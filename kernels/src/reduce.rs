//! 跨架构块级归约原语：
//! - `sm_70+` / `sm_80+`（Volta / Turing RTX 20 / Ampere RTX 30 / Ada RTX 40 / Hopper / Blackwell RTX 50，
//!   开启 `warp-shuffle`）：使用 `shfl.sync.bfly.b32` 做 warp 级蝶形归约，单次归约仅 2 次 `_syncthreads()`。
//! - `sm_61`（Pascal GTX 10，未开启 `warp-shuffle`）：使用共享内存树归约，零 Volta+ 指令。

use core::arch::nvptx::_syncthreads;

#[cfg(feature = "warp-shuffle")]
#[inline(always)]
unsafe fn shfl_bfly_u32(val: u32, delta: u32) -> u32 {
    let out: u32;
    core::arch::asm!(
        "shfl.sync.bfly.b32 {0}, {1}, {2}, 31, 0xffffffff;",
        out(reg32) out,
        in(reg32) val,
        in(reg32) delta,
    );
    out
}

#[cfg(feature = "warp-shuffle")]
#[inline(always)]
unsafe fn warp_sum(mut v: f32) -> f32 {
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 16));
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 8));
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 4));
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 2));
    v += f32::from_bits(shfl_bfly_u32(v.to_bits(), 1));
    v
}

#[cfg(feature = "warp-shuffle")]
#[inline(always)]
unsafe fn warp_max(mut v: f32) -> f32 {
    for d in [16u32, 8, 4, 2, 1] {
        let o = f32::from_bits(shfl_bfly_u32(v.to_bits(), d));
        if o > v {
            v = o;
        }
    }
    v
}

#[cfg(feature = "warp-shuffle")]
#[inline(always)]
unsafe fn warp_argmax(mut v: f32, mut idx: u32) -> (f32, u32) {
    for d in [16u32, 8, 4, 2, 1] {
        let ov = f32::from_bits(shfl_bfly_u32(v.to_bits(), d));
        let oi = shfl_bfly_u32(idx, d);
        if ov > v || (ov == v && oi < idx) {
            v = ov;
            idx = oi;
        }
    }
    (v, idx)
}

#[cfg(feature = "warp-shuffle")]
#[inline(always)]
unsafe fn warp_argmax_nan(mut v: f32, mut idx: u32) -> (f32, u32) {
    for d in [16u32, 8, 4, 2, 1] {
        let ov = f32::from_bits(shfl_bfly_u32(v.to_bits(), d));
        let oi = shfl_bfly_u32(idx, d);
        if idx == u32::MAX || oi == u32::MAX {
            idx = u32::MAX;
        } else if ov > v || (ov == v && oi < idx) {
            v = ov;
            idx = oi;
        }
    }
    (v, idx)
}

/// 64 线程组内求和（供 `gemv_nt_*` 每次对 1 个输出通道的 64 线程归约），结果写回 `*row_sm`（需 64 个 f32 槽）。
#[inline(always)]
pub(crate) unsafe fn group64_sum(row_sm: *mut f32, tx: usize, val: f32) -> f32 {
    #[cfg(feature = "warp-shuffle")]
    {
        let wv = warp_sum(val);
        if (tx & 31) == 0 {
            *row_sm.add(tx >> 5) = wv;
        }
        _syncthreads();
        let res = *row_sm + *row_sm.add(1);
        _syncthreads();
        res
    }
    #[cfg(not(feature = "warp-shuffle"))]
    {
        *row_sm.add(tx) = val;
        _syncthreads();
        let mut stride = 32;
        while stride > 0 {
            if tx < stride {
                *row_sm.add(tx) += *row_sm.add(tx + stride);
            }
            _syncthreads();
            stride >>= 1;
        }
        let res = *row_sm;
        _syncthreads();
        res
    }
}

/// 128 线程块求和，所有线程都拿到最终总和（`sm` 至少 128 个 f32 槽）。
#[inline(always)]
pub(crate) unsafe fn block128_sum(sm: *mut f32, tid: usize, val: f32) -> f32 {
    #[cfg(feature = "warp-shuffle")]
    {
        let wv = warp_sum(val);
        if (tid & 31) == 0 {
            *sm.add(tid >> 5) = wv;
        }
        _syncthreads();
        if tid < 32 {
            let x = if tid < 4 { *sm.add(tid) } else { 0.0 };
            let tot = warp_sum(x);
            if tid == 0 {
                *sm = tot;
            }
        }
        _syncthreads();
        *sm
    }
    #[cfg(not(feature = "warp-shuffle"))]
    {
        *sm.add(tid) = val;
        _syncthreads();
        let mut s = 64;
        while s > 0 {
            if tid < s {
                *sm.add(tid) += *sm.add(tid + s);
            }
            _syncthreads();
            s >>= 1;
        }
        *sm
    }
}

/// 128 线程块求最大值，所有线程都拿到最终最大值（`sm` 至少 128 个 f32 槽）。
#[inline(always)]
pub(crate) unsafe fn block128_max(sm: *mut f32, tid: usize, val: f32) -> f32 {
    #[cfg(feature = "warp-shuffle")]
    {
        let wv = warp_max(val);
        if (tid & 31) == 0 {
            *sm.add(tid >> 5) = wv;
        }
        _syncthreads();
        if tid < 32 {
            let x = if tid < 4 { *sm.add(tid) } else { f32::NEG_INFINITY };
            let m = warp_max(x);
            if tid == 0 {
                *sm = m;
            }
        }
        _syncthreads();
        *sm
    }
    #[cfg(not(feature = "warp-shuffle"))]
    {
        *sm.add(tid) = val;
        _syncthreads();
        let mut s = 64;
        while s > 0 {
            if tid < s {
                let b = *sm.add(tid + s);
                if b > *sm.add(tid) {
                    *sm.add(tid) = b;
                }
            }
            _syncthreads();
            s >>= 1;
        }
        *sm
    }
}

/// 256 线程块求和，所有线程都拿到最终总和（`sm` 至少 256 个 f32 槽）。
#[inline(always)]
pub(crate) unsafe fn block256_sum(sm: *mut f32, tid: usize, val: f32) -> f32 {
    #[cfg(feature = "warp-shuffle")]
    {
        let wv = warp_sum(val);
        if (tid & 31) == 0 {
            *sm.add(tid >> 5) = wv;
        }
        _syncthreads();
        if tid < 32 {
            let x = if tid < 8 { *sm.add(tid) } else { 0.0 };
            let tot = warp_sum(x);
            if tid == 0 {
                *sm = tot;
            }
        }
        _syncthreads();
        *sm
    }
    #[cfg(not(feature = "warp-shuffle"))]
    {
        *sm.add(tid) = val;
        _syncthreads();
        let mut s = 128;
        while s > 0 {
            if tid < s {
                *sm.add(tid) += *sm.add(tid + s);
            }
            _syncthreads();
            s >>= 1;
        }
        *sm
    }
}

/// 256 线程块求 `(max_val, argmax)`（同值取小下标），所有线程都拿到最终结果。
#[inline(always)]
pub(crate) unsafe fn block256_argmax(
    sm_val: *mut f32,
    sm_idx: *mut u32,
    tid: usize,
    val: f32,
    idx: u32,
) -> (f32, u32) {
    #[cfg(feature = "warp-shuffle")]
    {
        let (wv, wi) = warp_argmax(val, idx);
        if (tid & 31) == 0 {
            let w = tid >> 5;
            *sm_val.add(w) = wv;
            *sm_idx.add(w) = wi;
        }
        _syncthreads();
        if tid < 32 {
            let (xv, xi) = if tid < 8 {
                (*sm_val.add(tid), *sm_idx.add(tid))
            } else {
                (f32::NEG_INFINITY, u32::MAX)
            };
            let (mv, mi) = warp_argmax(xv, xi);
            if tid == 0 {
                *sm_val = mv;
                *sm_idx = mi;
            }
        }
        _syncthreads();
        (*sm_val, *sm_idx)
    }
    #[cfg(not(feature = "warp-shuffle"))]
    {
        *sm_val.add(tid) = val;
        *sm_idx.add(tid) = idx;
        _syncthreads();
        let mut s = 128;
        while s > 0 {
            if tid < s {
                let va = *sm_val.add(tid);
                let ia = *sm_idx.add(tid);
                let vb = *sm_val.add(tid + s);
                let ib = *sm_idx.add(tid + s);
                if vb > va || (vb == va && ib < ia) {
                    *sm_val.add(tid) = vb;
                    *sm_idx.add(tid) = ib;
                }
            }
            _syncthreads();
            s >>= 1;
        }
        let res = (*sm_val, *sm_idx);
        _syncthreads();
        res
    }
}

/// 256 线程块求带 `u32::MAX`（NaN/Inf 哨兵）传播的 argmax，返回 `tid == 0` 所需的最终下标。
#[inline(always)]
pub(crate) unsafe fn block256_argmax_nan(
    sm_val: *mut f32,
    sm_idx: *mut u32,
    tid: usize,
    val: f32,
    idx: u32,
) -> u32 {
    #[cfg(feature = "warp-shuffle")]
    {
        let (wv, wi) = warp_argmax_nan(val, idx);
        if (tid & 31) == 0 {
            let w = tid >> 5;
            *sm_val.add(w) = wv;
            *sm_idx.add(w) = wi;
        }
        _syncthreads();
        if tid < 32 {
            let (xv, xi) = if tid < 8 {
                (*sm_val.add(tid), *sm_idx.add(tid))
            } else {
                (f32::NEG_INFINITY, 0)
            };
            let (_, mi) = warp_argmax_nan(xv, xi);
            if tid == 0 {
                *sm_idx = mi;
            }
        }
        _syncthreads();
        *sm_idx
    }
    #[cfg(not(feature = "warp-shuffle"))]
    {
        *sm_val.add(tid) = val;
        *sm_idx.add(tid) = idx;
        _syncthreads();
        let mut s = 128;
        while s > 0 {
            if tid < s {
                let va = *sm_val.add(tid);
                let ia = *sm_idx.add(tid);
                let vb = *sm_val.add(tid + s);
                let ib = *sm_idx.add(tid + s);
                if ia == u32::MAX || ib == u32::MAX {
                    *sm_idx.add(tid) = u32::MAX;
                } else if vb > va || (vb == va && ib < ia) {
                    *sm_val.add(tid) = vb;
                    *sm_idx.add(tid) = ib;
                }
            }
            _syncthreads();
            s >>= 1;
        }
        *sm_idx
    }
}
