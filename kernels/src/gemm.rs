//! 全系列 NVIDIA GPU 高性能 GEMM / GEMV / Tensor Core MMA 内核集：
//! - `sgemm`：64×64 通用批量分块 SGEMM（0 栈帧，用于中小矩阵与隐式卷积）。
//! - `sgemm_64x128`：64×128 4×8 显式寄存器分块高吞吐 SGEMM（0 栈帧，<=128 寄存器支持 2 块/SM，融合行/列偏置）。
//! - `sgemm_nt_bf16` / `sgemm_nt_f32`：64×64 右转置线性层 `A[M,K] · W[N,K]^T + bias[N]`（原生 BF16 权重半显存）。
//! - `sgemm_nt_64x128_bf16` / `sgemm_nt_64x128_f32`：64×128 4×8 寄存器分块右转置线性层（0 栈帧）。
//! - `gemv_nt_bf16` / `gemv_nt_f32`：小 M（`1..=8`）纯寄存器协作 K-归约内核（0 栈帧，sm_70+ 启用 `shfl.sync`）。
//! - `mma_nt_bf16`（`#[cfg(feature = "tensor-core-bf16")]`，`sm_80..sm_120` 即 RTX 30/40/50 & A100/L4/H100/B200）：
//!   原生硬件 BF16 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` 64×64×16 4-warp 内核。

use core::arch::nvptx::{
    _block_idx_x, _block_idx_y, _block_idx_z, _syncthreads, _thread_idx_x, _thread_idx_y,
};

use crate::reduce::group64_sum;

#[inline(always)]
fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[cfg(feature = "tensor-core-bf16")]
#[inline(always)]
fn f32_to_bf16_rn(v: f32) -> u16 {
    let u = v.to_bits();
    // IEEE 754 round-to-nearest-even（保留 NaN 静默位）
    let r = u.wrapping_add(0x7FFF + ((u >> 16) & 1));
    (r >> 16) as u16
}

// ============================================================================
// 1. 通用 64×64 批量 SGEMM（0 栈帧）
// ============================================================================

const BM: usize = 64;
const BN: usize = 64;
const BK: usize = 16;
const THREADS: usize = 256;
const SIDE: usize = 16;
const SA_LD: usize = BM + 1;

#[inline(always)]
unsafe fn smem_64() -> *mut f32 {
    let p: u64;
    core::arch::asm!(
        "{{ .shared .align 16 .b8 sgemm_t64[8256]; .reg .u64 t; mov.u64 t, sgemm_t64; cvta.shared.u64 {0}, t; }}",
        out(reg64) p,
    );
    p as *mut f32
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn sgemm(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    ldb: u32,
    accumulate: u32,
    sa: u64,
    sb: u64,
    sc: u64,
) {
    let z = _block_idx_z() as usize;
    let a = a.add(z * sa as usize);
    let b = b.add(z * sb as usize);
    let c = c.add(z * sc as usize);
    let (m, n, k, ldb) = (m as usize, n as usize, k as usize, ldb as usize);
    let tx = _thread_idx_x() as usize;
    let ty = _thread_idx_y() as usize;
    let tid = ty * SIDE + tx;
    let row0 = _block_idx_y() as usize * BM;
    let col0 = _block_idx_x() as usize * BN;
    let sm = smem_64();
    let s_a = sm;
    let s_b = sm.add(BK * SA_LD);
    let mut acc = [[0.0f32; 4]; 4];
    let mut kk = 0;
    while kk < k {
        for r in 0..BM * BK / THREADS {
            let idx = tid + r * THREADS;
            let (i, p) = (idx / BK, idx % BK);
            let (gi, gp) = (row0 + i, kk + p);
            *s_a.add(p * SA_LD + i) = if gi < m && gp < k {
                *a.add(gi * k + gp)
            } else {
                0.0
            };
            let (p, j) = (idx / BN, idx % BN);
            let (gp, gj) = (kk + p, col0 + j);
            *s_b.add(p * BN + j) = if gp < k && gj < n {
                *b.add(gp * ldb + gj)
            } else {
                0.0
            };
        }
        _syncthreads();
        for p in 0..BK {
            let mut av = [0.0f32; 4];
            let mut bv = [0.0f32; 4];
            for x in 0..4 {
                av[x] = *s_a.add(p * SA_LD + ty + SIDE * x);
                bv[x] = *s_b.add(p * BN + tx + SIDE * x);
            }
            for i in 0..4 {
                for j in 0..4 {
                    acc[i][j] = core::f32::math::mul_add(av[i], bv[j], acc[i][j]);
                }
            }
        }
        _syncthreads();
        kk += BK;
    }
    for i in 0..4 {
        let row = row0 + ty + SIDE * i;
        if row < m {
            for j in 0..4 {
                let col = col0 + tx + SIDE * j;
                if col < n {
                    let p = c.add(row * n + col);
                    *p = if accumulate != 0 {
                        *p + acc[i][j]
                    } else {
                        acc[i][j]
                    };
                }
            }
        }
    }
}

// ============================================================================
// 2. 零栈帧 64×128（4×8 标量寄存器分块）高吞吐 SGEMM（含融合行/列偏置）
//    SMEM: BK * (64 + 1) + BK * 128 = 16 * 193 = 3088 f32 = 12352 B
// ============================================================================

const BN128: usize = 128;
const SB128_LD: usize = BN128 + 1;

#[inline(always)]
unsafe fn smem_64x128() -> *mut f32 {
    let p: u64;
    core::arch::asm!(
        "{{ .shared .align 16 .b8 sgemm_t64x128[12416]; .reg .u64 t; mov.u64 t, sgemm_t64x128; cvta.shared.u64 {0}, t; }}",
        out(reg64) p,
    );
    p as *mut f32
}

/// 4×8 外积累加宏：全部 32 个累加器驻留标量寄存器（0 字节本地栈帧）。
macro_rules! fma_row8 {
    ($a:expr, $b0:expr, $b1:expr, $b2:expr, $b3:expr, $b4:expr, $b5:expr, $b6:expr, $b7:expr,
     $c0:expr, $c1:expr, $c2:expr, $c3:expr, $c4:expr, $c5:expr, $c6:expr, $c7:expr) => {
        $c0 = core::f32::math::mul_add($a, $b0, $c0);
        $c1 = core::f32::math::mul_add($a, $b1, $c1);
        $c2 = core::f32::math::mul_add($a, $b2, $c2);
        $c3 = core::f32::math::mul_add($a, $b3, $c3);
        $c4 = core::f32::math::mul_add($a, $b4, $c4);
        $c5 = core::f32::math::mul_add($a, $b5, $c5);
        $c6 = core::f32::math::mul_add($a, $b6, $c6);
        $c7 = core::f32::math::mul_add($a, $b7, $c7);
    };
}

macro_rules! store_row8_bias {
    ($row:expr, $m:expr, $col0:expr, $tx:expr, $n:expr, $c:expr, $bias:expr, $bias_mode:expr, $acc_flag:expr,
     $v0:expr, $v1:expr, $v2:expr, $v3:expr, $v4:expr, $v5:expr, $v6:expr, $v7:expr) => {
        if $row < $m {
            let rb = if $bias_mode == 1 { *$bias.add($row) } else { 0.0 };
            let rbase = $c.add($row * $n);
            macro_rules! put_one {
                ($j:expr, $v:expr) => {{
                    let col = $col0 + $tx + SIDE * $j;
                    if col < $n {
                        let cb = if $bias_mode == 2 { *$bias.add(col) } else { rb };
                        let p = rbase.add(col);
                        *p = if $acc_flag != 0 { *p + $v + cb } else { $v + cb };
                    }
                }};
            }
            put_one!(0, $v0);
            put_one!(1, $v1);
            put_one!(2, $v2);
            put_one!(3, $v3);
            put_one!(4, $v4);
            put_one!(5, $v5);
            put_one!(6, $v6);
            put_one!(7, $v7);
        }
    };
}

/// `bias_mode`: 0 = 无偏置，1 = 行偏置 `bias[row]`（卷积用），2 = 列偏置 `bias[col]`（线性层用）。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn sgemm_64x128(
    a: *const f32,
    b: *const f32,
    bias: *const f32,
    c: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    ldb: u32,
    accumulate: u32,
    bias_mode: u32,
    sa: u64,
    sb: u64,
    sc: u64,
) {
    let z = _block_idx_z() as usize;
    let a = a.add(z * sa as usize);
    let b = b.add(z * sb as usize);
    let c = c.add(z * sc as usize);
    let (m, n, k, ldb) = (m as usize, n as usize, k as usize, ldb as usize);
    let tx = _thread_idx_x() as usize;
    let ty = _thread_idx_y() as usize;
    let tid = ty * SIDE + tx;
    let row0 = _block_idx_y() as usize * BM;
    let col0 = _block_idx_x() as usize * BN128;
    let sm = smem_64x128();
    let s_a = sm;
    let s_b = sm.add(BK * SA_LD);

    let (mut c00, mut c01, mut c02, mut c03, mut c04, mut c05, mut c06, mut c07) = (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut c10, mut c11, mut c12, mut c13, mut c14, mut c15, mut c16, mut c17) = (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut c20, mut c21, mut c22, mut c23, mut c24, mut c25, mut c26, mut c27) = (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut c30, mut c31, mut c32, mut c33, mut c34, mut c35, mut c36, mut c37) = (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    let mut kk = 0;
    while kk < k {
        for r in 0..4 {
            let idx = tid + r * THREADS;
            let (i, p) = (idx / BK, idx % BK);
            let (gi, gp) = (row0 + i, kk + p);
            *s_a.add(p * SA_LD + i) = if gi < m && gp < k {
                *a.add(gi * k + gp)
            } else {
                0.0
            };
        }
        for r in 0..8 {
            let idx = tid + r * THREADS;
            let (p, j) = (idx / BN128, idx % BN128);
            let (gp, gj) = (kk + p, col0 + j);
            *s_b.add(p * BN128 + j) = if gp < k && gj < n {
                *b.add(gp * ldb + gj)
            } else {
                0.0
            };
        }
        _syncthreads();
        for p in 0..BK {
            let pa = s_a.add(p * SA_LD + ty);
            let a0 = *pa;
            let a1 = *pa.add(SIDE);
            let a2 = *pa.add(SIDE * 2);
            let a3 = *pa.add(SIDE * 3);
            let pb = s_b.add(p * BN128 + tx);
            let b0 = *pb;
            let b1 = *pb.add(SIDE);
            let b2 = *pb.add(SIDE * 2);
            let b3 = *pb.add(SIDE * 3);
            let b4 = *pb.add(SIDE * 4);
            let b5 = *pb.add(SIDE * 5);
            let b6 = *pb.add(SIDE * 6);
            let b7 = *pb.add(SIDE * 7);
            fma_row8!(a0, b0, b1, b2, b3, b4, b5, b6, b7, c00, c01, c02, c03, c04, c05, c06, c07);
            fma_row8!(a1, b0, b1, b2, b3, b4, b5, b6, b7, c10, c11, c12, c13, c14, c15, c16, c17);
            fma_row8!(a2, b0, b1, b2, b3, b4, b5, b6, b7, c20, c21, c22, c23, c24, c25, c26, c27);
            fma_row8!(a3, b0, b1, b2, b3, b4, b5, b6, b7, c30, c31, c32, c33, c34, c35, c36, c37);
        }
        _syncthreads();
        kk += BK;
    }
    store_row8_bias!(row0 + ty, m, col0, tx, n, c, bias, bias_mode, accumulate, c00, c01, c02, c03, c04, c05, c06, c07);
    store_row8_bias!(row0 + ty + SIDE, m, col0, tx, n, c, bias, bias_mode, accumulate, c10, c11, c12, c13, c14, c15, c16, c17);
    store_row8_bias!(row0 + ty + SIDE * 2, m, col0, tx, n, c, bias, bias_mode, accumulate, c20, c21, c22, c23, c24, c25, c26, c27);
    store_row8_bias!(row0 + ty + SIDE * 3, m, col0, tx, n, c, bias, bias_mode, accumulate, c30, c31, c32, c33, c34, c35, c36, c37);
}

// ============================================================================
// 3. 右转置线性层 64×64 & 64×128：C[M,N] = A[M,K] · W[N,K]^T + bias[N]
// ============================================================================

#[inline(always)]
unsafe fn smem_64_nt() -> *mut f32 {
    let p: u64;
    core::arch::asm!(
        "{{ .shared .align 16 .b8 sgemm_nt64[8320]; .reg .u64 t; mov.u64 t, sgemm_nt64; cvta.shared.u64 {0}, t; }}",
        out(reg64) p,
    );
    p as *mut f32
}

/// 64×64 右转置 BF16 权重线性层 GEMM（带批次与融合偏置，0 栈帧）。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn sgemm_nt_bf16(
    a: *const f32,
    w: *const u16,
    bias: *const f32,
    c: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
    sa: u64,
    sc: u64,
) {
    let z = _block_idx_z() as usize;
    let a = a.add(z * sa as usize);
    let c = c.add(z * sc as usize);
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let tx = _thread_idx_x() as usize;
    let ty = _thread_idx_y() as usize;
    let tid = ty * SIDE + tx;
    let row0 = _block_idx_y() as usize * BM;
    let col0 = _block_idx_x() as usize * BN;
    let sm = smem_64_nt();
    let s_a = sm;
    let s_b = sm.add(BK * SA_LD);
    let mut acc = [[0.0f32; 4]; 4];
    let mut kk = 0;
    while kk < k {
        for r in 0..4 {
            let idx = tid + r * THREADS;
            let (i, p) = (idx / BK, idx % BK);
            let (gi, gp) = (row0 + i, kk + p);
            *s_a.add(p * SA_LD + i) = if gi < m && gp < k {
                *a.add(gi * k + gp)
            } else {
                0.0
            };
            let gj = col0 + i;
            *s_b.add(p * SA_LD + i) = if gj < n && gp < k {
                bf16_to_f32(*w.add(gj * k + gp))
            } else {
                0.0
            };
        }
        _syncthreads();
        for p in 0..BK {
            let mut av = [0.0f32; 4];
            let mut bv = [0.0f32; 4];
            for x in 0..4 {
                av[x] = *s_a.add(p * SA_LD + ty + SIDE * x);
                bv[x] = *s_b.add(p * SA_LD + tx + SIDE * x);
            }
            for i in 0..4 {
                for j in 0..4 {
                    acc[i][j] = core::f32::math::mul_add(av[i], bv[j], acc[i][j]);
                }
            }
        }
        _syncthreads();
        kk += BK;
    }
    for i in 0..4 {
        let row = row0 + ty + SIDE * i;
        if row < m {
            for j in 0..4 {
                let col = col0 + tx + SIDE * j;
                if col < n {
                    let bval = if has_bias != 0 { *bias.add(col) } else { 0.0 };
                    *c.add(row * n + col) = acc[i][j] + bval;
                }
            }
        }
    }
}

/// 64×64 右转置 F32 权重线性层 GEMM（带批次与融合偏置，0 栈帧）。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn sgemm_nt_f32(
    a: *const f32,
    w: *const f32,
    bias: *const f32,
    c: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
    sa: u64,
    sc: u64,
) {
    let z = _block_idx_z() as usize;
    let a = a.add(z * sa as usize);
    let c = c.add(z * sc as usize);
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let tx = _thread_idx_x() as usize;
    let ty = _thread_idx_y() as usize;
    let tid = ty * SIDE + tx;
    let row0 = _block_idx_y() as usize * BM;
    let col0 = _block_idx_x() as usize * BN;
    let sm = smem_64_nt();
    let s_a = sm;
    let s_b = sm.add(BK * SA_LD);
    let mut acc = [[0.0f32; 4]; 4];
    let mut kk = 0;
    while kk < k {
        for r in 0..4 {
            let idx = tid + r * THREADS;
            let (i, p) = (idx / BK, idx % BK);
            let (gi, gp) = (row0 + i, kk + p);
            *s_a.add(p * SA_LD + i) = if gi < m && gp < k {
                *a.add(gi * k + gp)
            } else {
                0.0
            };
            let gj = col0 + i;
            *s_b.add(p * SA_LD + i) = if gj < n && gp < k {
                *w.add(gj * k + gp)
            } else {
                0.0
            };
        }
        _syncthreads();
        for p in 0..BK {
            let mut av = [0.0f32; 4];
            let mut bv = [0.0f32; 4];
            for x in 0..4 {
                av[x] = *s_a.add(p * SA_LD + ty + SIDE * x);
                bv[x] = *s_b.add(p * SA_LD + tx + SIDE * x);
            }
            for i in 0..4 {
                for j in 0..4 {
                    acc[i][j] = core::f32::math::mul_add(av[i], bv[j], acc[i][j]);
                }
            }
        }
        _syncthreads();
        kk += BK;
    }
    for i in 0..4 {
        let row = row0 + ty + SIDE * i;
        if row < m {
            for j in 0..4 {
                let col = col0 + tx + SIDE * j;
                if col < n {
                    let bval = if has_bias != 0 { *bias.add(col) } else { 0.0 };
                    *c.add(row * n + col) = acc[i][j] + bval;
                }
            }
        }
    }
}

/// 零栈帧 64×128 右转置 BF16 权重线性层 GEMM（4×8 标量寄存器分块）。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn sgemm_nt_64x128_bf16(
    a: *const f32,
    w: *const u16,
    bias: *const f32,
    c: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
    sa: u64,
    sc: u64,
) {
    let z = _block_idx_z() as usize;
    let a = a.add(z * sa as usize);
    let c = c.add(z * sc as usize);
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let tx = _thread_idx_x() as usize;
    let ty = _thread_idx_y() as usize;
    let tid = ty * SIDE + tx;
    let row0 = _block_idx_y() as usize * BM;
    let col0 = _block_idx_x() as usize * BN128;
    let sm = smem_64x128();
    let s_a = sm;
    let s_b = sm.add(BK * SA_LD);

    let (mut c00, mut c01, mut c02, mut c03, mut c04, mut c05, mut c06, mut c07) = (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut c10, mut c11, mut c12, mut c13, mut c14, mut c15, mut c16, mut c17) = (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut c20, mut c21, mut c22, mut c23, mut c24, mut c25, mut c26, mut c27) = (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut c30, mut c31, mut c32, mut c33, mut c34, mut c35, mut c36, mut c37) = (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    let mut kk = 0;
    while kk < k {
        for r in 0..4 {
            let idx = tid + r * THREADS;
            let (i, p) = (idx / BK, idx % BK);
            let (gi, gp) = (row0 + i, kk + p);
            *s_a.add(p * SA_LD + i) = if gi < m && gp < k {
                *a.add(gi * k + gp)
            } else {
                0.0
            };
        }
        for r in 0..8 {
            let idx = tid + r * THREADS;
            let (j, p) = (idx / BK, idx % BK);
            let (gj, gp) = (col0 + j, kk + p);
            *s_b.add(p * SB128_LD + j) = if gj < n && gp < k {
                bf16_to_f32(*w.add(gj * k + gp))
            } else {
                0.0
            };
        }
        _syncthreads();
        for p in 0..BK {
            let pa = s_a.add(p * SA_LD + ty);
            let a0 = *pa;
            let a1 = *pa.add(SIDE);
            let a2 = *pa.add(SIDE * 2);
            let a3 = *pa.add(SIDE * 3);
            let pb = s_b.add(p * SB128_LD + tx);
            let b0 = *pb;
            let b1 = *pb.add(SIDE);
            let b2 = *pb.add(SIDE * 2);
            let b3 = *pb.add(SIDE * 3);
            let b4 = *pb.add(SIDE * 4);
            let b5 = *pb.add(SIDE * 5);
            let b6 = *pb.add(SIDE * 6);
            let b7 = *pb.add(SIDE * 7);
            fma_row8!(a0, b0, b1, b2, b3, b4, b5, b6, b7, c00, c01, c02, c03, c04, c05, c06, c07);
            fma_row8!(a1, b0, b1, b2, b3, b4, b5, b6, b7, c10, c11, c12, c13, c14, c15, c16, c17);
            fma_row8!(a2, b0, b1, b2, b3, b4, b5, b6, b7, c20, c21, c22, c23, c24, c25, c26, c27);
            fma_row8!(a3, b0, b1, b2, b3, b4, b5, b6, b7, c30, c31, c32, c33, c34, c35, c36, c37);
        }
        _syncthreads();
        kk += BK;
    }
    let bm = if has_bias != 0 { 2u32 } else { 0u32 };
    store_row8_bias!(row0 + ty, m, col0, tx, n, c, bias, bm, 0u32, c00, c01, c02, c03, c04, c05, c06, c07);
    store_row8_bias!(row0 + ty + SIDE, m, col0, tx, n, c, bias, bm, 0u32, c10, c11, c12, c13, c14, c15, c16, c17);
    store_row8_bias!(row0 + ty + SIDE * 2, m, col0, tx, n, c, bias, bm, 0u32, c20, c21, c22, c23, c24, c25, c26, c27);
    store_row8_bias!(row0 + ty + SIDE * 3, m, col0, tx, n, c, bias, bm, 0u32, c30, c31, c32, c33, c34, c35, c36, c37);
}

/// 零栈帧 64×128 右转置 F32 权重线性层 GEMM（4×8 标量寄存器分块）。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn sgemm_nt_64x128_f32(
    a: *const f32,
    w: *const f32,
    bias: *const f32,
    c: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
    sa: u64,
    sc: u64,
) {
    let z = _block_idx_z() as usize;
    let a = a.add(z * sa as usize);
    let c = c.add(z * sc as usize);
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let tx = _thread_idx_x() as usize;
    let ty = _thread_idx_y() as usize;
    let tid = ty * SIDE + tx;
    let row0 = _block_idx_y() as usize * BM;
    let col0 = _block_idx_x() as usize * BN128;
    let sm = smem_64x128();
    let s_a = sm;
    let s_b = sm.add(BK * SA_LD);

    let (mut c00, mut c01, mut c02, mut c03, mut c04, mut c05, mut c06, mut c07) = (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut c10, mut c11, mut c12, mut c13, mut c14, mut c15, mut c16, mut c17) = (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut c20, mut c21, mut c22, mut c23, mut c24, mut c25, mut c26, mut c27) = (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut c30, mut c31, mut c32, mut c33, mut c34, mut c35, mut c36, mut c37) = (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    let mut kk = 0;
    while kk < k {
        for r in 0..4 {
            let idx = tid + r * THREADS;
            let (i, p) = (idx / BK, idx % BK);
            let (gi, gp) = (row0 + i, kk + p);
            *s_a.add(p * SA_LD + i) = if gi < m && gp < k {
                *a.add(gi * k + gp)
            } else {
                0.0
            };
        }
        for r in 0..8 {
            let idx = tid + r * THREADS;
            let (j, p) = (idx / BK, idx % BK);
            let (gj, gp) = (col0 + j, kk + p);
            *s_b.add(p * SB128_LD + j) = if gj < n && gp < k {
                *w.add(gj * k + gp)
            } else {
                0.0
            };
        }
        _syncthreads();
        for p in 0..BK {
            let pa = s_a.add(p * SA_LD + ty);
            let a0 = *pa;
            let a1 = *pa.add(SIDE);
            let a2 = *pa.add(SIDE * 2);
            let a3 = *pa.add(SIDE * 3);
            let pb = s_b.add(p * SB128_LD + tx);
            let b0 = *pb;
            let b1 = *pb.add(SIDE);
            let b2 = *pb.add(SIDE * 2);
            let b3 = *pb.add(SIDE * 3);
            let b4 = *pb.add(SIDE * 4);
            let b5 = *pb.add(SIDE * 5);
            let b6 = *pb.add(SIDE * 6);
            let b7 = *pb.add(SIDE * 7);
            fma_row8!(a0, b0, b1, b2, b3, b4, b5, b6, b7, c00, c01, c02, c03, c04, c05, c06, c07);
            fma_row8!(a1, b0, b1, b2, b3, b4, b5, b6, b7, c10, c11, c12, c13, c14, c15, c16, c17);
            fma_row8!(a2, b0, b1, b2, b3, b4, b5, b6, b7, c20, c21, c22, c23, c24, c25, c26, c27);
            fma_row8!(a3, b0, b1, b2, b3, b4, b5, b6, b7, c30, c31, c32, c33, c34, c35, c36, c37);
        }
        _syncthreads();
        kk += BK;
    }
    let bm = if has_bias != 0 { 2u32 } else { 0u32 };
    store_row8_bias!(row0 + ty, m, col0, tx, n, c, bias, bm, 0u32, c00, c01, c02, c03, c04, c05, c06, c07);
    store_row8_bias!(row0 + ty + SIDE, m, col0, tx, n, c, bias, bm, 0u32, c10, c11, c12, c13, c14, c15, c16, c17);
    store_row8_bias!(row0 + ty + SIDE * 2, m, col0, tx, n, c, bias, bm, 0u32, c20, c21, c22, c23, c24, c25, c26, c27);
    store_row8_bias!(row0 + ty + SIDE * 3, m, col0, tx, n, c, bias, bm, 0u32, c30, c31, c32, c33, c34, c35, c36, c37);
}

// ============================================================================
// 4. 零栈帧小 M（M ∈ 1..=8）协作 K-归约 GEMV（纯寄存器累加 + sm_70+ shfl.sync）
//    Block = (64, 4, 1) = 256 线程：每 64 线程协作算 1 个输出通道
// ============================================================================

const GEMV_K_THREADS: usize = 64;
const GEMV_ROWS_PER_BLK: usize = 4;

#[inline(always)]
unsafe fn smem_gemv() -> *mut f32 {
    let p: u64;
    core::arch::asm!(
        "{{ .shared .align 16 .b8 gemv_red[1024]; .reg .u64 t; mov.u64 t, gemv_red; cvta.shared.u64 {0}, t; }}",
        out(reg64) p,
    );
    p as *mut f32
}

macro_rules! gemv_accum_pair {
    ($m:expr, $a:expr, $k:expr, $p:expr, $w0:expr, $w1:expr,
     $a0:expr, $a1:expr, $a2:expr, $a3:expr, $a4:expr, $a5:expr, $a6:expr, $a7:expr) => {
        macro_rules! step_r {
            ($r:expr, $acc:expr) => {
                if $r < $m {
                    let base = $a.add($r * $k + $p);
                    $acc = core::f32::math::mul_add(*base, $w0, $acc);
                    $acc = core::f32::math::mul_add(*base.add(1), $w1, $acc);
                }
            };
        }
        step_r!(0, $a0);
        step_r!(1, $a1);
        step_r!(2, $a2);
        step_r!(3, $a3);
        step_r!(4, $a4);
        step_r!(5, $a5);
        step_r!(6, $a6);
        step_r!(7, $a7);
    };
}

macro_rules! gemv_accum_one {
    ($m:expr, $a:expr, $k:expr, $p:expr, $wv:expr,
     $a0:expr, $a1:expr, $a2:expr, $a3:expr, $a4:expr, $a5:expr, $a6:expr, $a7:expr) => {
        if 0 < $m { $a0 = core::f32::math::mul_add(*$a.add($p), $wv, $a0); }
        if 1 < $m { $a1 = core::f32::math::mul_add(*$a.add($k + $p), $wv, $a1); }
        if 2 < $m { $a2 = core::f32::math::mul_add(*$a.add(2 * $k + $p), $wv, $a2); }
        if 3 < $m { $a3 = core::f32::math::mul_add(*$a.add(3 * $k + $p), $wv, $a3); }
        if 4 < $m { $a4 = core::f32::math::mul_add(*$a.add(4 * $k + $p), $wv, $a4); }
        if 5 < $m { $a5 = core::f32::math::mul_add(*$a.add(5 * $k + $p), $wv, $a5); }
        if 6 < $m { $a6 = core::f32::math::mul_add(*$a.add(6 * $k + $p), $wv, $a6); }
        if 7 < $m { $a7 = core::f32::math::mul_add(*$a.add(7 * $k + $p), $wv, $a7); }
    };
}

macro_rules! gemv_reduce_store {
    ($m:expr, $row_sm:expr, $tx:expr, $col:expr, $n:expr, $c:expr, $bval:expr,
     $a0:expr, $a1:expr, $a2:expr, $a3:expr, $a4:expr, $a5:expr, $a6:expr, $a7:expr) => {
        macro_rules! red_r {
            ($r:expr, $acc:expr) => {
                if $r < $m {
                    let s = group64_sum($row_sm, $tx, $acc);
                    if $tx == 0 && $col < $n {
                        *$c.add($r * $n + $col) = s + $bval;
                    }
                }
            };
        }
        red_r!(0, $a0);
        red_r!(1, $a1);
        red_r!(2, $a2);
        red_r!(3, $a3);
        red_r!(4, $a4);
        red_r!(5, $a5);
        red_r!(6, $a6);
        red_r!(7, $a7);
    };
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemv_nt_bf16(
    a: *const f32,
    w: *const u16,
    bias: *const f32,
    c: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
) {
    let tx = _thread_idx_x() as usize; // 0..64
    let ty = _thread_idx_y() as usize; // 0..4
    let col = _block_idx_x() as usize * GEMV_ROWS_PER_BLK + ty;
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let sm = smem_gemv();
    let row_sm = sm.add(ty * GEMV_K_THREADS);

    let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) =
        (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    if col < n {
        let wrow = w.add(col * k);
        if (k & 1) == 0 && ((w as usize) & 3) == 0 {
            let k2 = k / 2;
            let wrow_u32 = wrow as *const u32;
            let mut p2 = tx;
            while p2 < k2 {
                let packed = *wrow_u32.add(p2);
                let w0 = f32::from_bits((packed & 0xFFFF) << 16);
                let w1 = f32::from_bits(packed & 0xFFFF_0000);
                let p = p2 * 2;
                gemv_accum_pair!(m, a, k, p, w0, w1, a0, a1, a2, a3, a4, a5, a6, a7);
                p2 += GEMV_K_THREADS;
            }
        } else {
            let mut p = tx;
            while p < k {
                let wv = bf16_to_f32(*wrow.add(p));
                gemv_accum_one!(m, a, k, p, wv, a0, a1, a2, a3, a4, a5, a6, a7);
                p += GEMV_K_THREADS;
            }
        }
    }
    let bval = if col < n && has_bias != 0 {
        *bias.add(col)
    } else {
        0.0
    };
    gemv_reduce_store!(m, row_sm, tx, col, n, c, bval, a0, a1, a2, a3, a4, a5, a6, a7);
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemv_nt_f32(
    a: *const f32,
    w: *const f32,
    bias: *const f32,
    c: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
) {
    let tx = _thread_idx_x() as usize;
    let ty = _thread_idx_y() as usize;
    let col = _block_idx_x() as usize * GEMV_ROWS_PER_BLK + ty;
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let sm = smem_gemv();
    let row_sm = sm.add(ty * GEMV_K_THREADS);

    let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) =
        (0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    if col < n {
        let wrow = w.add(col * k);
        let mut p = tx;
        while p < k {
            let wv = *wrow.add(p);
            gemv_accum_one!(m, a, k, p, wv, a0, a1, a2, a3, a4, a5, a6, a7);
            p += GEMV_K_THREADS;
        }
    }
    let bval = if col < n && has_bias != 0 {
        *bias.add(col)
    } else {
        0.0
    };
    gemv_reduce_store!(m, row_sm, tx, col, n, c, bval, a0, a1, a2, a3, a4, a5, a6, a7);
}

// ============================================================================
// 5. Ampere / Ada / Hopper / Blackwell (sm_80..sm_120: RTX 30/40/50 & A100/L4/H100/B200)
//    原生硬件 BF16 Tensor Core MMA：mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//    Grid = (N.div_ceil(64), M.div_ceil(64), batch), Block = (128, 1, 1) (4 warps: 2×2)
//    SMEM: 2 × (64 × 24 × 2 B) = 6144 B（零 bank conflict，零栈帧）
// ============================================================================

#[cfg(feature = "tensor-core-bf16")]
const TC_STRIDE_U16: usize = 24;
#[cfg(feature = "tensor-core-bf16")]
const TC_STRIDE_U32: usize = TC_STRIDE_U16 / 2; // 12

#[cfg(feature = "tensor-core-bf16")]
#[inline(always)]
unsafe fn smem_tc_bf16() -> *mut u16 {
    let p: u64;
    core::arch::asm!(
        "{{ .shared .align 16 .b8 tc_bf16[6144]; .reg .u64 t; mov.u64 t, tc_bf16; cvta.shared.u64 {0}, t; }}",
        out(reg64) p,
    );
    p as *mut u16
}

#[cfg(feature = "tensor-core-bf16")]
#[inline(always)]
unsafe fn mma_m16n8k16_bf16(
    d0: &mut f32,
    d1: &mut f32,
    d2: &mut f32,
    d3: &mut f32,
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    b0: u32,
    b1: u32,
) {
    core::arch::asm!(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{0}, {1}, {2}, {3}}}, {{{4}, {5}, {6}, {7}}}, {{{8}, {9}}}, {{{0}, {1}, {2}, {3}}};",
        inout(reg32) *d0,
        inout(reg32) *d1,
        inout(reg32) *d2,
        inout(reg32) *d3,
        in(reg32) a0,
        in(reg32) a1,
        in(reg32) a2,
        in(reg32) a3,
        in(reg32) b0,
        in(reg32) b1,
    );
}

#[cfg(feature = "tensor-core-bf16")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mma_nt_bf16(
    a: *const f32,
    w: *const u16,
    bias: *const f32,
    c: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
    sa: u64,
    sc: u64,
) {
    let z = _block_idx_z() as usize;
    let a = a.add(z * sa as usize);
    let c = c.add(z * sc as usize);
    let (m, n, k) = (m as usize, n as usize, k as usize);
    let tid = _thread_idx_x() as usize; // 0..128
    let warp = tid >> 5; // 0..4
    let lane = tid & 31; // 0..32
    let group = lane >> 2; // 0..8
    let tid_g = lane & 3; // 0..4
    let warp_m = (warp >> 1) * 32; // 0 or 32
    let warp_n = (warp & 1) * 32; // 0 or 32
    let row0 = _block_idx_y() as usize * 64;
    let col0 = _block_idx_x() as usize * 64;

    let sm = smem_tc_bf16();
    let s_a = sm;
    let s_b = sm.add(64 * TC_STRIDE_U16);
    let s_a32 = s_a as *const u32;
    let s_b32 = s_b as *const u32;

    // 2×4 个 m16n8k16 瓦片，共 32 个标量 FP32 累加器（零栈帧）
    let (mut c00_0, mut c00_1, mut c00_2, mut c00_3) = (0.0f32, 0.0, 0.0, 0.0);
    let (mut c01_0, mut c01_1, mut c01_2, mut c01_3) = (0.0f32, 0.0, 0.0, 0.0);
    let (mut c02_0, mut c02_1, mut c02_2, mut c02_3) = (0.0f32, 0.0, 0.0, 0.0);
    let (mut c03_0, mut c03_1, mut c03_2, mut c03_3) = (0.0f32, 0.0, 0.0, 0.0);
    let (mut c10_0, mut c10_1, mut c10_2, mut c10_3) = (0.0f32, 0.0, 0.0, 0.0);
    let (mut c11_0, mut c11_1, mut c11_2, mut c11_3) = (0.0f32, 0.0, 0.0, 0.0);
    let (mut c12_0, mut c12_1, mut c12_2, mut c12_3) = (0.0f32, 0.0, 0.0, 0.0);
    let (mut c13_0, mut c13_1, mut c13_2, mut c13_3) = (0.0f32, 0.0, 0.0, 0.0);

    let mut kk = 0usize;
    while kk < k {
        // 128 线程协作搬运 64×16 个 A（转 BF16）和 64×16 个 W（直读 BF16），每线程 8 个元素
        for r in 0..8 {
            let idx = tid + r * 128;
            let i = idx >> 4; // 0..64
            let p = idx & 15; // 0..16
            let gi = row0 + i;
            let gp = kk + p;
            *s_a.add(i * TC_STRIDE_U16 + p) = if gi < m && gp < k {
                f32_to_bf16_rn(*a.add(gi * k + gp))
            } else {
                0
            };
            let gj = col0 + i;
            *s_b.add(i * TC_STRIDE_U16 + p) = if gj < n && gp < k {
                *w.add(gj * k + gp)
            } else {
                0
            };
        }
        _syncthreads();

        // 按 PTX ISA m16n8k16.row.col 精确片段映射载入 2 组 A 和 4 组 B
        let rm0 = warp_m + group;
        let rm0b = rm0 + 8;
        let a0_0 = *s_a32.add(rm0 * TC_STRIDE_U32 + tid_g);
        let a0_1 = *s_a32.add(rm0b * TC_STRIDE_U32 + tid_g);
        let a0_2 = *s_a32.add(rm0 * TC_STRIDE_U32 + tid_g + 4);
        let a0_3 = *s_a32.add(rm0b * TC_STRIDE_U32 + tid_g + 4);

        let rm1 = warp_m + 16 + group;
        let rm1b = rm1 + 8;
        let a1_0 = *s_a32.add(rm1 * TC_STRIDE_U32 + tid_g);
        let a1_1 = *s_a32.add(rm1b * TC_STRIDE_U32 + tid_g);
        let a1_2 = *s_a32.add(rm1 * TC_STRIDE_U32 + tid_g + 4);
        let a1_3 = *s_a32.add(rm1b * TC_STRIDE_U32 + tid_g + 4);

        let cn0 = warp_n + group;
        let b0_0 = *s_b32.add(cn0 * TC_STRIDE_U32 + tid_g);
        let b0_1 = *s_b32.add(cn0 * TC_STRIDE_U32 + tid_g + 4);
        let cn1 = warp_n + 8 + group;
        let b1_0 = *s_b32.add(cn1 * TC_STRIDE_U32 + tid_g);
        let b1_1 = *s_b32.add(cn1 * TC_STRIDE_U32 + tid_g + 4);
        let cn2 = warp_n + 16 + group;
        let b2_0 = *s_b32.add(cn2 * TC_STRIDE_U32 + tid_g);
        let b2_1 = *s_b32.add(cn2 * TC_STRIDE_U32 + tid_g + 4);
        let cn3 = warp_n + 24 + group;
        let b3_0 = *s_b32.add(cn3 * TC_STRIDE_U32 + tid_g);
        let b3_1 = *s_b32.add(cn3 * TC_STRIDE_U32 + tid_g + 4);

        mma_m16n8k16_bf16(&mut c00_0, &mut c00_1, &mut c00_2, &mut c00_3, a0_0, a0_1, a0_2, a0_3, b0_0, b0_1);
        mma_m16n8k16_bf16(&mut c01_0, &mut c01_1, &mut c01_2, &mut c01_3, a0_0, a0_1, a0_2, a0_3, b1_0, b1_1);
        mma_m16n8k16_bf16(&mut c02_0, &mut c02_1, &mut c02_2, &mut c02_3, a0_0, a0_1, a0_2, a0_3, b2_0, b2_1);
        mma_m16n8k16_bf16(&mut c03_0, &mut c03_1, &mut c03_2, &mut c03_3, a0_0, a0_1, a0_2, a0_3, b3_0, b3_1);

        mma_m16n8k16_bf16(&mut c10_0, &mut c10_1, &mut c10_2, &mut c10_3, a1_0, a1_1, a1_2, a1_3, b0_0, b0_1);
        mma_m16n8k16_bf16(&mut c11_0, &mut c11_1, &mut c11_2, &mut c11_3, a1_0, a1_1, a1_2, a1_3, b1_0, b1_1);
        mma_m16n8k16_bf16(&mut c12_0, &mut c12_1, &mut c12_2, &mut c12_3, a1_0, a1_1, a1_2, a1_3, b2_0, b2_1);
        mma_m16n8k16_bf16(&mut c13_0, &mut c13_1, &mut c13_2, &mut c13_3, a1_0, a1_1, a1_2, a1_3, b3_0, b3_1);

        _syncthreads();
        kk += 16;
    }

    macro_rules! store_mma_tile {
        ($wm_off:expr, $wn_off:expr, $d0:expr, $d1:expr, $d2:expr, $d3:expr) => {{
            let r0 = row0 + warp_m + $wm_off + group;
            let r1 = r0 + 8;
            let g0 = col0 + warp_n + $wn_off + tid_g * 2;
            let g1 = g0 + 1;
            let bv0 = if has_bias != 0 && g0 < n { *bias.add(g0) } else { 0.0 };
            let bv1 = if has_bias != 0 && g1 < n { *bias.add(g1) } else { 0.0 };
            if r0 < m {
                if g0 < n { *c.add(r0 * n + g0) = $d0 + bv0; }
                if g1 < n { *c.add(r0 * n + g1) = $d1 + bv1; }
            }
            if r1 < m {
                if g0 < n { *c.add(r1 * n + g0) = $d2 + bv0; }
                if g1 < n { *c.add(r1 * n + g1) = $d3 + bv1; }
            }
        }};
    }

    store_mma_tile!(0, 0, c00_0, c00_1, c00_2, c00_3);
    store_mma_tile!(0, 8, c01_0, c01_1, c01_2, c01_3);
    store_mma_tile!(0, 16, c02_0, c02_1, c02_2, c02_3);
    store_mma_tile!(0, 24, c03_0, c03_1, c03_2, c03_3);
    store_mma_tile!(16, 0, c10_0, c10_1, c10_2, c10_3);
    store_mma_tile!(16, 8, c11_0, c11_1, c11_2, c11_3);
    store_mma_tile!(16, 16, c12_0, c12_1, c12_2, c12_3);
    store_mma_tile!(16, 24, c13_0, c13_1, c13_2, c13_3);
}
