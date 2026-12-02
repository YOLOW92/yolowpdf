//! 序列部分的高并行块归约内核（100% 兼容 sm_61 Pascal 与 sm_70+）：
//! - `layer_norm`（每行 128 线程协作合并访存归约，替换原 1 线程/行）
//! - `attn_split` / `attn_qkv_split` / `attn_merge`
//! - `attn_softmax`（每行 128 线程协作归约）
//! - `ctc_digest`（每行 256 线程协作归约，专攻 18,710 词表，提速 50–80×）
//! - `argmax_rows`（每行 256 线程协作求 argmax + 非有限值检查，专攻公式 MTP-4 解码）

use core::arch::nvptx::{_block_idx_x, _thread_idx_x};
use core::f32::math::sqrt;

use crate::global_index;
use crate::math::expf;
use crate::reduce::{block128_max, block128_sum, block256_argmax, block256_argmax_nan, block256_sum};

#[inline(always)]
unsafe fn smem_128f() -> *mut f32 {
    let p: u64;
    core::arch::asm!(
        "{{ .shared .align 16 .b8 seq_s128[512]; .reg .u64 t; mov.u64 t, seq_s128; cvta.shared.u64 {0}, t; }}",
        out(reg64) p,
    );
    p as *mut f32
}

#[inline(always)]
unsafe fn smem_256f_u32() -> (*mut f32, *mut u32) {
    let p: u64;
    core::arch::asm!(
        "{{ .shared .align 16 .b8 seq_s256[2048]; .reg .u64 t; mov.u64 t, seq_s256; cvta.shared.u64 {0}, t; }}",
        out(reg64) p,
    );
    let f = p as *mut f32;
    (f, f.add(256) as *mut u32)
}

/// 块级 LayerNorm：Grid = `(rows, 1, 1)`，Block = `(128, 1, 1)`。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn layer_norm(
    x: *const f32,
    out: *mut f32,
    wt: *const f32,
    bias: *const f32,
    eps: f32,
    c: u32,
    rows: u32,
) {
    let r = _block_idx_x();
    if r >= rows {
        return;
    }
    let tid = _thread_idx_x() as usize; // 0..128
    let at = r as usize * c as usize;
    let (row, dst) = (x.add(at), out.add(at));
    let (c, cf) = (c as usize, c as f32);
    let sm = smem_128f();

    let mut sum = 0.0f32;
    let mut i = tid;
    while i < c {
        sum += *row.add(i);
        i += 128;
    }
    let mean = block128_sum(sm, tid, sum) / cf;

    let mut var = 0.0f32;
    i = tid;
    while i < c {
        let d = *row.add(i) - mean;
        var = core::f32::math::mul_add(d, d, var);
        i += 128;
    }
    let inv = 1.0 / sqrt(block128_sum(sm, tid, var) / cf + eps);

    i = tid;
    while i < c {
        *dst.add(i) = core::f32::math::mul_add((*row.add(i) - mean) * inv, *wt.add(i), *bias.add(i));
        i += 128;
    }
}

/// 把 `[N, T, 3C]` 拆成 `q`/`v` `[N·H, T, hd]` 与 `kt` `[N·H, hd, T]`。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attn_split(
    qkv: *const f32,
    q: *mut f32,
    kt: *mut f32,
    v: *mut f32,
    t: u32,
    heads: u32,
    hd: u32,
    total: u32,
) {
    let i = global_index();
    if i >= total as u64 {
        return;
    }
    let i = i as u32;
    let per = t * hd;
    let (nh, r) = (i / per, i % per);
    let (tt, d) = (r / hd, r % hd);
    let (z, h) = (nh / heads, nh % heads);
    let c = heads * hd;
    let row = ((z * t + tt) as usize) * (3 * c) as usize;
    let col = (h * hd + d) as usize;
    let c = c as usize;
    *q.add(i as usize) = *qkv.add(row + col);
    *kt.add((nh * per + d * t + tt) as usize) = *qkv.add(row + c + col);
    *v.add(i as usize) = *qkv.add(row + 2 * c + col);
}

/// 把独立的 `q_in, k_in, v_in` (`[N, T, C]`) 拆成每头 `[N·H, T, hd]` / `[N·H, hd, T]`。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attn_qkv_split(
    q_in: *const f32,
    k_in: *const f32,
    v_in: *const f32,
    q: *mut f32,
    kt: *mut f32,
    v: *mut f32,
    t: u32,
    heads: u32,
    hd: u32,
    total: u32,
) {
    let i = global_index();
    if i >= total as u64 {
        return;
    }
    let i = i as u32;
    let per = t * hd;
    let (nh, r) = (i / per, i % per);
    let (tt, d) = (r / hd, r % hd);
    let (z, h) = (nh / heads, nh % heads);
    let c = heads * hd;
    let at = ((z * t + tt) * c + h * hd + d) as usize;
    *q.add(i as usize) = *q_in.add(at);
    *kt.add((nh * per + d * t + tt) as usize) = *k_in.add(at);
    *v.add(i as usize) = *v_in.add(at);
}

/// 块级注意力 Softmax：Grid = `(rows, 1, 1)`，Block = `(128, 1, 1)`。
/// `lens` 为空指针（0）表示无长度遮罩，整行 `[0, t)` 有效。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attn_softmax(
    a: *mut f32,
    lens: *const u32,
    scale: f32,
    t: u32,
    heads: u32,
    rows: u32,
) {
    let r = _block_idx_x();
    if r >= rows {
        return;
    }
    let tid = _thread_idx_x() as usize; // 0..128
    let (nh, tt) = (r / t, r % t);
    let len = if lens.is_null() {
        t
    } else {
        let l = *lens.add((nh / heads) as usize);
        if tt < l { l } else { 0 }
    } as usize;
    let row = a.add(r as usize * t as usize);
    let t = t as usize;
    let sm = smem_128f();

    let mut m = f32::NEG_INFINITY;
    let mut j = tid;
    while j < len {
        let v = *row.add(j) * scale;
        *row.add(j) = v;
        if v > m {
            m = v;
        }
        j += 128;
    }
    let max_v = block128_max(sm, tid, m);

    let mut sum = 0.0f32;
    j = tid;
    while j < len {
        let e = expf(*row.add(j) - max_v);
        *row.add(j) = e;
        sum += e;
        j += 128;
    }
    let tot = block128_sum(sm, tid, sum);
    let inv = if tot > 0.0 { 1.0 / tot } else { 0.0 };

    j = tid;
    while j < t {
        *row.add(j) = if j < len { *row.add(j) * inv } else { 0.0 };
        j += 128;
    }
}

/// 把每头的 `o`（`[N·H, T, hd]`）拼回 `[N, T, C]`：列 = h·hd + d。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attn_merge(
    o: *const f32,
    out: *mut f32,
    t: u32,
    heads: u32,
    hd: u32,
    total: u32,
) {
    let i = global_index();
    if i >= total as u64 {
        return;
    }
    let i = i as u32;
    let c = heads * hd;
    let per = t * c;
    let (z, r) = (i / per, i % per);
    let (tt, col) = (r / c, r % c);
    let (h, d) = (col / hd, col % hd);
    *out.add(i as usize) = *o.add((((z * heads + h) * t + tt) * hd + d) as usize);
}

/// 块级 CTC 摘要：Grid = `(rows, 1, 1)`，Block = `(256, 1, 1)`。
/// 256 线程合并扫描 `vocab`（如 18,710），共享内存树归约求 `(argmax, 1 / Σ exp(x - max))`。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn ctc_digest(x: *const f32, out: *mut f32, n: u32, rows: u32) {
    let r = _block_idx_x();
    if r >= rows {
        return;
    }
    let tid = _thread_idx_x() as usize; // 0..256
    let n = n as usize;
    let row = x.add(r as usize * n);
    let (sm_val, sm_idx) = smem_256f_u32();

    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = 0u32;
    let mut i = tid;
    while i < n {
        let v = *row.add(i);
        if v > best_v || (v == best_v && (i as u32) < best_i) {
            best_v = v;
            best_i = i as u32;
        }
        i += 256;
    }
    let (max_v, arg) = block256_argmax(sm_val, sm_idx, tid, best_v, best_i);

    let mut z = 0.0f32;
    i = tid;
    while i < n {
        z += expf(*row.add(i) - max_v);
        i += 256;
    }
    let z_sum = block256_sum(sm_val, tid, z);
    if tid == 0 {
        let r = r as usize;
        *out.add(2 * r) = f32::from_bits(arg);
        *out.add(2 * r + 1) = 1.0 / z_sum;
    }
}

/// 块级 Argmax（公式解码用）：Grid = `(rows, 1, 1)`，Block = `(256, 1, 1)`。
/// `out[r]` 写最大类下标，若该行出现 NaN/Inf 则写 `u32::MAX`。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn argmax_rows(x: *const f32, out: *mut u32, n: u32, rows: u32) {
    let r = _block_idx_x();
    if r >= rows {
        return;
    }
    let tid = _thread_idx_x() as usize;
    let n = n as usize;
    let row = x.add(r as usize * n);
    let (sm_val, sm_idx) = smem_256f_u32();

    let mut best_v = f32::NEG_INFINITY;
    let mut best_i = 0u32;
    let mut bad = false;
    let mut i = tid;
    while i < n {
        let v = *row.add(i);
        if !v.is_finite() {
            bad = true;
        } else if v > best_v || (v == best_v && (i as u32) < best_i) {
            best_v = v;
            best_i = i as u32;
        }
        i += 256;
    }
    let res = block256_argmax_nan(sm_val, sm_idx, tid, best_v, if bad { u32::MAX } else { best_i });
    if tid == 0 {
        *out.add(r as usize) = res;
    }
}
