//! 视觉与解码器专用 GPU 内核（100% 兼容 Pascal sm_61 与 Volta+ sm_70）：
//! - `seq_to_chw`：序列 `[N, H·W, C]` → `[N, C, H, W]`
//! - `resize_bilinear`：双线性插值（`align_corners=False`），供 Layout MaskHead FPN 用
//! - `sam_win_partition` / `sam_win_unpartition`：SAM-ViT 14×14 窗口切分与还原
//! - `sam_rel_pos_softmax`：融合 MViTv2 分解 2D 相对位置偏置（`q·rel_h + q·rel_w`）+ 块级 Softmax
//! - `embed_lookup_bf16` / `embed_lookup_f32`：公式解码器词向量 + 位置向量查表与缩放
//! - `kv_append`：公式解码器自注意力 KV 缓存零拷贝追加
//! - `decoder_attn_blk`：融合 Flash-style 在线 Softmax 因果自注意力 / 交叉注意力（零 `[T, S]` 显存分配！）

use core::arch::nvptx::{_block_idx_x, _syncthreads, _thread_idx_x};

use crate::global_index;
use crate::math::expf;
use crate::reduce::{block128_max, block128_sum};

#[inline(always)]
fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// `[N, hw, C]` → `[N, C, hw]`（`chw_to_seq` 的逆）。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn seq_to_chw(
    x: *const f32,
    out: *mut f32,
    c: u32,
    hw: u32,
    n: u32,
) {
    let i = global_index();
    if i >= n as u64 {
        return;
    }
    let i = i as u32;
    let per = c * hw;
    let (z, r) = (i / per, i % per);
    let (cc, t) = (r / hw, r % hw);
    *out.add(i as usize) = *x.add(((z * hw + t) * c + cc) as usize);
}

/// 双线性缩放（`F.interpolate(mode="bilinear", align_corners=False)`）。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn resize_bilinear(
    x: *const f32,
    out: *mut f32,
    c: u32,
    h: u32,
    w: u32,
    oh: u32,
    ow: u32,
) {
    let plane = oh * ow;
    let i = global_index();
    if i >= c as u64 * plane as u64 {
        return;
    }
    let i = i as u32;
    let (ch, pos) = (i / plane, i % plane);
    let (oy, ox) = (pos / ow, pos % ow);
    let sy = h as f32 / oh as f32;
    let sx = w as f32 / ow as f32;
    let fy_src = ((oy as f32 + 0.5) * sy - 0.5).max(0.0);
    let fx_src = ((ox as f32 + 0.5) * sx - 0.5).max(0.0);
    let y0 = (fy_src as u32).min(h - 1);
    let x0 = (fx_src as u32).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let ly = fy_src - y0 as f32;
    let lx = fx_src - x0 as f32;
    let base = (ch * h * w) as usize;
    let r0 = base + (y0 * w) as usize;
    let r1 = base + (y1 * w) as usize;
    let top = *x.add(r0 + x0 as usize) * (1.0 - lx) + *x.add(r0 + x1 as usize) * lx;
    let bot = *x.add(r1 + x0 as usize) * (1.0 - lx) + *x.add(r1 + x1 as usize) * lx;
    *out.add(i as usize) = top * (1.0 - ly) + bot * ly;
}

/// SAM 窗口切分：`[h·w, c]` → `[ph·pw, c]`（右、下补 0 到 `win` 的倍数）。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn sam_win_partition(
    x: *const f32,
    out: *mut f32,
    h: u32,
    w: u32,
    ph: u32,
    pw: u32,
    c: u32,
    win: u32,
) {
    let total = ph as u64 * pw as u64 * c as u64;
    let i = global_index();
    if i >= total {
        return;
    }
    let i = i as u32;
    let cc = i % c;
    let tok = i / c;
    let w2 = win * win;
    let nw = pw / win;
    let widx = tok / w2;
    let rem = tok % w2;
    let (wy, wx) = (widx / nw, widx % nw);
    let (iy, ix) = (rem / win, rem % win);
    let (y, xx) = (wy * win + iy, wx * win + ix);
    *out.add(i as usize) = if y < h && xx < w {
        *x.add(((y * w + xx) * c + cc) as usize)
    } else {
        0.0
    };
}

/// SAM 窗口还原：`[ph·pw, c]` → `[h·w, c]`。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn sam_win_unpartition(
    x: *const f32,
    out: *mut f32,
    h: u32,
    w: u32,
    pw: u32,
    c: u32,
    win: u32,
) {
    let total = h as u64 * w as u64 * c as u64;
    let i = global_index();
    if i >= total {
        return;
    }
    let i = i as u32;
    let cc = i % c;
    let tok = i / c;
    let (y, xx) = (tok / w, tok % w);
    let nw = pw / win;
    let (wy, iy) = (y / win, y % win);
    let (wx, ix) = (xx / win, xx % win);
    let src = (((wy * nw + wx) * win * win + iy * win + ix) * c + cc) as usize;
    *out.add(i as usize) = *x.add(src);
}

/// 融合 SAM MViTv2 相对位置偏置 + 缩放 + 块级 Softmax：
/// Grid = `(groups * heads * t, 1, 1)`，Block = `(128, 1, 1)`（支持任意 `sh, sw <= 128`）。
/// `a` 为 `[G*H, t, t]`（已算好未缩放的 `Q @ K^T`），`q` 为 `[G*H, t, hd]`，
/// `rel_h` 为 `[sh, sh, hd]`，`rel_w` 为 `[sw, sw, hd]`。
#[inline(always)]
unsafe fn smem_sam_rel() -> *mut f32 {
    // q_sh[128] + rh[128] + rw[128] + red[128] = 512 f32 = 2048 B
    let p: u64;
    core::arch::asm!(
        "{{ .shared .align 16 .b8 sam_rel_sm[2048]; .reg .u64 t; mov.u64 t, sam_rel_sm; cvta.shared.u64 {0}, t; }}",
        out(reg64) p,
    );
    p as *mut f32
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn sam_rel_pos_softmax(
    a: *mut f32,
    q: *const f32,
    rel_h: *const f32,
    rel_w: *const f32,
    scale: f32,
    sh: u32,
    sw: u32,
    hd: u32,
    rows: u32,
) {
    let r = _block_idx_x();
    if r >= rows {
        return;
    }
    let tid = _thread_idx_x() as usize; // 0..128
    let (sh_u, sw_u, hd_u) = (sh as usize, sw as usize, hd as usize);
    let t = sh_u * sw_u;
    let q_idx = (r as usize) % t;
    let (qy, qx) = (q_idx / sw_u, q_idx % sw_u);

    let sm = smem_sam_rel();
    let q_sh = sm;
    let rh_sh = sm.add(128);
    let rw_sh = sm.add(256);
    let red = sm.add(384);

    // 1. 协作把当前查询向量 q[r, 0..hd] 搬进共享内存
    let q_row = q.add(r as usize * hd_u);
    if tid < hd_u {
        *q_sh.add(tid) = *q_row.add(tid);
    }
    _syncthreads();

    // 2. 并行计算 rh[0..sh] 与 rw[0..sw]（未缩放的 q 与相对位置表点积）
    if tid < sh_u {
        let rh_ptr = rel_h.add((qy * sh_u + tid) * hd_u);
        let mut dot = 0.0f32;
        for d in 0..hd_u {
            dot = core::f32::math::mul_add(*q_sh.add(d), *rh_ptr.add(d), dot);
        }
        *rh_sh.add(tid) = dot;
    }
    if tid < sw_u {
        let rw_ptr = rel_w.add((qx * sw_u + tid) * hd_u);
        let mut dot = 0.0f32;
        for d in 0..hd_u {
            dot = core::f32::math::mul_add(*q_sh.add(d), *rw_ptr.add(d), dot);
        }
        *rw_sh.add(tid) = dot;
    }
    _syncthreads();

    // 3. 缩放 + 加上 rh[ky] + rw[kx] 并同步求行最大值
    let a_row = a.add(r as usize * t);
    let mut m = f32::NEG_INFINITY;
    let mut j = tid;
    while j < t {
        let ky = j / sw_u;
        let kx = j % sw_u;
        let v = core::f32::math::mul_add(*a_row.add(j), scale, *rh_sh.add(ky) + *rw_sh.add(kx));
        *a_row.add(j) = v;
        if v > m {
            m = v;
        }
        j += 128;
    }
    let max_v = block128_max(red, tid, m);

    // 4. exp 与求和归约
    let mut sum = 0.0f32;
    j = tid;
    while j < t {
        let e = expf(*a_row.add(j) - max_v);
        *a_row.add(j) = e;
        sum += e;
        j += 128;
    }
    let inv = 1.0 / block128_sum(red, tid, sum);

    // 5. 写回归一化概率
    j = tid;
    while j < t {
        *a_row.add(j) *= inv;
        j += 128;
    }
}

/// 公式解码器词向量 + 位置向量查表（BF16 词表与位置表）。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn embed_lookup_bf16(
    tokens: *const u32,
    emb_tok: *const u16,
    emb_pos: *const u16,
    out: *mut f32,
    scale: f32,
    pos_start: u32,
    d_model: u32,
    total: u32,
) {
    let i = global_index();
    if i >= total as u64 {
        return;
    }
    let i = i as u32;
    let (step, col) = (i / d_model, i % d_model);
    let tok = *tokens.add(step as usize);
    let pos = pos_start + step;
    let tv = bf16_to_f32(*emb_tok.add((tok * d_model + col) as usize));
    let pv = bf16_to_f32(*emb_pos.add((pos * d_model + col) as usize));
    *out.add(i as usize) = core::f32::math::mul_add(tv, scale, pv);
}

/// 公式解码器词向量 + 位置向量查表（F32 词表与位置表）。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn embed_lookup_f32(
    tokens: *const u32,
    emb_tok: *const f32,
    emb_pos: *const f32,
    out: *mut f32,
    scale: f32,
    pos_start: u32,
    d_model: u32,
    total: u32,
) {
    let i = global_index();
    if i >= total as u64 {
        return;
    }
    let i = i as u32;
    let (step, col) = (i / d_model, i % d_model);
    let tok = *tokens.add(step as usize);
    let pos = pos_start + step;
    let tv = *emb_tok.add((tok * d_model + col) as usize);
    let pv = *emb_pos.add((pos * d_model + col) as usize);
    *out.add(i as usize) = core::f32::math::mul_add(tv, scale, pv);
}

/// 将新算出的 `[T, D]` K、V 追加写入缓存 `[max_len, D]` 的 `past..past+T` 行。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn kv_append(
    k_new: *const f32,
    v_new: *const f32,
    k_cache: *mut f32,
    v_cache: *mut f32,
    past_elems: u32,
    n: u32,
) {
    let i = global_index();
    if i < n as u64 {
        let i = i as usize;
        let dst = past_elems as usize + i;
        *k_cache.add(dst) = *k_new.add(i);
        *v_cache.add(dst) = *v_new.add(i);
    }
}

/// 融合在线 Flash-style 解码器多头注意力（自注意力因果掩码 & 交叉注意力共用）：
/// Grid = `(T * heads, 1, 1)`，Block = `(128, 1, 1)`。
/// 每次分块扫描 128 个 KV 位置，维护在线 Softmax `(m_i, l_i)` 与输出累加器 `out_sh[0..hd]`，
/// 支持任意长度 `visible_len` 与任意 `hd <= 128`，零全局显存中间张量，100% 兼容 sm_61！
#[inline(always)]
unsafe fn smem_dec_attn() -> *mut f32 {
    // q_sh[128] + scores[128] + red[128] + out_sh[128] = 512 f32 = 2048 B
    let p: u64;
    core::arch::asm!(
        "{{ .shared .align 16 .b8 dec_attn_sm[2048]; .reg .u64 t; mov.u64 t, dec_attn_sm; cvta.shared.u64 {0}, t; }}",
        out(reg64) p,
    );
    p as *mut f32
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn decoder_attn(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    scale: f32,
    d_model: u32,
    heads: u32,
    hd: u32,
    kv_len: u32,
    past: u32,
    is_causal: u32,
) {
    let blk = _block_idx_x();
    let tid = _thread_idx_x() as usize; // 0..128
    let q_idx = blk / heads;
    let h = blk % heads;
    let (d_u, hd_u) = (d_model as usize, hd as usize);
    let head_off = (h * hd) as usize;
    let vis = if is_causal != 0 {
        (past + q_idx + 1) as usize
    } else {
        kv_len as usize
    };

    let sm = smem_dec_attn();
    let q_sh = sm;
    let scores = sm.add(128);
    let red = sm.add(256);
    let out_sh = sm.add(384);

    if tid < hd_u {
        *q_sh.add(tid) = *q.add(q_idx as usize * d_u + head_off + tid);
        *out_sh.add(tid) = 0.0;
    }
    _syncthreads();

    let mut m_prev = f32::NEG_INFINITY;
    let mut l_prev = 0.0f32;
    let mut s0 = 0usize;
    while s0 < vis {
        let chunk = (vis - s0).min(128);
        // 1. 每线程计算一个位置 s = s0 + tid 的 q·k * scale
        let sc = if tid < chunk {
            let k_ptr = k.add((s0 + tid) * d_u + head_off);
            let mut dot = 0.0f32;
            for d in 0..hd_u {
                dot = core::f32::math::mul_add(*q_sh.add(d), *k_ptr.add(d), dot);
            }
            dot * scale
        } else {
            f32::NEG_INFINITY
        };
        *scores.add(tid) = sc;
        let m_blk = block128_max(red, tid, sc);
        let m_new = if m_blk > m_prev { m_blk } else { m_prev };
        let alpha = if l_prev > 0.0 { expf(m_prev - m_new) } else { 0.0 };

        // 3. 算 exp(score - m_new) 并归约求和
        let p = if tid < chunk {
            expf(*scores.add(tid) - m_new)
        } else {
            0.0
        };
        *scores.add(tid) = p;
        let l_blk = block128_sum(red, tid, p);
        let l_new = core::f32::math::mul_add(l_prev, alpha, l_blk);

        // 4. 更新输出累加器：tid < hd_u 的每个线程负责一个特征维 d，遍历本块 0..chunk
        if tid < hd_u {
            let mut acc = *out_sh.add(tid) * alpha;
            for c in 0..chunk {
                let vv = *v.add((s0 + c) * d_u + head_off + tid);
                acc = core::f32::math::mul_add(*scores.add(c), vv, acc);
            }
            *out_sh.add(tid) = acc;
        }
        _syncthreads();

        m_prev = m_new;
        l_prev = l_new;
        s0 += 128;
    }

    if tid < hd_u {
        let inv = if l_prev > 0.0 { 1.0 / l_prev } else { 0.0 };
        *out.add(q_idx as usize * d_u + head_off + tid) = *out_sh.add(tid) * inv;
    }
}

/// 多尺度可变形注意力双线性采样（`PPDocLayoutV3MultiscaleDeformableAttention`）：
/// 每线程算 `out[qi, col]`（共 `q * c` 个元素）。`levels` 为 `[nl, 3]` 的 `(h, w, start)`。
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn deform_attn_sample(
    value: *const f32,
    offsets: *const f32,
    weights: *const f32,
    refs: *const f32,
    levels: *const u32,
    out: *mut f32,
    q: u32,
    c: u32,
    heads: u32,
    nl: u32,
    points: u32,
) {
    let i = global_index();
    let total = q as u64 * c as u64;
    if i >= total {
        return;
    }
    let i = i as u32;
    let qi = i / c;
    let col = i % c;
    let d = c / heads;
    let h = col / d;
    let off_d = col % d;
    let lp = nl * points;
    let at = qi * heads + h;

    let r_ptr = refs.add((qi * 4) as usize);
    let cx = *r_ptr;
    let cy = *r_ptr.add(1);
    let bw = *r_ptr.add(2);
    let bh = *r_ptr.add(3);
    let inv_pts = 0.5f32 / (points as f32);

    let mut acc = 0.0f32;
    let c_u = c as usize;
    let col_u = (h * d + off_d) as usize;

    for l in 0..nl {
        let lv_h = *levels.add((l * 3) as usize) as i32;
        let lv_w = *levels.add((l * 3 + 1) as usize) as i32;
        let lv_start = *levels.add((l * 3 + 2) as usize) as usize;
        let lv_wf = lv_w as f32;
        let lv_hf = lv_h as f32;
        for p in 0..points {
            let idx = (at * nl + l) * points + p;
            let ox = *offsets.add((idx * 2) as usize);
            let oy = *offsets.add((idx * 2 + 1) as usize);
            let wt = *weights.add((at * lp + l * points + p) as usize);
            let lx = core::f32::math::mul_add(ox, bw * inv_pts, cx);
            let ly = core::f32::math::mul_add(oy, bh * inv_pts, cy);
            let ix = lx * lv_wf - 0.5;
            let iy = ly * lv_hf - 0.5;
            let fx = core::f32::math::floor(ix);
            let fy = core::f32::math::floor(iy);
            let tx = ix - fx;
            let ty = iy - fy;
            let x0 = fx as i32;
            let y0 = fy as i32;
            let x1 = x0 + 1;
            let y1 = y0 + 1;
            let mut s = 0.0f32;
            if y0 >= 0 && y0 < lv_h {
                let row0 = lv_start + (y0 * lv_w) as usize;
                if x0 >= 0 && x0 < lv_w {
                    s = core::f32::math::mul_add(
                        *value.add((row0 + x0 as usize) * c_u + col_u),
                        (1.0 - tx) * (1.0 - ty),
                        s,
                    );
                }
                if x1 >= 0 && x1 < lv_w {
                    s = core::f32::math::mul_add(
                        *value.add((row0 + x1 as usize) * c_u + col_u),
                        tx * (1.0 - ty),
                        s,
                    );
                }
            }
            if y1 >= 0 && y1 < lv_h {
                let row1 = lv_start + (y1 * lv_w) as usize;
                if x0 >= 0 && x0 < lv_w {
                    s = core::f32::math::mul_add(
                        *value.add((row1 + x0 as usize) * c_u + col_u),
                        (1.0 - tx) * ty,
                        s,
                    );
                }
                if x1 >= 0 && x1 < lv_w {
                    s = core::f32::math::mul_add(
                        *value.add((row1 + x1 as usize) * c_u + col_u),
                        tx * ty,
                        s,
                    );
                }
            }
            acc = core::f32::math::mul_add(wt, s, acc);
        }
    }
    *out.add(i as usize) = acc;
}

