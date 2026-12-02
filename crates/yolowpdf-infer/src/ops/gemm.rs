//! 单精度矩阵乘 C = 初值 + A·B（以及右转置线性层 C = 偏置 + A·W^T，原生支持 BF16/F32 权重）。
//! 大 M 走 BLIS 三向分块 + 6×16 AVX2/FMA 微内核；小 M（1..=6，如自回归 / MTP-4 公式解码）
//! 直接走零打包行主序 AVX2+FMA BF16/F32 GEMV 内核，消除打包开销并减半显存/内存带宽。

use std::sync::Mutex;

use super::kernel::{self, Kernel, MR, NR};
use crate::hw;
use crate::par::{self, SyncPtr};
use crate::safetensors::WeightData;

/// [推导] K 方向块长：一条 B 微面板 KC×NR×4 B = 16 KB，占 L1d（32 KB）的一半，
/// 余下放一条 A 微面板 KC×MR×4 B = 6 KB 和 C 块。
const KC: usize = 256;
/// [推导] M 方向块高（MR 的倍数）：A 块 MC×KC×4 B = 120 KB，放在 L2（每核 256 KB）里。
const MC: usize = 120;
/// [策略] N 方向块宽（NR 的倍数）：B 块 KC×NC×4 B = 256 KB，从 L2/L3 流过。
const NC: usize = 256;
/// [策略] 多线程时每个线程平均分到的块数。
const TILES_PER_THREAD: usize = 2;
/// [策略] 为凑够块数缩小块时的下限。
const MIN_NT: usize = 4 * NR;
const MIN_MT: usize = 4 * MR;

/// C 的初值。
#[derive(Clone, Copy)]
pub(crate) enum Init<'a> {
    /// C 已经有值，在上面累加（目前只有测试用）。
    #[cfg_attr(not(test), allow(dead_code))]
    Accumulate,
    /// C 尚未初始化：先把第 i 行填成 `bias[i]`（`None` 填 0），再累加（卷积用）。
    Fill(Option<&'a [f32]>),
    /// C 尚未初始化：先把第 j 列填成 `bias[j]`（`None` 填 0），再累加（Linear 用）。
    FillCol(Option<&'a [f32]>),
}

impl<'a> Init<'a> {
    fn rows_from(self, i0: usize) -> Init<'a> {
        match self {
            Init::Fill(Some(b)) => Init::Fill(Some(&b[i0..])),
            other => other,
        }
    }

    fn cols_from(self, j0: usize) -> Init<'a> {
        match self {
            Init::FillCol(Some(b)) => Init::FillCol(Some(&b[j0..])),
            other => other,
        }
    }
}

/// 打包 A 的 m×kc 块（`a[i·lda + p]`）：每 MR 行一条，条内按 p 优先、每个 p 连着 MR 个数，不足补 0。
fn pack_a(m: usize, kc: usize, a: &[f32], lda: usize, dst: &mut Vec<f32>) {
    dst.clear();
    dst.resize(m.div_ceil(MR) * kc * MR, 0.0);
    for (ip, out) in dst.chunks_exact_mut(kc * MR).enumerate() {
        let i0 = ip * MR;
        for i in 0..MR.min(m - i0) {
            let row = &a[(i0 + i) * lda..(i0 + i) * lda + kc];
            for (p, &v) in row.iter().enumerate() {
                out[p * MR + i] = v;
            }
        }
    }
}

/// 打包 B 的 kc×n 块（`b[p·ldb + j]`）：每 NR 列一条，条内每个 p 连着 NR 个数，不足补 0。
fn pack_b(kc: usize, n: usize, b: &[f32], ldb: usize, dst: &mut Vec<f32>) {
    dst.clear();
    dst.resize(n.div_ceil(NR) * kc * NR, 0.0);
    for (jp, out) in dst.chunks_exact_mut(kc * NR).enumerate() {
        let j0 = jp * NR;
        let w = NR.min(n - j0);
        for p in 0..kc {
            out[p * NR..p * NR + w].copy_from_slice(&b[p * ldb + j0..p * ldb + j0 + w]);
        }
    }
}

/// 把右转置 F32 权重 `W[n0..n0+n, p0..p0+kc]`（原矩阵宽 `ldw`）打包成 B 微面板（每 NR 列一条，不足补 0）。
fn pack_b_t_f32(kc: usize, n: usize, w: &[f32], ldw: usize, p0: usize, dst: &mut Vec<f32>) {
    dst.clear();
    dst.resize(n.div_ceil(NR) * kc * NR, 0.0);
    for (jp, out) in dst.chunks_exact_mut(kc * NR).enumerate() {
        let j0 = jp * NR;
        let cols = NR.min(n - j0);
        for j in 0..cols {
            let row = &w[(j0 + j) * ldw + p0..(j0 + j) * ldw + p0 + kc];
            for (p, &v) in row.iter().enumerate() {
                out[p * NR + j] = v;
            }
        }
    }
}

/// 把右转置 BF16 权重 `W[n0..n0+n, p0..p0+kc]`（原矩阵宽 `ldw`）边解包边打包成 F32 B 微面板。
fn pack_b_t_bf16(kc: usize, n: usize, w: &[u16], ldw: usize, p0: usize, dst: &mut Vec<f32>) {
    dst.clear();
    dst.resize(n.div_ceil(NR) * kc * NR, 0.0);
    for (jp, out) in dst.chunks_exact_mut(kc * NR).enumerate() {
        let j0 = jp * NR;
        let cols = NR.min(n - j0);
        for j in 0..cols {
            let row = &w[(j0 + j) * ldw + p0..(j0 + j) * ldw + p0 + kc];
            for (p, &h) in row.iter().enumerate() {
                out[p * NR + j] = f32::from_bits(u32::from(h) << 16);
            }
        }
    }
}

/// 打包缓冲。
#[derive(Default)]
pub(crate) struct Packs {
    pa: Vec<f32>,
    pb: Vec<f32>,
}

/// 一个线程的临时缓冲：打包用的，加上 im2col 的列矩阵。
#[derive(Default)]
pub(crate) struct Scratch {
    pub(crate) packs: Packs,
    pub(crate) cols: Vec<f32>,
}

static POOL: Mutex<Vec<Scratch>> = Mutex::new(Vec::new());

impl Scratch {
    pub(crate) fn take() -> ScratchGuard {
        let s = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop();
        ScratchGuard(s.unwrap_or_default())
    }
}

pub(crate) struct ScratchGuard(Scratch);

impl std::ops::Deref for ScratchGuard {
    type Target = Scratch;
    fn deref(&self) -> &Scratch {
        &self.0
    }
}

impl std::ops::DerefMut for ScratchGuard {
    fn deref_mut(&mut self) -> &mut Scratch {
        &mut self.0
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < 2 * par::max_threads() {
            pool.push(std::mem::take(&mut self.0));
        }
    }
}

unsafe fn fill_init(c: *mut f32, m: usize, n: usize, ldc: usize, init: Init) {
    match init {
        Init::Accumulate => {}
        Init::Fill(bias) => {
            for i in 0..m {
                let v = bias.map_or(0.0, |b| b[i]);
                for j in 0..n {
                    // SAFETY: 调用方保证 `[i, j]` 可写。
                    unsafe { c.add(i * ldc + j).write(v) };
                }
            }
        }
        Init::FillCol(bias) => match bias {
            Some(b) => {
                for i in 0..m {
                    for (j, &bv) in b.iter().enumerate().take(n) {
                        // SAFETY: 调用方保证 `[i, j]` 可写且 `b.len() >= n`。
                        unsafe { c.add(i * ldc + j).write(bv) };
                    }
                }
            }
            None => {
                for i in 0..m {
                    for j in 0..n {
                        // SAFETY: 调用方保证 `[i, j]` 可写。
                        unsafe { c.add(i * ldc + j).write(0.0) };
                    }
                }
            }
        },
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_tile(
    kern: Kernel,
    (m, n, k): (usize, usize, usize),
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    init: Init,
    s: &mut Packs,
) {
    // SAFETY: `c` 起的 m×n 范围由调用方保证可写。
    unsafe { fill_init(c, m, n, ldc, init) };
    for p0 in (0..k).step_by(KC) {
        let kc = KC.min(k - p0);
        pack_b(kc, n, &b[p0 * ldb..], ldb, &mut s.pb);
        pack_a(m, kc, &a[p0..], lda, &mut s.pa);
        for (jp, bp) in s.pb.chunks_exact(kc * NR).enumerate() {
            let j0 = jp * NR;
            for (ip, ap) in s.pa.chunks_exact(kc * MR).enumerate() {
                let i0 = ip * MR;
                // SAFETY: 坐标落在调用方保证的可写区间内，打包缓冲长度足够。
                unsafe {
                    kern(
                        kc,
                        ap.as_ptr(),
                        bp.as_ptr(),
                        c.add(i0 * ldc + j0),
                        ldc,
                        MR.min(m - i0),
                        NR.min(n - j0),
                    )
                };
            }
        }
    }
}

/// 单线程计算一块右转置矩阵乘 `C[m×n] = init + A[m×k] · W[n×k]^T`。
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_tile_nt(
    kern: Kernel,
    (m, n, k): (usize, usize, usize),
    a: &[f32],
    lda: usize,
    w: &WeightData,
    j_start: usize,
    ldw: usize,
    c: *mut f32,
    ldc: usize,
    init: Init,
    s: &mut Packs,
) {
    // SAFETY: `c` 起的 m×n 范围由调用方保证可写。
    unsafe { fill_init(c, m, n, ldc, init) };
    for p0 in (0..k).step_by(KC) {
        let kc = KC.min(k - p0);
        match w {
            WeightData::F32(v) => pack_b_t_f32(kc, n, &v[j_start * ldw..], ldw, p0, &mut s.pb),
            WeightData::Bf16(v) => pack_b_t_bf16(kc, n, &v[j_start * ldw..], ldw, p0, &mut s.pb),
        }
        pack_a(m, kc, &a[p0..], lda, &mut s.pa);
        for (jp, bp) in s.pb.chunks_exact(kc * NR).enumerate() {
            let j0 = jp * NR;
            for (ip, ap) in s.pa.chunks_exact(kc * MR).enumerate() {
                let i0 = ip * MR;
                // SAFETY: 坐标落在调用方保证的可写区间内，打包缓冲长度足够。
                unsafe {
                    kern(
                        kc,
                        ap.as_ptr(),
                        bp.as_ptr(),
                        c.add(i0 * ldc + j0),
                        ldc,
                        MR.min(m - i0),
                        NR.min(n - j0),
                    )
                };
            }
        }
    }
}

fn check_ab(
    (m, n, k): (usize, usize, usize),
    (a, lda): (&[f32], usize),
    (b, ldb): (&[f32], usize),
) {
    assert!(lda >= k && ldb >= n, "矩阵乘的行距小于列数");
    assert!(m == 0 || a.len() >= (m - 1) * lda + k, "矩阵乘的 A 太短");
    assert!(k == 0 || b.len() >= (k - 1) * ldb + n, "矩阵乘的 B 太短");
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_serial(
    (m, n, k): (usize, usize, usize),
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    init: Init,
    s: &mut Packs,
) {
    check_ab((m, n, k), (a, lda), (b, ldb));
    let kern = kernel::best();
    for i0 in (0..m).step_by(MC) {
        for j0 in (0..n).step_by(NC) {
            let dims = (MC.min(m - i0), NC.min(n - j0), k);
            // SAFETY: 子块落在整块里，整块的可写性由调用方保证。
            unsafe {
                gemm_tile(
                    kern,
                    dims,
                    &a[i0 * lda..],
                    lda,
                    &b[j0..],
                    ldb,
                    c.add(i0 * ldc + j0),
                    ldc,
                    init.rows_from(i0).cols_from(j0),
                    s,
                )
            };
        }
    }
}

fn tile_shape(m: usize, n: usize, threads: usize) -> (usize, usize) {
    let (mut mt, mut nt) = (MC.min(m), NC.min(n));
    if threads > 1 {
        let want = threads * TILES_PER_THREAD;
        let tiles = |mt: usize, nt: usize| m.div_ceil(mt) * n.div_ceil(nt);
        while tiles(mt, nt) < want && nt > MIN_NT {
            nt = (nt / 2).next_multiple_of(NR).max(MIN_NT);
        }
        while tiles(mt, nt) < want && mt > MIN_MT {
            mt = (mt / 2).next_multiple_of(MR).max(MIN_MT);
        }
    }
    (mt, nt)
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm(
    kern: Kernel,
    (m, n, k): (usize, usize, usize),
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    init: Init,
) {
    if m == 0 || n == 0 {
        return;
    }
    check_ab((m, n, k), (a, lda), (b, ldb));
    let threads = par::threads_for(m * n * k, usize::MAX);
    let (mt, nt) = tile_shape(m, n, threads);
    let (tm, tn) = (m.div_ceil(mt), n.div_ceil(nt));
    let cp = SyncPtr::new(c);
    par::for_each(tm * tn, threads, Scratch::take, |s, t| {
        let (i0, j0) = ((t / tn) * mt, (t % tn) * nt);
        let dims = (mt.min(m - i0), nt.min(n - j0), k);
        // SAFETY: 块互不重叠，落在调用方保证的范围内。
        unsafe {
            gemm_tile(
                kern,
                dims,
                &a[i0 * lda..],
                lda,
                &b[j0..],
                ldb,
                cp.get().add(i0 * ldc + j0),
                ldc,
                init.rows_from(i0).cols_from(j0),
                &mut s.packs,
            )
        };
    });
}

/// 新建 C[m×n] = 每行偏置（`None` 为 0）+ A[m×k]·B[k×n]，行距 n。
pub(crate) fn gemm_new(
    dims: (usize, usize, usize),
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let (m, n, _) = dims;
    if let Some(bias) = bias {
        assert!(bias.len() >= m, "偏置比行数短");
    }
    let mut out = Vec::with_capacity(m * n);
    // SAFETY: 容量 m·n，Init::Fill 保证全部元素写入后再 set_len。
    unsafe {
        gemm(
            kernel::best(),
            dims,
            a,
            lda,
            b,
            ldb,
            out.as_mut_ptr(),
            n,
            Init::Fill(bias),
        );
        out.set_len(m * n);
    }
    out
}

/// 新建 `C[m×n] = 列偏置 + A[m×k] · W[n×k]^T`（`W` 为原生 BF16 或 F32 权重，无需转置）。
pub(crate) fn gemm_nt_new(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    w: &WeightData,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    assert_eq!(a.len(), m * k, "A 长度与 [m, k] 不符");
    assert_eq!(w.len(), n * k, "W 长度与 [n, k] 不符");
    if let Some(b) = bias {
        assert_eq!(b.len(), n, "偏置长度与输出通道数不符");
    }
    if m == 0 || n == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(m * n);
    let cp = SyncPtr::new(out.as_mut_ptr());
    if m <= 6 {
        // 小 M（含 M=1 贪心解码与 M=5 MTP-4 投机验证）：零打包直算，按输出通道分段多线程
        let threads = par::threads_for(m * n * k, n.div_ceil(16));
        let chunks = if threads <= 1 {
            1
        } else {
            (threads * 2).min(n.div_ceil(16)).max(1)
        };
        let chunk_n = n.div_ceil(chunks);
        let actual_chunks = n.div_ceil(chunk_n);
        par::for_each(
            actual_chunks,
            threads,
            || (),
            |_, ci| {
                let n0 = ci * chunk_n;
                let n_len = chunk_n.min(n - n0);
                let b_slice = bias.map(|b| &b[n0..n0 + n_len]);
                match w {
                    WeightData::Bf16(ws) => hw::gemv_nt_bf16_range(
                        m,
                        k,
                        a,
                        &ws[n0 * k..(n0 + n_len) * k],
                        b_slice,
                        cp.get(),
                        n,
                        n0,
                        n_len,
                    ),
                    WeightData::F32(ws) => hw::gemv_nt_f32_range(
                        m,
                        k,
                        a,
                        &ws[n0 * k..(n0 + n_len) * k],
                        b_slice,
                        cp.get(),
                        n,
                        n0,
                        n_len,
                    ),
                }
            },
        );
    } else {
        let kern = kernel::best();
        let threads = par::threads_for(m * n * k, usize::MAX);
        let (mt, nt) = tile_shape(m, n, threads);
        let (tm, tn) = (m.div_ceil(mt), n.div_ceil(nt));
        let init = Init::FillCol(bias);
        par::for_each(tm * tn, threads, Scratch::take, |s, t| {
            let (i0, j0) = ((t / tn) * mt, (t % tn) * nt);
            let dims = (mt.min(m - i0), nt.min(n - j0), k);
            // SAFETY: 块互不重叠，落在 `out` 的容量 `m * n` 内，FillCol 先写全部元素。
            unsafe {
                gemm_tile_nt(
                    kern,
                    dims,
                    &a[i0 * k..],
                    k,
                    w,
                    j0,
                    k,
                    cp.get().add(i0 * n + j0),
                    n,
                    init.cols_from(j0),
                    &mut s.packs,
                )
            };
        });
    }
    // SAFETY: 两条分支均已对 `[0, m * n)` 每个元素完成写入。
    unsafe { out.set_len(m * n) };
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_match_naive() {
        let dims = [
            (1, 1, 1),
            (3, 5, 0),
            (5, 15, 3),
            (6, 16, 256),
            (7, 17, 257),
            (13, 300, 70),
            (121, 33, 520),
            (130, 513, 90),
        ];
        let mut seed = 1u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        for kern in kernel::all() {
            for &(m, n, k) in &dims {
                for fill in [false, true] {
                    let (lda, ldb, ldc) = (k + 3, n + 3, n + 3);
                    let a: Vec<f32> = (0..m * lda).map(|_| rnd()).collect();
                    let b: Vec<f32> = (0..k * ldb).map(|_| rnd()).collect();
                    let c0: Vec<f32> = (0..m * ldc).map(|_| rnd()).collect();
                    let bias: Vec<f32> = (0..m).map(|_| rnd()).collect();
                    let mut want = c0.clone();
                    for i in 0..m {
                        for j in 0..n {
                            let mut s = 0f64;
                            for p in 0..k {
                                s += a[i * lda + p] as f64 * b[p * ldb + j] as f64;
                            }
                            let base = if fill { bias[i] } else { c0[i * ldc + j] };
                            want[i * ldc + j] = (base as f64 + s) as f32;
                        }
                    }
                    let mut got = c0.clone();
                    let init = if fill {
                        Init::Fill(Some(&bias))
                    } else {
                        Init::Accumulate
                    };
                    // SAFETY: got 有 m 行、行距 ldc，且已初始化
                    unsafe {
                        gemm(
                            kern,
                            (m, n, k),
                            &a,
                            lda,
                            &b,
                            ldb,
                            got.as_mut_ptr(),
                            ldc,
                            init,
                        )
                    };
                    for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                            "({m},{n},{k}) fill={fill} 第 {idx} 个：{g} ≠ {w}"
                        );
                        if idx % ldc >= n {
                            assert_eq!(g.to_bits(), c0[idx].to_bits(), "写到了行距空隙");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gemm_nt_bf16_and_f32_match_naive() {
        let mut seed = 42u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        for &(m, n, k) in &[
            (1, 1, 7),
            (1, 33, 65),
            (2, 17, 31),
            (5, 130, 97),
            (6, 64, 128),
            (7, 65, 129),
            (37, 259, 270),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let w_raw: Vec<u16> = (0..n * k).map(|_| (rnd().to_bits() >> 16) as u16).collect();
            let w_f32: Vec<f32> = w_raw
                .iter()
                .map(|&h| f32::from_bits(u32::from(h) << 16))
                .collect();
            let bias: Vec<f32> = (0..n).map(|_| rnd()).collect();
            let mut want = vec![0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut s = bias[j] as f64;
                    for p in 0..k {
                        s += a[i * k + p] as f64 * w_f32[j * k + p] as f64;
                    }
                    want[i * n + j] = s as f32;
                }
            }
            let got_bf16 = gemm_nt_new(m, n, k, &a, &WeightData::Bf16(w_raw), Some(&bias));
            let got_f32 = gemm_nt_new(m, n, k, &a, &WeightData::F32(w_f32), Some(&bias));
            for i in 0..m * n {
                let tol = 1e-4 * want[i].abs().max(1.0);
                assert!(
                    (got_bf16[i] - want[i]).abs() <= tol,
                    "bf16 ({m},{n},{k})[{i}]: {} vs {}",
                    got_bf16[i],
                    want[i]
                );
                assert!(
                    (got_f32[i] - want[i]).abs() <= tol,
                    "f32 ({m},{n},{k})[{i}]: {} vs {}",
                    got_f32[i],
                    want[i]
                );
            }
        }
    }
}
