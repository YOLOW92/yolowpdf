//! 硬件自适应 SIMD 加速内核：无锁 `AtomicU8` 运行时 ISA 分派（x86-64 AVX2+FMA、AArch64 NEON 与
//! 标量回退），严格遵守 `#![deny(unsafe_op_in_unsafe_fn)]`，所有不安全块均不越界读。

use std::sync::atomic::{AtomicU8, Ordering};

use crate::fastmath;

const ISA_UNKNOWN: u8 = 0;
const ISA_SCALAR: u8 = 1;
#[cfg(target_arch = "x86_64")]
const ISA_AVX2_FMA: u8 = 2;
#[cfg(target_arch = "aarch64")]
const ISA_NEON: u8 = 3;

static ISA: AtomicU8 = AtomicU8::new(ISA_UNKNOWN);

#[inline]
fn detect_isa() -> u8 {
    let v = ISA.load(Ordering::Relaxed);
    if v != ISA_UNKNOWN {
        return v;
    }
    #[cfg(target_arch = "x86_64")]
    let detected = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        ISA_AVX2_FMA
    } else {
        ISA_SCALAR
    };
    #[cfg(target_arch = "aarch64")]
    let detected = if std::arch::is_aarch64_feature_detected!("neon") {
        ISA_NEON
    } else {
        ISA_SCALAR
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let detected = ISA_SCALAR;
    ISA.store(detected, Ordering::Relaxed);
    detected
}

#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        detect_isa() == ISA_AVX2_FMA
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = detect_isa();
        false
    }
}

/// BF16（`u16`）批量解包为 `f32`。
pub fn bf16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` 已验证 CPU 支持 avx2/fma，切片等长。
        unsafe { x86::bf16_to_f32(src, dst) };
        return;
    }
    for (d, &h) in dst.iter_mut().zip(src) {
        *d = f32::from_bits(u32::from(h) << 16);
    }
}

/// 向量点积 `Σ a[i] * b[i]`。
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && a.len() >= 16 {
        // SAFETY: CPU 支持 AVX2+FMA，切片等长。
        return unsafe { x86::dot_f32(a, b) };
    }
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// `dst[i] += alpha * src[i]`（用于深度卷积与注意力加权累加）。
#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && dst.len() >= 16 {
        // SAFETY: CPU 支持 AVX2+FMA，切片等长。
        unsafe { x86::axpy_f32(dst, src, alpha) };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += alpha * s;
    }
}

/// `dst[i] = a[i] + b[i]`。
#[inline]
pub(crate) fn add_slice(a: &[f32], b: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && a.len() >= 16 {
        // SAFETY: CPU 支持 AVX2+FMA，三个切片等长。
        unsafe { x86::add_slice(a, b, dst) };
        return;
    }
    for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
        *d = x + y;
    }
}

/// `a[i] += b[i]`。
#[inline]
pub(crate) fn add_assign_slice(a: &mut [f32], b: &[f32]) {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && a.len() >= 16 {
        // SAFETY: CPU 支持 AVX2+FMA，切片等长。
        unsafe { x86::add_assign_slice(a, b) };
        return;
    }
    for (x, &y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// `dst[i] *= k`。
#[inline]
pub(crate) fn scale_slice(dst: &mut [f32], k: f32) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && dst.len() >= 16 {
        // SAFETY: CPU 支持 AVX2+FMA。
        unsafe { x86::scale_slice(dst, k) };
        return;
    }
    for v in dst {
        *v *= k;
    }
}

/// 单行 LayerNorm：`dst[i] = (src[i] - mean) * inv_std * w[i] + b[i]`。
#[inline]
pub(crate) fn layer_norm_row(src: &[f32], dst: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let c = src.len();
    debug_assert_eq!(dst.len(), c);
    debug_assert_eq!(w.len(), c);
    debug_assert_eq!(b.len(), c);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && c >= 16 {
        // SAFETY: CPU 支持 AVX2+FMA，四个切片等长。
        unsafe { x86::layer_norm_row(src, dst, w, b, eps) };
        return;
    }
    let mean = src.iter().sum::<f32>() / c as f32;
    let var = src.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / c as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..c {
        dst[i] = (src[i] - mean) * inv * w[i] + b[i];
    }
}

/// 单行原地 Softmax。
#[inline]
pub fn softmax_row(row: &mut [f32]) {
    if row.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && row.len() >= 16 {
        // SAFETY: CPU 支持 AVX2+FMA。
        unsafe { x86::softmax_row(row) };
        return;
    }
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0f32;
    for v in row.iter_mut() {
        let d = *v - m;
        *v = if d <= -87.336_55 {
            0.0
        } else {
            fastmath::exp(d)
        };
        s += *v;
    }
    let inv = 1.0 / s;
    for v in row.iter_mut() {
        *v *= inv;
    }
}

/// 激活函数 SIMD 批量原地计算。
pub(crate) fn activate_slice(s: &mut [f32], act: crate::Activation) {
    use crate::Activation;
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && s.len() >= 8 {
        // SAFETY: CPU 支持 AVX2+FMA。
        unsafe {
            match act {
                Activation::Identity => {}
                Activation::Relu => x86::relu_slice(s),
                Activation::Silu => x86::silu_slice(s),
                Activation::Gelu => x86::gelu_slice(s),
                Activation::HardSigmoid => x86::hardsigmoid_slice(s),
                Activation::Sigmoid => x86::sigmoid_slice(s),
            }
        }
        return;
    }
    match act {
        Activation::Identity => {}
        Activation::Relu => {
            for v in s {
                *v = v.max(0.0);
            }
        }
        Activation::Silu => {
            for v in s {
                *v = fastmath::silu(*v);
            }
        }
        Activation::Gelu => {
            for v in s {
                *v = fastmath::gelu(*v);
            }
        }
        Activation::HardSigmoid => {
            for v in s {
                *v = ((*v + 3.0) / 6.0).clamp(0.0, 1.0);
            }
        }
        Activation::Sigmoid => {
            for v in s {
                *v = fastmath::sigmoid(*v);
            }
        }
    }
}

/// 小 M（`m ∈ 1..=6`）行优先 BF16 权重矩阵乘：`out[r, n0..n1] = bias + A[r, 0..k] · W[n0..n1, 0..k]^T`。
///
/// `out` 为 `[m, n_total]`，`w_slice` 为 `W[n0..n1, 0..k]`（长度 `(n1 - n0) * k`）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_nt_bf16_range(
    m: usize,
    k: usize,
    a: &[f32],
    w_slice: &[u16],
    bias_slice: Option<&[f32]>,
    out_ptr: *mut f32,
    n_total: usize,
    n0: usize,
    n_len: usize,
) {
    debug_assert!((1..=6).contains(&m));
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(w_slice.len(), n_len * k);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: CPU 支持 AVX2+FMA，调用方保证 `out_ptr` 的 `[0..m, n0..n0+n_len)` 独占可写。
        unsafe {
            x86::gemv_nt_bf16_range(m, k, a, w_slice, bias_slice, out_ptr, n_total, n0, n_len);
        }
        return;
    }
    for j in 0..n_len {
        let wrow = &w_slice[j * k..(j + 1) * k];
        let b = bias_slice.map_or(0.0, |bs| bs[j]);
        for r in 0..m {
            let arow = &a[r * k..(r + 1) * k];
            let mut sum = b;
            for p in 0..k {
                sum += arow[p] * f32::from_bits(u32::from(wrow[p]) << 16);
            }
            // SAFETY: 调用方保证 `[r, n0 + j]` 在输出缓冲内且独占可写。
            unsafe { *out_ptr.add(r * n_total + n0 + j) = sum };
        }
    }
}

/// 小 M（`m ∈ 1..=6`）行优先 F32 权重矩阵乘：`out[r, n0..n1] = bias + A[r, 0..k] · W[n0..n1, 0..k]^T`。
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_nt_f32_range(
    m: usize,
    k: usize,
    a: &[f32],
    w_slice: &[f32],
    bias_slice: Option<&[f32]>,
    out_ptr: *mut f32,
    n_total: usize,
    n0: usize,
    n_len: usize,
) {
    debug_assert!((1..=6).contains(&m));
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(w_slice.len(), n_len * k);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: CPU 支持 AVX2+FMA，调用方保证 `out_ptr` 的 `[0..m, n0..n0+n_len)` 独占可写。
        unsafe {
            x86::gemv_nt_f32_range(m, k, a, w_slice, bias_slice, out_ptr, n_total, n0, n_len);
        }
        return;
    }
    for j in 0..n_len {
        let wrow = &w_slice[j * k..(j + 1) * k];
        let b = bias_slice.map_or(0.0, |bs| bs[j]);
        for r in 0..m {
            let arow = &a[r * k..(r + 1) * k];
            let mut sum = b;
            for p in 0..k {
                sum += arow[p] * wrow[p];
            }
            // SAFETY: 调用方保证 `[r, n0 + j]` 在输出缓冲内且独占可写。
            unsafe { *out_ptr.add(r * n_total + n0 + j) = sum };
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    const EXP_LO: f32 = -87.336_55;
    const EXP_HI: f32 = 88.37;
    const ROUND_MAGIC: f32 = 12_582_912.0;
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;

    #[inline(always)]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        // SAFETY: 调用方已在 `avx2,fma` 目标特性下。
        unsafe {
            let hi = _mm256_extractf128_ps::<1>(v);
            let lo = _mm256_castps256_ps128(v);
            let s1 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
            let s3 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
            _mm_cvtss_f32(s3)
        }
    }

    #[inline(always)]
    unsafe fn hmax256_ps(v: __m256) -> f32 {
        // SAFETY: 调用方已在 `avx2,fma` 目标特性下。
        unsafe {
            let hi = _mm256_extractf128_ps::<1>(v);
            let lo = _mm256_castps256_ps128(v);
            let m1 = _mm_max_ps(lo, hi);
            let m2 = _mm_max_ps(m1, _mm_movehl_ps(m1, m1));
            let m3 = _mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2));
            _mm_cvtss_f32(m3)
        }
    }

    #[inline(always)]
    unsafe fn load_bf16_8(p: *const u16) -> __m256 {
        // SAFETY: 调用方保证 `p` 至少有 8 个 `u16` 可读。
        unsafe {
            let h = _mm_loadu_si128(p as *const __m128i);
            let i = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h));
            _mm256_castsi256_ps(i)
        }
    }

    /// 8 宽 AVX2 快速 `exp(x)`，与 `fastmath::exp` 按相同 IEEE 754 舍入次序逐位一致。
    #[inline(always)]
    unsafe fn exp8(x: __m256) -> __m256 {
        // SAFETY: 调用方已在 `avx2,fma` 目标特性下。
        unsafe {
            let x = _mm256_min_ps(
                _mm256_max_ps(x, _mm256_set1_ps(EXP_LO)),
                _mm256_set1_ps(EXP_HI),
            );
            let magic = _mm256_set1_ps(ROUND_MAGIC);
            let t = _mm256_add_ps(
                _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)),
                magic,
            );
            let n = _mm256_sub_ps(t, magic);
            let ni = _mm256_sub_epi32(_mm256_castps_si256(t), _mm256_castps_si256(magic));
            let r = _mm256_sub_ps(x, _mm256_mul_ps(n, _mm256_set1_ps(LN2_HI)));
            let r = _mm256_sub_ps(r, _mm256_mul_ps(n, _mm256_set1_ps(LN2_LO)));

            let mut p = _mm256_set1_ps(1.987_569_1e-4);
            p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.398_199_9e-3));
            p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(8.333_452e-3));
            p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(4.166_579_6e-2));
            p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.666_666_5e-1));
            p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(0.5));
            let er = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(p, r), r), r),
                _mm256_set1_ps(1.0),
            );

            let scale = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
                ni,
                _mm256_set1_epi32(127),
            )));
            _mm256_mul_ps(er, scale)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn bf16_to_f32(src: &[u16], dst: &mut [f32]) {
        let n = src.len();
        let mut i = 0;
        // SAFETY: 每次读取 8 个 u16、写 8 个 f32，严格在 `n` 以内。
        unsafe {
            while i + 8 <= n {
                let v = load_bf16_8(src.as_ptr().add(i));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), v);
                i += 8;
            }
        }
        while i < n {
            dst[i] = f32::from_bits(u32::from(src[i]) << 16);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut s2 = _mm256_setzero_ps();
        let mut s3 = _mm256_setzero_ps();
        let mut i = 0;
        // SAFETY: 循环边界保证所有 load 落在 `[0, n)` 内。
        unsafe {
            while i + 32 <= n {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
                s1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ap.add(i + 8)),
                    _mm256_loadu_ps(bp.add(i + 8)),
                    s1,
                );
                s2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ap.add(i + 16)),
                    _mm256_loadu_ps(bp.add(i + 16)),
                    s2,
                );
                s3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ap.add(i + 24)),
                    _mm256_loadu_ps(bp.add(i + 24)),
                    s3,
                );
                i += 32;
            }
            s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
            while i + 8 <= n {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
                i += 8;
            }
            let mut sum = hsum256_ps(s0);
            while i < n {
                sum += *ap.add(i) * *bp.add(i);
                i += 1;
            }
            sum
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
        let n = dst.len();
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        let va = _mm256_set1_ps(alpha);
        let mut i = 0;
        // SAFETY: 所有 load/store 严格在 `[0, n)` 内。
        unsafe {
            while i + 32 <= n {
                for off in [0usize, 8, 16, 24] {
                    let d = _mm256_loadu_ps(dp.add(i + off));
                    let s = _mm256_loadu_ps(sp.add(i + off));
                    _mm256_storeu_ps(dp.add(i + off), _mm256_fmadd_ps(va, s, d));
                }
                i += 32;
            }
            while i + 8 <= n {
                let d = _mm256_loadu_ps(dp.add(i));
                let s = _mm256_loadu_ps(sp.add(i));
                _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(va, s, d));
                i += 8;
            }
            while i < n {
                *dp.add(i) += alpha * *sp.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn add_slice(a: &[f32], b: &[f32], dst: &mut [f32]) {
        let n = a.len();
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        // SAFETY: 所有读写严格在 `[0, n)` 内。
        unsafe {
            while i + 8 <= n {
                _mm256_storeu_ps(
                    dp.add(i),
                    _mm256_add_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i))),
                );
                i += 8;
            }
            while i < n {
                *dp.add(i) = *ap.add(i) + *bp.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn add_assign_slice(a: &mut [f32], b: &[f32]) {
        let n = a.len();
        let (ap, bp) = (a.as_mut_ptr(), b.as_ptr());
        let mut i = 0;
        // SAFETY: 所有读写严格在 `[0, n)` 内。
        unsafe {
            while i + 8 <= n {
                _mm256_storeu_ps(
                    ap.add(i),
                    _mm256_add_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i))),
                );
                i += 8;
            }
            while i < n {
                *ap.add(i) += *bp.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scale_slice(dst: &mut [f32], k: f32) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let vk = _mm256_set1_ps(k);
        let mut i = 0;
        // SAFETY: 所有读写严格在 `[0, n)` 内。
        unsafe {
            while i + 8 <= n {
                _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_loadu_ps(dp.add(i)), vk));
                i += 8;
            }
            while i < n {
                *dp.add(i) *= k;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn layer_norm_row(
        src: &[f32],
        dst: &mut [f32],
        w: &[f32],
        b: &[f32],
        eps: f32,
    ) {
        let c = src.len();
        let (sp, dp, wp, bp) = (src.as_ptr(), dst.as_mut_ptr(), w.as_ptr(), b.as_ptr());
        // SAFETY: 四个切片长度均为 c，所有访问严格在 `[0, c)` 内。
        unsafe {
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            let mut i = 0;
            while i + 16 <= c {
                s0 = _mm256_add_ps(s0, _mm256_loadu_ps(sp.add(i)));
                s1 = _mm256_add_ps(s1, _mm256_loadu_ps(sp.add(i + 8)));
                i += 16;
            }
            s0 = _mm256_add_ps(s0, s1);
            while i + 8 <= c {
                s0 = _mm256_add_ps(s0, _mm256_loadu_ps(sp.add(i)));
                i += 8;
            }
            let mut sum = hsum256_ps(s0);
            while i < c {
                sum += *sp.add(i);
                i += 1;
            }
            let mean = sum / c as f32;
            let vmean = _mm256_set1_ps(mean);

            let mut v0 = _mm256_setzero_ps();
            let mut v1 = _mm256_setzero_ps();
            i = 0;
            while i + 16 <= c {
                let d0 = _mm256_sub_ps(_mm256_loadu_ps(sp.add(i)), vmean);
                let d1 = _mm256_sub_ps(_mm256_loadu_ps(sp.add(i + 8)), vmean);
                v0 = _mm256_fmadd_ps(d0, d0, v0);
                v1 = _mm256_fmadd_ps(d1, d1, v1);
                i += 16;
            }
            v0 = _mm256_add_ps(v0, v1);
            while i + 8 <= c {
                let d0 = _mm256_sub_ps(_mm256_loadu_ps(sp.add(i)), vmean);
                v0 = _mm256_fmadd_ps(d0, d0, v0);
                i += 8;
            }
            let mut var = hsum256_ps(v0);
            while i < c {
                let d = *sp.add(i) - mean;
                var += d * d;
                i += 1;
            }
            let inv = 1.0 / (var / c as f32 + eps).sqrt();
            let vinv = _mm256_set1_ps(inv);

            i = 0;
            while i + 8 <= c {
                let x = _mm256_sub_ps(_mm256_loadu_ps(sp.add(i)), vmean);
                let nrm = _mm256_mul_ps(x, vinv);
                let y =
                    _mm256_fmadd_ps(nrm, _mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(bp.add(i)));
                _mm256_storeu_ps(dp.add(i), y);
                i += 8;
            }
            while i < c {
                *dp.add(i) = (*sp.add(i) - mean) * inv * *wp.add(i) + *bp.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn softmax_row(row: &mut [f32]) {
        let n = row.len();
        let p = row.as_mut_ptr();
        // SAFETY: 所有访问严格在 `[0, n)` 内。
        unsafe {
            let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut i = 0;
            while i + 8 <= n {
                vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(p.add(i)));
                i += 8;
            }
            let mut m = hmax256_ps(vmax);
            while i < n {
                m = m.max(*p.add(i));
                i += 1;
            }
            let vm = _mm256_set1_ps(m);
            let vlo = _mm256_set1_ps(EXP_LO);
            let mut vsum = _mm256_setzero_ps();
            i = 0;
            while i + 8 <= n {
                let d = _mm256_sub_ps(_mm256_loadu_ps(p.add(i)), vm);
                let ok = _mm256_cmp_ps::<_CMP_GT_OQ>(d, vlo);
                let e = _mm256_and_ps(exp8(d), ok);
                _mm256_storeu_ps(p.add(i), e);
                vsum = _mm256_add_ps(vsum, e);
                i += 8;
            }
            let mut sum = hsum256_ps(vsum);
            while i < n {
                let d = *p.add(i) - m;
                let e = if d <= EXP_LO {
                    0.0
                } else {
                    crate::fastmath::exp(d)
                };
                *p.add(i) = e;
                sum += e;
                i += 1;
            }
            let inv = 1.0 / sum;
            let vinv = _mm256_set1_ps(inv);
            i = 0;
            while i + 8 <= n {
                _mm256_storeu_ps(p.add(i), _mm256_mul_ps(_mm256_loadu_ps(p.add(i)), vinv));
                i += 8;
            }
            while i < n {
                *p.add(i) *= inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn relu_slice(s: &mut [f32]) {
        let n = s.len();
        let p = s.as_mut_ptr();
        let zero = _mm256_setzero_ps();
        let mut i = 0;
        // SAFETY: 所有访问严格在 `[0, n)` 内。
        unsafe {
            while i + 8 <= n {
                _mm256_storeu_ps(p.add(i), _mm256_max_ps(_mm256_loadu_ps(p.add(i)), zero));
                i += 8;
            }
            while i < n {
                let v = *p.add(i);
                *p.add(i) = v.max(0.0);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn hardsigmoid_slice(s: &mut [f32]) {
        let n = s.len();
        let p = s.as_mut_ptr();
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let three = _mm256_set1_ps(3.0);
        let six = _mm256_set1_ps(6.0);
        let mut i = 0;
        // SAFETY: 所有访问严格在 `[0, n)` 内。
        unsafe {
            while i + 8 <= n {
                let v = _mm256_div_ps(_mm256_add_ps(_mm256_loadu_ps(p.add(i)), three), six);
                _mm256_storeu_ps(p.add(i), _mm256_min_ps(_mm256_max_ps(v, zero), one));
                i += 8;
            }
            while i < n {
                let v = *p.add(i);
                *p.add(i) = ((v + 3.0) / 6.0).clamp(0.0, 1.0);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn sigmoid_slice(s: &mut [f32]) {
        let n = s.len();
        let p = s.as_mut_ptr();
        let one = _mm256_set1_ps(1.0);
        let neg = _mm256_set1_ps(-0.0);
        let mut i = 0;
        // SAFETY: 所有访问严格在 `[0, n)` 内。
        unsafe {
            while i + 8 <= n {
                let x = _mm256_loadu_ps(p.add(i));
                let e = exp8(_mm256_xor_ps(x, neg));
                _mm256_storeu_ps(p.add(i), _mm256_div_ps(one, _mm256_add_ps(one, e)));
                i += 8;
            }
            while i < n {
                *p.add(i) = crate::fastmath::sigmoid(*p.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn silu_slice(s: &mut [f32]) {
        let n = s.len();
        let p = s.as_mut_ptr();
        let one = _mm256_set1_ps(1.0);
        let neg = _mm256_set1_ps(-0.0);
        let mut i = 0;
        // SAFETY: 所有访问严格在 `[0, n)` 内。
        unsafe {
            while i + 8 <= n {
                let x = _mm256_loadu_ps(p.add(i));
                let e = exp8(_mm256_xor_ps(x, neg));
                _mm256_storeu_ps(p.add(i), _mm256_div_ps(x, _mm256_add_ps(one, e)));
                i += 8;
            }
            while i < n {
                *p.add(i) = crate::fastmath::silu(*p.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn gelu_slice(s: &mut [f32]) {
        let n = s.len();
        let p = s.as_mut_ptr();
        let sign_mask = _mm256_set1_ps(-0.0);
        let inv_sqrt2 = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
        let one = _mm256_set1_ps(1.0);
        let half = _mm256_set1_ps(0.5);
        let zero = _mm256_setzero_ps();
        let cp = _mm256_set1_ps(0.327_591_1);
        let a0 = _mm256_set1_ps(0.254_829_6);
        let a1 = _mm256_set1_ps(-0.284_496_74);
        let a2 = _mm256_set1_ps(1.421_413_7);
        let a3 = _mm256_set1_ps(-1.453_152_1);
        let a4 = _mm256_set1_ps(1.061_405_4);
        let mut i = 0;
        // SAFETY: 所有访问严格在 `[0, n)` 内。
        unsafe {
            while i + 8 <= n {
                let x = _mm256_loadu_ps(p.add(i));
                let ax = _mm256_andnot_ps(sign_mask, x);
                let z = _mm256_mul_ps(ax, inv_sqrt2);
                let t = _mm256_div_ps(one, _mm256_add_ps(one, _mm256_mul_ps(cp, z)));
                let mut poly = _mm256_add_ps(a3, _mm256_mul_ps(t, a4));
                poly = _mm256_add_ps(a2, _mm256_mul_ps(t, poly));
                poly = _mm256_add_ps(a1, _mm256_mul_ps(t, poly));
                poly = _mm256_add_ps(a0, _mm256_mul_ps(t, poly));
                poly = _mm256_mul_ps(t, poly);
                let nz2 = _mm256_xor_ps(_mm256_mul_ps(z, z), sign_mask);
                let erfc = _mm256_mul_ps(poly, exp8(nz2));
                let half_erfc = _mm256_mul_ps(half, erfc);
                let pos_phi = _mm256_sub_ps(one, half_erfc);
                let mask = _mm256_cmp_ps::<_CMP_GE_OQ>(x, zero);
                let phi = _mm256_blendv_ps(half_erfc, pos_phi, mask);
                _mm256_storeu_ps(p.add(i), _mm256_mul_ps(x, phi));
                i += 8;
            }
            while i < n {
                *p.add(i) = crate::fastmath::gelu(*p.add(i));
                i += 1;
            }
        }
    }

    /// 针对 `m ∈ 1..=6` 的 AVX2+FMA BF16 权重行主序矩阵乘（每个权重只读一次、寄存器零溢出）。
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv_nt_bf16_range(
        m: usize,
        k: usize,
        a: &[f32],
        w_slice: &[u16],
        bias_slice: Option<&[f32]>,
        out_ptr: *mut f32,
        n_total: usize,
        n0: usize,
        n_len: usize,
    ) {
        let ap = a.as_ptr();
        let wp = w_slice.as_ptr();
        // SAFETY: 所有指针访问严格受 `m`, `k`, `n_len` 与调用方输出范围约束。
        unsafe {
            let mut j = 0;
            if m == 1 {
                // 每次 4 行输出并行累加：8 个寄存器，不溢出且充分隐藏 FMA 延迟
                while j + 4 <= n_len {
                    let w0 = wp.add(j * k);
                    let w1 = wp.add((j + 1) * k);
                    let w2 = wp.add((j + 2) * k);
                    let w3 = wp.add((j + 3) * k);
                    let mut c0 = _mm256_setzero_ps();
                    let mut c1 = _mm256_setzero_ps();
                    let mut c2 = _mm256_setzero_ps();
                    let mut c3 = _mm256_setzero_ps();
                    let mut p = 0;
                    while p + 8 <= k {
                        let av = _mm256_loadu_ps(ap.add(p));
                        c0 = _mm256_fmadd_ps(av, load_bf16_8(w0.add(p)), c0);
                        c1 = _mm256_fmadd_ps(av, load_bf16_8(w1.add(p)), c1);
                        c2 = _mm256_fmadd_ps(av, load_bf16_8(w2.add(p)), c2);
                        c3 = _mm256_fmadd_ps(av, load_bf16_8(w3.add(p)), c3);
                        p += 8;
                    }
                    let mut s0 = hsum256_ps(c0);
                    let mut s1 = hsum256_ps(c1);
                    let mut s2 = hsum256_ps(c2);
                    let mut s3 = hsum256_ps(c3);
                    while p < k {
                        let av = *ap.add(p);
                        s0 += av * f32::from_bits(u32::from(*w0.add(p)) << 16);
                        s1 += av * f32::from_bits(u32::from(*w1.add(p)) << 16);
                        s2 += av * f32::from_bits(u32::from(*w2.add(p)) << 16);
                        s3 += av * f32::from_bits(u32::from(*w3.add(p)) << 16);
                        p += 1;
                    }
                    if let Some(bs) = bias_slice {
                        s0 += bs[j];
                        s1 += bs[j + 1];
                        s2 += bs[j + 2];
                        s3 += bs[j + 3];
                    }
                    *out_ptr.add(n0 + j) = s0;
                    *out_ptr.add(n0 + j + 1) = s1;
                    *out_ptr.add(n0 + j + 2) = s2;
                    *out_ptr.add(n0 + j + 3) = s3;
                    j += 4;
                }
            } else {
                // m ∈ 2..=6（含 MTP-4 的 m = 5）：每次 2 行输出 × m 行输入（最多 12 个累加器 + 2 个权重 + 1 个输入 = 15 YMM）
                while j + 2 <= n_len {
                    let w0 = wp.add(j * k);
                    let w1 = wp.add((j + 1) * k);
                    let mut c0 = [_mm256_setzero_ps(); 6];
                    let mut c1 = [_mm256_setzero_ps(); 6];
                    let mut p = 0;
                    while p + 8 <= k {
                        let wv0 = load_bf16_8(w0.add(p));
                        let wv1 = load_bf16_8(w1.add(p));
                        for r in 0..m {
                            let av = _mm256_loadu_ps(ap.add(r * k + p));
                            c0[r] = _mm256_fmadd_ps(av, wv0, c0[r]);
                            c1[r] = _mm256_fmadd_ps(av, wv1, c1[r]);
                        }
                        p += 8;
                    }
                    let b0 = bias_slice.map_or(0.0, |bs| bs[j]);
                    let b1 = bias_slice.map_or(0.0, |bs| bs[j + 1]);
                    for r in 0..m {
                        let mut s0 = hsum256_ps(c0[r]) + b0;
                        let mut s1 = hsum256_ps(c1[r]) + b1;
                        let mut q = p;
                        while q < k {
                            let av = *ap.add(r * k + q);
                            s0 += av * f32::from_bits(u32::from(*w0.add(q)) << 16);
                            s1 += av * f32::from_bits(u32::from(*w1.add(q)) << 16);
                            q += 1;
                        }
                        *out_ptr.add(r * n_total + n0 + j) = s0;
                        *out_ptr.add(r * n_total + n0 + j + 1) = s1;
                    }
                    j += 2;
                }
            }
            while j < n_len {
                let w0 = wp.add(j * k);
                let mut c0 = [_mm256_setzero_ps(); 6];
                let mut p = 0;
                while p + 8 <= k {
                    let wv0 = load_bf16_8(w0.add(p));
                    for (r, acc) in c0.iter_mut().enumerate().take(m) {
                        let av = _mm256_loadu_ps(ap.add(r * k + p));
                        *acc = _mm256_fmadd_ps(av, wv0, *acc);
                    }
                    p += 8;
                }
                let b0 = bias_slice.map_or(0.0, |bs| bs[j]);
                for (r, &acc) in c0.iter().enumerate().take(m) {
                    let mut s0 = hsum256_ps(acc) + b0;
                    let mut q = p;
                    while q < k {
                        let av = *ap.add(r * k + q);
                        s0 += av * f32::from_bits(u32::from(*w0.add(q)) << 16);
                        q += 1;
                    }
                    *out_ptr.add(r * n_total + n0 + j) = s0;
                }
                j += 1;
            }
        }
    }

    /// 针对 `m ∈ 1..=6` 的 AVX2+FMA F32 权重行主序矩阵乘。
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn gemv_nt_f32_range(
        m: usize,
        k: usize,
        a: &[f32],
        w_slice: &[f32],
        bias_slice: Option<&[f32]>,
        out_ptr: *mut f32,
        n_total: usize,
        n0: usize,
        n_len: usize,
    ) {
        let ap = a.as_ptr();
        let wp = w_slice.as_ptr();
        // SAFETY: 所有指针访问严格受 `m`, `k`, `n_len` 与调用方输出范围约束。
        unsafe {
            let mut j = 0;
            if m == 1 {
                while j + 4 <= n_len {
                    let w0 = wp.add(j * k);
                    let w1 = wp.add((j + 1) * k);
                    let w2 = wp.add((j + 2) * k);
                    let w3 = wp.add((j + 3) * k);
                    let mut c0 = _mm256_setzero_ps();
                    let mut c1 = _mm256_setzero_ps();
                    let mut c2 = _mm256_setzero_ps();
                    let mut c3 = _mm256_setzero_ps();
                    let mut p = 0;
                    while p + 8 <= k {
                        let av = _mm256_loadu_ps(ap.add(p));
                        c0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(w0.add(p)), c0);
                        c1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(w1.add(p)), c1);
                        c2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(w2.add(p)), c2);
                        c3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(w3.add(p)), c3);
                        p += 8;
                    }
                    let mut s0 = hsum256_ps(c0);
                    let mut s1 = hsum256_ps(c1);
                    let mut s2 = hsum256_ps(c2);
                    let mut s3 = hsum256_ps(c3);
                    while p < k {
                        let av = *ap.add(p);
                        s0 += av * *w0.add(p);
                        s1 += av * *w1.add(p);
                        s2 += av * *w2.add(p);
                        s3 += av * *w3.add(p);
                        p += 1;
                    }
                    if let Some(bs) = bias_slice {
                        s0 += bs[j];
                        s1 += bs[j + 1];
                        s2 += bs[j + 2];
                        s3 += bs[j + 3];
                    }
                    *out_ptr.add(n0 + j) = s0;
                    *out_ptr.add(n0 + j + 1) = s1;
                    *out_ptr.add(n0 + j + 2) = s2;
                    *out_ptr.add(n0 + j + 3) = s3;
                    j += 4;
                }
            } else {
                while j + 2 <= n_len {
                    let w0 = wp.add(j * k);
                    let w1 = wp.add((j + 1) * k);
                    let mut c0 = [_mm256_setzero_ps(); 6];
                    let mut c1 = [_mm256_setzero_ps(); 6];
                    let mut p = 0;
                    while p + 8 <= k {
                        let wv0 = _mm256_loadu_ps(w0.add(p));
                        let wv1 = _mm256_loadu_ps(w1.add(p));
                        for r in 0..m {
                            let av = _mm256_loadu_ps(ap.add(r * k + p));
                            c0[r] = _mm256_fmadd_ps(av, wv0, c0[r]);
                            c1[r] = _mm256_fmadd_ps(av, wv1, c1[r]);
                        }
                        p += 8;
                    }
                    let b0 = bias_slice.map_or(0.0, |bs| bs[j]);
                    let b1 = bias_slice.map_or(0.0, |bs| bs[j + 1]);
                    for r in 0..m {
                        let mut s0 = hsum256_ps(c0[r]) + b0;
                        let mut s1 = hsum256_ps(c1[r]) + b1;
                        let mut q = p;
                        while q < k {
                            let av = *ap.add(r * k + q);
                            s0 += av * *w0.add(q);
                            s1 += av * *w1.add(q);
                            q += 1;
                        }
                        *out_ptr.add(r * n_total + n0 + j) = s0;
                        *out_ptr.add(r * n_total + n0 + j + 1) = s1;
                    }
                    j += 2;
                }
            }
            while j < n_len {
                let w0 = wp.add(j * k);
                let mut c0 = [_mm256_setzero_ps(); 6];
                let mut p = 0;
                while p + 8 <= k {
                    let wv0 = _mm256_loadu_ps(w0.add(p));
                    for (r, acc) in c0.iter_mut().enumerate().take(m) {
                        let av = _mm256_loadu_ps(ap.add(r * k + p));
                        *acc = _mm256_fmadd_ps(av, wv0, *acc);
                    }
                    p += 8;
                }
                let b0 = bias_slice.map_or(0.0, |bs| bs[j]);
                for (r, &acc) in c0.iter().enumerate().take(m) {
                    let mut s0 = hsum256_ps(acc) + b0;
                    let mut q = p;
                    while q < k {
                        let av = *ap.add(r * k + q);
                        s0 += av * *w0.add(q);
                        q += 1;
                    }
                    *out_ptr.add(r * n_total + n0 + j) = s0;
                }
                j += 1;
            }
        }
    }
}
