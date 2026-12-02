//! 硬件加速 8×8 AAN JPEG IDCT（AVX2 8-wide 整块寄存器内计算 + 8×8 转置 + 向量化截断打包）。
//!
//! 参考 Y. Arai, T. Agui, M. Nakajima (Trans. IEICE 1988) 蝶形算法：
//! - 1 遍 AVX2 8-wide 蝶形同时完成 8 列（`r0..r7` 各为 1 行 8 个 `f32`）；
//! - 寄存器内 8×8 `f32` 转置（`vunpcklps`/`vunpckhps`/`vshufps`/`vperm2f128`）；
//! - 第 2 遍 AVX2 8-wide 蝶形同时完成 8 行；
//! - `+128.0` → 最近偶数舍入 → `clamp(0, 255)` → 打包为 8×8 `u8` 直接写入目标行距。

use super::{ISA_AVX2, isa};

const M_C4: f32 = std::f32::consts::SQRT_2;
const M_C2: f32 = 1.847_759;
const M_C2_MINUS_C6: f32 = 1.082_392_2;
const M_C2_PLUS_C6: f32 = 2.613_126;

/// 硬件自适应 8×8 反量化 + AAN IDCT + 写回 `out[y * stride .. y * stride + 8]`。
#[inline]
pub(crate) fn idct_8x8(coefs: &[i16], scaled: &[f32; 64], out: &mut [u8], stride: usize) {
    debug_assert!(coefs.len() >= 64);
    debug_assert!(stride >= 8);
    debug_assert!(out.len() >= 7 * stride + 8);

    #[cfg(target_arch = "x86_64")]
    if isa() >= ISA_AVX2 {
        // SAFETY: `isa() >= ISA_AVX2` 已探测 AVX2；调用方保证 `coefs.len() >= 64` 且 `out` 可写 8 行×8 列。
        unsafe {
            idct_8x8_avx2(coefs, scaled, out, stride);
        }
        return;
    }

    idct_8x8_scalar(coefs, scaled, out, stride);
}

#[inline]
pub(crate) fn idct_8x8_scalar(coefs: &[i16], scaled: &[f32; 64], out: &mut [u8], stride: usize) {
    let mut w = [0f32; 64];
    for u in 0..8 {
        let at = |v: usize| f32::from(coefs[v * 8 + u]) * scaled[v * 8 + u];
        if (1..8).all(|v| coefs[v * 8 + u] == 0) {
            let dc = at(0);
            for v in 0..8 {
                w[v * 8 + u] = dc;
            }
            continue;
        }
        let col = butterfly_scalar([at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7)]);
        for v in 0..8 {
            w[v * 8 + u] = col[v];
        }
    }
    for y in 0..8 {
        let r = &w[y * 8..(y + 1) * 8];
        let row = butterfly_scalar([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]]);
        let o = &mut out[y * stride..y * stride + 8];
        for x in 0..8 {
            o[x] = (row[x] + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

#[inline(always)]
fn butterfly_scalar(i: [f32; 8]) -> [f32; 8] {
    let (t10, t11) = (i[0] + i[4], i[0] - i[4]);
    let t13 = i[2] + i[6];
    let t12 = (i[2] - i[6]) * M_C4 - t13;
    let (e0, e3, e1, e2) = (t10 + t13, t10 - t13, t11 + t12, t11 - t12);
    let (z13, z10) = (i[5] + i[3], i[5] - i[3]);
    let (z11, z12) = (i[1] + i[7], i[1] - i[7]);
    let o7 = z11 + z13;
    let o11 = (z11 - z13) * M_C4;
    let z5 = (z10 + z12) * M_C2;
    let o10 = z5 - z12 * M_C2_MINUS_C6;
    let o12 = z5 - z10 * M_C2_PLUS_C6;
    let o6 = o12 - o7;
    let o5 = o11 - o6;
    let o4 = o10 - o5;
    [
        e0 + o7,
        e1 + o6,
        e2 + o5,
        e3 + o4,
        e3 - o4,
        e2 - o5,
        e1 - o6,
        e0 - o7,
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn butterfly_avx2(r: [std::arch::x86_64::__m256; 8]) -> [std::arch::x86_64::__m256; 8] {
    use std::arch::x86_64::*;

    let c4 = _mm256_set1_ps(M_C4);
    let c2 = _mm256_set1_ps(M_C2);
    let c2m6 = _mm256_set1_ps(M_C2_MINUS_C6);
    let c2p6 = _mm256_set1_ps(M_C2_PLUS_C6);

    let t10 = _mm256_add_ps(r[0], r[4]);
    let t11 = _mm256_sub_ps(r[0], r[4]);
    let t13 = _mm256_add_ps(r[2], r[6]);
    let t12 = _mm256_sub_ps(_mm256_mul_ps(_mm256_sub_ps(r[2], r[6]), c4), t13);
    let e0 = _mm256_add_ps(t10, t13);
    let e3 = _mm256_sub_ps(t10, t13);
    let e1 = _mm256_add_ps(t11, t12);
    let e2 = _mm256_sub_ps(t11, t12);

    let z13 = _mm256_add_ps(r[5], r[3]);
    let z10 = _mm256_sub_ps(r[5], r[3]);
    let z11 = _mm256_add_ps(r[1], r[7]);
    let z12 = _mm256_sub_ps(r[1], r[7]);
    let o7 = _mm256_add_ps(z11, z13);
    let o11 = _mm256_mul_ps(_mm256_sub_ps(z11, z13), c4);
    let z5 = _mm256_mul_ps(_mm256_add_ps(z10, z12), c2);
    let o10 = _mm256_sub_ps(z5, _mm256_mul_ps(z12, c2m6));
    let o12 = _mm256_sub_ps(z5, _mm256_mul_ps(z10, c2p6));
    let o6 = _mm256_sub_ps(o12, o7);
    let o5 = _mm256_sub_ps(o11, o6);
    let o4 = _mm256_sub_ps(o10, o5);

    [
        _mm256_add_ps(e0, o7),
        _mm256_add_ps(e1, o6),
        _mm256_add_ps(e2, o5),
        _mm256_add_ps(e3, o4),
        _mm256_sub_ps(e3, o4),
        _mm256_sub_ps(e2, o5),
        _mm256_sub_ps(e1, o6),
        _mm256_sub_ps(e0, o7),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_8x8_avx2(r: [std::arch::x86_64::__m256; 8]) -> [std::arch::x86_64::__m256; 8] {
    use std::arch::x86_64::*;

    let t0 = _mm256_unpacklo_ps(r[0], r[1]);
    let t1 = _mm256_unpackhi_ps(r[0], r[1]);
    let t2 = _mm256_unpacklo_ps(r[2], r[3]);
    let t3 = _mm256_unpackhi_ps(r[2], r[3]);
    let t4 = _mm256_unpacklo_ps(r[4], r[5]);
    let t5 = _mm256_unpackhi_ps(r[4], r[5]);
    let t6 = _mm256_unpacklo_ps(r[6], r[7]);
    let t7 = _mm256_unpackhi_ps(r[6], r[7]);

    let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
    let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
    let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
    let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
    let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

    [
        _mm256_permute2f128_ps(s0, s4, 0x20),
        _mm256_permute2f128_ps(s1, s5, 0x20),
        _mm256_permute2f128_ps(s2, s6, 0x20),
        _mm256_permute2f128_ps(s3, s7, 0x20),
        _mm256_permute2f128_ps(s0, s4, 0x31),
        _mm256_permute2f128_ps(s1, s5, 0x31),
        _mm256_permute2f128_ps(s2, s6, 0x31),
        _mm256_permute2f128_ps(s3, s7, 0x31),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn idct_8x8_avx2(coefs: &[i16], scaled: &[f32; 64], out: &mut [u8], stride: usize) {
    use std::arch::x86_64::*;

    let c_ptr = coefs.as_ptr();
    let s_ptr = scaled.as_ptr();

    // SAFETY: `coefs.len() >= 64`、`scaled.len() == 64`，每行 8 个 `i16`（16 B）与 8 个 `f32`（32 B）严格在界内。
    let mut rows = unsafe {
        [
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                    c_ptr as *const __m128i,
                ))),
                _mm256_loadu_ps(s_ptr),
            ),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                    c_ptr.add(8) as *const __m128i
                ))),
                _mm256_loadu_ps(s_ptr.add(8)),
            ),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                    c_ptr.add(16) as *const __m128i
                ))),
                _mm256_loadu_ps(s_ptr.add(16)),
            ),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                    c_ptr.add(24) as *const __m128i
                ))),
                _mm256_loadu_ps(s_ptr.add(24)),
            ),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                    c_ptr.add(32) as *const __m128i
                ))),
                _mm256_loadu_ps(s_ptr.add(32)),
            ),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                    c_ptr.add(40) as *const __m128i
                ))),
                _mm256_loadu_ps(s_ptr.add(40)),
            ),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                    c_ptr.add(48) as *const __m128i
                ))),
                _mm256_loadu_ps(s_ptr.add(48)),
            ),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                    c_ptr.add(56) as *const __m128i
                ))),
                _mm256_loadu_ps(s_ptr.add(56)),
            ),
        ]
    };

    // 第 1 遍：8 列同时蝶形 → 寄存器内 8×8 转置 → 第 2 遍：8 行同时蝶形 → 转置回行优先
    // SAFETY: 当前函数已启用 `avx2`。
    unsafe {
        rows = butterfly_avx2(rows);
        rows = transpose_8x8_avx2(rows);
        rows = butterfly_avx2(rows);
        rows = transpose_8x8_avx2(rows);
    }

    // 电平偏移 +128、四舍五入、截断 [0, 255] 并一次写 8 字节（u64）
    let bias = _mm256_set1_ps(128.0);
    let zero = _mm256_setzero_ps();
    let maxv = _mm256_set1_ps(255.0);
    let dst = out.as_mut_ptr();
    for (y, &rv) in rows.iter().enumerate() {
        let clamped = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(rv, bias), zero), maxv);
        // 向下取整 `(v + 0.5)` 与标量非负 `round()`（半值向上）完全一致
        let rounded = _mm256_cvttps_epi32(_mm256_add_ps(clamped, _mm256_set1_ps(0.5)));
        let lo = _mm256_castsi256_si128(rounded);
        let hi = _mm256_extracti128_si256(rounded, 1);
        let i16x8 = _mm_packus_epi32(lo, hi);
        let u8x16 = _mm_packus_epi16(i16x8, i16x8);
        let packed = _mm_cvtsi128_si64(u8x16) as u64;
        // SAFETY: `y < 8` 且 `out.len() >= 7 * stride + 8`，写入 8 字节严格在界内。
        unsafe {
            (dst.add(y * stride) as *mut u64).write_unaligned(packed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_idct_matches_scalar_within_1_lsb() {
        let mut scaled = [0f32; 64];
        let a = |k: usize| {
            if k == 0 {
                1.0
            } else {
                (std::f64::consts::SQRT_2 * (k as f64 * std::f64::consts::PI / 16.0).cos()) as f32
            }
        };
        for v in 0..8 {
            for u in 0..8 {
                scaled[v * 8 + u] = (16.0 + (u + v) as f32 * 3.0) * a(u) * a(v) / 8.0;
            }
        }
        let mut rng = 0xDEAD_BEEF_1337_CAFEu64;
        for _ in 0..200 {
            let mut coefs = [0i16; 64];
            for c in &mut coefs {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                *c = ((rng as i32 % 41) - 20) as i16;
            }
            let mut out_s = [0u8; 8 * 12];
            let mut out_v = [0u8; 8 * 12];
            idct_8x8_scalar(&coefs, &scaled, &mut out_s, 12);
            idct_8x8(&coefs, &scaled, &mut out_v, 12);
            for y in 0..8 {
                for x in 0..8 {
                    let diff = (i16::from(out_s[y * 12 + x]) - i16::from(out_v[y * 12 + x])).abs();
                    assert!(
                        diff <= 1,
                        "mismatch at ({x},{y}): {} vs {}",
                        out_s[y * 12 + x],
                        out_v[y * 12 + x]
                    );
                }
            }
        }
    }
}
