//! SIMD PDF 词法字节分类扫描器（Langdale & Lemire, VLDB 2019 两段 4-bit `vpshufb` 查表）
//! 与向量化 PNG 预测器反滤波。
//!
//! 所有向量读取严格控制在 `i + 32 <= len` / `i + 16 <= len` 内，尾部退回精确标量回路，
//! 零越界读（经 Linux `PROT_NONE` 守卫页验证）。

use super::{ISA_AVX2, ISA_SSSE3, isa};

/// 标量字节分类表（1 = PDF 空白，2 = PDF 分隔符，0 = 普通字节）。
const PDF_STOP: [u8; 256] = {
    let mut t = [0u8; 256];
    t[0x00] = 1;
    t[b'\t' as usize] = 1;
    t[b'\n' as usize] = 1;
    t[0x0c] = 1;
    t[b'\r' as usize] = 1;
    t[b' ' as usize] = 1;
    t[b'(' as usize] = 2;
    t[b')' as usize] = 2;
    t[b'<' as usize] = 2;
    t[b'>' as usize] = 2;
    t[b'[' as usize] = 2;
    t[b']' as usize] = 2;
    t[b'{' as usize] = 2;
    t[b'}' as usize] = 2;
    t[b'/' as usize] = 2;
    t[b'%' as usize] = 2;
    t
};

/// 扫描 `data[start..]`，返回首个 PDF 空白或分隔符的下标（若全为普通字节则返回 `data.len()`）。
#[inline]
pub(crate) fn find_non_regular(data: &[u8], start: usize) -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if data.len().saturating_sub(start) >= 16 {
        let k = isa();
        if k >= ISA_AVX2 && data.len().saturating_sub(start) >= 32 {
            // SAFETY: 已探测 AVX2，且内部循环仅在 `p + 32 <= len` 时读取。
            return unsafe { find_non_regular_avx2(data, start) };
        }
        if k >= ISA_SSSE3 {
            // SAFETY: 已探测 SSSE3，且内部循环仅在 `p + 16 <= len` 时读取。
            return unsafe { find_non_regular_ssse3(data, start) };
        }
    }
    find_non_regular_scalar(data, start)
}

#[inline]
fn find_non_regular_scalar(data: &[u8], mut p: usize) -> usize {
    let len = data.len();
    while p < len && PDF_STOP[data[p] as usize] == 0 {
        p += 1;
    }
    p
}

/// 扫描 `data[start..]`，返回首个 `)`、`\` 或 `(` 的下标（无转义字面串快路径）。
#[inline]
pub(crate) fn find_lit_special(data: &[u8], start: usize) -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if data.len().saturating_sub(start) >= 32 && isa() >= ISA_AVX2 {
        // SAFETY: 已探测 AVX2，仅在 `p + 32 <= len` 时读取 32 B。
        return unsafe { find_lit_special_avx2(data, start) };
    }
    let mut p = start;
    let len = data.len();
    while p < len {
        let b = data[p];
        if b == b')' || b == b'\\' || b == b'(' {
            return p;
        }
        p += 1;
    }
    len
}

/// 扫描 `data[start..]`，返回首个等于 `needle` 的下标（如十六进制串结尾 `>`）。
#[inline]
pub(crate) fn find_byte(data: &[u8], start: usize, needle: u8) -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if data.len().saturating_sub(start) >= 32 && isa() >= ISA_AVX2 {
        // SAFETY: 已探测 AVX2，仅在 `p + 32 <= len` 时读取 32 B。
        return unsafe { find_byte_avx2(data, start, needle) };
    }
    let mut p = start;
    let len = data.len();
    while p < len && data[p] != needle {
        p += 1;
    }
    p
}

/// 扫描 `data[start..]`，返回首个 `\n` 或 `\r` 的下标（跳过 `%` 注释）。
#[inline]
pub(crate) fn find_eol(data: &[u8], start: usize) -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if data.len().saturating_sub(start) >= 32 && isa() >= ISA_AVX2 {
        // SAFETY: 已探测 AVX2，仅在 `p + 32 <= len` 时读取 32 B。
        return unsafe { find_eol_avx2(data, start) };
    }
    let mut p = start;
    let len = data.len();
    while p < len {
        let b = data[p];
        if b == b'\n' || b == b'\r' {
            return p;
        }
        p += 1;
    }
    len
}

// 2-nibble 精确查表覆盖全部 16 个 PDF 空白+分隔符字节：
// bit 0x01: hi=0, lo in {0,9,A,C,D} -> 0x00, 0x09, 0x0A, 0x0C, 0x0D
// bit 0x02: hi=2, lo in {0,5,8,9,F} -> ' ', '%', '(', ')', '/'
// bit 0x04: hi=3, lo in {C,E}       -> '<', '>'
// bit 0x08: hi=5, lo in {B,D}       -> '[', ']'
// bit 0x10: hi=7, lo in {B,D}       -> '{', '}'
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const LO_LUT: [i8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, // 0..7
    0x02, 0x03, 0x01, 0x18, 0x05, 0x19, 0x04, 0x02, // 8..F
];
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const HI_LUT: [i8; 16] = [
    0x01, 0x00, 0x02, 0x04, 0x00, 0x08, 0x00, 0x10, // 0..7
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 8..F
];

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn find_non_regular_avx2(data: &[u8], start: usize) -> usize {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let lo_128 = unsafe { _mm_loadu_si128(LO_LUT.as_ptr() as *const __m128i) };
    let hi_128 = unsafe { _mm_loadu_si128(HI_LUT.as_ptr() as *const __m128i) };
    let lo_lut = _mm256_broadcastsi128_si256(lo_128);
    let hi_lut = _mm256_broadcastsi128_si256(hi_128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();

    let ptr = data.as_ptr();
    let len = data.len();
    let mut p = start;
    while p + 32 <= len {
        // SAFETY: `p + 32 <= len`。
        let v = unsafe { _mm256_loadu_si256(ptr.add(p) as *const __m256i) };
        let lo = _mm256_and_si256(v, mask_0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);
        let cls = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_lut, lo),
            _mm256_shuffle_epi8(hi_lut, hi),
        );
        let eq0 = _mm256_cmpeq_epi8(cls, zero);
        let mask = !(_mm256_movemask_epi8(eq0) as u32);
        if mask != 0 {
            return p + mask.trailing_zeros() as usize;
        }
        p += 32;
    }
    find_non_regular_scalar(data, p)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "ssse3")]
unsafe fn find_non_regular_ssse3(data: &[u8], start: usize) -> usize {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let lo_lut = unsafe { _mm_loadu_si128(LO_LUT.as_ptr() as *const __m128i) };
    let hi_lut = unsafe { _mm_loadu_si128(HI_LUT.as_ptr() as *const __m128i) };
    let mask_0f = _mm_set1_epi8(0x0F);
    let zero = _mm_setzero_si128();

    let ptr = data.as_ptr();
    let len = data.len();
    let mut p = start;
    while p + 16 <= len {
        // SAFETY: `p + 16 <= len`。
        let v = unsafe { _mm_loadu_si128(ptr.add(p) as *const __m128i) };
        let lo = _mm_and_si128(v, mask_0f);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f);
        let cls = _mm_and_si128(_mm_shuffle_epi8(lo_lut, lo), _mm_shuffle_epi8(hi_lut, hi));
        let eq0 = _mm_cmpeq_epi8(cls, zero);
        let mask = (!(_mm_movemask_epi8(eq0) as u32)) & 0xFFFF;
        if mask != 0 {
            return p + mask.trailing_zeros() as usize;
        }
        p += 16;
    }
    find_non_regular_scalar(data, p)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn find_lit_special_avx2(data: &[u8], start: usize) -> usize {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let rp = _mm256_set1_epi8(b')' as i8);
    let bs = _mm256_set1_epi8(b'\\' as i8);
    let lp = _mm256_set1_epi8(b'(' as i8);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut p = start;
    while p + 32 <= len {
        // SAFETY: `p + 32 <= len`。
        let v = unsafe { _mm256_loadu_si256(ptr.add(p) as *const __m256i) };
        let m = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, rp), _mm256_cmpeq_epi8(v, bs)),
            _mm256_cmpeq_epi8(v, lp),
        );
        let bits = _mm256_movemask_epi8(m) as u32;
        if bits != 0 {
            return p + bits.trailing_zeros() as usize;
        }
        p += 32;
    }
    while p < len {
        let b = data[p];
        if b == b')' || b == b'\\' || b == b'(' {
            return p;
        }
        p += 1;
    }
    len
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn find_byte_avx2(data: &[u8], start: usize, needle: u8) -> usize {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let tgt = _mm256_set1_epi8(needle as i8);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut p = start;
    while p + 32 <= len {
        // SAFETY: `p + 32 <= len`。
        let v = unsafe { _mm256_loadu_si256(ptr.add(p) as *const __m256i) };
        let bits = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, tgt)) as u32;
        if bits != 0 {
            return p + bits.trailing_zeros() as usize;
        }
        p += 32;
    }
    while p < len && data[p] != needle {
        p += 1;
    }
    p
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn find_eol_avx2(data: &[u8], start: usize) -> usize {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let lf = _mm256_set1_epi8(b'\n' as i8);
    let cr = _mm256_set1_epi8(b'\r' as i8);
    let ptr = data.as_ptr();
    let len = data.len();
    let mut p = start;
    while p + 32 <= len {
        // SAFETY: `p + 32 <= len`。
        let v = unsafe { _mm256_loadu_si256(ptr.add(p) as *const __m256i) };
        let m = _mm256_or_si256(_mm256_cmpeq_epi8(v, lf), _mm256_cmpeq_epi8(v, cr));
        let bits = _mm256_movemask_epi8(m) as u32;
        if bits != 0 {
            return p + bits.trailing_zeros() as usize;
        }
        p += 32;
    }
    while p < len && data[p] != b'\n' && data[p] != b'\r' {
        p += 1;
    }
    p
}

/// PNG Up 滤波器（type 2）：`cur[i] = cur[i].wrapping_add(prev[i])`，AVX2 每次 32 B。
#[inline]
pub(crate) fn png_unfilter_up(cur: &mut [u8], prev: &[u8]) {
    let n = cur.len().min(prev.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if n >= 32 && isa() >= ISA_AVX2 {
        // SAFETY: 已探测 AVX2，`n <= cur.len()` 且 `n <= prev.len()`。
        unsafe {
            png_unfilter_up_avx2(cur, prev, n);
        }
        return;
    }
    for i in 0..n {
        cur[i] = cur[i].wrapping_add(prev[i]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn png_unfilter_up_avx2(cur: &mut [u8], prev: &[u8], n: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let c_ptr = cur.as_mut_ptr();
    let p_ptr = prev.as_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n <= cur.len().min(prev.len())`。
        unsafe {
            let vc = _mm256_loadu_si256(c_ptr.add(i) as *const __m256i);
            let vp = _mm256_loadu_si256(p_ptr.add(i) as *const __m256i);
            _mm256_storeu_si256(c_ptr.add(i) as *mut __m256i, _mm256_add_epi8(vc, vp));
        }
        i += 32;
    }
    while i < n {
        cur[i] = cur[i].wrapping_add(prev[i]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nibble_lut_matches_scalar_for_all_256_bytes() {
        for b in 0..=255u8 {
            let mut buf = vec![b'A'; 65];
            buf[47] = b;
            let got = find_non_regular(&buf, 0);
            let want = find_non_regular_scalar(&buf, 0);
            assert_eq!(got, want, "byte 0x{b:02X}");
        }
    }

    #[test]
    fn png_up_avx2_matches_scalar() {
        let prev: Vec<u8> = (0..137).map(|i| (i * 7) as u8).collect();
        let mut a: Vec<u8> = (0..137).map(|i| (i * 13 + 3) as u8).collect();
        let mut b = a.clone();
        png_unfilter_up(&mut a, &prev);
        for i in 0..b.len() {
            b[i] = b[i].wrapping_add(prev[i]);
        }
        assert_eq!(a, b);
    }
}
