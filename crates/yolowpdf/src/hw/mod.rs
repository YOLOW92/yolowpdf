//! 硬件自适应底层加速内核：运行时无锁 `AtomicU8` ISA 分发（AVX2 / SSSE3 / SSE2 / NEON / 标量）。
//!
//! - [`inflate`]: 自研 RFC 1951 Inflate（Fabian Giesen Variant-4 64-bit 位缓冲 + 11-bit 自适应规范哈夫曼 + 16B wildcopy + PDF 容错/前缀早停）；
//! - [`scan`]: Langdale & Lemire (VLDB 2019) 两段 4-bit `vpshufb` SIMD PDF 词法扫描与 PNG 预测器反滤波；
//! - [`jpeg`]: AVX2 8-wide 8×8 AAN IDCT + 寄存器内 8×8 转置 + 向量化截断打包。

pub(crate) mod inflate;
pub(crate) mod jpeg;
pub(crate) mod scan;

use std::sync::atomic::{AtomicU8, Ordering};

pub(crate) const ISA_SCALAR: u8 = 0;
pub(crate) const ISA_SSE2: u8 = 1;
pub(crate) const ISA_SSSE3: u8 = 2;
pub(crate) const ISA_AVX2: u8 = 3;
#[cfg(target_arch = "aarch64")]
pub(crate) const ISA_NEON: u8 = 4;

const ISA_UNINIT: u8 = 0xFF;
static CACHED_ISA: AtomicU8 = AtomicU8::new(ISA_UNINIT);

#[inline(always)]
pub(crate) fn isa() -> u8 {
    let v = CACHED_ISA.load(Ordering::Relaxed);
    if v != ISA_UNINIT {
        return v;
    }
    detect_isa()
}

#[cold]
fn detect_isa() -> u8 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let detected = {
        if std::is_x86_feature_detected!("avx2") {
            ISA_AVX2
        } else if std::is_x86_feature_detected!("ssse3") {
            ISA_SSSE3
        } else if std::is_x86_feature_detected!("sse2") {
            ISA_SSE2
        } else {
            ISA_SCALAR
        }
    };
    #[cfg(target_arch = "aarch64")]
    let detected = {
        if std::arch::is_aarch64_feature_detected!("neon") {
            ISA_NEON
        } else {
            ISA_SCALAR
        }
    };
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    let detected = ISA_SCALAR;
    CACHED_ISA.store(detected, Ordering::Relaxed);
    detected
}
