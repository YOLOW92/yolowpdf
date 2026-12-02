//! 反量化与 8×8 反 DCT。定义见 ITU-T T.81 §A.3.3：
//! s(y,x) = 1/4 · Σu Σv C(u) C(v) S(v,u) cos((2x+1)uπ/16) cos((2y+1)vπ/16)，C(0) = 1/√2，其余为 1；
//! 结果加电平偏移 128（8 位样本，§A.3.1）后取整、截到 0–255。
//!
//! 用 Arai–Agui–Nakajima 的快速算法（Y. Arai, T. Agui, M. Nakajima, "A Fast DCT-SQ Scheme for
//! Images", Trans. IEICE E71(11), 1988；Pennebaker & Mitchell《JPEG Still Image Data Compression
//! Standard》§4.3.5 的蝶形图）：一维 8 点只要 5 次乘法，其余的缩放并进反量化表。

use super::marker::{BLOCK, COEFS};

/// 反量化表并上 AAN 的缩放：q'(u,v) = q(u,v) · a(u) · a(v) / 8，a(0) = 1，a(k) = √2·cos(kπ/16)。
pub(super) struct Idct {
    scaled: [f32; COEFS],
}

impl Idct {
    pub(super) fn new(quant: &[u16; COEFS]) -> Idct {
        let a = |k: usize| {
            if k == 0 {
                1.0
            } else {
                // [协议] T.81 §A.3.3 的余弦 kπ/16，乘 √2 是 AAN 的归一化
                (std::f64::consts::SQRT_2 * (k as f64 * std::f64::consts::PI / 16.0).cos()) as f32
            }
        };
        let mut scaled = [0f32; COEFS];
        for v in 0..BLOCK {
            for u in 0..BLOCK {
                // [推导] 两遍一维变换合起来多出因子 8，除掉
                scaled[v * BLOCK + u] = f32::from(quant[v * BLOCK + u]) * a(u) * a(v) / 8.0;
            }
        }
        Idct { scaled }
    }

    /// 反量化一块系数（自然顺序）并做 IDCT，写进 `out`（行距 `stride`）的 8×8 区域。
    pub(super) fn block(&self, coefs: &[i16], out: &mut [u8], stride: usize) {
        if coefs[1..].iter().all(|&c| c == 0) {
            // 只有 DC：整块同一个值 F(0,0)·C(0)²/4 = F(0,0)/8，正好是缩放表里的 q'(0,0)
            let v = level(f32::from(coefs[0]) * self.scaled[0]);
            for y in 0..BLOCK {
                out[y * stride..y * stride + BLOCK].fill(v);
            }
            return;
        }
        crate::hw::jpeg::idct_8x8(coefs, &self.scaled, out, stride);
    }
}

/// [协议] 8 位样本的电平偏移 128（T.81 §A.3.1），截到 0–255
#[inline(always)]
fn level(s: f32) -> u8 {
    // [协议] 加电平偏移 128，截到 8 位样本范围 0–255（T.81 §A.3.1）
    (s + 128.0).round().clamp(0.0, 255.0) as u8
}
