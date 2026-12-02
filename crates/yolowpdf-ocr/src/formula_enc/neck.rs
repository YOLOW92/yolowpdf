//! ViT 之后的两段：
//!
//! - 颈部（`PPFormulaNetVisionNeck`，SAM 的 neck）：1×1 卷积 768→256（无偏置）→ 通道 LayerNorm →
//!   3×3 卷积 256→256（补 1，无偏置）→ 通道 LayerNorm；输出 `[256, 48, 48]`。
//! - 投影（`PPFormulaNetMultiModalProjector`）：3×3 步长 2 卷积 256→512 → 3×3 步长 2 卷积 512→1024
//!   （都补 1、无偏置、中间无激活）→ 展平成 `[144, 1024]` → Linear 1024→1024 → Linear 1024→512
//!   （中间无激活）。
//!
//! 通道 LayerNorm（`data_format="channels_first"`）就是对每个位置的 C 个通道做 LayerNorm，
//! 在 `[H·W, C]` 的序列上直接用普通 LayerNorm。

use yolowpdf_infer::exec::{Cpu, Exec};
use yolowpdf_infer::{Conv2d, LayerNorm, Linear, RawTensor, Tensor, Weights};

/// [协议] `PPFormulaNetLayerNorm` 的缺省 eps（颈部没有另给）
const NECK_EPS: f32 = 1e-6;

/// 颈部。
pub(crate) struct Neck {
    /// 1×1 卷积当作无偏置的全连接
    conv1: Linear,
    ln1: LayerNorm,
    conv2: Conv2d,
    ln2: LayerNorm,
}

impl Neck {
    pub(crate) fn load(w: &Weights, p: &str) -> Result<Neck, String> {
        let k = w.load_raw(&format!("{p}.conv1.weight"))?;
        // [协议] 卷积权重是 [O, C, kh, kw] 四维，1×1 卷积等价于 [O, C] 无偏置全连接（原生保留 BF16）
        if k.shape.len() != 4 || k.shape[2] != 1 || k.shape[3] != 1 {
            return Err(format!("{p}.conv1 is not a 1x1 convolution: {:?}", k.shape));
        }
        Ok(Neck {
            conv1: Linear {
                weight: RawTensor {
                    shape: vec![k.shape[0], k.shape[1]],
                    data: k.data,
                },
                bias: None,
            },
            ln1: LayerNorm::load(w, &format!("{p}.layer_norm1"), NECK_EPS)?,
            // [协议] kernel 3、padding 1、stride 1
            conv2: Conv2d::load(w, &format!("{p}.conv2"), (1, 1), (1, 1), (1, 1), 1)?,
            ln2: LayerNorm::load(w, &format!("{p}.layer_norm2"), NECK_EPS)?,
        })
    }

    /// `[grid_h·grid_w, C]` → `[out_c, grid_h, grid_w]`。
    pub(crate) fn forward(&self, x: &Tensor, grid_h: usize, grid_w: usize) -> Tensor {
        self.forward_on(&Cpu, x, grid_h, grid_w)
    }

    pub(crate) fn forward_on<E: Exec>(
        &self,
        e: &E,
        x: &E::T,
        grid_h: usize,
        grid_w: usize,
    ) -> E::T {
        let s = e.layer_norm(&self.ln1, &e.linear(&self.conv1, x));
        let y = e.conv(&self.conv2, &e.seq_to_chw(&s, grid_h, grid_w));
        let s = e.layer_norm(&self.ln2, &e.chw_to_seq(&y));
        e.seq_to_chw(&s, grid_h, grid_w)
    }
}

/// 投影到解码器的维度。
pub(crate) struct Projector {
    conv1: Conv2d,
    conv2: Conv2d,
    lin1: Linear,
    lin2: Linear,
}

impl Projector {
    pub(crate) fn load(w: &Weights, p: &str, conv2_stride: usize) -> Result<Projector, String> {
        // [协议] conv1 步长 2、padding 1；conv2 步长由 `post_conv2_stride` 定（上游为 2，v2 为 1）
        Ok(Projector {
            conv1: Conv2d::load(w, &format!("{p}.conv1"), (2, 2), (1, 1), (1, 1), 1)?,
            conv2: Conv2d::load(
                w,
                &format!("{p}.conv2"),
                (conv2_stride, conv2_stride),
                (1, 1),
                (1, 1),
                1,
            )?,
            lin1: Linear::load(w, &format!("{p}.linear_1"))?,
            lin2: Linear::load(w, &format!("{p}.linear_2"))?,
        })
    }

    /// `[256, H, W]` → `[(H/4)·(W/4), 512]`（行优先展平）。
    pub(crate) fn forward(&self, x: &Tensor) -> Tensor {
        self.forward_on(&Cpu, x)
    }

    pub(crate) fn forward_on<E: Exec>(&self, e: &E, x: &E::T) -> E::T {
        let y = e.conv(&self.conv2, &e.conv(&self.conv1, x));
        let s = e.chw_to_seq(&y);
        e.linear(&self.lin2, &e.linear(&self.lin1, &s))
    }
}
