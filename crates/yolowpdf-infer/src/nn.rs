//! 带权重的层（语义同 `torch.nn` 的同名模块），从 [`Weights`] 按前缀取参数。

use crate::{RawTensor, Tensor, Weights, backend, hw, ops, par};

/// 激活函数（语义同 transformers 的 `ACT2FN` 与 `torch.nn` 的同名模块）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Identity,
    Relu,
    /// x · σ(x)
    Silu,
    /// 精确的 GELU：x · Φ(x) = x/2 · (1 + erf(x/√2))（`nn.GELU()` 的缺省）
    Gelu,
    /// `nn.Hardsigmoid`：relu6(x + 3) / 6
    HardSigmoid,
    Sigmoid,
}

impl Activation {
    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Activation::Identity => x,
            Activation::Relu => x.max(0.0),
            Activation::Silu => crate::fastmath::silu(x),
            Activation::Gelu => crate::fastmath::gelu(x),
            Activation::HardSigmoid => ((x + 3.0) / 6.0).clamp(0.0, 1.0),
            Activation::Sigmoid => crate::fastmath::sigmoid(x),
        }
    }

    /// 对每个元素做 [`apply`](Self::apply)（AVX2+FMA 向量化 + 持久线程池）。
    pub fn apply_all(self, t: &mut Tensor) {
        if self == Activation::Identity {
            return;
        }
        if backend::current().is_some_and(|b| b.activate(&mut t.data, self)) {
            return;
        }
        let cost = match self {
            Activation::Silu | Activation::Gelu | Activation::Sigmoid => 32,
            _ => 2,
        };
        let n = t.data.len();
        let threads = par::threads_for(n * cost, usize::MAX);
        par::for_chunks_mut(&mut t.data, n.div_ceil(threads), threads, |_, s| {
            hw::activate_slice(s, self);
        });
    }
}

/// 误差函数。Abramowitz & Stegun《Handbook of Mathematical Functions》式 7.1.26，
/// 绝对误差不超过 1.5 × 10⁻⁷，低于 f32 的分辨率。
pub fn erf(x: f32) -> f32 {
    const P: f64 = 0.327_591_1;
    const A: [f64; 5] = [
        0.254_829_592,
        -0.284_496_736,
        1.421_413_741,
        -1.453_152_027,
        1.061_405_429,
    ];
    let s = x.signum() as f64;
    let x = (x as f64).abs();
    let t = 1.0 / (1.0 + P * x);
    let poly = t * (A[0] + t * (A[1] + t * (A[2] + t * (A[3] + t * A[4]))));
    (s * (1.0 - poly * (-x * x).exp())) as f32
}

/// 二维卷积层（`nn.Conv2d`）。
#[derive(Debug, Clone)]
pub struct Conv2d {
    pub weight: Tensor,
    pub bias: Option<Vec<f32>>,
    pub stride: (usize, usize),
    pub pad: (usize, usize),
    pub dilation: (usize, usize),
    pub groups: usize,
}

impl Conv2d {
    /// 读 `{prefix}.weight` 和（有的话）`{prefix}.bias`。
    pub fn load(
        w: &Weights,
        prefix: &str,
        stride: (usize, usize),
        pad: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
    ) -> Result<Conv2d, String> {
        Ok(Conv2d {
            weight: w.get(&format!("{prefix}.weight"))?,
            bias: w.opt(&format!("{prefix}.bias")).map(|t| t.data),
            stride,
            pad,
            dilation,
            groups,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        ops::conv2d(
            x,
            &self.weight,
            self.bias.as_deref(),
            self.stride,
            self.pad,
            self.dilation,
            self.groups,
        )
    }

    /// 把其后的批归一化并进卷积的权重和偏置（推理时 BN 是逐通道的仿射变换）。
    pub fn fold(&mut self, bn: &BatchNorm) {
        let o = self.weight.shape[0];
        let per = self.weight.data.len() / o;
        let mut bias = self.bias.take().unwrap_or_else(|| vec![0.0; o]);
        for (oc, (w, b)) in self.weight.data.chunks_mut(per).zip(&mut bias).enumerate() {
            for v in w {
                *v *= bn.scale[oc];
            }
            *b = *b * bn.scale[oc] + bn.shift[oc];
        }
        self.bias = Some(bias);
    }
}

/// 转置卷积层（`nn.ConvTranspose2d`，groups = 1）。
#[derive(Debug, Clone)]
pub struct ConvTranspose2d {
    pub weight: Tensor,
    pub bias: Option<Vec<f32>>,
    pub stride: (usize, usize),
    pub pad: (usize, usize),
}

impl ConvTranspose2d {
    pub fn load(
        w: &Weights,
        prefix: &str,
        stride: (usize, usize),
        pad: (usize, usize),
    ) -> Result<Self, String> {
        Ok(ConvTranspose2d {
            weight: w.get(&format!("{prefix}.weight"))?,
            bias: w.opt(&format!("{prefix}.bias")).map(|t| t.data),
            stride,
            pad,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        ops::conv_transpose2d(x, &self.weight, self.bias.as_deref(), self.stride, self.pad)
    }

    /// 并进其后的批归一化（转置卷积的输出通道是权重的第 1 维）。
    pub fn fold(&mut self, bn: &BatchNorm) {
        let (c, o) = (self.weight.shape[0], self.weight.shape[1]);
        let per = self.weight.data.len() / (c * o);
        for ic in 0..c {
            for oc in 0..o {
                let at = (ic * o + oc) * per;
                for v in &mut self.weight.data[at..at + per] {
                    *v *= bn.scale[oc];
                }
            }
        }
        let mut bias = self.bias.take().unwrap_or_else(|| vec![0.0; o]);
        for (b, (s, t)) in bias.iter_mut().zip(bn.scale.iter().zip(&bn.shift)) {
            *b = *b * s + t;
        }
        self.bias = Some(bias);
    }
}

/// 推理时的批归一化（`nn.BatchNorm2d` 的 eval 模式），化成逐通道 y = scale·x + shift。
#[derive(Debug, Clone)]
pub struct BatchNorm {
    pub scale: Vec<f32>,
    pub shift: Vec<f32>,
}

/// [协议] `nn.BatchNorm2d` 的缺省 eps
pub const BN_EPS: f32 = 1e-5;

impl BatchNorm {
    /// 读 `{prefix}.weight/bias/running_mean/running_var`。
    pub fn load(w: &Weights, prefix: &str, eps: f32) -> Result<BatchNorm, String> {
        let g = w.get(&format!("{prefix}.weight"))?.data;
        let b = w.get(&format!("{prefix}.bias"))?.data;
        let m = w.get(&format!("{prefix}.running_mean"))?.data;
        let v = w.get(&format!("{prefix}.running_var"))?.data;
        let scale: Vec<f32> = g
            .iter()
            .zip(&v)
            .map(|(g, v)| g / (v + eps).sqrt())
            .collect();
        let shift = b
            .iter()
            .zip(&m)
            .zip(&scale)
            .map(|((b, m), s)| b - m * s)
            .collect();
        Ok(BatchNorm { scale, shift })
    }

    pub fn forward(&self, x: &mut Tensor) {
        let (c, h, w) = x.chw();
        for ch in 0..c {
            for v in &mut x.data[ch * h * w..(ch + 1) * h * w] {
                *v = *v * self.scale[ch] + self.shift[ch];
            }
        }
    }
}

/// 全连接层（`nn.Linear`），作用在 `[T, in]` 上。
///
/// 权重保持 PyTorch 原生 `[out, in]` 行主序及原生精度（BF16 权重直接存 `Vec<u16>`，
/// 内存/显存与访存带宽减半，零转置峰值开销，并在 CPU/GPU 上直走小 M GEMV 与大 M BLIS/Tiled GEMM）。
#[derive(Debug, Clone)]
pub struct Linear {
    /// `[out, in]` 原生权重（BF16 或 F32）。
    pub weight: RawTensor,
    pub bias: Option<Vec<f32>>,
}

impl Linear {
    pub fn load(w: &Weights, prefix: &str) -> Result<Linear, String> {
        let weight = w.load_raw(&format!("{prefix}.weight"))?;
        if weight.shape.len() != 2 {
            return Err(format!(
                "{prefix}.weight has shape {:?}, expected 2D [out, in]",
                weight.shape
            ));
        }
        Ok(Linear {
            weight,
            bias: w.opt(&format!("{prefix}.bias")).map(|t| t.data),
        })
    }

    /// 从内存 F32 `[out, in]` 构造（测试及 1×1 卷积转换用）。
    pub fn from_f32(weight_out_in: Tensor, bias: Option<Vec<f32>>) -> Linear {
        assert_eq!(
            weight_out_in.shape.len(),
            2,
            "Linear 权重须为二维 [out, in]"
        );
        Linear {
            weight: RawTensor::from_f32(weight_out_in.shape, weight_out_in.data),
            bias,
        }
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        self.weight.shape[0]
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        self.weight.shape[1]
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        ops::linear_nt(x, &self.weight, self.bias.as_deref())
    }
}

/// 层归一化（`nn.LayerNorm`），作用在 `[T, C]` 的最后一维。
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub eps: f32,
}

impl LayerNorm {
    pub fn load(w: &Weights, prefix: &str, eps: f32) -> Result<LayerNorm, String> {
        Ok(LayerNorm {
            weight: w.get(&format!("{prefix}.weight"))?.data,
            bias: w.get(&format!("{prefix}.bias"))?.data,
            eps,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let (t, c) = x.tc();
        let mut out = vec![0f32; t * c];
        let threads = par::threads_for(t * c * 16, t);
        par::for_chunks_mut(&mut out, c, threads, |r, dst| {
            let src = &x.data[r * c..(r + 1) * c];
            hw::layer_norm_row(src, dst, &self.weight, &self.bias, self.eps);
        });
        Tensor::new(x.shape.clone(), out)
    }
}
