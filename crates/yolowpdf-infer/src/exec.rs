//! 执行器：模型的前向写成对 [`Exec`] 泛型，同一份代码既能在 CPU 上算，也能在显存里连续算、拼批算。
//!
//! 为什么不只靠 [`crate::ops`] 分流（见 [`crate::backend`]）：`Tensor.data` 是公开的 `Vec<f32>`，
//! 模型可以随时直接读写，所以经过 `ops` 的每个结果都必须回到内存，每层来回拷一次；而且 `[C, H, W]` 的
//! 接口也表达不了“一批”。[`Exec::T`] 是不透明的句柄，张量可以留在显存，批次维度也藏在句柄里，
//! 模型代码看到的仍是单个样本的形状。
//!
//! [`Cpu`] 单态化之后就是原来对 `ops` 的直接调用，没有额外开销。

use crate::{Activation, Conv2d, ConvTranspose2d, LayerNorm, Linear, Tensor, ops};

/// 模型前向要用的全部算子，语义同 [`crate::ops`] 和 `nn` 里的同名层。
/// 形状都指单个样本：图像特征 `[C, H, W]`，序列 `[T, C]`。
pub trait Exec {
    /// 张量句柄。
    type T;

    /// 单个样本的形状。
    fn shape(&self, x: &Self::T) -> Vec<usize>;
    fn conv(&self, l: &Conv2d, x: &Self::T) -> Self::T;
    fn conv_transpose(&self, l: &ConvTranspose2d, x: &Self::T) -> Self::T;
    fn act(&self, a: Activation, x: &mut Self::T);
    fn add(&self, a: &Self::T, b: &Self::T) -> Self::T;
    fn add_assign(&self, a: &mut Self::T, b: &Self::T);
    /// 把常量数组（如位置编码 `pos_embed`）逐元素加到 `x` 上；GPU 端按指针缓存。
    fn add_const(&self, x: &mut Self::T, c: &[f32]);
    fn pad_right_bottom(&self, x: &Self::T, right: usize, bottom: usize) -> Self::T;
    fn max_pool2d(
        &self,
        x: &Self::T,
        k: (usize, usize),
        stride: (usize, usize),
        ceil_mode: bool,
    ) -> Self::T;
    fn avg_pool2d(&self, x: &Self::T, k: (usize, usize)) -> Self::T;
    /// 每个通道的全局平均，结果 `[C, 1, 1]`。
    fn global_avg(&self, x: &Self::T) -> Self::T;
    /// `s` 是 `[C, 1, 1]`，逐通道乘到 `x` 上。
    fn scale_channels(&self, x: &mut Self::T, s: &Self::T);
    /// 颈部 SE 的门：`v ← 1 + clamp(0.2·v + 0.5, 0, 1)`。
    fn se_gate(&self, s: &mut Self::T);
    fn concat(&self, xs: &[&Self::T]) -> Self::T;
    /// 最近邻插值到 `oh × ow`。
    fn upsample(&self, x: &Self::T, oh: usize, ow: usize) -> Self::T;
    /// 双线性插值到 `oh × ow`（`align_corners=False`）。
    fn resize_bilinear(&self, x: &Self::T, oh: usize, ow: usize) -> Self::T;
    fn chw_to_seq(&self, x: &Self::T) -> Self::T;
    fn seq_to_chw(&self, x: &Self::T, h: usize, w: usize) -> Self::T;
    fn linear(&self, l: &Linear, x: &Self::T) -> Self::T;
    fn layer_norm(&self, l: &LayerNorm, x: &Self::T) -> Self::T;
    /// 多头自注意力的中段：输入线性层出来的 `[T, 3C]`（列 = s·C + h·hd + d，s 为 0 = q、1 = k、2 = v），
    /// 返回拼回的 `[T, C]`，分数按 `head_dim^−0.5` 缩放。
    fn attention(&self, qkv: &Self::T, heads: usize) -> Self::T;
    /// 独立 Q/K/V 多头缩放点积注意力：`q, k, v` 为 `[T, C]`，返回 `[T, C]`。
    fn attention_qkv(&self, q: &Self::T, k: &Self::T, v: &Self::T, heads: usize) -> Self::T;
    /// SAM 窗口切分：`[h·w, c]` → `([ph·pw, c], ph, pw)`。
    fn sam_window_partition(
        &self,
        x: &Self::T,
        h: usize,
        w: usize,
        win: usize,
    ) -> (Self::T, usize, usize);
    /// SAM 窗口还原：`[ph·pw, c]` → `[h·w, c]`。
    fn sam_window_unpartition(
        &self,
        x: &Self::T,
        ph: usize,
        pw: usize,
        h: usize,
        w: usize,
        win: usize,
    ) -> Self::T;
    /// SAM 分解 2D 相对位置自注意力：`qkv` 为 `[G·sh·sw, 3C]`，`rel_h` `[sh·sh·hd]`，`rel_w` `[sw·sw·hd]`。
    #[allow(clippy::too_many_arguments)]
    fn sam_attention(
        &self,
        qkv: &Self::T,
        heads: usize,
        side_h: usize,
        side_w: usize,
        rel_h: &[f32],
        rel_w: &[f32],
    ) -> Self::T;
    /// CTC 摘要：每个样本一个列表，每步一个（最大类下标，softmax 的最大概率）。
    fn ctc_digest(&self, logits: &Self::T) -> Vec<Vec<(u32, f32)>>;
}

/// [协议] 注意力分数的缩放 `head_dim^−0.5`（Transformer 的 scaled dot-product）。
pub fn attention_scale(head_dim: usize) -> f32 {
    (head_dim as f32).powf(-0.5)
}

/// CPU 执行器。
#[derive(Debug, Clone, Copy, Default)]
pub struct Cpu;

impl Exec for Cpu {
    type T = Tensor;

    fn shape(&self, x: &Tensor) -> Vec<usize> {
        x.shape.clone()
    }

    fn conv(&self, l: &Conv2d, x: &Tensor) -> Tensor {
        l.forward(x)
    }

    fn conv_transpose(&self, l: &ConvTranspose2d, x: &Tensor) -> Tensor {
        l.forward(x)
    }

    fn act(&self, a: Activation, x: &mut Tensor) {
        a.apply_all(x);
    }

    fn add(&self, a: &Tensor, b: &Tensor) -> Tensor {
        ops::add(a, b)
    }

    fn add_assign(&self, a: &mut Tensor, b: &Tensor) {
        ops::add_assign(a, b);
    }

    fn add_const(&self, x: &mut Tensor, c: &[f32]) {
        assert_eq!(x.data.len(), c.len(), "常量加的长度不符");
        crate::hw::add_assign_slice(&mut x.data, c);
    }

    fn pad_right_bottom(&self, x: &Tensor, right: usize, bottom: usize) -> Tensor {
        ops::pad_right_bottom(x, right, bottom)
    }

    fn max_pool2d(
        &self,
        x: &Tensor,
        k: (usize, usize),
        stride: (usize, usize),
        ceil_mode: bool,
    ) -> Tensor {
        ops::max_pool2d(x, k, stride, ceil_mode)
    }

    fn avg_pool2d(&self, x: &Tensor, k: (usize, usize)) -> Tensor {
        ops::avg_pool2d(x, k)
    }

    fn global_avg(&self, x: &Tensor) -> Tensor {
        Tensor::new(vec![x.shape[0], 1, 1], ops::global_avg_pool(x))
    }

    fn scale_channels(&self, x: &mut Tensor, s: &Tensor) {
        ops::scale_channels(x, &s.data);
    }

    fn se_gate(&self, s: &mut Tensor) {
        for v in &mut s.data {
            *v = se_gate(*v);
        }
    }

    fn concat(&self, xs: &[&Tensor]) -> Tensor {
        ops::concat_channels(xs)
    }

    fn upsample(&self, x: &Tensor, oh: usize, ow: usize) -> Tensor {
        ops::interpolate_nearest(x, oh, ow)
    }

    fn resize_bilinear(&self, x: &Tensor, oh: usize, ow: usize) -> Tensor {
        let (c, h, w) = x.chw();
        if (h, w) == (oh, ow) {
            return x.clone();
        }
        let taps = |input: usize, output: usize| -> Vec<(usize, usize, f32)> {
            let scale = input as f32 / output as f32;
            (0..output)
                .map(|o| {
                    let src = ((o as f32 + 0.5) * scale - 0.5).max(0.0);
                    let i0 = (src as usize).min(input - 1);
                    (i0, (i0 + 1).min(input - 1), src - i0 as f32)
                })
                .collect()
        };
        let tx = taps(w, ow);
        let ty = taps(h, oh);
        let mut out = Vec::with_capacity(c * oh * ow);
        for plane in x.data.chunks_exact(h * w) {
            for &(y0, y1, ly) in &ty {
                let (r0, r1) = (&plane[y0 * w..(y0 + 1) * w], &plane[y1 * w..(y1 + 1) * w]);
                out.extend(tx.iter().map(|&(x0, x1, lx)| {
                    let top = r0[x0] * (1.0 - lx) + r0[x1] * lx;
                    let bottom = r1[x0] * (1.0 - lx) + r1[x1] * lx;
                    top * (1.0 - ly) + bottom * ly
                }));
            }
        }
        Tensor::new(vec![c, oh, ow], out)
    }

    fn chw_to_seq(&self, x: &Tensor) -> Tensor {
        ops::chw_to_seq(x)
    }

    fn seq_to_chw(&self, x: &Tensor, h: usize, w: usize) -> Tensor {
        ops::seq_to_chw(x, h, w)
    }

    fn linear(&self, l: &Linear, x: &Tensor) -> Tensor {
        l.forward(x)
    }

    fn layer_norm(&self, l: &LayerNorm, x: &Tensor) -> Tensor {
        l.forward(x)
    }

    fn attention(&self, qkv: &Tensor, heads: usize) -> Tensor {
        let (t, c3) = qkv.tc();
        let c = c3 / 3;
        let hd = c / heads;
        let scale = attention_scale(hd);
        let mut out = vec![0f32; t * c];
        let take = |s: usize, h: usize| {
            let mut d = Vec::with_capacity(t * hd);
            for row in qkv.data.chunks(3 * c) {
                let at = s * c + h * hd;
                d.extend_from_slice(&row[at..at + hd]);
            }
            Tensor::new(vec![t, hd], d)
        };
        for h in 0..heads {
            let q = take(0, h);
            let kt = ops::transpose(&take(1, h));
            let v = take(2, h);
            let mut a = ops::matmul(&q, &kt);
            crate::hw::scale_slice(&mut a.data, scale);
            ops::softmax_rows(&mut a);
            let o = ops::matmul(&a, &v);
            for (i, row) in o.data.chunks(hd).enumerate() {
                out[i * c + h * hd..i * c + (h + 1) * hd].copy_from_slice(row);
            }
        }
        Tensor::new(vec![t, c], out)
    }

    fn attention_qkv(&self, q: &Tensor, k: &Tensor, v: &Tensor, heads: usize) -> Tensor {
        let (t, c) = q.tc();
        let d = c / heads;
        let scale = (d as f32).sqrt().recip();
        let mut out = vec![0f32; t * c];
        let cols = |x: &Tensor, at: usize| -> Tensor {
            let mut data = Vec::with_capacity(t * d);
            for row in x.data.chunks_exact(c) {
                data.extend_from_slice(&row[at..at + d]);
            }
            Tensor::new(vec![t, d], data)
        };
        for h in 0..heads {
            let at = h * d;
            let kt = ops::transpose(&cols(k, at));
            let mut s = ops::matmul(&cols(q, at), &kt);
            crate::hw::scale_slice(&mut s.data, scale);
            ops::softmax_rows(&mut s);
            let o = ops::matmul(&s, &cols(v, at));
            for (dst, src) in out.chunks_exact_mut(c).zip(o.data.chunks_exact(d)) {
                dst[at..at + d].copy_from_slice(src);
            }
        }
        Tensor::new(vec![t, c], out)
    }

    fn sam_window_partition(
        &self,
        x: &Tensor,
        h: usize,
        w: usize,
        win: usize,
    ) -> (Tensor, usize, usize) {
        let (_, c) = x.tc();
        let (ph, pw) = (h.next_multiple_of(win), w.next_multiple_of(win));
        let (nh, nw) = (ph / win, pw / win);
        let mut out = vec![0f32; ph * pw * c];
        for wy in 0..nh {
            for wx in 0..nw {
                let base = (wy * nw + wx) * win * win;
                for iy in 0..win {
                    let y = wy * win + iy;
                    if y >= h {
                        break;
                    }
                    for ix in 0..win {
                        let xx = wx * win + ix;
                        if xx >= w {
                            break;
                        }
                        let src = (y * w + xx) * c;
                        let dst = (base + iy * win + ix) * c;
                        out[dst..dst + c].copy_from_slice(&x.data[src..src + c]);
                    }
                }
            }
        }
        (Tensor::new(vec![ph * pw, c], out), ph, pw)
    }

    fn sam_window_unpartition(
        &self,
        x: &Tensor,
        _ph: usize,
        pw: usize,
        h: usize,
        w: usize,
        win: usize,
    ) -> Tensor {
        let (_, c) = x.tc();
        let nw = pw / win;
        let mut out = vec![0f32; h * w * c];
        for y in 0..h {
            let (wy, iy) = (y / win, y % win);
            for xx in 0..w {
                let (wx, ix) = (xx / win, xx % win);
                let src = ((wy * nw + wx) * win * win + iy * win + ix) * c;
                let dst = (y * w + xx) * c;
                out[dst..dst + c].copy_from_slice(&x.data[src..src + c]);
            }
        }
        Tensor::new(vec![h * w, c], out)
    }

    fn sam_attention(
        &self,
        qkv: &Tensor,
        heads: usize,
        side_h: usize,
        side_w: usize,
        rel_h: &[f32],
        rel_w: &[f32],
    ) -> Tensor {
        let (n, c3) = qkv.tc();
        let c = c3 / 3;
        let t = side_h * side_w;
        let groups = n / t;
        let hd = c / heads;
        let scale = (hd as f32).powf(-0.5);
        let mut out = vec![0f32; n * c];
        let run_head = |g: usize, h: usize, parallel: bool| -> Vec<f32> {
            let take = |part: usize| -> Vec<f32> {
                let mut d = Vec::with_capacity(t * hd);
                let per = 3 * c;
                for row in qkv.data[g * t * per..(g + 1) * t * per].chunks_exact(per) {
                    let at = part * c + h * hd;
                    d.extend_from_slice(&row[at..at + hd]);
                }
                d
            };
            let q = take(0);
            let mut qs_data = q.clone();
            crate::hw::scale_slice(&mut qs_data, scale);
            let qs = Tensor::new(vec![t, hd], qs_data);
            let kt = ops::transpose(&Tensor::new(vec![t, hd], take(1)));
            let v = Tensor::new(vec![t, hd], take(2));
            let mut a = ops::matmul(&qs, &kt);
            let row_fn = |i: usize, row: &mut [f32]| {
                let qi = &q[i * hd..(i + 1) * hd];
                let (y, x) = (i / side_w, i % side_w);
                let rh: Vec<f32> = (0..side_h)
                    .map(|kh| crate::hw::dot_f32(qi, &rel_h[(y * side_h + kh) * hd..][..hd]))
                    .collect();
                let rw: Vec<f32> = (0..side_w)
                    .map(|kw| crate::hw::dot_f32(qi, &rel_w[(x * side_w + kw) * hd..][..hd]))
                    .collect();
                for (kh, seg) in row.chunks_exact_mut(side_w).enumerate() {
                    let rhk = rh[kh];
                    for (v, &r) in seg.iter_mut().zip(&rw) {
                        *v += rhk + r;
                    }
                }
                crate::hw::softmax_row(row);
            };
            if parallel {
                crate::par::parallel_chunks_mut(&mut a.data, t, row_fn);
            } else {
                for (i, row) in a.data.chunks_exact_mut(t).enumerate() {
                    row_fn(i, row);
                }
            }
            ops::matmul(&a, &v).data
        };
        if groups > 1 {
            let total = groups * heads;
            let mut results: Vec<Vec<f32>> = vec![Vec::new(); total];
            let ptr = results.as_mut_ptr() as usize;
            crate::par::parallel_for(total, |idx| {
                let res = run_head(idx / heads, idx % heads, false);
                // SAFETY: 每个 `idx` 唯一对应 `results[idx]`，且在并行块结束前 `results` 不移动。
                unsafe { *(ptr as *mut Vec<f32>).add(idx) = res };
            });
            for (idx, o) in results.iter().enumerate() {
                let (g, h) = (idx / heads, idx % heads);
                for (i, row) in o.chunks_exact(hd).enumerate() {
                    let at = (g * t + i) * c + h * hd;
                    out[at..at + hd].copy_from_slice(row);
                }
            }
        } else {
            for h in 0..heads {
                let o = run_head(0, h, true);
                for (i, row) in o.chunks_exact(hd).enumerate() {
                    let at = i * c + h * hd;
                    out[at..at + hd].copy_from_slice(row);
                }
            }
        }
        Tensor::new(vec![n, c], out)
    }

    fn ctc_digest(&self, logits: &Tensor) -> Vec<Vec<(u32, f32)>> {
        let (_, n) = logits.tc();
        vec![
            logits
                .data
                .chunks(n)
                .map(|row| {
                    let (mut arg, mut m) = (0u32, f32::NEG_INFINITY);
                    for (i, &v) in row.iter().enumerate() {
                        if v > m {
                            (arg, m) = (i as u32, v);
                        }
                    }
                    // softmax 的最大概率 = 1 / Σ exp(xᵢ − max)，取最大的类不用整行归一化
                    let z: f32 = row.iter().map(|&v| (v - m).exp()).sum();
                    (arg, 1.0 / z)
                })
                .collect(),
        ]
    }
}

/// 颈部 SE 的门，一个值。
#[inline]
pub fn se_gate(v: f32) -> f32 {
    // [协议] 颈部 SE 用 Paddle 式硬 sigmoid：clamp(0.2·x + 0.5, 0, 1)（不是 PyTorch 的 x/6 + 1/2）；
    // 以 h + se(h) 的形式出现，等价于逐通道乘 1 + s
    1.0 + (0.2 * v + 0.5).clamp(0.0, 1.0)
}
