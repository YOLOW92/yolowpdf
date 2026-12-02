//! SAM 式多头自注意力，带分解的相对位置编码（MViTv2），照参考实现的
//! `PPFormulaNetVisionAttention`：
//!
//! ```text
//! qkv = Linear(x)                      # 列 = s·C + h·hd + d（s = 0 q、1 k、2 v）
//! A   = (q·scale) @ kᵀ + rel_h[.., kh] + rel_w[.., kw]
//! rel_h[(y,x), kh] = q[(y,x)] · Rh[y, kh]，Rh[y, kh] = 插值后的 rel_pos_h[y − kh + s − 1]
//! out = proj(softmax(A) @ v)
//! ```
//!
//! 相对位置项用的是未乘 scale 的 q。输入是 G 组（窗口）各 s×s 个 token 叠在一起的 `[G·s·s, C]`，
//! 每组单独做注意力；全局注意力就是 G = 1、s = 48。

#[cfg(test)]
use yolowpdf_infer::Tensor;
#[cfg(test)]
use yolowpdf_infer::exec::Cpu;
use yolowpdf_infer::exec::Exec;
use yolowpdf_infer::{Linear, Weights};

/// [协议] qkv 线性层一次出 q、k、v 三份，输出维是 3·C
const QKV_PARTS: usize = 3;

/// `F.interpolate(mode="linear", align_corners=False)` 沿第 0 维把 `[len, d]` 的表插值到 `out` 行。
/// 源坐标 = (目标 + 0.5)·len/out − 0.5，负数截到 0。
pub(crate) fn interp_linear(table: &[f32], d: usize, out: usize) -> Vec<f32> {
    let len = table.len() / d;
    if len == out {
        return table.to_vec();
    }
    let scale = len as f64 / out as f64;
    let mut res = Vec::with_capacity(out * d);
    for i in 0..out {
        let src = ((i as f64 + 0.5) * scale - 0.5).max(0.0);
        let i0 = (src as usize).min(len - 1);
        let i1 = (i0 + 1).min(len - 1);
        let f = (src - i0 as f64) as f32;
        let (a, b) = (&table[i0 * d..(i0 + 1) * d], &table[i1 * d..(i1 + 1) * d]);
        res.extend(a.iter().zip(b).map(|(&a, &b)| a + (b - a) * f));
    }
    res
}

/// `get_rel_pos`：表 `[len, d]` 插值到 2·max(q, k) − 1 行后，按相对坐标取出 `[q, k, d]`。
/// 相对坐标 = q_i·max(k/q, 1) − k_j·max(q/k, 1) + (k − 1)·max(q/k, 1)，向零取整。
pub(crate) fn rel_pos(table: &[f32], d: usize, q: usize, k: usize) -> Vec<f32> {
    let max_rel = 2 * q.max(k) - 1;
    let resized = interp_linear(table, d, max_rel);
    let (sq, sk) = (
        (k as f64 / q as f64).max(1.0),
        (q as f64 / k as f64).max(1.0),
    );
    let mut out = Vec::with_capacity(q * k * d);
    for i in 0..q {
        for j in 0..k {
            let r = (i as f64 * sq - j as f64 * sk + (k - 1) as f64 * sk) as usize;
            out.extend_from_slice(&resized[r * d..(r + 1) * d]);
        }
    }
    out
}

/// 一层的注意力。
pub(crate) struct Attention {
    qkv: Linear,
    proj: Linear,
    heads: usize,
    /// 每组的高、宽（窗口时为 window×window，全局时为 grid_h×grid_w）
    side_h: usize,
    side_w: usize,
    /// 取好的相对位置 `[side_h, side_h, hd]` 与 `[side_w, side_w, hd]`
    rel_h: Vec<f32>,
    rel_w: Vec<f32>,
}

impl Attention {
    /// 读 `{p}.qkv`、`{p}.proj`、`{p}.rel_pos_h/w`；`(side_h, side_w)` 是每组的高、宽。
    pub(crate) fn load(
        w: &Weights,
        p: &str,
        heads: usize,
        side_h: usize,
        side_w: usize,
    ) -> Result<Self, String> {
        let qkv = Linear::load(w, &format!("{p}.qkv"))?;
        let proj = Linear::load(w, &format!("{p}.proj"))?;
        let c = proj.out_features();
        if !c.is_multiple_of(heads) || qkv.out_features() != QKV_PARTS * c {
            return Err(format!(
                "{p}: {c} channels do not match {heads} heads or the qkv shape"
            ));
        }
        let hd = c / heads;
        let table = |name: &str, side: usize| -> Result<Vec<f32>, String> {
            let t = w.get(&format!("{p}.{name}"))?;
            if t.shape.len() != 2 || t.shape[1] != hd {
                return Err(format!("{p}.{name} has shape {:?}, not [L, {hd}]", t.shape));
            }
            Ok(rel_pos(&t.data, hd, side, side))
        };
        Ok(Attention {
            rel_h: table("rel_pos_h", side_h)?,
            rel_w: table("rel_pos_w", side_w)?,
            qkv,
            proj,
            heads,
            side_h,
            side_w,
        })
    }

    /// `x` 是 `[G·side_h·side_w, C]`（G 组叠在一起），返回同形状。
    #[cfg(test)]
    pub(crate) fn forward(&self, x: &Tensor) -> Tensor {
        self.forward_on(&Cpu, x)
    }

    pub(crate) fn forward_on<E: Exec>(&self, e: &E, x: &E::T) -> E::T {
        let qkv = e.linear(&self.qkv, x);
        let out = e.sam_attention(
            &qkv,
            self.heads,
            self.side_h,
            self.side_w,
            &self.rel_h,
            &self.rel_w,
        );
        e.linear(&self.proj, &out)
    }
}

/// 一行就地 softmax（测试辅助）。
#[cfg(test)]
fn softmax(row: &mut [f32]) {
    yolowpdf_infer::hw::softmax_row(row);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 同长插值是恒等_放大保两端() {
        let t: Vec<f32> = (0..6).map(|v| v as f32).collect(); // [3, 2]
        assert_eq!(interp_linear(&t, 2, 3), t);
        // 3 行放大到 5 行：源坐标 (i+0.5)·0.6−0.5 = 0, 0.4, 1.0, 1.6, 2.2→截到 2
        let up = interp_linear(&t, 2, 5);
        let col0: Vec<f32> = up.chunks(2).map(|r| r[0]).collect();
        let want = [0.0, 0.8, 2.0, 3.2, 4.0];
        for (a, b) in col0.iter().zip(want) {
            assert!((a - b).abs() < 1e-5, "{col0:?}");
        }
        // 缩小：5 行到 3 行，中间一行取第 2 行
        let t5: Vec<f32> = (0..5).map(|v| v as f32).collect();
        let down = interp_linear(&t5, 1, 3);
        assert!((down[1] - 2.0).abs() < 1e-6, "{down:?}");
    }

    #[test]
    fn 相对位置按差取表() {
        // 表第 r 行的值就是 r：q = k = 4 时取出的是 i − j + 3
        let table: Vec<f32> = (0..7).map(|v| v as f32).collect();
        let r = rel_pos(&table, 1, 4, 4);
        assert_eq!(r.len(), 16);
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(r[i * 4 + j], (i + 3 - j) as f32);
            }
        }
        // 表长不符时先插值：5 行的表插到 7 行
        let short: Vec<f32> = (0..5).map(|v| v as f32).collect();
        let r = rel_pos(&short, 1, 4, 4);
        assert_eq!(r[3], 0.0); // i=0, j=3 → 第 0 行
        assert_eq!(r[12], 4.0); // i=3, j=0 → 第 6 行（插值后末行 = 原末行）
    }

    /// 确定性的伪随机数，范围 [−1, 1)。
    fn rnd(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
    }

    fn rand_vec(n: usize, seed: &mut u32) -> Vec<f32> {
        (0..n).map(|_| rnd(seed)).collect()
    }

    fn rand_linear(i: usize, o: usize, seed: &mut u32) -> Linear {
        Linear::from_f32(
            Tensor::new(vec![o, i], rand_vec(o * i, seed)),
            Some(rand_vec(o, seed)),
        )
    }

    /// 按定义逐元素算的线性层。
    fn naive_linear(l: &Linear, row: &[f32]) -> Vec<f32> {
        let (o, i) = (l.out_features(), l.in_features());
        let wf = l.weight.data.to_f32_vec();
        (0..o)
            .map(|j| {
                let s: f32 = (0..i).map(|k| row[k] * wf[j * i + k]).sum();
                s + l.bias.as_ref().map_or(0.0, |b| b[j])
            })
            .collect()
    }

    /// 照参考实现的公式逐元素算的注意力，不共用被测代码的取头、相对位置和矩阵乘。
    fn naive_attention(a: &Attention, x: &Tensor, hd: usize, tables: (&[f32], &[f32])) -> Vec<f32> {
        let (n, c) = x.tc();
        let (sh, sw) = (a.side_h, a.side_w);
        let t = sh * sw;
        let scale = (hd as f32).powf(-0.5);
        let mut mid = vec![0f32; n * c];
        for g in 0..n / t {
            let qkv: Vec<Vec<f32>> = (0..t)
                .map(|i| naive_linear(&a.qkv, &x.data[(g * t + i) * c..(g * t + i + 1) * c]))
                .collect();
            for h in 0..a.heads {
                let part = |p: usize, i: usize| &qkv[i][p * c + h * hd..p * c + (h + 1) * hd];
                for i in 0..t {
                    let (qy, qx) = (i / sw, i % sw);
                    let q = part(0, i);
                    let mut row: Vec<f32> = (0..t)
                        .map(|j| {
                            let (ky, kx) = (j / sw, j % sw);
                            let rh = &tables.0[(qy + sh - 1 - ky) * hd..][..hd];
                            let rw = &tables.1[(qx + sw - 1 - kx) * hd..][..hd];
                            let k = part(1, j);
                            (0..hd)
                                .map(|d| q[d] * scale * k[d] + q[d] * rh[d] + q[d] * rw[d])
                                .sum()
                        })
                        .collect();
                    let sum: f32 = row.iter().map(|v| v.exp()).sum();
                    for v in &mut row {
                        *v = v.exp() / sum;
                    }
                    for d in 0..hd {
                        let v: f32 = (0..t).map(|j| row[j] * part(2, j)[d]).sum();
                        mid[(g * t + i) * c + h * hd + d] = v;
                    }
                }
            }
        }
        mid.chunks_exact(c)
            .flat_map(|r| naive_linear(&a.proj, r))
            .collect()
    }

    #[test]
    fn 注意力与按定义的逐元素计算一致() {
        let (c, heads) = (8, 2);
        let hd = c / heads;
        let mut seed = 7u32;
        for (sh, sw) in [(3, 3), (2, 5)] {
            let th = rand_vec((2 * sh - 1) * hd, &mut seed);
            let tw = rand_vec((2 * sw - 1) * hd, &mut seed);
            let a = Attention {
                qkv: rand_linear(c, QKV_PARTS * c, &mut seed),
                proj: rand_linear(c, c, &mut seed),
                heads,
                side_h: sh,
                side_w: sw,
                rel_h: rel_pos(&th, hd, sh, sh),
                rel_w: rel_pos(&tw, hd, sw, sw),
            };
            // groups = 1 走全局路径（逐头、softmax 多线程），groups = 3 走窗口路径（任务并行）
            for groups in [1, 3] {
                let n = groups * sh * sw;
                let x = Tensor::new(vec![n, c], rand_vec(n * c, &mut seed));
                let got = a.forward(&x);
                let want = naive_attention(&a, &x, hd, (&th, &tw));
                assert_eq!(got.shape, vec![n, c]);
                for (i, (g, w)) in got.data.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                        "({sh}x{sw}) groups={groups} 第 {i} 个：{g} ≠ {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn 每组互不影响() {
        let (c, heads, side) = (8, 2, 3);
        let hd = c / heads;
        let mut seed = 11u32;
        let t = side * side;
        let len = 2 * side - 1;
        let a = Attention {
            qkv: rand_linear(c, QKV_PARTS * c, &mut seed),
            proj: rand_linear(c, c, &mut seed),
            heads,
            side_h: side,
            side_w: side,
            rel_h: rel_pos(&rand_vec(len * hd, &mut seed), hd, side, side),
            rel_w: rel_pos(&rand_vec(len * hd, &mut seed), hd, side, side),
        };
        let g0 = rand_vec(t * c, &mut seed);
        let g1 = rand_vec(t * c, &mut seed);
        let both = a.forward(&Tensor::new(vec![2 * t, c], [g0.clone(), g1].concat()));
        let one = a.forward(&Tensor::new(vec![t, c], g0));
        for (x, y) in both.data[..t * c].iter().zip(&one.data) {
            assert!((x - y).abs() < 1e-5, "{x} ≠ {y}");
        }
    }

    #[test]
    fn softmax_归一() {
        let mut r = vec![1.0, 2.0, 3.0, -1e30];
        softmax(&mut r);
        assert!((r.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(r[3], 0.0);
    }
}
