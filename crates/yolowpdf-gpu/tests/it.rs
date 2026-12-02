//! GPU 结果与 `yolowpdf_infer` 的 CPU 参考实现对照。没有 N 卡（或没有驱动）时每个测试打印原因后跳过。
//!
//! 误差口径：矩阵乘与卷积用 max|GPU − CPU| / max|CPU|（相对于输出的最大幅值，累加顺序不同、
//! GPU 用 FMA，单个接近 0 的输出不适合逐元素算相对误差）；激活函数逐元素算
//! |GPU − CPU| / max(|CPU|, 1e-30)。上限都是 1e-4。

use std::sync::OnceLock;

use yolowpdf_gpu::Gpu;
use yolowpdf_infer::{Activation, Tensor, ops};

const TOL: f64 = 1e-4;

/// 共用的 GPU。没有驱动或没有 N 卡时返回 None（测试跳过）；有卡却打不开（PTX 载不进、驱动报错）
/// 是要报出来的故障，直接失败，不能当成“没有 GPU”跳过。
fn gpu() -> Option<&'static Gpu> {
    static GPU: OnceLock<Result<Gpu, String>> = OnceLock::new();
    match GPU.get_or_init(Gpu::open) {
        Ok(g) => Some(g),
        Err(e) if yolowpdf_gpu::device_count() == 0 => {
            eprintln!("跳过 GPU 测试：{e}");
            None
        }
        Err(e) => panic!("有 N 卡但打开失败：{e}"),
    }
}

/// xorshift64，取值 [−1, 1)。
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn tensor(&mut self, shape: Vec<usize>) -> Tensor {
        let n = shape.iter().product();
        Tensor::new(shape, (0..n).map(|_| self.next()).collect())
    }
}

/// max|g − c| / max|c|。
fn norm_rel_err(g: &[f32], c: &[f32]) -> f64 {
    assert_eq!(g.len(), c.len(), "长度不同");
    let scale = c
        .iter()
        .fold(0f64, |m, &v| m.max(v.abs() as f64))
        .max(1e-30);
    let diff = g
        .iter()
        .zip(c)
        .fold(0f64, |m, (&a, &b)| m.max((a as f64 - b as f64).abs()));
    if g.iter().zip(c).any(|(a, b)| a.is_nan() != b.is_nan()) {
        return f64::INFINITY;
    }
    diff / scale
}

#[test]
fn open_does_not_panic() {
    match Gpu::open() {
        Ok(g) => eprintln!("GPU：{}，算力 {:?}", g.name(), g.compute_capability()),
        Err(e) => eprintln!("没有可用 GPU：{e}"),
    }
}

#[test]
fn buffer_round_trip() {
    let Some(g) = gpu() else { return };
    let data: Vec<f32> = (0..1000).map(|i| i as f32 * 0.5).collect();
    let a = g.upload(&data).unwrap();
    let mut b = g.alloc(data.len()).unwrap();
    b.copy_from_device(&a).unwrap();
    assert_eq!(b.to_vec().unwrap(), data);
    let empty = g.upload(&[]).unwrap();
    assert!(empty.is_empty() && empty.to_vec().unwrap().is_empty());
}

#[test]
fn matmul_matches_cpu() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for (m, k, n) in [
        (1, 1, 1),
        (3, 5, 7),
        (64, 64, 64),
        (65, 33, 129),
        (100, 77, 300),
        (256, 1024, 512),
    ] {
        let a = rng.tensor(vec![m, k]);
        let b = rng.tensor(vec![k, n]);
        let cpu = ops::matmul(&a, &b);
        let gpu = g.matmul(&a, &b).unwrap();
        let e = norm_rel_err(&gpu, &cpu.data);
        eprintln!("matmul {m}×{k}·{k}×{n}：相对误差 {e:.2e}");
        assert!(e <= TOL, "matmul {m}×{k}·{k}×{n} 相对误差 {e:.2e}");
    }
}

struct Case {
    name: &'static str,
    chw: (usize, usize, usize),
    okk: (usize, usize, usize),
    stride: (usize, usize),
    pad: (usize, usize),
    dilation: (usize, usize),
    groups: usize,
    bias: bool,
}

#[rustfmt::skip]
const CASES: &[Case] = &[
    Case { name: "1×1", chw: (16, 20, 20), okk: (32, 1, 1), stride: (1, 1), pad: (0, 0), dilation: (1, 1), groups: 1, bias: true },
    Case { name: "1×1 步长 2", chw: (16, 20, 21), okk: (8, 1, 1), stride: (2, 2), pad: (0, 0), dilation: (1, 1), groups: 1, bias: false },
    Case { name: "1×1 groups 2", chw: (8, 10, 10), okk: (12, 1, 1), stride: (1, 1), pad: (0, 0), dilation: (1, 1), groups: 2, bias: true },
    Case { name: "3×3", chw: (8, 13, 17), okk: (16, 3, 3), stride: (1, 1), pad: (1, 1), dilation: (1, 1), groups: 1, bias: true },
    Case { name: "3×3 步长 2", chw: (3, 33, 31), okk: (32, 3, 3), stride: (2, 2), pad: (1, 1), dilation: (1, 1), groups: 1, bias: true },
    Case { name: "3×3 步长 (2,1)", chw: (16, 12, 40), okk: (24, 3, 3), stride: (2, 1), pad: (1, 1), dilation: (1, 1), groups: 1, bias: true },
    Case { name: "3×3 大 K、O 非 64 倍数", chw: (64, 24, 24), okk: (96, 3, 3), stride: (1, 1), pad: (1, 1), dilation: (1, 1), groups: 1, bias: true },
    Case { name: "3×3 dilation 2", chw: (8, 20, 20), okk: (8, 3, 3), stride: (1, 1), pad: (2, 2), dilation: (2, 2), groups: 1, bias: false },
    Case { name: "3×3 dilation (1,3)", chw: (6, 17, 25), okk: (10, 3, 3), stride: (1, 1), pad: (1, 3), dilation: (1, 3), groups: 1, bias: true },
    Case { name: "3×3 groups 4", chw: (16, 14, 14), okk: (32, 3, 3), stride: (1, 1), pad: (1, 1), dilation: (1, 1), groups: 4, bias: true },
    Case { name: "2×2 不补边", chw: (4, 9, 9), okk: (6, 2, 2), stride: (1, 1), pad: (0, 0), dilation: (1, 1), groups: 1, bias: true },
    Case { name: "3×3 深度", chw: (32, 16, 16), okk: (32, 3, 3), stride: (1, 1), pad: (1, 1), dilation: (1, 1), groups: 32, bias: true },
    Case { name: "3×3 深度 通道倍增", chw: (8, 15, 15), okk: (16, 3, 3), stride: (1, 1), pad: (1, 1), dilation: (1, 1), groups: 8, bias: true },
    Case { name: "7×7 深度", chw: (24, 19, 23), okk: (24, 7, 7), stride: (1, 1), pad: (3, 3), dilation: (1, 1), groups: 24, bias: true },
    Case { name: "7×7 深度 步长 2", chw: (32, 28, 28), okk: (32, 7, 7), stride: (2, 2), pad: (3, 3), dilation: (1, 1), groups: 32, bias: false },
    Case { name: "5×5 深度 dilation 2", chw: (12, 30, 30), okk: (12, 5, 5), stride: (1, 1), pad: (4, 4), dilation: (2, 2), groups: 12, bias: true },
    Case { name: "3×3 深度 步长 (2,1)", chw: (16, 12, 40), okk: (16, 3, 3), stride: (2, 1), pad: (1, 1), dilation: (1, 1), groups: 16, bias: true },
    Case { name: "单通道输入", chw: (1, 32, 48), okk: (16, 3, 3), stride: (2, 2), pad: (1, 1), dilation: (1, 1), groups: 1, bias: true },
];

#[test]
fn conv2d_matches_cpu() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for c in CASES {
        let (ch, h, w) = c.chw;
        let (o, kh, kw) = c.okk;
        let x = rng.tensor(vec![ch, h, w]);
        let wt = rng.tensor(vec![o, ch / c.groups, kh, kw]);
        let bias: Option<Vec<f32>> = c.bias.then(|| (0..o).map(|_| rng.next()).collect());
        let cpu = ops::conv2d(
            &x,
            &wt,
            bias.as_deref(),
            c.stride,
            c.pad,
            c.dilation,
            c.groups,
        );
        let gpu = g
            .conv2d(
                &x,
                &wt,
                bias.as_deref(),
                c.stride,
                c.pad,
                c.dilation,
                c.groups,
            )
            .unwrap();
        let e = norm_rel_err(&gpu, &cpu.data);
        eprintln!("conv {}：输出 {:?}，相对误差 {e:.2e}", c.name, cpu.shape);
        assert!(e <= TOL, "conv {} 相对误差 {e:.2e}", c.name);
    }
}

#[test]
fn activations_match_cpu() {
    let Some(g) = gpu() else { return };
    let mut xs: Vec<f32> = (0..=4800).map(|i| (i as f32 - 2400.0) / 200.0).collect(); // −12 … 12，步长 0.005
    xs.extend([
        0.0,
        -0.0,
        1e-30,
        -1e-30,
        3.0,
        -3.0,
        50.0,
        -50.0,
        87.0,
        -87.0,
        100.0,
        -100.0,
        f32::MAX,
        f32::MIN,
    ]);
    for act in [
        Activation::Relu,
        Activation::Silu,
        Activation::Gelu,
        Activation::HardSigmoid,
        Activation::Sigmoid,
    ] {
        let cpu: Vec<f32> = xs.iter().map(|&v| act.apply(v)).collect();
        let mut gpu = xs.clone();
        g.activate(&mut gpu, act).unwrap();
        let mut worst = (0f64, 0f32);
        for ((&gv, &cv), &x) in gpu.iter().zip(&cpu).zip(&xs) {
            let e = if gv == cv {
                0.0
            } else {
                (gv as f64 - cv as f64).abs() / (cv.abs() as f64).max(1e-30)
            };
            if e > worst.0 {
                worst = (e, x);
            }
        }
        eprintln!(
            "{act:?}：逐元素最大相对误差 {:.2e}（x = {}）",
            worst.0, worst.1
        );
        assert!(
            worst.0 <= TOL,
            "{act:?} 在 x = {} 相对误差 {:.2e}",
            worst.1,
            worst.0
        );
    }
}

#[test]
fn bias_then_activation_on_device() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng(7);
    let x = rng.tensor(vec![5, 3, 7]);
    let bias: Vec<f32> = (0..5).map(|_| rng.next()).collect();
    let mut want = x.clone();
    for (i, v) in want.data.iter_mut().enumerate() {
        *v += bias[i / 21];
    }
    Activation::Silu.apply_all(&mut want);
    let mut d = g.upload(&x.data).unwrap();
    g.add_bias_device(&mut d, &g.upload(&bias).unwrap(), 21)
        .unwrap();
    g.activate_device(&mut d, Activation::Silu).unwrap();
    let e = norm_rel_err(&d.to_vec().unwrap(), &want.data);
    assert!(e <= TOL, "加偏置再激活 相对误差 {e:.2e}");
}

/// `info()` 和不载内核的 `probe()` 看到的是同一块卡；不存在的序号要带原因报错。
#[test]
fn info_and_probe_agree() {
    let Some(g) = gpu() else { return };
    let (a, b) = (g.info().unwrap(), yolowpdf_gpu::probe(0).unwrap());
    assert_eq!(a.name, b.name);
    assert_eq!(a.compute_capability, b.compute_capability);
    assert_eq!(a.memory_total, b.memory_total);
    assert_eq!(a.ptx, b.ptx);
    assert!(a.memory_total >= a.memory_free && a.memory_free > 0);
    assert!(a.cuda_version.0 > 0);
    let e = yolowpdf_gpu::probe(9999).unwrap_err();
    assert!(e.contains("9999"), "{e}");
    assert!(Gpu::open_index(9999).is_err());
}

/// 透明分流：模型直接调 `ops`，大算子按实测开销走 GPU，小算子留在 CPU，结果都和 CPU 一致。
#[test]
fn backend_offloads_by_measured_cost() {
    if gpu().is_none() {
        return;
    }
    let worker = std::sync::Arc::new(yolowpdf_gpu::Worker::spawn(0).unwrap());
    let b = yolowpdf_gpu::GpuBackend::new(worker).unwrap();
    let c = b.costs();
    eprintln!("实测开销：{c:?}");
    assert!(c.latency > 0.0 && c.up > 0.0 && c.down > 0.0, "{c:?}");
    let mut rng = Rng(0x1234_5678_9abc_def1);

    // 公式编码器全局注意力的形状（48² 个 token、线性层 768 维）
    let (big_a, big_b) = (rng.tensor(vec![2304, 768]), rng.tensor(vec![768, 2304]));
    let (small_a, small_b) = (rng.tensor(vec![4, 8]), rng.tensor(vec![8, 4]));
    let x = rng.tensor(vec![128, 256, 256]);
    let w = rng.tensor(vec![128, 128, 3, 3]);
    let bias: Vec<f32> = (0..128).map(|_| rng.next()).collect();

    let cpu_big = ops::matmul(&big_a, &big_b);
    let cpu_small = ops::matmul(&small_a, &small_b);
    let cpu_conv = ops::conv2d(&x, &w, Some(&bias), (1, 1), (1, 1), (1, 1), 1);
    let (got_big, got_small, got_conv) = yolowpdf_infer::backend::scoped(&b, || {
        let before = b.offloaded();
        let s = ops::matmul(&small_a, &small_b);
        assert_eq!(b.offloaded(), before, "这么小的矩阵乘不该走 GPU");
        let big = ops::matmul(&big_a, &big_b);
        // 权重走两次：第二次命中内容哈希缓存，结果也要一样
        let first = ops::conv2d(&x, &w, Some(&bias), (1, 1), (1, 1), (1, 1), 1);
        let second = ops::conv2d(&x, &w, Some(&bias), (1, 1), (1, 1), (1, 1), 1);
        assert_eq!(first.data, second.data);
        (big, s, first)
    });
    assert_eq!(b.last_error(), None);
    assert_eq!(got_small.data, cpu_small.data);
    assert!(norm_rel_err(&got_big.data, &cpu_big.data) <= TOL);
    assert!(norm_rel_err(&got_conv.data, &cpu_conv.data) <= TOL);
    eprintln!("走 GPU 的算子：{}", b.offloaded());
    if c.gemm_on_gpu((2304, 2304, 768), false) {
        assert!(b.offloaded() > 0, "开销模型说该走 GPU，实际没走");
    }
}

#[test]
fn v4_linear_bf16_and_f32_all_paths_match_cpu() {
    use std::sync::Arc;
    use yolowpdf_gpu::Ctx;
    use yolowpdf_infer::exec::{Cpu, Exec};
    use yolowpdf_infer::{Linear, RawTensor, WeightData};

    let Some(g) = gpu() else { return };
    let ctx = Ctx::new(g);
    let mut rng = Rng(0xfeed_face_1234_5678);

    // 覆盖：GEMV M=1/5（含奇偶 K 检验对齐分支）、64×64、128×128，以及 BF16/F32 与有无 bias
    for (m, n, k, use_bf16, has_bias) in [
        (1, 1842, 768, true, false),  // Formula lm_head M=1 BF16
        (5, 768, 768, true, true),    // Formula MTP-4 M=5 BF16
        (3, 129, 127, true, true),    // 奇数 K，触发 BF16 u16 非对齐安全路径
        (1, 256, 127, false, true),   // GEMV F32 奇数 K
        (37, 73, 129, true, true),    // 64×64 BF16
        (37, 73, 129, false, false),  // 64×64 F32
        (513, 641, 384, true, true),  // 128×128 BF16
        (400, 512, 384, false, true), // 128×128 F32
    ] {
        let x = rng.tensor(vec![m, k]);
        let wf: Vec<f32> = (0..n * k).map(|_| rng.next()).collect();
        let raw = if use_bf16 {
            let bits: Vec<u16> = wf.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            RawTensor {
                shape: vec![n, k],
                data: WeightData::Bf16(bits),
            }
        } else {
            RawTensor {
                shape: vec![n, k],
                data: WeightData::F32(wf),
            }
        };
        let bias = has_bias.then(|| (0..n).map(|_| rng.next()).collect());
        let lin = Arc::new(Linear { weight: raw, bias });
        let cpu = Cpu.linear(&lin, &x);
        let ex = ctx.exec(1, lin.clone());
        let dx = ex.upload(&x);
        let dy = ex.linear(&lin, &dx);
        let gpu_out = ex.download(&dy).unwrap();
        let e = norm_rel_err(&gpu_out, &cpu.data);
        assert!(
            e <= TOL,
            "linear m={m} n={n} k={k} bf16={use_bf16} bias={has_bias}: rel_err={e:.2e}"
        );
    }
}

#[test]
fn v4_block_parallel_seq_ops_match_cpu() {
    use std::sync::Arc;
    use yolowpdf_gpu::Ctx;
    use yolowpdf_infer::LayerNorm;
    use yolowpdf_infer::exec::{Cpu, Exec};

    let Some(g) = gpu() else { return };
    let ctx = Ctx::new(g);
    let mut rng = Rng(0xabcd_ef01_2345_6789);

    // 1. LayerNorm: c < 128 和 c > 128
    for (t, c) in [(11, 13), (25, 768), (7, 1024)] {
        let ln = Arc::new(LayerNorm {
            weight: (0..c).map(|_| rng.next()).collect(),
            bias: (0..c).map(|_| rng.next()).collect(),
            eps: 1e-5,
        });
        let x = rng.tensor(vec![t, c]);
        let cpu = Cpu.layer_norm(&ln, &x);
        let ex = ctx.exec(1, ln.clone());
        let dy = ex.layer_norm(&ln, &ex.upload(&x));
        let gpu_out = ex.download(&dy).unwrap();
        let e = norm_rel_err(&gpu_out, &cpu.data);
        assert!(e <= TOL, "layer_norm [{t},{c}] rel_err={e:.2e}");
    }

    // 2. CTC digest: 18,710 词表（rec_v4_ultra 实测尺寸）与小词表
    for (t, vocab) in [(5, 17), (13, 18_710)] {
        let x = rng.tensor(vec![t, vocab]);
        let cpu = Cpu.ctc_digest(&x);
        let ex = ctx.exec(1, Arc::new(()));
        let gpu_out = ex.ctc_digest(&ex.upload(&x));
        assert_eq!(gpu_out.len(), 1);
        assert_eq!(gpu_out[0].len(), cpu[0].len());
        for (i, (&(ga, gp), &(ca, cp))) in gpu_out[0].iter().zip(&cpu[0]).enumerate() {
            assert_eq!(ga, ca, "ctc_digest[{vocab}] step {i}: {ga} != {ca}");
            assert!((gp - cp).abs() <= 1e-4, "ctc prob {gp} != {cp}");
        }
    }

    // 3. argmax_rows_dev（正常 + NaN 报错）
    let mut logits = rng.tensor(vec![5, 1842]);
    let ex = ctx.exec(1, Arc::new(()));
    let got = ex.argmax_rows_dev(&ex.upload(&logits)).unwrap();
    for (r, &g_idx) in got.iter().enumerate() {
        let row = &logits.data[r * 1842..(r + 1) * 1842];
        let mut best_i = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i as u32;
            }
        }
        assert_eq!(g_idx, best_i);
    }
    logits.data[2 * 1842 + 17] = f32::NAN;
    let err = ex.argmax_rows_dev(&ex.upload(&logits)).unwrap_err();
    assert!(err.contains("NaN"), "{err}");
}

#[test]
fn v4_sam_vision_and_decoder_kernels_match_cpu() {
    use std::sync::Arc;
    use yolowpdf_gpu::Ctx;
    use yolowpdf_infer::exec::{Cpu, Exec};
    use yolowpdf_infer::{RawTensor, WeightData};

    let Some(g) = gpu() else { return };
    let ctx = Ctx::new(g);
    let mut rng = Rng(0x3141_5926_5358_9793);

    // 1. resize_bilinear & seq_to_chw & attention_qkv
    let img = rng.tensor(vec![16, 13, 19]);
    let cpu_rb = Cpu.resize_bilinear(&img, 26, 37);
    let ex = ctx.exec(1, Arc::new(()));
    let gpu_rb = ex
        .download(&ex.resize_bilinear(&ex.upload(&img), 26, 37))
        .unwrap();
    assert!(norm_rel_err(&gpu_rb, &cpu_rb.data) <= TOL);

    let seq = rng.tensor(vec![35, 12]);
    let cpu_chw = Cpu.seq_to_chw(&seq, 5, 7);
    let gpu_chw = ex.download(&ex.seq_to_chw(&ex.upload(&seq), 5, 7)).unwrap();
    assert_eq!(gpu_chw, cpu_chw.data);

    let q = rng.tensor(vec![29, 64]);
    let k = rng.tensor(vec![29, 64]);
    let v = rng.tensor(vec![29, 64]);
    let cpu_aqkv = Cpu.attention_qkv(&q, &k, &v, 8);
    let gpu_aqkv = ex
        .download(&ex.attention_qkv(&ex.upload(&q), &ex.upload(&k), &ex.upload(&v), 8))
        .unwrap();
    assert!(norm_rel_err(&gpu_aqkv, &cpu_aqkv.data) <= TOL);

    // 2. SAM window partition/unpartition + SAM rel_pos attention（窗口与全局）
    let vit_x = rng.tensor(vec![28 * 30, 128]);
    let (cw, ph, pw) = Cpu.sam_window_partition(&vit_x, 28, 30, 14);
    let (gw, gph, gpw) = ex.sam_window_partition(&ex.upload(&vit_x), 28, 30, 14);
    assert_eq!((ph, pw), (gph, gpw));
    assert_eq!(ex.download(&gw).unwrap(), cw.data);
    let cu = Cpu.sam_window_unpartition(&cw, ph, pw, 28, 30, 14);
    let gu = ex.sam_window_unpartition(&gw, ph, pw, 28, 30, 14);
    assert_eq!(ex.download(&gu).unwrap(), cu.data);

    for (groups, sh, sw, heads, hd) in [(4, 14, 14, 4, 32), (1, 16, 20, 4, 64)] {
        let c = heads * hd;
        let qkv = rng.tensor(vec![groups * sh * sw, 3 * c]);
        let rel = Arc::new((
            (0..sh * sh * hd).map(|_| rng.next()).collect::<Vec<_>>(),
            (0..sw * sw * hd).map(|_| rng.next()).collect::<Vec<_>>(),
        ));
        let cpu_s = Cpu.sam_attention(&qkv, heads, sh, sw, &rel.0, &rel.1);
        let ex_s = ctx.exec(1, rel.clone());
        let gpu_s = ex_s
            .download(&ex_s.sam_attention(&ex_s.upload(&qkv), heads, sh, sw, &rel.0, &rel.1))
            .unwrap();
        let e = norm_rel_err(&gpu_s, &cpu_s.data);
        assert!(
            e <= TOL,
            "sam_attention g={groups} {sh}x{sw}: rel_err={e:.2e}"
        );
    }

    // 3. embed_lookup_bf16 + kv_append + decoder_attn（跨越 128 分块边界：past=140, T=5 与 cross kv_len=196）
    let d = 128usize;
    let heads = 4usize;
    let hd = d / heads;
    let emb_tok_f: Vec<f32> = (0..64 * d).map(|_| rng.next()).collect();
    let emb_pos_f: Vec<f32> = (0..200 * d).map(|_| rng.next()).collect();
    let emb = Arc::new((
        RawTensor {
            shape: vec![64, d],
            data: WeightData::Bf16(
                emb_tok_f
                    .iter()
                    .map(|v| (v.to_bits() >> 16) as u16)
                    .collect(),
            ),
        },
        RawTensor {
            shape: vec![200, d],
            data: WeightData::Bf16(
                emb_pos_f
                    .iter()
                    .map(|v| (v.to_bits() >> 16) as u16)
                    .collect(),
            ),
        },
    ));
    let ex_e = ctx.exec(1, emb.clone());
    let toks = [3u32, 17, 42, 0, 63];
    let scale = (d as f32).sqrt();
    let got_emb = ex_e
        .download(&ex_e.embed_lookup_dev(&toks, &emb.0, &emb.1, scale, 12))
        .unwrap();
    let tok_f32 = emb.0.data.to_f32_vec();
    let pos_f32 = emb.1.data.to_f32_vec();
    let mut want_emb = Vec::with_capacity(toks.len() * d);
    for (s, &tk) in toks.iter().enumerate() {
        for j in 0..d {
            want_emb.push(tok_f32[tk as usize * d + j] * scale + pos_f32[(12 + s) * d + j]);
        }
    }
    assert!(norm_rel_err(&got_emb, &want_emb) <= TOL);

    // decoder_attn 因果（past=140, T=5）与交叉（kv_len=196, T=5）
    let past = 140usize;
    let t = 5usize;
    let kv_total = past + t;
    let q_dec = rng.tensor(vec![t, d]);
    let k_past = rng.tensor(vec![past, d]);
    let v_past = rng.tensor(vec![past, d]);
    let k_new = rng.tensor(vec![t, d]);
    let v_new = rng.tensor(vec![t, d]);
    let mut k_cache = ex_e.alloc_kv(256, d);
    let mut v_cache = ex_e.alloc_kv(256, d);
    ex_e.kv_append_dev(
        &ex_e.upload(&k_past),
        &ex_e.upload(&v_past),
        &mut k_cache,
        &mut v_cache,
        0,
    );
    ex_e.kv_append_dev(
        &ex_e.upload(&k_new),
        &ex_e.upload(&v_new),
        &mut k_cache,
        &mut v_cache,
        past,
    );
    let gpu_causal = ex_e
        .download(&ex_e.decoder_attn_dev(
            &ex_e.upload(&q_dec),
            &k_cache,
            &v_cache,
            heads,
            kv_total,
            past,
            true,
        ))
        .unwrap();
    let mut k_full = k_past.data.clone();
    k_full.extend_from_slice(&k_new.data);
    let mut v_full = v_past.data.clone();
    v_full.extend_from_slice(&v_new.data);
    let sc = (hd as f32).sqrt().recip();
    let mut want_causal = vec![0f32; t * d];
    for qi in 0..t {
        let vis = past + qi + 1;
        for h in 0..heads {
            let off = h * hd;
            let mut scores = vec![0f32; vis];
            let mut m = f32::NEG_INFINITY;
            for s in 0..vis {
                let dot: f32 = (0..hd)
                    .map(|j| q_dec.data[qi * d + off + j] * k_full[s * d + off + j])
                    .sum();
                scores[s] = dot * sc;
                m = m.max(scores[s]);
            }
            let sum: f32 = scores.iter().map(|&v| (v - m).exp()).sum();
            for s in 0..vis {
                let p = (scores[s] - m).exp() / sum;
                for j in 0..hd {
                    want_causal[qi * d + off + j] += p * v_full[s * d + off + j];
                }
            }
        }
    }
    let e_c = norm_rel_err(&gpu_causal, &want_causal);
    assert!(e_c <= TOL, "decoder_attn causal rel_err={e_c:.2e}");

    let kv_cross = 196usize;
    let kc = rng.tensor(vec![kv_cross, d]);
    let vc = rng.tensor(vec![kv_cross, d]);
    let gpu_cross = ex_e
        .download(&ex_e.decoder_attn_dev(
            &ex_e.upload(&q_dec),
            &ex_e.upload(&kc),
            &ex_e.upload(&vc),
            heads,
            kv_cross,
            0,
            false,
        ))
        .unwrap();
    let mut want_cross = vec![0f32; t * d];
    for qi in 0..t {
        for h in 0..heads {
            let off = h * hd;
            let mut scores = vec![0f32; kv_cross];
            let mut m = f32::NEG_INFINITY;
            for (s, sc_slot) in scores.iter_mut().enumerate().take(kv_cross) {
                let dot: f32 = (0..hd)
                    .map(|j| q_dec.data[qi * d + off + j] * kc.data[s * d + off + j])
                    .sum();
                *sc_slot = dot * sc;
                m = m.max(*sc_slot);
            }
            let sum: f32 = scores.iter().map(|&v| (v - m).exp()).sum();
            for (s, &sc_val) in scores.iter().enumerate().take(kv_cross) {
                let p = (sc_val - m).exp() / sum;
                for j in 0..hd {
                    want_cross[qi * d + off + j] += p * vc.data[s * d + off + j];
                }
            }
        }
    }
    let e_x = norm_rel_err(&gpu_cross, &want_cross);
    assert!(e_x <= TOL, "decoder_attn cross rel_err={e_x:.2e}");

    // 4. deform_attn_dev vs CPU 双线性参考
    let (q_n, c_n, h_n, nl, pts) = (17usize, 64usize, 4usize, 2usize, 4usize);
    let levels_meta = [(8usize, 8usize, 0usize), (4, 4, 64)];
    let s_tot = 64 + 16;
    let val = rng.tensor(vec![s_tot, c_n]);
    let offs = rng.tensor(vec![q_n, h_n * nl * pts * 2]);
    let mut wts = rng.tensor(vec![q_n * h_n, nl * pts]);
    ops::softmax_rows(&mut wts);
    let refs_data: Vec<f32> = (0..q_n)
        .flat_map(|_| {
            [
                rng.next().abs(),
                rng.next().abs(),
                0.2 + rng.next().abs() * 0.5,
                0.2 + rng.next().abs() * 0.5,
            ]
        })
        .collect();
    let lv_u32: Vec<u32> = levels_meta
        .iter()
        .flat_map(|&(h, w, st)| [h as u32, w as u32, st as u32])
        .collect();
    let gpu_def = ex_e
        .download(&ex_e.deform_attn_dev(
            &ex_e.upload(&val),
            &ex_e.upload(&offs),
            &ex_e.upload(&wts),
            &ex_e.upload_raw(&refs_data, vec![q_n, 4]),
            &ex_e.upload_u32_buf(&lv_u32),
            q_n,
            c_n,
            h_n,
            nl,
            pts,
        ))
        .unwrap();
    let hd_d = c_n / h_n;
    let lp = nl * pts;
    let mut want_def = vec![0f32; q_n * c_n];
    for qi in 0..q_n {
        let [cx, cy, bw, bh] = [
            refs_data[qi * 4],
            refs_data[qi * 4 + 1],
            refs_data[qi * 4 + 2],
            refs_data[qi * 4 + 3],
        ];
        for h in 0..h_n {
            let at = qi * h_n + h;
            for (l, &(lh, lw, lstart)) in levels_meta.iter().enumerate() {
                for p in 0..pts {
                    let idx = (at * nl + l) * pts + p;
                    let lx = cx + offs.data[idx * 2] / pts as f32 * bw * 0.5;
                    let ly = cy + offs.data[idx * 2 + 1] / pts as f32 * bh * 0.5;
                    let wt = wts.data[at * lp + l * pts + p];
                    let ix = lx * lw as f32 - 0.5;
                    let iy = ly * lh as f32 - 0.5;
                    let (fx, fy) = (ix.floor(), iy.floor());
                    let (tx, ty) = (ix - fx, iy - fy);
                    let (x0, y0) = (fx as i64, fy as i64);
                    for (xx, yy, coef) in [
                        (x0, y0, (1.0 - tx) * (1.0 - ty)),
                        (x0 + 1, y0, tx * (1.0 - ty)),
                        (x0, y0 + 1, (1.0 - tx) * ty),
                        (x0 + 1, y0 + 1, tx * ty),
                    ] {
                        if xx >= 0 && yy >= 0 && xx < lw as i64 && yy < lh as i64 {
                            let src = (lstart + yy as usize * lw + xx as usize) * c_n + h * hd_d;
                            for j in 0..hd_d {
                                want_def[qi * c_n + h * hd_d + j] += wt * coef * val.data[src + j];
                            }
                        }
                    }
                }
            }
        }
    }
    let e_def = norm_rel_err(&gpu_def, &want_def);
    assert!(e_def <= TOL, "deform_attn rel_err={e_def:.2e}");
}
