<div align="center">

# yolowpdf

**零原生依赖的 SIMD Rust PDF → Markdown 解析库与多代 CUDA 纯 Rust OCR 引擎**

[**English**](../README.md) · [**简体中文**](README.zh-CN.md) · [**API 参考**](API.md) · [**开源模型 v4**](https://huggingface.co/YOLOW92/yolowocr-v4) · [**开源模型 v2**](https://huggingface.co/YOLOW92/yolowocr-v2) · [**基准测试**](../benchmarks/README.md)

[![Crates.io](https://img.shields.io/crates/v/yolowpdf.svg)](https://crates.io/crates/yolowpdf)
[![Docs.rs](https://docs.rs/yolowpdf/badge.svg)](https://docs.rs/yolowpdf)
[![Hugging Face v4](https://img.shields.io/badge/HuggingFace-YOLOW92%2Fyolowocr--v4-yellow.svg)](https://huggingface.co/YOLOW92/yolowocr-v4)
[![Hugging Face v2](https://img.shields.io/badge/HuggingFace-YOLOW92%2Fyolowocr--v2-yellow.svg)](https://huggingface.co/YOLOW92/yolowocr-v2)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](../LICENSE)
[![Rust: 1.89+](https://img.shields.io/badge/rust-1.89%2B-orange.svg)](../Cargo.toml)

</div>

用 Rust 编写的 PDF → Markdown 库与 OCR 引擎，从 [PageSift](https://github.com/YOLOW92/pagesift) 提取而来。它直接从底层读取 PDF 文件格式：**不依赖 Poppler、MuPDF、PDFium 或任何其他本地 C/C++ PDF 库**。

<p align="center">
  <img src="figures/hero-pdf-bench.svg" alt="yolowpdf 0.3.0 电子版 PDF 基准测试" width="100%">
</p>

---

## 一眼看过

- **`yolowpdf`（`0.3.0`）**：纯 Rust PDF 解析器，内置运行时分发的 `hw/` SIMD 加速（64 位位缓冲自研 RFC 1951 Inflate + 16B 宽拷贝、AVX2/SSSE3 双半字节 `vpshufb` PDF 词法扫描、AVX2 8×8 AAN JPEG IDCT、AVX2 PNG Up 预测器反滤波——全部收敛在 `hw/` 内，词法扫描与 `FlateDecode` 提取路径通过 Linux MMU `PROT_NONE` 保护页零越界验证）、递归 X-Y 切分多栏版面重建、表格、原生二维 LaTeX 公式与矩阵重建（`pmatrix`/`cases`/`\binom` + Viterbi HMM 文本/公式切分）、原编码无损图片导出、[`yolow64`](https://crates.io/crates/yolow64) **`0.5`** SIMD Base64 Data URL 编码（`PdfImage::data_url`）以及扫描页检测。**不依赖任何模型**。
- **`yolowpdf-ocr`（`0.3.0`）**：纯 Rust 扫描页 OCR 引擎，CPU 侧搭载 **AVX2+FMA GEMM 微内核 + 持久化线程池 + 流式 BF16 safetensors 读取**，GPU 侧支持**通用多代 NVIDIA CUDA**（**3 档内置 PTX 覆盖 Pascal `sm_61`、Volta/Turing RTX 20 `sm_70/75` 与 Ampere/Ada/Hopper/Blackwell RTX 30/40/50 `sm_80..sm_120` 原生 BF16 Tensor Core MMA**、SM 数量自适应分块、Det/Rec/Layout/Formula 全程驻留显存）。`Quality::Accurate` 默认接入完整训完的 [**`YolowOCR-Suite v4`**](https://huggingface.co/YOLOW92/yolowocr-v4)（Apache-2.0，多语种 4 模型套件 663M / 1,329 MB；含 Latin 共 5 模型 721M / 1,445.1 MB BF16），`Quality::Fast` 走 [**`YolowOCR-Suite v2`**](https://huggingface.co/YOLOW92/yolowocr-v2)（MIT，多语种 4 模型套件 109.6 MB / 含 Latin 共 5 模型 115.8 MB），`Quality::Auto` 按空闲显存自动选（≥ 2.5 GiB 选 `v4`，否则选 `v2`），并完整兼容上游 `PP-OCRv6` / `PP-DocLayoutV3` / `PP-FormulaNet_plus-L`。
- **精简 API**：`extract`、`extract_with`，以及 `PageOcr` trait。
- **宽松许可证且自包含**：运行时依赖均为宽松许可证；PDF 核心没有本地库，也没有模型运行时。
- **工具链与授权**：Rust 1.89 或更新，edition 2024。MIT 许可证（见 [LICENSE](../LICENSE)、[THIRD-PARTY.md](../THIRD-PARTY.md)、[UPSTREAM.md](../UPSTREAM.md)）。

## 故事

PageSift 是一个抓取和正文抽取引擎。它的 PDF 分支一开始只有一个要求：把互联网上拿到的 PDF 变成干净的 Markdown，不要让每台机器都装一套本地 PDF 工具链。

真实文件并不干净：坏的 `xref`、对象流、加密流、没有 `ToUnicode` 的 CID 字体、多栏排版、表格、二维数学公式、图片、扫描页。处理这些问题最后长成了一个独立的 PDF 阅读器：文件结构、字体、版面、表格、公式、图片，再留一个 OCR 接口。扫描页又需要 OCR，于是有了第二个 crate，并配套在 Hugging Face 发布了开源 BF16 模型套件（Apache-2.0 套件 [`YOLOW92/yolowocr-v4`](https://huggingface.co/YOLOW92/yolowocr-v4) 与从零训练的 MIT 套件 [`YOLOW92/yolowocr-v2`](https://huggingface.co/YOLOW92/yolowocr-v2)）。

这份代码从 PageSift 1.2.4（提交 `07a7053e`）提取出来，由版权持有人以 MIT 重新授权，成为独立的 `yolowpdf` 工作区（并作为上游依赖供 PageSift 使用）。核心处理带文字层的文档；可选 OCR crate 让扫描页通过同一接口进入处理流程。解析快或输出非空，并不意味着困难页面一定被正确理解。

---

## 安装

已发布到 crates.io：

```toml
[dependencies]
yolowpdf = "0.3"

# 可选扫描页 OCR：
yolowpdf-ocr = "0.3"
```

---

## 开源模型套件（`YolowOCR-Suite v4` 与 `v2`）

所有 BF16 safetensors 模型均以宽松开源协议发布于 Hugging Face：

### 1. [`YOLOW92/yolowocr-v4`](https://huggingface.co/YOLOW92/yolowocr-v4) — 旗舰 XL/Ultra 套件（`Quality::Accurate`，Apache-2.0，多语种 4 模型套件 662.8M / 1,328.7 MB；含 Latin 共 5 模型 720.8M / 1,445.1 MB）

| 模型目录 | 任务 | 架构与输入 | 参数量 / 体积（BF16） | 验证集指标 |
|---|---|---|---:|---|
| `det_v4_xl/` | 文字检测 | `pp_ocrv6_medium_det`，1024px（`18k` 步） | 47.40M / **95.2 MB** | `F1=0.9392`（`P=0.9107`, `R=0.9696`） |
| `rec_v4_ultra/` | 多语种识别 | 10L SVTR `h=512`，`3×48×W`（18,710 字，`35k` 步） | 67.45M / **135.4 MB** | `1-CER=0.9635`, `EM=38.7%` |
| `rec_v4_latin_ultra/` | 英文/拉丁识别 | 10L SVTR `h=512`，`3×48×W`（254 字，`18k` 步） | 57.98M / **116.4 MB** | `1-CER=0.9634`, `EM=39.0%` |
| `layout_v4_xl/` | 版面分析 | HGNetV2-B6 `800×800`，`d=384`，8L 解码器（`14k` 步） | 116.96M / **235.0 MB** | `F1_all=0.9319`, `F1_formula=0.9807`, `plain_fp=0.00/pg` |
| `formula_v4_ultra/` | LaTeX 公式识别 | 24L SAM-ViT-Large `448×896` + 12L 解码器 + MTP-4（`20k` 步） | 430.98M / **863.1 MB** | `mean_sim=0.8730`, `spe=0.9407`, `hwe=0.8819`, `tau=4.43×` |

### 2. [`YOLOW92/yolowocr-v2`](https://huggingface.co/YOLOW92/yolowocr-v2) — 轻量高速套件（`Quality::Fast`，MIT，多语种 4 模型套件 109.6 MB / 含 Latin 共 5 模型 115.8 MB）

| 模型目录 | 任务 | 输入尺寸 | 体积（BF16） | 说明 |
|---|---|---|---:|---|
| `det_v2/` | 文字检测 | 动态（短边 736） | **5.05 MB** | LCNetV4 + RepLKFPN + DB Head |
| `rec_v2_multi/` | 多语种文字识别 | `3×48×W` | **10.74 MB** | LCNetV4 + SVTR + CTC（18,710 字符表） |
| `rec_v2_latin/` | 英文/拉丁轻量识别 | `3×48×W` | **6.24 MB** | LCNetV4 + SVTR + CTC（254 字符表） |
| `layout_s_v2/` | 版面分析 | `640×640` | **26.81 MB** | HGNetV2 + 1 层混合编码器 + 3 层 150 查询解码器 |
| `formula_v2_rect_mtp/` | LaTeX 公式识别 | `224×672` | **66.99 MB** | 8 层矩形 SAM-ViT + 6 层解码器 + 无损 MTP-4 |

过渡版 v3 权重保留归档于 [`YOLOW92/yolowocr-v3`](https://huggingface.co/YOLOW92/yolowocr-v3)。

```bash
huggingface-cli download YOLOW92/yolowocr-v4 --local-dir ./yolowocr-v4
huggingface-cli download YOLOW92/yolowocr-v2 --local-dir ./yolowocr-v2
```

`V4_*`、`V2_*`、`V3_*` 及上游 `PP-OCRv6` / `PP-DocLayoutV3` / `PP-FormulaNet_plus-L` 的锁定提交号、文件大小和 SHA-256 均已内置于 `crates/yolowpdf-ocr/src/models.rs`。

---

## 通用多代 NVIDIA GPU 架构支持（`yolowpdf-gpu`）

`yolowpdf-gpu` 在 Linux 上运行时直接通过 `dlopen("libcuda.so.1")` 调用 CUDA 驱动 API 加载 PTX，**无需本机安装 CUDA Toolkit**（非 Unix 平台不可用，自动回退至 CPU），内置 3 档预编译 PTX（经 CUDA 13.0 `cuLinkCreate_v2` 在 `sm_61..sm_120` 共 9 档目标架构上完成 PTX→SASS 链接验证，编译期 SASS 均为 **0 字节栈帧 / 0 寄存器溢出**）：

| PTX 档位 | 目标 NVIDIA 显卡架构 | 核心算子特性 |
|---|---|---|
| `kernels_sm61.ptx` | Pascal（`sm_61`：GTX 1060 / 1070 / 1080 Ti / P40） | 零溢出 FP32 分块 GEMM、LayerNorm/GELU/Softmax 与融合注意力内核、全流程显存驻留 `BatchExec` |
| `kernels_sm70.ptx` | Volta & Turing（`sm_70`、`sm_75`：V100 / T4 / RTX 2060–2080 Ti） | 独立线程调度（`shfl.sync`）、SM 数量自适应网格分块 |
| `kernels_sm80.ptx` | Ampere / Ada / Hopper / Blackwell（`sm_80/86/89/90/100/120`：A100 / L4 / H100 / B200 / RTX 30 / 40 / 50） | **原生 BF16 Tensor Core MMA**（`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`）、启动 MMA 自检、老驱动自动回退 `sm_70` |

---

## 用法

### 1. PDF 转 Markdown

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read("document.pdf")?;
    let doc = yolowpdf::extract(&bytes)?;

    println!("{}", doc.markdown);
    println!("页数: {}", doc.pages.len());
    println!("扫描件: {}", doc.scanned);
    Ok(())
}
```

### 2. 带资源限制、图片导出与 Base64 Data URL

```rust
use std::time::Duration;

let opts = yolowpdf::Options {
    timeout: Some(Duration::from_secs(30)),
    images: yolowpdf::ImageOptions {
        markdown: true,
        export: true, // 导出原编码图片字节并支持生成 Base64 data_url()
        ..Default::default()
    },
    ..Default::default()
};

let doc = yolowpdf::extract_with(&bytes, &opts)?;
for img in &doc.images {
    if let Some(uri) = img.data_url() {
        println!("{} ({}) -> {} chars", img.file_name(), img.mime_type(), uri.len());
    }
}
for warning in &doc.warnings {
    eprintln!("warning: {warning}");
}
```

`PdfDocument` 给出整篇 Markdown、逐页 Markdown、元数据、页质量、图片引用（`file_name()`、`mime_type()`、`data_url()`）、文档警告和 OCR 报告。`Error` 有 `Malformed`、`Encrypted`、`TooLarge`、`Timeout`；解析器 panic 会被接住并作为错误返回，不会带崩调用方。

### 3. 扫描页 OCR

```rust
use std::sync::Arc;
use yolowpdf_ocr::{Device, ModelSuite, Quality, RecScript};
use yolowpdf_ocr::pdf::{PdfOcr, PdfOcrConfig};

// 缓存自动路由（Fast 走 v2 轻量；Accurate 走完整 v4 XL/Ultra；Auto 在空闲显存 >= 2.5 GiB 时自动选 v4）：
let cfg = PdfOcrConfig::new(cache_root)
    .suite(ModelSuite::Yolow)    // 或 ModelSuite::Paddle
    .quality(Quality::Auto)      // Fast | Accurate | Auto
    .script(RecScript::Multi)    // 或 RecScript::Latin
    .device(Device::Gpu { index: 0 })
    .formulas(true);
let engine = Arc::new(PdfOcr::new(cfg));

// 也可以直接指定本地模型目录：
// let engine = Arc::new(PdfOcr::from_dirs(
//     "yolowocr-v4/det_v4_xl".into(),
//     "yolowocr-v4/rec_v4_ultra".into(),
//     Some(("yolowocr-v4/layout_v4_xl".into(), "yolowocr-v4/formula_v4_ultra".into())),
//     Device::Gpu { index: 0 },
// )?);

let opts = yolowpdf::Options {
    ocr: Some(engine),
    ..Default::default()
};

let doc = yolowpdf::extract_with(&bytes, &opts)?;
```

`PdfOcr::from_dirs` 会立即加载指定模型；使用配置创建的 `PdfOcr::new` 则在首次 OCR 请求时加载。GPU 打不开时退回 CPU，并带回原因。模型由调用方下载，不随仓库分发。完整接口见 [`docs/API.md`](API.md)。

并发是文档级的：一次 `extract_with` 处理一份文档；要吞吐就多线程/多进程跑多份。OCR 引擎内部有 GPU 批调度，多个文档 worker 可以喂同一张卡。

---

## 性能

以下是公开 olmOCR-bench 数据上的探索性测试，机器为 `i7-10700`（8 核 16 线程）、15 GB 内存、`GTX 1070`（8 GB `sm_61`）。所有 `0.3.0` 数据均为 [2026-12-02 实测报告](../benchmarks/results/2026-12-02/report.md) 中的 3 轮中位值（注：同目录存档的 `olmocr-all-summary.json` 与 `pdfjs-summary.json` 记录的是最快单轮摘要，中位轮汇总见 `report.md`）；历史 `0.2.x` / `0.1.2` 与竞品基线引用同机的 [2026-11-26](../benchmarks/results/2026-11-26/report.md) 与 [2026-11-09](../benchmarks/results/2026-11-09/report.md) 报告。峰值内存是单 worker 的 cgroup 峰值，不是进程总 RSS。

Docling 受时间上限截断，未完成页面在评分时计失败，分数混合了质量和完成率。评分使用 `YOLOWPDF_FAST_MATH=1`（尚未验证严格等价性的公式预筛），**不能称为严格官方分**。完成数、吞吐和分数越高越好，时间和内存越低越好。

### 1. 纯文本 PDF（CPU）：olmOCR-bench（1,269 页电子版，7,295 项测试）

| 工具 | 完成 ↑ | wall ↓ | 页/s ↑ | p50 ↓ | p95 ↓ | 峰值内存 ↓ | 评分 ↑ | 不含 baseline ↑ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **yolowpdf 0.3.0**（`hw/` SIMD，3 轮中位） | **1269/1269** | **0.481 s** | **2,637** | **2.78 ms** | **7.18 ms** | **24.0 MB** | **0.695** | **0.634** |
| yolowpdf 0.2.0（2026-11-26） | 1269/1269 | 0.562 s | 2,256 | 3.4 ms | 10.1 ms | 37.8 MB | 0.695 | 0.634 |
| yolowpdf 0.1.2（2026-11-09） | 1269/1269 | 0.668 s | 1,900 | 3.2 ms | 9.0 ms | 24.3 MB | 0.592 | 0.510 |
| pypdf | 1213/1269 | 15.285 s | 79.4 | 73.9 ms | 233.5 ms | 186 MB | 0.385 | 0.271 |
| MarkItDown | 1204/1269 | 88.469 s | 13.6 | 172.8 ms | 518.2 ms | 1,171 MB | 0.373 | 0.258 |
| pymupdf4llm | 1213/1269 | 184.933 s | 6.56 | 845.6 ms | 1,980.5 ms | 600 MB | 0.489 | 0.396 |
| Docling GPU（截断） | 589/1269 | 185.150 s | 3.18 | 364.2 ms | 1,823.8 ms | 2,323 MB | 0.116 | 0.046 |
| Docling CPU（截断） | 89/1269 | 185.840 s | 0.48 | 1,317.1 ms | 12,149.1 ms | 2,745 MB | 0.012 | 0.000 |

`0.3.0` 相比 `0.2.0` 吞吐提升 **+16.9%**（`0.562 s → 0.481 s`），p50 / p95 下降 **-18.2% / -28.9%**，单 worker 峰值内存降低 **-36.5%**（`37.8 → 24.0 MB`，未舍入 `23.95 MB` 为 `-36.6%`），评分 **100% 比特等价**（`5,170` 项通过：`arxiv_math 0.6505`、`headers_footers 0.7316`、`multi_column 0.7161`、`table_tests 0.5930`、`long_tiny_text 0.4796`、`baseline 0.9992`）。

### 2. 扫描件与公式 OCR（CPU 与 GPU）：`old_scans` + `old_scans_math`（134 页，1,118 项测试）

<p align="center">
  <img src="figures/ocr-bench.svg" alt="yolowpdf-ocr 0.3.0 CPU 与 GPU 基准测试" width="100%">
</p>

| 工具与版本 | 模型与设备 | 完成 ↑ | wall ↓ | 页/s ↑ | 峰值内存 ↓ | 评分 ↑ | 不含 baseline ↑ | `old_scans` ↑ | `old_scans_math` ↑ |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **yolowpdf-ocr 0.3.0** | **v2 多语（16 MB），GPU 纯文字**（4w，98.2% GPU） | **134/134** | **32.905 s** | **4.072** | 636 MB | 0.3897 | 0.0846 | 0.1692 | 0.0000 |
| **yolowpdf-ocr 0.3.0** | **v2 多语（16 MB），CPU 纯文字**（10w） | **134/134** | 105.401 s | 1.271 | **599 MB** | 0.3897 | 0.0846 | 0.1692 | 0.0000 |
| **yolowpdf-ocr 0.3.0** | **v2 全套（110 MB），GPU + 公式**（4w，99.7% GPU） | **134/134** | **125.224 s** | **1.070** | 789 MB | **0.4799** | **0.2199** | 0.1559 | **0.2838** |
| **yolowpdf-ocr 0.3.0** | **v2 全套（110 MB），CPU + 公式**（7w，AVX2+FMA） | **134/134** | **248.199 s** | **0.540** | 712 MB | **0.4799** | **0.2199** | 0.1559 | **0.2838** |
| **yolowpdf-ocr 0.3.0** | **v4 XL+Ultra（231 MB），GPU 纯文字**（2w，99.6% GPU） | **134/134** | 228.624 s | 0.586 | 987 MB | **0.3954** | **0.0932** | **0.1863** | 0.0000 |
| **yolowpdf-ocr 0.3.0** | **v4 全套（663M / 1,329 MB），GPU + 公式**（1w，5.0 GB 显存） | **134/134** | 475.327 s | 0.282 | 2,259 MB | **0.4660** | **0.1991** | **0.1863** | 0.2118 |
| **yolowpdf-ocr 0.3.0** | **上游 Paddle v1（892 MB），GPU + 公式**（2w） | **134/134** | **234.015 s** | **0.573** | 1,919 MB | **0.5435** | **0.3152** | **0.2243** | **0.4061** |
| yolowpdf-ocr 0.2.0 | v2 全套（110 MB），GPU + 公式（历史） | 134/134 | 367.664 s | 0.364 | 939 MB | 0.4799 | 0.2199 | 0.1559 | 0.2838 |
| yolowpdf-ocr 0.2.0 | v2 全套（110 MB），CPU + 公式（历史） | 134/134 | 388.367 s | 0.345 | 831 MB | 0.4799 | 0.2199 | 0.1559 | 0.2838 |
| yolowpdf-ocr 0.2.0 | 上游 Paddle v1（892 MB），GPU + 公式（历史） | 134/134 | 882.395 s | 0.152 | 2,225 MB | 0.5428 | 0.3143 | 0.2224 | 0.4061 |
| Docling OCR GPU（截断） | 默认（上限 154.8 s） | 64/134 | 155.163 s | 0.412 | 4,083 MB | 0.2251 | 0.0989 | 0.1977 | 0.0000 |
| Docling OCR CPU（截断） | 默认（上限 154.8 s） | 14/134 | 155.749 s | 0.090 | 2,543 MB | 0.0519 | 0.0257 | 0.0513 | 0.0000 |

`0.3.0` 核心实测结论：
- **同权重引擎跨代提速（全部 7 轮共 938 次扫描页推理 0 回退、0 报错）：**
  - **GPU + 公式（`v2` 全套）：** 提速 **2.94×**（`367.7 s → 125.2 s`，**99.7% GPU 利用率**，内存 `-16%`）。
  - **GPU + 公式（`v1` 上游 Paddle）：** 提速 **3.77×**（`882.4 s → 234.0 s`，**98.2% GPU 利用率**，内存 `-14%`）。
  - **GPU 纯文字（`v2` 多语）：** 提速 **+41.4%**（`46.5 s → 32.9 s`，**`4.072 页/s`**）。
  - **CPU + 公式（`v2` 全套）：** 纯 CPU 提速 **1.56×**（`388.4 s → 248.2 s`，内存 `-14%`），得益于 AVX2+FMA GEMM 微内核与持久化线程池。
- **CPU 与 GPU 质量严格一致：** `v2` 纯文字（`0.3897`，223/1,118 通过）与 `v2` 全套含公式（`0.4799`，346/1,118 通过）在 CPU 与 GPU 上**评分 100.00% 完全一致**；`v4` 全套含公式抽检（`old_scans_math/1_pg10.pdf`、`2_pg349.pdf`）在 CPU 与 GPU 间**逐字节一致**。
- **`YolowOCR-Suite v4` 优势与如实边界：** `layout_v4_xl` 将纯文本页的公式误检框从 `v2` 的 `600` 个降至 **98 页仅 1 个**（`0.01/页`），因此开启版面与公式后 `old_scans` 保持 **`0.1863 → 0.1863` 零退化**（领先 `v2+math` `0.1559` 达 +3.04 pp）；表 2 实测的 `v4` 全套 4 模型组合（`det` + 多语种 `rec` + `layout` + `formula`，合计 **663M 参数 / 1,329 MB**，不含 58M 专用 Latin 识别模型；全套 5 模型合计 721M / 1,445.1 MB）在 8 GB GTX 1070（仅 FP32 `sm_61`）上显存仅 `5.0 GB` 零回退跑完，在 RTX 30/40/50（`sm_80+`）上可进一步启用原生 BF16 Tensor Core 加速。在密集习题页上 `layout_v4_xl` 的框召回相对保守（`old_scans_math 0.2118`，而 `formula_v4_ultra` 搭配 `PP-DocLayoutV3` 可达 `0.3100`）；追求最高公式召回的用户可选用 `ModelSuite::Paddle` + `Quality::Fast`（即表 2 实测的 892 MB `small` 组合，在 `0.3.0` 上已提速 3.77× 至 `234 s`；`Quality::Auto` 在空闲显存 ≥ 2.5 GiB 时默认选用 `medium` 组合）。详细分析见 [2026-12-02 报告](../benchmarks/results/2026-12-02/report.md)。

### 3. 难题 PDF（CPU）：`pdf.js` 语料库（1,089 份）

<p align="center">
  <img src="figures/hard-pdfs.svg" alt="pdf.js 难题 PDF 基准测试" width="100%">
</p>

| 工具 | 完成 ↑ | wall ↓ | 份/s ↑ | p50 ↓ | 峰值内存 ↓ |
|:---|---:|---:|---:|---:|---:|
| **yolowpdf 0.3.0**（3 轮中位） | 830/1089 | **0.709 s** | **1,170** | 0.54 ms | **101 MB** |
| yolowpdf 0.2.0（2026-11-26，3 轮中位） | 830/1089 | 0.737 s | 1,126 | **0.2 ms** | 102 MB |
| pymupdf4llm | 841/1089 | 640.861 s | 1.31 | 445.3 ms | 4,094 MB |

`pymupdf4llm` 的 `pdf.js` 轮次使用 NTFS；两次运行 I/O 条件不同，不是受控对比。

---

## 架构与实现

<p align="center">
  <img src="figures/architecture.svg" alt="yolowpdf 0.3.0 5 阶段架构图" width="100%">
</p>

1. **SIMD 文件核心**：扁平直索 `SlotTable`、`xref` 表和流、对象流、坏文件修复、加密、AVX2/SSSE3 双半字节 `vpshufb` 词法器、自研 64 位位缓冲 RFC 1951 Flate 与纯 Rust Brotli（`brotli-decompressor`）、AVX2 8×8 AAN JPEG IDCT、JPEG 2000、JBIG2、CCITT、PNG（AVX2 Up 预测器）、TIFF、WebP。
2. **字体和文字**：Type1、TrueType、CFF、Type3、CID 字体、`ToUnicode`、预定义 CMap、没有 `ToUnicode` 的 CJK 字符集、CTAN `mathabx` / `CMBR*` 数学字体支持、字形宽度和文本矩阵。
3. **版面**：段落、标题、递归 X-Y 切分多栏阅读顺序、页眉页脚、列表、图片、页质量检查。
4. **表格、公式和图片**：有框线、booktabs 风格横线、无框线对齐；原生二维 LaTeX 公式、分式、根式、矩阵与二项式重建及 Viterbi HMM 正文/公式切分；原编码导出图片并由 [`yolow64`](https://crates.io/crates/yolow64) `0.5` 提供 SIMD Base64 Data URL 编码。
5. **OCR**：核心 crate 定义 `PageOcr` trait；`yolowpdf-ocr` 以纯 Rust 实现，支持 [`YolowOCR-Suite v4`](https://huggingface.co/YOLOW92/yolowocr-v4)（Apache-2.0）/ [`v2`](https://huggingface.co/YOLOW92/yolowocr-v2)（MIT）或上游 `PP-OCRv6` / `PP-DocLayoutV3` / `PP-FormulaNet_plus-L`，在 AVX2+FMA CPU 或通用多代 NVIDIA CUDA（`sm_61..sm_120`，`sm_80+` 启用原生 BF16 Tensor Core MMA）上运行，失败时自动退回并报告原因。

核心 crate 不依赖模型运行时，OCR crate 是可选的。

---

## 正确性和边界

- 所有输入都有上限：输入大小、页数、单个流解压后大小、单文件时间；`page_limit` 只处理前 N 页。
- `yolowpdf` 中所有 `unsafe` SIMD 内核严格隔离于 `crates/yolowpdf/src/hw/`（启用 `#![deny(unsafe_op_in_unsafe_fn)]`），词法扫描与 `FlateDecode` 提取路径通过 Linux MMU `PROT_NONE` 保护页边界测试（`crates/yolowpdf/tests/safety.rs`）验证零越界读取。
- 流过滤器（`ASCII85`、`ASCIIHex`、`RunLength`、`Crypt` 以及 `PNG`/`TIFF` 预测器）在预分配或扩容前检查输出预算上限。
- `extract_with` 接住解析器 panic；坏文件返回 `Error`。
- 扫描页检测、OCR 状态、GPU 回退及部分失败均附在返回文档中，不会吞掉。
- `cargo test --profile release-fast --workspace` 覆盖解析、SIMD 保护页安全、字体、表格、二维公式、AVX2+FMA CPU GEMM、多代 CUDA/MMA 模拟、LaTeX PDA 括号配平、MTP-4 投机解码一致性、压力测试和 fuzz 回归。
- `cargo fmt --check`、`cargo clippy --workspace --all-targets -- -D warnings` 与 `cargo deny --config .github/deny.toml check` 通过。

## 基准

- 方法和命令：[`benchmarks/README.md`](../benchmarks/README.md)
- 工具版本和环境：[`benchmarks/tools.lock.md`](../benchmarks/tools.lock.md)
- 最新 0.3.0 / v4 与 CPU/GPU 引擎大横评报告：[`benchmarks/results/2026-12-02/`](../benchmarks/results/2026-12-02/report.md)
- 0.2.1 / v3 OCR 实测报告：[`benchmarks/results/2026-11-27/`](../benchmarks/results/2026-11-27/report.md)
- 0.2.0 / v2 实测报告：[`benchmarks/results/2026-11-26/`](../benchmarks/results/2026-11-26/report.md)
- 上一轮 0.1.2 / 竞品基线结果：[`benchmarks/results/2026-11-09/`](../benchmarks/results/2026-11-09/report.md)
- SVG 图表生成脚本：[`benchmarks/figures/generate.py`](../benchmarks/figures/generate.py)
- 数据只下载、不再分发：olmOCR-bench（ODC-BY 1.0，官方评分代码 Apache-2.0）和 `pdf.js` 测试集（Apache-2.0）。

## 更新日志

见 [CHANGELOG.md](../CHANGELOG.md)。

## `yolow*` 生态组件

全部 `yolow*` crate 均为独立维护、**MIT 许可**的纯 Rust 库（Rust 1.89+，无需原生 C 工具链），既是 [PageSift](https://github.com/YOLOW92/pagesift) 的核心依赖，也可单独集成使用：

- [`yolow64`](https://github.com/YOLOW92/yolow64) — 硬件加速 Base64 编解码库（AVX-512 / AVX2 / NEON，支持流式与多核并行）
- [`yolowzstd`](https://github.com/YOLOW92/yolowzstd) — 硬件加速 Zstandard（RFC 8878）编解码库，内置零依赖多核并行帧引擎
- [`yolowhtml`](https://github.com/YOLOW92/yolowhtml) — 零拷贝 Arena HTML5 解析器、两阶段网页正文提取与 Markdown 渲染引擎
- [`yolowpdf`](https://github.com/YOLOW92/yolowpdf) — SIMD PDF 转 Markdown 解析库与纯 Rust CUDA/CPU OCR 引擎 *（当前库）*
- [`yolowdoc`](https://github.com/YOLOW92/yolowdoc) — 纯 Rust 办公文档、电子书、压缩包、邮件与数据库转 Markdown 解析库
- [`yolowsyntax`](https://github.com/YOLOW92/yolowsyntax) — 硬件加速 tree-sitter 解析运行时与 41 种语言代码大纲提取器

## 许可证

MIT。见 [LICENSE](../LICENSE)。第三方声明：[THIRD-PARTY.md](../THIRD-PARTY.md)。来源说明：[UPSTREAM.md](../UPSTREAM.md)。
