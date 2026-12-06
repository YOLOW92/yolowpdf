<div align="center">

# yolowpdf

**Zero-Native-Dependency SIMD PDF-to-Markdown Library & Pure-Rust Multi-Gen CUDA OCR Engine**

[**English**](README.md) · [**简体中文**](docs/README.zh-CN.md) · [**API Reference**](docs/API.md) · [**Models v4**](https://huggingface.co/YOLOW92/yolowocr-v4) · [**Models v2**](https://huggingface.co/YOLOW92/yolowocr-v2) · [**Benchmarks**](benchmarks/README.md)

[![Crates.io](https://img.shields.io/crates/v/yolowpdf.svg)](https://crates.io/crates/yolowpdf)
[![Docs.rs](https://docs.rs/yolowpdf/badge.svg)](https://docs.rs/yolowpdf)
[![Hugging Face v4](https://img.shields.io/badge/HuggingFace-YOLOW92%2Fyolowocr--v4-yellow.svg)](https://huggingface.co/YOLOW92/yolowocr-v4)
[![Hugging Face v2](https://img.shields.io/badge/HuggingFace-YOLOW92%2Fyolowocr--v2-yellow.svg)](https://huggingface.co/YOLOW92/yolowocr-v2)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust: 1.89+](https://img.shields.io/badge/rust-1.89%2B-orange.svg)](Cargo.toml)

</div>

A PDF-to-Markdown library and OCR engine in Rust, extracted from [PageSift](https://github.com/YOLOW92/pagesift). It reads the PDF file format from the ground up: **no Poppler, MuPDF, PDFium, or other native C/C++ PDF library**.

<p align="center">
  <img src="docs/figures/hero-pdf-bench.svg" alt="yolowpdf 0.3.0 Born-Digital PDF Benchmark" width="100%">
</p>

---

## At a Glance

- **`yolowpdf` (`0.3.0`)**: Pure-Rust PDF parser with runtime-dispatched `hw/` SIMD acceleration (64-bit bit-buffer RFC 1951 Inflate with 16B wildcopy, AVX2/SSSE3 2-nibble `vpshufb` PDF byte-class lexer, AVX2 8×8 AAN JPEG IDCT, AVX2 PNG Up predictor unfiltering — all isolated in `hw/`, with Linux MMU `PROT_NONE` guard-page boundary tests covering the lexer and `FlateDecode` extraction path), recursive X-Y cut multi-column layout reconstruction, tables, native 2-D LaTeX formulas & matrices (`pmatrix`/`cases`/`\binom` + HMM text/math segmentation), zero-reencode image export, [`yolow64`](https://crates.io/crates/yolow64) **`0.5`** SIMD Base64 Data URL generation (`PdfImage::data_url`), and scanned-page detection. **Zero model dependencies.**
- **`yolowpdf-ocr` (`0.3.0`)**: Pure-Rust OCR engine on CPU (**AVX2+FMA GEMM microkernel + persistent thread pool + streaming BF16 safetensors**) and **universal NVIDIA CUDA** (**3-tier embedded PTX covering Pascal `sm_61`, Volta/Turing RTX 20 `sm_70/75`, and Ampere/Ada/Hopper/Blackwell RTX 30/40/50 `sm_80..sm_120` with native BF16 Tensor Core MMA**, SM-count adaptive tiling, and 100% GPU-resident Det/Rec/Layout/Formula execution). Routes `Quality::Accurate` to the converged [**`YolowOCR-Suite v4`**](https://huggingface.co/YOLOW92/yolowocr-v4) (Apache-2.0, 663M / 1,329 MB multilingual 4-model suite; 721M / 1,445.1 MB all 5 models), `Quality::Fast` to [**`YolowOCR-Suite v2`**](https://huggingface.co/YOLOW92/yolowocr-v2) (MIT, 109.6 MB multilingual 4-model suite / 115.8 MB all 5 models), and `Quality::Auto` by free VRAM (≥ 2.5 GiB → `v4`, else `v2`), with full compatibility for upstream `PP-OCRv6` / `PP-DocLayoutV3` / `PP-FormulaNet_plus-L`.
- **Minimal API**: `extract`, `extract_with`, and the `PageOcr` trait.
- **Permissive & Self-Contained**: Runtime dependencies are permissive; the PDF core has no native library and no model runtime.
- **Toolchain & License**: Rust 1.89 or newer, edition 2024. MIT licensed (see [LICENSE](LICENSE), [THIRD-PARTY.md](THIRD-PARTY.md), and [UPSTREAM.md](UPSTREAM.md)).

## Story

PageSift is a crawler and content-extraction engine. Its PDF path began with a simple requirement: take a PDF found in the wild and return clean Markdown, without installing a native PDF stack on every machine.

The files were not clean. They had broken `xref` tables, object streams, encrypted streams, CID fonts without a `ToUnicode` map, multi-column layouts, tables, 2-D math formulas, images, and scanned pages. Handling them grew into a standalone PDF reader: file structure, fonts, layout, tables, math, images, and a hook for OCR. Scanned pages then needed an OCR engine, which became the second crate—paired with our open-source BF16 model suites on Hugging Face (Apache-2.0 [`YOLOW92/yolowocr-v4`](https://huggingface.co/YOLOW92/yolowocr-v4) and from-scratch MIT [`YOLOW92/yolowocr-v2`](https://huggingface.co/YOLOW92/yolowocr-v2)).

That work became `yolowpdf`: the PDF reader and OCR engine extracted from PageSift 1.2.4 (commit `07a7053e`), now in an independent MIT-licensed workspace (and used upstream by PageSift as a dependency). The core handles documents with a text layer; the optional OCR crate gives scanned pages a path through the same interface. Neither a fast parse nor nonempty output guarantees that a difficult page was understood.

---

## Install

Published on crates.io:

```toml
[dependencies]
yolowpdf = "0.3"

# Optional OCR for scanned pages:
yolowpdf-ocr = "0.3"
```

---

## Open-Source Models (`YolowOCR-Suite v4` & `v2`)

All BF16 safetensors models are trained with permissive open-source licenses and published on Hugging Face:

### 1. [`YOLOW92/yolowocr-v4`](https://huggingface.co/YOLOW92/yolowocr-v4) — Flagship XL/Ultra Suite (`Quality::Accurate`, Apache-2.0, 662.8M / 1,328.7 MB multilingual 4-model suite · 720.8M / 1,445.1 MB all 5 models)

| Model Directory | Task | Architecture & Input | Params / Size (BF16) | Validation Metric |
|---|---|---|---:|---|
| `det_v4_xl/` | Text Detection | `pp_ocrv6_medium_det`, 1024px (`18k` steps) | 47.40M / **95.2 MB** | `F1=0.9392` (`P=0.9107`, `R=0.9696`) |
| `rec_v4_ultra/` | Multilingual Recognition | 10L SVTR `h=512`, `3×48×W` (18,710 vocab, `35k`) | 67.45M / **135.4 MB** | `1-CER=0.9635`, `EM=38.7%` |
| `rec_v4_latin_ultra/` | Latin/English Recognition | 10L SVTR `h=512`, `3×48×W` (254 vocab, `18k`) | 57.98M / **116.4 MB** | `1-CER=0.9634`, `EM=39.0%` |
| `layout_v4_xl/` | Document Layout | HGNetV2-B6 `800×800`, `d=384`, 8L Dec (`14k`) | 116.96M / **235.0 MB** | `F1_all=0.9319`, `F1_formula=0.9807`, `plain_fp=0.00/pg` |
| `formula_v4_ultra/` | LaTeX Formula Recognition | 24L SAM-ViT-Large `448×896` + 12L Dec + MTP-4 (`20k`) | 430.98M / **863.1 MB** | `mean_sim=0.8730`, `spe=0.9407`, `hwe=0.8819`, `tau=4.43×` |

### 2. [`YOLOW92/yolowocr-v2`](https://huggingface.co/YOLOW92/yolowocr-v2) — Compact Lightweight Suite (`Quality::Fast`, MIT, 109.6 MB multilingual 4-model suite / 115.8 MB all 5 models)

| Model Directory | Task | Input | Size (BF16) | Notes |
|---|---|---|---:|---|
| `det_v2/` | Text Detection | Dynamic (min 736) | **5.05 MB** | LCNetV4 + RepLKFPN + DB Head |
| `rec_v2_multi/` | Multilingual Recognition | `3×48×W` | **10.74 MB** | LCNetV4 + SVTR + CTC (18,710 vocab) |
| `rec_v2_latin/` | Fast Latin/English Recognition | `3×48×W` | **6.24 MB** | LCNetV4 + SVTR + CTC (254 vocab) |
| `layout_s_v2/` | Document Layout | `640×640` | **26.81 MB** | HGNetV2 + 1L HybridEncoder + 3L 150-Query Decoder |
| `formula_v2_rect_mtp/` | LaTeX Formula Recognition | `224×672` | **66.99 MB** | 8L Rect SAM-ViT + 6L Decoder + lossless MTP-4 |

Intermediate v3 weights remain archived at [`YOLOW92/yolowocr-v3`](https://huggingface.co/YOLOW92/yolowocr-v3).

```bash
huggingface-cli download YOLOW92/yolowocr-v4 --local-dir ./yolowocr-v4
huggingface-cli download YOLOW92/yolowocr-v2 --local-dir ./yolowocr-v2
```

Pinned revisions, file sizes, and SHA-256 digests for `V4_*`, `V2_*`, `V3_*`, and upstream `PP-OCRv6` / `PP-DocLayoutV3` / `PP-FormulaNet_plus-L` live in `crates/yolowpdf-ocr/src/models.rs`.

---

## Universal NVIDIA GPU Architecture Support (`yolowpdf-gpu`)

`yolowpdf-gpu` loads PTX on Linux at runtime via `dlopen("libcuda.so.1")` through the CUDA driver API — **no CUDA toolkit installation required** (non-Unix platforms are unsupported and fall back to CPU) — and embeds 3 compiled PTX tiers whose PTX→SASS linking is verified with **0 bytes stack frame / 0 register spills** in compiled SASS across all 9 target architectures (`sm_61`..`sm_120`) via CUDA 13.0 `cuLinkCreate_v2`:

| PTX Tier | Target NVIDIA Architectures | Key Kernel Features |
|---|---|---|
| `kernels_sm61.ptx` | Pascal (`sm_61`: GTX 1060 / 1070 / 1080 Ti / P40) | Zero-spill FP32 tiled GEMM, LayerNorm/GELU/Softmax & fused attention kernels, GPU-resident `BatchExec` |
| `kernels_sm70.ptx` | Volta & Turing (`sm_70`, `sm_75`: V100 / T4 / RTX 2060–2080 Ti) | Independent thread scheduling (`shfl.sync`), SM-count adaptive tiling |
| `kernels_sm80.ptx` | Ampere, Ada, Hopper & Blackwell (`sm_80/86/89/90/100/120`: A100 / L4 / H100 / B200 / RTX 30 / 40 / 50) | **Native BF16 Tensor Core MMA** (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`), startup MMA self-test, automatic fallback to `sm_70` on older drivers |

---

## Usage

### 1. PDF to Markdown

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read("document.pdf")?;
    let doc = yolowpdf::extract(&bytes)?;

    println!("{}", doc.markdown);
    println!("pages: {}", doc.pages.len());
    println!("scanned: {}", doc.scanned);
    Ok(())
}
```

### 2. With Resource Limits, Images, and Base64 Data URLs

```rust
use std::time::Duration;

let opts = yolowpdf::Options {
    timeout: Some(Duration::from_secs(30)),
    images: yolowpdf::ImageOptions {
        markdown: true,
        export: true, // export raw image bytes & enable Base64 data_url()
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

`PdfDocument` exposes the whole Markdown, per-page Markdown, metadata, page quality, image references (`file_name()`, `mime_type()`, `data_url()`), document warnings, and an OCR report. `Error` is `Malformed`, `Encrypted`, `TooLarge`, or `Timeout`; a parser panic is caught and returned as an error instead of taking the caller down.

### 3. OCR for Scanned Pages

```rust
use std::sync::Arc;
use yolowpdf_ocr::{Device, ModelSuite, Quality, RecScript};
use yolowpdf_ocr::pdf::{PdfOcr, PdfOcrConfig};

// Managed cache routing (Fast -> v2 Light; Accurate -> full v4 XL/Ultra; Auto -> v4 if >=2.5 GiB free VRAM):
let cfg = PdfOcrConfig::new(cache_root)
    .suite(ModelSuite::Yolow)    // or ModelSuite::Paddle
    .quality(Quality::Auto)      // Fast | Accurate | Auto
    .script(RecScript::Multi)    // or RecScript::Latin
    .device(Device::Gpu { index: 0 })
    .formulas(true);
let engine = Arc::new(PdfOcr::new(cfg));

// Or pass explicit local model directories directly:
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

`PdfOcr::from_dirs` loads the supplied models immediately. `PdfOcr::new` with a configuration loads them on the first OCR request instead. A GPU that cannot start falls back to CPU and reports the reason. Models are downloaded by the caller and are not bundled. See [`docs/API.md`](docs/API.md) for the full surface.

Concurrency is document-level: one `extract_with` call processes one document; run multiple calls on multiple threads or processes for throughput. The OCR engine has its own GPU batch scheduler, so several document workers can feed one GPU.

---

## Performance

These exploratory runs use public olmOCR-bench data on one machine (`i7-10700` 8C/16T, 15 GB RAM, `GTX 1070` 8 GB `sm_61`). All `0.3.0` rows report the 3-run median from the [2026-12-02 grand benchmark report](benchmarks/results/2026-12-02/report.md) (note: the archived `olmocr-all-summary.json` and `pdfjs-summary.json` under `benchmarks/results/2026-12-02/` record the fastest individual run, while median summaries are in `report.md`); prior `0.2.x` / `0.1.2` and competitor rows are from the [2026-11-26](benchmarks/results/2026-11-26/report.md) and [2026-11-09](benchmarks/results/2026-11-09/report.md) reports on the same machine. Peak MB is the largest per-worker cgroup memory peak, not total RSS.

Docling ran last with a time cap; unfinished pages count as failed tests, so its reported scores combine completion and quality. Scoring used `YOLOWPDF_FAST_MATH=1` (an unverified math prefilter), so these are **not certified official scores**. Higher completion, throughput, and score are better; lower time and memory are better.

### 1. Born-Digital PDFs (CPU): olmOCR-bench (1,269 Pages, 7,295 Tests)

| Tool | Completed ↑ | Wall s ↓ | Pages/s ↑ | p50 ms ↓ | p95 ms ↓ | Peak MB ↓ | Score ↑ | No-baseline ↑ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **yolowpdf 0.3.0** (`hw/` SIMD, median of 3) | **1269/1269** | **0.481** | **2,637** | **2.78** | **7.18** | **24.0** | **0.695** | **0.634** |
| yolowpdf 0.2.0 (2026-11-26) | 1269/1269 | 0.562 | 2,256 | 3.4 | 10.1 | 37.8 | 0.695 | 0.634 |
| yolowpdf 0.1.2 (2026-11-09) | 1269/1269 | 0.668 | 1,900 | 3.2 | 9.0 | 24.3 | 0.592 | 0.510 |
| pypdf | 1213/1269 | 15.285 | 79.4 | 73.9 | 233.5 | 186 | 0.385 | 0.271 |
| MarkItDown | 1204/1269 | 88.469 | 13.6 | 172.8 | 518.2 | 1,171 | 0.373 | 0.258 |
| pymupdf4llm | 1213/1269 | 184.933 | 6.56 | 845.6 | 1,980.5 | 600 | 0.489 | 0.396 |
| Docling GPU (capped) | 589/1269 | 185.150 | 3.18 | 364.2 | 1,823.8 | 2,323 | 0.116 | 0.046 |
| Docling CPU (capped) | 89/1269 | 185.840 | 0.48 | 1,317.1 | 12,149.1 | 2,745 | 0.012 | 0.000 |

In `0.3.0`, born-digital throughput rises **+16.9%** over `0.2.0` (`0.562 s → 0.481 s`), p50/p95 drop **-18.2% / -28.9%**, and peak worker RAM drops **-36.5%** (`37.8 → 24.0 MB`, or `-36.6%` unrounded at `23.95 MB`) with **100% bit-exact score** (`5,170` passed: `arxiv_math 0.6505`, `headers_footers 0.7316`, `multi_column 0.7161`, `table_tests 0.5930`, `long_tiny_text 0.4796`, `baseline 0.9992`).

### 2. Scanned PDFs & Math OCR (CPU & GPU): `old_scans` + `old_scans_math` (134 Pages, 1,118 Tests)

<p align="center">
  <img src="docs/figures/ocr-bench.svg" alt="yolowpdf-ocr 0.3.0 CPU & GPU Benchmark" width="100%">
</p>

| Tool & Version | Models & Device | Completed ↑ | Wall s ↓ | Pages/s ↑ | Peak MB ↓ | Score ↑ | No-base ↑ | `old_scans` ↑ | `old_scans_math` ↑ |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **yolowpdf-ocr 0.3.0** | **v2 Multi (16 MB), GPU text** (`4w`, 98.2% GPU) | **134/134** | **32.905** | **4.072** | 636 | 0.3897 | 0.0846 | 0.1692 | 0.0000 |
| **yolowpdf-ocr 0.3.0** | **v2 Multi (16 MB), CPU text** (`10w`) | **134/134** | 105.401 | 1.271 | **599** | 0.3897 | 0.0846 | 0.1692 | 0.0000 |
| **yolowpdf-ocr 0.3.0** | **v2 Full (110 MB), GPU + math** (`4w`, 99.7% GPU) | **134/134** | **125.224** | **1.070** | 789 | **0.4799** | **0.2199** | 0.1559 | **0.2838** |
| **yolowpdf-ocr 0.3.0** | **v2 Full (110 MB), CPU + math** (`7w`, AVX2+FMA) | **134/134** | **248.199** | **0.540** | 712 | **0.4799** | **0.2199** | 0.1559 | **0.2838** |
| **yolowpdf-ocr 0.3.0** | **v4 XL+Ultra (231 MB), GPU text** (`2w`, 99.6% GPU) | **134/134** | 228.624 | 0.586 | 987 | **0.3954** | **0.0932** | **0.1863** | 0.0000 |
| **yolowpdf-ocr 0.3.0** | **v4 Full (663M / 1,329 MB), GPU + math** (`1w`, 5.0 GB VRAM) | **134/134** | 475.327 | 0.282 | 2,259 | **0.4660** | **0.1991** | **0.1863** | 0.2118 |
| **yolowpdf-ocr 0.3.0** | **Upstream Paddle v1 (892 MB), GPU + math** (`2w`) | **134/134** | **234.015** | **0.573** | 1,919 | **0.5435** | **0.3152** | **0.2243** | **0.4061** |
| yolowpdf-ocr 0.2.0 | v2 Full (110 MB), GPU + math (prior) | 134/134 | 367.664 | 0.364 | 939 | 0.4799 | 0.2199 | 0.1559 | 0.2838 |
| yolowpdf-ocr 0.2.0 | v2 Full (110 MB), CPU + math (prior) | 134/134 | 388.367 | 0.345 | 831 | 0.4799 | 0.2199 | 0.1559 | 0.2838 |
| yolowpdf-ocr 0.2.0 | Upstream Paddle v1 (892 MB), GPU + math (prior) | 134/134 | 882.395 | 0.152 | 2,225 | 0.5428 | 0.3143 | 0.2224 | 0.4061 |
| Docling OCR GPU (capped) | default (cap 154.8 s) | 64/134 | 155.163 | 0.412 | 4,083 | 0.2251 | 0.0989 | 0.1977 | 0.0000 |
| Docling OCR CPU (capped) | default (cap 154.8 s) | 14/134 | 155.749 | 0.090 | 2,543 | 0.0519 | 0.0257 | 0.0513 | 0.0000 |

Key takeaways from `0.3.0`:
- **Massive engine speedups on identical weights (0 fallbacks, 0 errors across all 7 runs):**
  - **GPU + math (`v2` Full):** **2.94× faster** (`367.7 s → 125.2 s`, **99.7% GPU util**, peak RAM `-16%`).
  - **GPU + math (`v1` Upstream Paddle):** **3.77× faster** (`882.4 s → 234.0 s`, **98.2% GPU util**, peak RAM `-14%`).
  - **GPU text (`v2` Multi):** **+41.4% faster** (`46.5 s → 32.9 s`, **`4.072 pages/s`**).
  - **CPU + math (`v2` Full):** **1.56× faster** on pure CPU (`388.4 s → 248.2 s`, peak RAM `-14%`) via AVX2+FMA GEMM microkernels and persistent thread pool.
- **CPU vs GPU quality parity:** `v2` text (`0.3897`, 223/1,118 passed) and `v2` full+math (`0.4799`, 346/1,118 passed) achieve **100.00% identical scores on CPU and GPU**; `v4` full+math spot-checks (`old_scans_math/1_pg10.pdf`, `2_pg349.pdf`) are **byte-for-byte identical** between CPU and GPU.
- **`YolowOCR-Suite v4` strengths & transparent trade-offs:** `layout_v4_xl` cuts plain-text false-positive `$$` blocks from `600` (`v2`) to **`1` across 98 plain-text pages** (`0.01/pg`), preserving `old_scans` at **`0.1863 → 0.1863`** (+3.04 pp over `v2-math` `0.1559`); on GTX 1070 (`sm_61`, FP32-only), the benchmarked 4-model `v4 Full` pipeline (`det` + multilingual `rec` + `layout` + `formula`, **663M params / 1,329 MB**, excluding the 58M dedicated Latin recognizer; all 5 published models total 721M / 1,445.1 MB) fits inside `5.0 GB` VRAM with 0 fallbacks (and scales further on RTX 30/40/50 via `sm_80+` native BF16 Tensor Cores). On dense exercise-list math scans, `layout_v4_xl` is more conservative on box recall (`old_scans_math 0.2118`, vs `0.3100` for `formula_v4_ultra` paired with `PP-DocLayoutV3`); users seeking maximum math recall can select `ModelSuite::Paddle` + `Quality::Fast` (the 892 MB `small` combination benchmarked at `234 s` on `0.3.0`, 3.77× faster; `Quality::Auto` defaults to the `medium` combination when ≥ 2.5 GiB free VRAM is available). Full diagnostics in [benchmarks/results/2026-12-02/report.md](benchmarks/results/2026-12-02/report.md).

### 3. Stress & Hard PDFs (CPU): `pdf.js` Corpus (1,089 Files)

<p align="center">
  <img src="docs/figures/hard-pdfs.svg" alt="pdf.js Hard PDFs Benchmark" width="100%">
</p>

| Tool | Completed ↑ | Wall s ↓ | Files/s ↑ | p50 ms ↓ | Peak MB ↓ |
|:---|---:|---:|---:|---:|---:|
| **yolowpdf 0.3.0** (median of 3) | 830/1089 | **0.709** | **1,170** | 0.54 | **101** |
| yolowpdf 0.2.0 (2026-11-26, median of 3) | 830/1089 | 0.737 | 1,126 | **0.2** | 102 |
| pymupdf4llm | 841/1089 | 640.861 | 1.31 | 445.3 | 4,094 |

The `pymupdf4llm` `pdf.js` run used an NTFS mount; the runs had different I/O conditions and are not a controlled comparison.

---

## How It Works

<p align="center">
  <img src="docs/figures/architecture.svg" alt="yolowpdf 0.3.0 5-Stage Architecture" width="100%">
</p>

1. **SIMD file core.** Flat direct-indexed `SlotTable`, `xref` tables and streams, object streams, damaged-file repair, encryption, AVX2/SSSE3 2-nibble `vpshufb` lexer, self-written 64-bit bit-buffer RFC 1951 Flate plus pure-Rust Brotli (`brotli-decompressor`), AVX2 8×8 AAN JPEG IDCT, JPEG 2000, JBIG2, CCITT, PNG (AVX2 Up predictor), TIFF, and WebP images.
2. **Fonts and text.** Type1, TrueType, CFF, Type3, CID fonts, `ToUnicode`, predefined CMaps, CJK collections without `ToUnicode`, CTAN `mathabx` / `CMBR*` math font support, glyph widths, and text matrices.
3. **Layout.** Paragraphs, headings, recursive X-Y cut multi-column reading order, headers and footers, lists, figures, and page-quality checks.
4. **Tables, math, and images.** Ruled grids, booktabs-style rules, borderless alignment; native 2-D LaTeX formula, fraction, radical, matrix, and binomial reconstruction with Viterbi HMM prose/math segmentation; original-encoding image export and [`yolow64`](https://crates.io/crates/yolow64) `0.5` SIMD Base64 Data URL encoding.
5. **OCR.** `PageOcr` is a trait in the core crate. `yolowpdf-ocr` implements it in pure Rust with [`YolowOCR-Suite v4`](https://huggingface.co/YOLOW92/yolowocr-v4) (Apache-2.0) / [`v2`](https://huggingface.co/YOLOW92/yolowocr-v2) (MIT) or upstream `PP-OCRv6` / `PP-DocLayoutV3` / `PP-FormulaNet_plus-L`, on AVX2+FMA CPU or universal multi-gen NVIDIA CUDA (`sm_61`..`sm_120` with native BF16 Tensor Core MMA on `sm_80+`) with automatic fallback.

The core crate never depends on a model runtime. The OCR crate is optional.

---

## Correctness and Limits

- Every input is bounded: input size, page count, decompressed stream size, and per-file time. `page_limit` processes only the first N pages.
- All `unsafe` SIMD kernels in `yolowpdf` live strictly inside `crates/yolowpdf/src/hw/` under `#![deny(unsafe_op_in_unsafe_fn)]`, with Linux MMU `PROT_NONE` guard-page boundary tests (`crates/yolowpdf/tests/safety.rs`) covering the lexer and `FlateDecode` extraction path against over-reads.
- Stream filters (`ASCII85`, `ASCIIHex`, `RunLength`, `Crypt`, and `PNG`/`TIFF` predictors) verify output budgets before reserving or resizing buffers.
- Parser panics are caught in `extract_with`; malformed files return `Error`.
- Scanned-page detection, OCR status, and GPU fallbacks/partial failures are attached to the returned document, not swallowed.
- `cargo test --profile release-fast --workspace` covers parser, SIMD guard-page safety, fonts, tables, 2-D math, AVX2+FMA CPU GEMM, multi-gen CUDA/MMA simulation, LaTeX PDA balancing, MTP-4 speculative decoding parity, stress cases, and fuzz regressions.
- `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo deny --config .github/deny.toml check` pass.

## Benchmarks

- Method and commands: [`benchmarks/README.md`](benchmarks/README.md).
- Tool versions and environments: [`benchmarks/tools.lock.md`](benchmarks/tools.lock.md).
- Latest 0.3.0 / v4 + CPU/GPU engine grand report: [`benchmarks/results/2026-12-02/`](benchmarks/results/2026-12-02/report.md).
- 0.2.1 / v3 OCR report: [`benchmarks/results/2026-11-27/`](benchmarks/results/2026-11-27/report.md).
- 0.2.0 / v2 report: [`benchmarks/results/2026-11-26/`](benchmarks/results/2026-11-26/report.md).
- Prior 0.1.2 / competitor baseline report: [`benchmarks/results/2026-11-09/`](benchmarks/results/2026-11-09/report.md).
- SVG chart generator: [`benchmarks/figures/generate.py`](benchmarks/figures/generate.py).
- Data are downloaded, not redistributed: olmOCR-bench (ODC-BY 1.0, official scoring code Apache-2.0) and the `pdf.js` test corpus (Apache-2.0).

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## `yolow*` Ecosystem

All `yolow*` crates are independent, MIT-licensed pure-Rust libraries (Rust 1.89+, zero C toolchain dependencies) that power [PageSift](https://github.com/YOLOW92/pagesift) and can be used standalone:

- [`yolow64`](https://github.com/YOLOW92/yolow64) — SIMD/assembly Base64 codec (AVX-512 / AVX2 / NEON, streaming & parallel)
- [`yolowzstd`](https://github.com/YOLOW92/yolowzstd) — Hardware-accelerated Zstandard (RFC 8878) codec with multi-core parallel frames
- [`yolowhtml`](https://github.com/YOLOW92/yolowhtml) — Zero-copy Arena HTML5 parser, two-stage main-content extractor & Markdown engine
- [`yolowpdf`](https://github.com/YOLOW92/yolowpdf) — SIMD PDF-to-Markdown library & pure-Rust CUDA/CPU OCR engine *(this crate)*
- [`yolowdoc`](https://github.com/YOLOW92/yolowdoc) — Pure-Rust Office, e-book, archive, email & database document-to-Markdown parsers
- [`yolowsyntax`](https://github.com/YOLOW92/yolowsyntax) — Hardware-accelerated tree-sitter runtime & 41-language code outline extractor

## License

MIT. See [LICENSE](LICENSE). Third-party notices: [THIRD-PARTY.md](THIRD-PARTY.md). Upstream provenance: [UPSTREAM.md](UPSTREAM.md).
