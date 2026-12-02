# Changelog

All notable changes are listed here. The project follows [Semantic Versioning](https://semver.org/).

## 0.3.0

Major performance, hardware, and model upgrade across the entire workspace (`yolowpdf`, `yolowpdf-infer`, `yolowpdf-gpu`, `yolowpdf-ocr`).

### PDF Core (`yolowpdf`) — Runtime-Dispatched `hw/` SIMD Acceleration
- **Lifted `forbid(unsafe_code)` → `#![deny(unsafe_op_in_unsafe_fn)]`** with all unsafe SIMD/pointer kernels strictly isolated in `crates/yolowpdf/src/hw/` and verified by Linux MMU `PROT_NONE` guard-page boundary tests (`crates/yolowpdf/tests/safety.rs`).
- **Self-written RFC 1951/1950 Inflate (`hw/inflate.rs`):** 64-bit Variant-4 bit-buffer, 11-bit adaptive-root canonical Huffman tables, 16-byte wildcopy with `STEP16` overlap, tolerant PDF partial-output + raw/zlib fallback + prefix early-stop; wired into `file/filter.rs`, `image/decode/file/png.rs`, and `tiff.rs`.
- **SIMD PDF Lexer & PNG Predictor (`hw/scan.rs`):** Langdale & Lemire 2-nibble `vpshufb` AVX2/SSSE3 PDF byte-class scanner wired into `lexer.rs` + AVX2 PNG Up predictor unfiltering.
- **AVX2 8×8 AAN JPEG IDCT (`hw/jpeg.rs`):** 8-wide vectorized 8×8 AAN IDCT with in-register transpose and clamping wired into `image/decode/jpeg/idct.rs`.
- **`yolow64` `0.5.2`:** Upgraded [`yolow64`](https://crates.io/crates/yolow64) from `0.4.0` to `0.5.2` for Base64 Data URL generation.

### CPU Inference Engine (`yolowpdf-infer`)
- **AVX2+FMA GEMM microkernel & persistent thread pool:** Eliminated per-op thread spawn overhead and accelerated FP32/BF16 linear & convolution layers on x86-64 CPUs.
- **BF16-native streaming `Weights::from_file`:** Streams tensors directly from disk without buffering entire safetensors files in RAM.
- **Exact softmax underflow parity:** Fixed `hw::softmax_row` exact `0.0` underflow parity with scalar/GPU paths.

### Universal Multi-Generation NVIDIA GPU Backend (`yolowpdf-gpu` + `kernels/`)
- **3-tier embedded PTX (`sm_61`..`sm_120`):** Compiles cleanly with **0 bytes stack frame / 0 register spills across all 9 NVIDIA architectures** (`sm_61` Pascal GTX 10, `sm_70/75` Volta/Turing RTX 20, `sm_80/86/89/90/100/120` Ampere/Ada/Hopper/Blackwell RTX 30/40/50), verified via CUDA 13.0 `cuLinkCreate_v2`.
- **Native BF16 Tensor Core MMA on `sm_80+`:** `mma_nt_bf16` kernel using `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, startup MMA self-test, SM-count adaptive grid tiling (`ATTR_SM_COUNT`), and automatic `sm_80 → sm_70` fallback for older drivers.
- **100% GPU-resident `BatchExec` pipeline:** Full GPU primitives for Layout (HGNetV2 + HybridEncoder + DETR Decoder) and Formula (SAM-ViT + mBART Decoder + MTP-4) keeping ViT encoder memory in VRAM throughout decoding.

### OCR Engine & Open-Source `YolowOCR-Suite v4` (`yolowpdf-ocr`)
- **Published [`YOLOW92/yolowocr-v4`](https://huggingface.co/YOLOW92/yolowocr-v4) (Apache-2.0 BF16, 720.77M params / 1,445.1 MB, pinned rev `3f44be17`):**
  - `det_v4_xl` (95.2 MB, 1024px, `F1=0.9392`), `rec_v4_ultra` (135.4 MB, 10L SVTR `h=512`, `1-CER=0.9635`), `rec_v4_latin_ultra` (116.4 MB, `1-CER=0.9634`), `layout_v4_xl` (235.0 MB, HGNetV2-B6 `800×800`, `F1_all=0.9319`, `plain_fp=0.00/pg`), and `formula_v4_ultra` (863.1 MB, 24L SAM-ViT-Large `448×896` + 12L Dec + MTP-4, `mean_sim=0.8730`, `tau=4.43×`).
- **Default routing update:** `Quality::Accurate` routes to full `YolowOCR-Suite v4`; `Quality::Auto` selects `v4` when free GPU VRAM ≥ 2.5 GiB, otherwise `v2` (`Quality::Fast`).
- **VRAM cap & LaTeX hardening:** Added Rec batch VRAM budget cap (`REC_BATCH_WORK_CAP = 512 MiB`, `MAX_REC_BATCH = 64`), online suffix-cycle loop guard, deterministic LaTeX PDA closer (including `&`/`\\` cell boundaries), `\operatorname{v e r s}` space collapsing, and `\qquad R` command-letter spacing preservation.

### Measured (`2026-12-02`, `i7-10700` / 15 GB / `GTX 1070`, `YOLOWPDF_FAST_MATH=1`)
- **Born-digital PDFs (`olmocr-all`, 1,269p, CPU):** `1269/1269` in **`0.481 s`** (**`2,637 pages/s`**, **+16.9%** vs 0.2.0 `0.562 s`), p50 `2.78 ms` (-18.2%), p95 `7.18 ms` (-28.9%), peak RAM **`24.0 MB`** (-36.6%), bit-exact score **`0.6950`**.
- **Hard PDFs (`pdf.js`, 1,089 files, CPU):** `830/1089` in **`0.709 s`** (**`1,170 files/s`**), peak `100.9 MB`, 0 panics.
- **OCR CPU & GPU (`olmocr-scans`, 134p / 1,118 tests, 0 fallbacks, 0 errors):**
  - `yolowpdf-ocr-gpu` (`v2` text): `32.9 s` (**`4.072 p/s`**, **+41.4%** vs 0.2.0 `46.5 s`), score `0.3897` (**= CPU exact**).
  - `yolowpdf-ocr` (`v2` CPU text): `105.4 s` (`1.271 p/s`, `599 MB`), score `0.3897`.
  - `yolowpdf-ocr-math-gpu` (`v2` Full): **`125.2 s`** (**`1.070 p/s`**, **2.94× faster** than 0.2.0 `367.7 s`, 99.7% GPU util), score `0.4799` (**= CPU exact**).
  - `yolowpdf-ocr-math` (`v2` CPU Full): **`248.2 s`** (**`0.540 p/s`**, **1.56× faster** than 0.2.0 `388.4 s`, `712 MB`), score `0.4799`.
  - `yolowpdf-ocr-v4-gpu` (`v4` text): `228.6 s` (`0.586 p/s`, 99.6% GPU util), score **`0.3954`** (`old_scans 0.1863`).
  - `yolowpdf-ocr-v4-math-gpu` (`v4` Full, 721M): `475.3 s` (`5.0 GB` VRAM, 0 fallbacks), score **`0.4660`** (`old_scans 0.1863` with zero plain-text degradation, `1` FP box across 98 pages vs `600` in v2).
  - `yolowpdf-ocr-v1-math-gpu` (Upstream Paddle 892 MB): **`234.0 s`** (**3.77× faster** than 0.2.0 `882.4 s`), score **`0.5435`**.

## 0.2.1

### PDF Core (`yolowpdf`)
- **`yolow64` `0.4.0`:** Upgraded [`yolow64`](https://crates.io/crates/yolow64) from `0.3.0` to `0.4.0` for runtime-dispatched AVX-512 (VBMI2 / VBMI / BW), AVX2, and NEON SIMD Base64 acceleration in `PdfImage::data_url()`.

### OCR Engine & Open-Source v3 Weights (`yolowpdf-ocr`)
- **Open-Source `YolowOCR-Suite v3` (MIT BF16) on Hugging Face ([`YOLOW92/yolowocr-v3`](https://huggingface.co/YOLOW92/yolowocr-v3)):**
  - **Completed & enabled in `Quality::Accurate`:** `rec_v3_large` (44.72 MB, 38.4k steps, LCNetV4-L + 4L SVTR `h=256`, 18,710 vocab) and `rec_v3_latin_large` (35.20 MB, 18.0k steps, 254 vocab), pinned as `V3_REC_MULTI` and `V3_REC_LATIN` with SHA-256 digests in `models.rs`.
  - **Mid-schedule preview checkpoints (published as-is, not yet in default routing):** `det_v3_large` (44.20 MB, 6.6k/24k), `layout_l_v3` (67.03 MB, 4.3k/24k), and `formula_v3_pro` (255.20 MB, 15.8k/35k) were stopped by the compute budget before finishing their full schedules and are exposed as `V3_DET`, `V3_LAYOUT`, and `V3_FORMULA` for inspection and reproducibility.
- **Unified Model Routing & Builder API:** Added `ModelSuite::{Yolow, Paddle}` (default `Yolow`), `RecScript::{Multi, Latin}`, unified 4-model `ModelChoice` (`{ det, rec, layout, formula, suite, script, tier }` + `models(formulas)`), `select_models_with(...)`, and a fluent `PdfOcrConfig::new(root)` builder. `PdfOcr::from_dirs(...)` now reports the actual loaded directory/engine label in `OcrInfo`.
- **Formula LaTeX KaTeX Hardening:** `formula::to_latex` now rewrites `\boldmath` → `\mathbf` and collapses degenerate 3+ consecutive `\qquad`/`\quad`/`\ ` spacing runs.

### Measured (`2026-11-27`, `olmocr-scans` 134 pages / 1,118 tests, `YOLOWPDF_FAST_MATH=1`)
- **`det_v2 + rec_v3_large` (`Quality::Accurate`, GPU text, 49.5 MB):** `134/134` in `133.7 s`, peak `791.3 MB`, score **`0.3993`** (`no-base 0.0990`, **`old_scans 0.1958`**, **+2.66 pp** over v2 `0.1692`, matching Docling-GPU `0.1977` at 100% completion vs 47.8%).
- **`det_v2 + rec_v3_latin_large` (`Quality::Accurate` + Latin, GPU text, 40.3 MB):** `134/134` in `138.0 s`, peak `706.9 MB`, score `0.3948` (`no-base 0.0922`, **`old_scans 0.1844`**, **+1.71 pp** over v2 Latin `0.1673`).
- **Preview check diagnostics:** `formula_v3_pro` cut degenerate formula loops 6.4× (`116/860` → `4/190`, `2.1%`, `mtp_tau=3.94×`); `layout_l_v3` cut plain-text false-positive `$$` boxes 24× (`600` → `25`), though both remain incomplete mid-schedule checkpoints (see `benchmarks/results/2026-11-27/report.md`).

## 0.2.0

Consolidated release summarizing all changes since `0.1.2` across both `yolowpdf` (PDF core) and `yolowpdf-ocr` (pure-Rust OCR + open-source `YolowOCR-Suite v2` models).

### PDF Core (`yolowpdf`)
- **2-D Math & Matrix Reconstruction:** Native 2-D formula reconstruction (fractions, roots, sub/superscripts, big-operator limits, overlapping scripts) from glyph geometry with a bucketed spatial index; 2-D matrix/cases/binomial reconstruction (`pmatrix`, `bmatrix`, `vmatrix`, `Bmatrix`, `cases`, `\binom`); Ghostscript/dvips 1×1 `ImageMask` rule recovery for fraction and radical bars; 2-state Viterbi HMM text/math segmentation protecting inline units and prose.
- **Layout & Tables:** Recursive X-Y cut column detection with gutter checks for mixed 2/3-column pages, margin line numbers, and small-type multi-column text; faster lattice grid construction; full-page background rectangles are no longer treated as table frames.
- **Fonts & Encoding:** CTAN `mathabx` (`TeX-matha/b/x`) T1/Cork decoding, `CMBR*` non-bold handling, CMMI `0x0F`/`0xB2` and Greek `U+1D6B9`/`U+1D6F3` fixes; OML fix-up scoped strictly to 8-bit simple fonts.
- **Parsing Speed & Robustness:** Flat direct-indexed object `SlotTable`, zero-copy lexer and filter paths, reused inflate state, unified prefix-decoded Type1 `Length1` inflate path, 256-slot simple font lookup table, loop-invariant hoisting in text placement; long numeric tokens are no longer truncated and extreme glyph coordinates no longer overflow.

### OCR Engine & Open-Source v2 Models (`yolowpdf-ocr`)
- **Open-Source `YolowOCR-Suite v2` (BF16, MIT):** Published five from-scratch BF16 safetensors models on Hugging Face ([`YOLOW92/yolowocr-v2`](https://huggingface.co/YOLOW92/yolowocr-v2)): `det_v2` (5.05 MB), `rec_v2_multi` (10.74 MB, 18,710 vocab), `rec_v2_latin` (6.24 MB, 254 vocab), `layout_s_v2` (26.81 MB, 640×640 3L), and `formula_v2_rect_mtp` (66.99 MB, 224×672 rect + MTP-4) — **109.59 MB** full multilingual suite (**8.14× smaller** than the 892 MB upstream FP32 reference stack). Pinned revision, file sizes, and SHA-256 digests are registered in `yolowpdf_ocr::models::{V2_DET, V2_REC_MULTI, V2_REC_LATIN, V2_LAYOUT, V2_FORMULA}` with full backward compatibility for upstream `PP-OCRv6` / `PP-DocLayoutV3` / `PP-FormulaNet_plus-L`.
- **Rectangular Formula Encoder & Lossless MTP-4 Speculative Decoding:** Generalized `formula_enc` to rectangular vision inputs (e.g. `224×672`, decomposed `(14, 42)` relative attention, configurable `post_conv2_stride`), added `preprocess_to`, and implemented lossless batched Multi-Token Prediction (`MtpHead`) self-speculative greedy decoding in `formula::Decoder` (bit-for-bit identical to greedy decoding, ~3.1–3.5 ms/token on CPU).
- **Layout Threshold & Formula Box Deduplication:** `Layout::load` now honors `draw_threshold` from `inference.yml` (default `0.5`); `Math::formula_boxes` applies class-level IoU NMS deduplication while preserving reading order.

### Measured (`2026-11-26`, `YOLOWPDF_FAST_MATH=1` scoring)
- **Born-digital PDFs (`olmocr-all`, 1,269 pages, 7,295 tests, 16 workers):** `1269/1269` in **0.562 s** (**2,256.3 pages/s**, p50 3.4 ms, p95 10.1 ms, peak 37.8 MB); mean score **0.5915 → 0.6950** (`no-base` **0.5100 → 0.6341**, passed **3,484 → 5,170**; `arxiv_math` 0.0881 → 0.6505, `multi_column` 0.6821 → 0.7161, `long_tiny_text` 0.4525 → 0.4796, `table_tests` 0.5930, `headers_footers` 0.7316, `baseline` 0.9992).
- **Hard PDFs (`pdf.js`, 1,089 files, 16 workers, median of 3):** `830/1089` in **0.737 s** (1,125.8 files/s, p50 0.2 ms, peak 102.3 MB, 0 panics).
- **Scanned & Math OCR (`olmocr-scans`, 134 pages, 1,118 tests, `YolowOCR-Suite v2` BF16):**
  - `yolowpdf-ocr-latin-gpu` (text only): `134/134` in **37.562 s** (**3.567 p/s**, peak 628.2 MB, score 0.3891 / no-base 0.0837).
  - `yolowpdf-ocr-gpu` (text only): `134/134` in **46.548 s** (**2.879 p/s**, peak 665.2 MB, score 0.3897 / no-base 0.0846).
  - `yolowpdf-ocr` (CPU text only): `134/134` in **106.580 s** (**1.257 p/s**, peak 592.7 MB, score 0.3897 / no-base 0.0846).
  - `yolowpdf-ocr-math-gpu` (layout + formula): `134/134` in **367.664 s** (**0.364 p/s**, **2.40× faster** than v1 882.4 s; peak **938.5 MB**, **58% less** than v1 2,225 MB; score **0.4799** / no-base **0.2199**).
  - `yolowpdf-ocr-math` (CPU layout + formula): `134/134` in **388.367 s** (**0.345 p/s**, peak 831.2 MB, score **0.4799** / no-base **0.2199**).

## 0.1.2

- **Base64 Data URLs (`yolow64` 0.3):** `yolowpdf` now depends on [`yolow64`](https://crates.io/crates/yolow64) `0.3` and exposes `PdfImage::mime_type()` and `PdfImage::data_url()` to encode exported PDF images directly as `data:<mime>;base64,...` URIs for multimodal and LLM pipelines.
- **Documentation & Visualizations:** Redesigned `README.md` and `docs/README.zh-CN.md` with SVG benchmark and architecture diagrams (`docs/figures/`) generated by `benchmarks/figures/generate.py`.

## 0.1.1

PDF decoding now enforces its resource budget before allocation.

- **Predictors:** PNG/TIFF predictor row buffers are checked against the decode limit before `prev`/`cur` are allocated; `Columns`, `Colors` and `BitsPerComponent` arithmetic is checked, and the TIFF 1/2/4-bit component table is included in the budget.
- **Filters:** ASCII85, ASCIIHex, RunLength and Crypt verify the output limit before reserving, extending or resizing buffers, and return `TooLarge` instead of truncating.
- **Compatibility:** valid PDFs, including PNG filters 0–4 and TIFF 1/2/4/8/16-bit samples, decode to the same bytes. Corrupt inputs that previously parsed by accident can now return a format or size error.
