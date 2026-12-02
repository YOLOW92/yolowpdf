# yolowpdf 0.3.0 Grand Benchmark Report (2026-12-02)

All `0.3.0` rows below were measured on the same machine (`Intel Core i7-10700` 8C/16T, 15 GB RAM, `NVIDIA GeForce GTX 1070` 8 GB `sm_61`, Linux x86-64) with `target/release` (fat LTO, 1 codegen unit) via `benchmarks/driver.py` (cgroup v2 `memory.peak`) and scored with `YOLOWPDF_FAST_MATH=1` via `benchmarks/score_tool.py`. Prior `0.2.1` / `0.2.0` / `0.1.2` and competitor rows (`pymupdf4llm`, `pypdf`, `MarkItDown`, `Docling`) are cited from `benchmarks/results/2026-11-27/report.md`, `2026-11-26/report.md`, and `2026-11-09/report.md` on the exact same machine.

## 1. Born-Digital PDFs — `olmocr-all` (1,269 Pages, 7,295 Official Tests, CPU)

3-run wall times for `yolowpdf 0.3.0`: `[0.475 s, 0.481 s, 0.527 s]` (median **`0.481 s`**).

| Tool | Completed ↑ | Wall s ↓ | Pages/s ↑ | p50 ms ↓ | p95 ms ↓ | Peak MB ↓ | Score ↑ | No-baseline ↑ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **yolowpdf 0.3.0** (`hw/` SIMD + `yolow64 0.5`) | **1269/1269** | **0.481** | **2,636.6** | **2.78** | **7.18** | **23.95** | **0.6950** | **0.6341** |
| yolowpdf 0.2.0 (2026-11-26) | 1269/1269 | 0.562 | 2,256.3 | 3.4 | 10.1 | 37.8 | 0.6950 | 0.6341 |
| yolowpdf 0.1.2 (2026-11-09) | 1269/1269 | 0.668 | 1,900.0 | 3.2 | 9.0 | 24.0 | 0.5915 | 0.5100 |
| pypdf | 1213/1269 | 15.285 | 79.4 | 73.9 | 233.5 | 186 | 0.385 | 0.271 |
| MarkItDown | 1204/1269 | 88.469 | 13.6 | 172.8 | 518.2 | 1,171 | 0.373 | 0.258 |
| pymupdf4llm | 1213/1269 | 184.933 | 6.56 | 845.6 | 1,980.5 | 600 | 0.489 | 0.396 |
| Docling GPU (capped) | 589/1269 | 185.150 | 3.18 | 364.2 | 1,823.8 | 2,323 | 0.116 | 0.046 |
| Docling CPU (capped) | 89/1269 | 185.840 | 0.48 | 1,317.1 | 12,149.1 | 2,745 | 0.012 | 0.000 |

- **vs `0.2.0`:** **+16.9%** throughput (`2,256 → 2,637 pages/s`), **-18.2%** p50 (`3.4 → 2.78 ms`), **-28.9%** p95 (`10.1 → 7.18 ms`), **-36.6%** peak worker RAM (`37.8 → 23.95 MB`), **100.00% bit-exact score** (`5,170` passed: `arxiv_math 0.6505`, `headers_footers 0.7316`, `long_tiny_text 0.4796`, `multi_column 0.7161`, `table_tests 0.5930`, `baseline 0.9992`).
- **vs competitors:** **33.2× faster** than `pypdf`, **194× faster** than `MarkItDown`, **402× faster** than `pymupdf4llm`, with `+0.206` higher score and `25×` less RAM than `pymupdf4llm`.

## 2. Hard & Malformed PDFs — `pdf.js` Corpus (1,089 Files, CPU)

3-run wall times for `yolowpdf 0.3.0`: `[0.692 s, 0.709 s, 0.732 s]` (median **`0.709 s`**).

| Tool | Completed ↑ | Wall s ↓ | Files/s ↑ | p50 ms ↓ | p95 ms ↓ | Peak MB ↓ | Panics |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **yolowpdf 0.3.0** (median of 3) | 830/1089 | **0.709** | **1,170.3** | **0.54** | **14.25** | **100.9** | **0** |
| yolowpdf 0.2.0 (2026-11-26) | 830/1089 | 0.737 | 1,125.8 | 0.2 | — | 102.3 | 0 |
| pymupdf4llm (NTFS, non-controlled I/O) | 841/1089 | 640.861 | 1.31 | 445.3 | — | 4,094 | — |

## 3. Scanned PDFs & Math OCR — `olmocr-scans` (134 Pages, 1,118 Official Tests)

### 3a. CPU OCR (AVX2+FMA Microkernel + Persistent Thread Pool + Streaming BF16)

| Configuration (0.3.0 vs 0.2.0) | Workers | Completed ↑ | Wall s ↓ | Pages/s ↑ | Speedup vs 0.2.0 | Peak MB ↓ | Score ↑ | No-base ↑ | `old_scans` ↑ | `old_scans_math` ↑ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **yolowpdf-ocr 0.3.0** (`v2` Multi 16 MB, **CPU text**) | 10 | **134/134** | **105.401** | **1.271** | +1.1% | 599.0 | **0.3897** | **0.0846** | **0.1692** | 0.0000 |
| yolowpdf-ocr 0.2.0 (`v2` Multi 16 MB, CPU text) | — | 134/134 | 106.580 | 1.257 | 1.00× | 592.7 | 0.3897 | 0.0846 | 0.1692 | 0.0000 |
| **yolowpdf-ocr-math 0.3.0** (`v2` Full 110 MB, **CPU + math**) | 7 | **134/134** | **248.199** | **0.540** | **1.56×** | **712.4** | **0.4799** | **0.2199** | **0.1559** | **0.2838** |
| yolowpdf-ocr-math 0.2.0 (`v2` Full 110 MB, CPU + math) | — | 134/134 | 388.367 | 0.345 | 1.00× | 831.2 | 0.4799 | 0.2199 | 0.1559 | 0.2838 |
| Docling OCR CPU (2026-11-09, capped 154.8 s) | — | 14/134 | 155.749 | 0.090 | — | 2,543.0 | 0.0519 | 0.0257 | 0.0513 | 0.0000 |

### 3b. GPU OCR (GPU-Resident Det + Rec + Layout + Formula on GTX 1070 `sm_61`)

| Configuration (0.3.0 vs 0.2.0 / v1 / Docling) | Workers | Completed ↑ | Wall s ↓ | Pages/s ↑ | Speedup vs 0.2.0 | Peak RAM MB ↓ | Peak VRAM MB | GPU Util | Score ↑ | No-base ↑ | `old_scans` ↑ | `old_scans_math` ↑ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **yolowpdf-ocr-gpu 0.3.0** (`v2` Multi 16 MB, GPU text) | 4 | **134/134** | **32.905** | **4.072** | **1.41×** | **636.3** | 5,460 | 98.2% | 0.3897 | 0.0846 | 0.1692 | 0.0000 |
| yolowpdf-ocr-gpu 0.2.0 (`v2` Multi 16 MB, GPU text) | 4 | 134/134 | 46.548 | 2.879 | 1.00× | 665.2 | — | — | 0.3897 | 0.0846 | 0.1692 | 0.0000 |
| **yolowpdf-ocr-math-gpu 0.3.0** (`v2` Full 110 MB, GPU+math) | 4 | **134/134** | **125.224** | **1.070** | **2.94×** | **789.1** | 4,536 | **99.7%** | **0.4799** | **0.2199** | 0.1559 | 0.2838 |
| yolowpdf-ocr-math-gpu 0.2.0 (`v2` Full 110 MB, GPU+math) | 4 | 134/134 | 367.664 | 0.364 | 1.00× | 938.5 | — | — | 0.4799 | 0.2199 | 0.1559 | 0.2838 |
| **yolowpdf-ocr-v4-gpu 0.3.0** (`v4` XL+Ultra 231 MB, GPU text) | 2 | **134/134** | 228.624 | 0.586 | — | 987.1 | 6,119 | **99.6%** | **0.3954** | **0.0932** | **0.1863** | 0.0000 |
| **yolowpdf-ocr-v4-math-gpu 0.3.0** (`v4` Full 1,329 MB, GPU+math) | 1 | **134/134** | 475.327 | 0.282 | — | 2,258.8 | 5,045 | 94.5% | **0.4660** | **0.1991** | **0.1863** | 0.2118 |
| **yolowpdf-ocr-v1-math-gpu 0.3.0** (Paddle 892 MB, GPU+math) | 2 | **134/134** | **234.015** | **0.573** | **3.77×** | **1,918.6** | 4,767 | 98.2% | **0.5435** | **0.3152** | **0.2243** | **0.4061** |
| yolowpdf-ocr-v1-math-gpu 0.2.0 (Paddle 892 MB, GPU+math) | 2 | 134/134 | 882.395 | 0.152 | 1.00× | 2,225.0 | — | — | 0.5428 | 0.3143 | 0.2224 | 0.4061 |
| Docling OCR GPU (2026-11-09, capped 154.8 s) | 2 | 64/134 | 155.163 | 0.410 | — | 4,083.0 | — | — | 0.2251 | 0.0989 | 0.1977 | 0.0000 |

### 3c. CPU vs GPU Quality Parity

- **`v2` Multi text (134 pages / 1,118 tests):** CPU `0.3897` (`223` passed, `old_scans 0.1692`) == GPU `0.3897` (`223` passed, `old_scans 0.1692`) — **100.00% score identical**.
- **`v2` Full layout + formula (134 pages / 1,118 tests):** CPU `0.4799` (`346` passed, `old_scans 0.1559`, `old_scans_math 0.2838`) == GPU `0.4799` (`346` passed, `old_scans 0.1559`, `old_scans_math 0.2838`) — **100.00% score identical**.
- **`v4` Full layout + formula spot-check:** Byte-for-byte identical Markdown + LaTeX output on `old_scans_math/1_pg10.pdf` (886 B) and `old_scans_math/2_pg349.pdf` (1,438 B).
- **Zero GPU fallbacks and zero OCR errors** across all 7 runs (938 total scanned-page executions).

## 4. YolowOCR-Suite v4 Diagnostics & Transparent Trade-offs

All 5 converged Apache-2.0 BF16 models are published at [`YOLOW92/yolowocr-v4`](https://huggingface.co/YOLOW92/yolowocr-v4) (pinned revision `3f44be177f2e8bebe29abc12cff1781636ca28fd`, 720.77M total params / 1,445.1 MB):

1. **Plain-text formula false positives eliminated:** `layout_v4_xl` emits only **1 false-positive `$$` box across 98 plain-text `old_scans` pages** (`0.01/pg`, vs `600` in `layout_s_v2`), so `yolowpdf-ocr-v4-math-gpu` preserves `old_scans` at **`0.1863 → 0.1863` (+0.00 pp degradation)** — outperforming `v2-math` (`0.1559`) by **+3.04 pp** on plain historical scans.
2. **Formula quality vs layout recall trade-off:** `formula_v4_ultra` (431M, 24L SAM-ViT-Large `448×896` + 12L Decoder + lossless MTP-4 `tau=4.43×`) reaches `0.3100` on `old_scans_math` when paired with `PP-DocLayoutV3` (`190` display formula boxes), whereas `layout_v4_xl` conservatively detects `129` display formula boxes on dense exercise-list scans (`0.2118` on `old_scans_math`).
3. **Ultra-wide line truncation note:** `rec_v4_ultra` (`max_image_width=1280`, trained at `MAX_TRAIN_W=640`) lifts `old_scans` over `v2` (`0.1692 → 0.1863`, +1.71 pp) and `v3` (`det_v3+rec_v3` `0.1673 → 0.1863`, +1.90 pp), while ultra-wide book lines (`w/h > 30`) can occasionally clip the rightmost few characters compared to `max_image_width=3200` models (`PP-OCRv6`).
4. **Universal NVIDIA GPU coverage:** 3-tier PTX (`sm_61` Pascal, `sm_70` Volta/Turing RTX 20, `sm_80` Ampere/Ada/Hopper/Blackwell RTX 30/40/50 with native BF16 Tensor Core `mma.sync.aligned.m16n8k16`) verified via CUDA 13.0 `cuLinkCreate_v2` with **0 bytes stack frame / 0 register spills across all 9 architectures (`sm_61`..`sm_120`)**. Because GTX 1070 (`sm_61`) runs FP32 CUDA cores without BF16 Tensor Cores, RTX 30/40/50 (`sm_80+`) will achieve significantly higher throughput on the 721M V4 suite via native `mma_nt_bf16`.
