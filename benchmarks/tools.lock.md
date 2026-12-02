# Tool versions and environments

Machine: Intel Core i7-10700 (8 cores / 16 threads), 15 GB RAM, NVIDIA GTX 1070
8 GB (sm_61), Linux x86-64. Python 3.12.15 via uv. Rust 1.99.0.

| Tool | Version | Environment | Notes |
|---|---|---|---|
| yolowpdf | 0.3.0, this workspace | `target/release/examples/bench_worker` | fat LTO, AVX2/SSSE3/NEON `hw/` SIMD (inflate/lexer/IDCT), `yolow64 0.5.2`, 16 processes |
| yolowpdf-ocr | 0.3.0, this workspace | `target/release/examples/bench_ocr_worker` | YolowOCR-Suite v4/v3/v2 BF16 & PP-OCRv6; AVX2+FMA CPU or multi-gen CUDA PTX (`sm_61..sm_120`) |
| pymupdf4llm | pymupdf 1.28.2 | `~/pagesift-bench-env/tools/py` | `to_markdown` defaults |
| pypdf | 6.21.2 | same | `PdfReader` + `extract_text` |
| MarkItDown | 0.1.9 | same | `MarkItDown().convert(path).text_content` |
| Docling | 2.142.1 | `~/yolowpdf-bench/py/docling-gpu` | torch 2.14.1+cu126; CPU mode and GPU mode |
| Tesseract | 5.5.0 | extracted Ubuntu .deb under `~/yolowpdf-bench/tesseract` | installed without root; external pdftoppm pipeline was too slow, excluded from the tables |
| PaddleOCR | pending | `~/yolowpdf-bench/py/paddleocr` | CPU wheel; not the same model revision as PP-OCRv6 |

Model files (downloaded, not redistributed):

- YolowOCR-Suite v4 (`YOLOW92/yolowocr-v4`, Apache-2.0 BF16): `det_v4_xl`, `rec_v4_ultra`, `rec_v4_latin_ultra`, `layout_v4_xl`, `formula_v4_ultra`.
- YolowOCR-Suite v2 & v3 (`YOLOW92/yolowocr-v2`, `YOLOW92/yolowocr-v3`, MIT BF16).
- PP-OCRv6 small/medium det/rec, PP-DocLayoutV3, PP-FormulaNet_plus-L (Apache-2.0).
- Pinned revisions and SHA-256 are in `crates/yolowpdf-ocr/src/models.rs`.

Data revisions:

- olmOCR-bench: `54a96a6fb6a2bd3b297e59869491db4d3625b711`.
- pdf.js: `6619bf0c6fa6f7797e6b109cb6d431b0ab1ed00d`.

The light Python environment is the existing `~/pagesift-bench-env/tools/py`
(PyMuPDF 1.28.2, pypdf 6.21.2, MarkItDown 0.1.9). No packages were added to it
for this benchmark.
