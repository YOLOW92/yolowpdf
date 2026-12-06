# API reference

The generated Rust documentation (`cargo doc --no-deps --open`) is authoritative.
This page lists the main entry points.

## PDF

```rust
pub fn extract(bytes: &[u8]) -> Result<PdfDocument, Error>;
pub fn extract_with(bytes: &[u8], opts: &Options) -> Result<PdfDocument, Error>;
```

`Options`:

| Field | Meaning |
|---|---|
| `timeout` | hard per-file time limit; the adaptive limit can be smaller |
| `adaptive_timeout` | learn the byte-to-time relation per thread (default on) |
| `max_input_bytes` | input size limit (default 256 MiB) |
| `max_pages` | page limit (default 5,000) |
| `max_stream_bytes` | decompressed stream limit (default 64 MiB) |
| `page_limit` | process only the first N pages |
| `images` | list/export/embed images |
| `ocr` | `Option<Arc<dyn PageOcr>>`; default `None` |
| `force_ocr` | OCR every page with images, not only detected scans |

`PdfDocument` has `markdown`, `pages`, `metadata`, `scanned`, `inferred_title`,
`warnings`, `images`, and `ocr`. Each `PdfPage` has its Markdown, character count,
image references, scan flag, quality report and OCR flag. Each `PdfImage` provides
`file_name()`, `mime_type()`, and (when `ImageOptions::export` is enabled) `data_url()`
powered by [`yolow64`](https://crates.io/crates/yolow64).

`Error` is `Malformed`, `Encrypted`, `TooLarge` or `Timeout`. A parser panic is
caught inside `extract_with` and returned as `Malformed("parser panicked")`.

## OCR

`PageOcr` is the interface between the two crates:

```rust
pub trait PageOcr: Send + Sync + Debug {
    fn prepare(&self, deadline: Option<Instant>) -> Result<(), String> { Ok(()) }
    fn recognize(&self, width: u32, height: u32, gray: &[u8], deadline: Option<Instant>)
        -> Result<OcrOutput, String>;
    fn info(&self) -> OcrInfo { OcrInfo::default() }
}
```

`yolowpdf_ocr::pdf::PdfOcr` implements it, with two entry points:

1. **Managed cache & tier routing** (recommended — defaults to the open-source `ModelSuite::Yolow` BF16 suite, routing `Quality::Fast` → `YolowOCR-Suite v2`, `Quality::Accurate` → full `YolowOCR-Suite v4`, and `Quality::Auto` → `v4` when GPU free VRAM ≥ 2.5 GiB else `v2`, with `RecScript::{Multi, Latin}` and optional `ModelSuite::Paddle` upstream compatibility where `Quality::Fast` selects `small` and `Quality::Accurate` / `Quality::Auto` with ≥ 2.5 GiB free VRAM selects `medium`):

```rust
use yolowpdf_ocr::{Device, ModelSuite, Quality, RecScript};
use yolowpdf_ocr::pdf::{PdfOcr, PdfOcrConfig};

let cfg = PdfOcrConfig::new(cache_root)
    .suite(ModelSuite::Yolow)
    .quality(Quality::Auto)
    .script(RecScript::Multi) // or RecScript::Latin for English/European scans
    .device(Device::Gpu { index: 0 })
    .formulas(true);
let choice = cfg.selected_models(); // unified { det, rec, layout, formula }
let engine = PdfOcr::new(cfg);
```

2. **Explicit local directories** (benchmarking or custom fine-tuned weights such as `v4` / `v3` / `v2` or upstream Paddle):

```rust
let engine = PdfOcr::from_dirs(det, rec, math_dirs, Device::Cpu)?;
```

- `det`: text detection model directory (`det_v4_xl`, `det_v2`, `det_v3_large`, or PP-OCRv6 det).
- `rec`: text recognition model directory (`rec_v4_ultra`, `rec_v4_latin_ultra`, `rec_v3_large`, `rec_v2_multi`, `rec_v2_latin`, or PP-OCRv6 rec).
- `math_dirs`: optional `(layout, formula)` directories (`layout_v4_xl` / `layout_s_v2` / `PP-DocLayoutV3` and `formula_v4_ultra` / `formula_v2_rect_mtp` / `PP-FormulaNet_plus-L`).
- `Device::Cpu` or `Device::Gpu { index }`: the Linux CUDA backend (`libcuda.so.1` via `dlopen`; non-Unix platforms fall back to CPU) embeds 3-tier PTX supporting all modern NVIDIA architectures (`sm_61` Pascal GTX 10, `sm_70/75` Volta/Turing RTX 20, and `sm_80/86/89/90/100/120` Ampere/Ada/Hopper/Blackwell RTX 30/40/50 with native BF16 Tensor Core MMA). A GPU that cannot start falls back to CPU and reports why.
- `PdfOcr::engine()` exposes device status and GPU statistics after use.

Models are not bundled. `crates/yolowpdf-ocr/src/models.rs` pins the Hugging Face
repositories, revisions, file sizes and SHA-256 for
[`YOLOW92/yolowocr-v4`](https://huggingface.co/YOLOW92/yolowocr-v4) (Apache-2.0,
`V4_DET`, `V4_REC_MULTI`, `V4_REC_LATIN`, `V4_LAYOUT`, `V4_FORMULA`, used by
`Quality::Accurate`),
[`YOLOW92/yolowocr-v2`](https://huggingface.co/YOLOW92/yolowocr-v2) (MIT,
`V2_DET`, `V2_REC_MULTI`, `V2_REC_LATIN`, `V2_LAYOUT`, `V2_FORMULA`, used by
`Quality::Fast`),
[`YOLOW92/yolowocr-v3`](https://huggingface.co/YOLOW92/yolowocr-v3) (MIT,
`V3_REC_MULTI`, `V3_REC_LATIN`, plus preview checkpoints `V3_DET`, `V3_LAYOUT`,
`V3_FORMULA`), and upstream PP-OCRv6 small/medium, PP-DocLayoutV3 and
PP-FormulaNet_plus-L. `ModelChoice::models(formulas)` returns the exact list of
models required for downloading and SHA-256 verification.

Concurrency is document-level: one `extract_with` call processes one document;
run multiple calls on multiple threads/processes for throughput. The OCR engine
has its own GPU batch scheduler, so several document threads can feed one GPU.
