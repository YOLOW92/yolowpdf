#!/usr/bin/env bash
# 编译 crates/yolowpdf-gpu/ptx/ 下三代架构 PTX（使用 /mnt/d/nvptx-exp 预装 nightly nvptx 工具链）：
#   1. kernels_sm61.ptx — Pascal (sm_61 / sm_62: GTX 10 系列)，纯共享内存归约，零 Volta+ 指令
#   2. kernels_sm70.ptx — Volta & Turing (sm_70 / sm_72 / sm_75: V100 / RTX 20 / T4)，启用 shfl.sync warp 归约
#   3. kernels_sm80.ptx — Ampere / Ada / Hopper / Blackwell (sm_80..sm_120: RTX 30/40/50 & A100/L4/H100/B200)，
#                         启用 shfl.sync + 原生硬件 BF16 Tensor Core (mma.sync.aligned.m16n8k16)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TC="${NVPTX_TOOLCHAIN:-/mnt/d/nvptx-exp/rustup/toolchains/nightly-x86_64-unknown-linux-gnu}"
if [ ! -x "$TC/bin/rustc" ]; then
    echo "error: nightly nvptx toolchain not found at $TC" >&2
    exit 1
fi

export RUSTUP_HOME="/mnt/d/nvptx-exp/rustup"
export CARGO_HOME="/mnt/d/nvptx-exp/cargo"
export PATH="$TC/bin:$PATH"

OUT_DIR="$ROOT/crates/yolowpdf-gpu/ptx"
mkdir -p "$OUT_DIR"

build_one() {
    local target_cpu="$1"
    local extra_flags="$2"
    local features="$3"
    local dest="$4"
    local tdir="/tmp/yolowpdf-kernels-target-${target_cpu}"

    CARGO_TARGET_DIR="$tdir" RUSTFLAGS="-C target-cpu=${target_cpu} ${extra_flags}" \
        "$TC/bin/cargo" build \
        --manifest-path "$ROOT/kernels/Cargo.toml" \
        --target nvptx64-nvidia-cuda \
        --release \
        --offline \
        ${features:+--features "$features"} \
        -Z build-std=core

    local raw="$tdir/nvptx64-nvidia-cuda/release/yolowpdf_kernels.ptx"
    if [ ! -f "$raw" ]; then
        echo "error: expected PTX not found at $raw" >&2
        exit 1
    fi
    cp "$raw" "$dest"
}

# 1. Pascal sm_61（由 sm_70 无 shuffle 编译后降 .target 为 sm_61，避免 LLVM sm_61 兼容差异，并严格检查零 Volta+ 指令）
build_one "sm_70" "" "" "$OUT_DIR/.tmp_sm61_src.ptx"
python3 - "$OUT_DIR/.tmp_sm61_src.ptx" "$OUT_DIR/kernels_sm61.ptx" <<'PY'
import sys, re
src, dst = sys.argv[1], sys.argv[2]
txt = open(src, "r", encoding="utf-8").read()
forbidden = ["shfl.sync", "vote.sync", "bar.warp.sync", "match.any.sync", "match.all.sync", "mma.sync", "wmma.", "redux.sync"]
bad = [f for f in forbidden if f in txt]
if bad:
    raise SystemExit(f"ERROR: sm_61 PTX contains forbidden Volta+ instructions: {bad}")
assert ".target sm_70" in txt, "missing .target sm_70"
sm61 = txt.replace(".target sm_70", ".target sm_61", 1)
open(dst, "w", encoding="utf-8").write(sm61)
entries = re.findall(r"\.visible\s+\.entry\s+(\w+)", sm61)
print(f"OK sm_61: {len(entries)} kernels, {len(sm61)} bytes (0 Volta+ insns)")
PY
rm -f "$OUT_DIR/.tmp_sm61_src.ptx"

# 2. Volta / Turing sm_70 (RTX 20 / T4 / V100): 启用 shfl.sync warp 归约
build_one "sm_70" "" "warp-shuffle" "$OUT_DIR/kernels_sm70.ptx"
python3 - "$OUT_DIR/kernels_sm70.ptx" <<'PY'
import sys, re
txt = open(sys.argv[1], "r", encoding="utf-8").read()
assert ".target sm_70" in txt
assert "shfl.sync.bfly.b32" in txt, "expected shfl.sync in sm_70 PTX"
entries = re.findall(r"\.visible\s+\.entry\s+(\w+)", txt)
print(f"OK sm_70: {len(entries)} kernels, {len(txt)} bytes (shfl.sync enabled)")
PY

# 3. Ampere / Ada / Hopper / Blackwell sm_80 (RTX 30/40/50 & A100/L4/H100/B200): 启用 shfl.sync + BF16 Tensor Core MMA
build_one "sm_80" "-C target-feature=+ptx70" "tensor-core-bf16" "$OUT_DIR/kernels_sm80.ptx"
python3 - "$OUT_DIR/kernels_sm80.ptx" <<'PY'
import sys, re
txt = open(sys.argv[1], "r", encoding="utf-8").read()
assert ".target sm_80" in txt
assert "shfl.sync.bfly.b32" in txt, "expected shfl.sync in sm_80 PTX"
assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in txt, "expected BF16 Tensor Core MMA in sm_80 PTX"
entries = re.findall(r"\.visible\s+\.entry\s+(\w+)", txt)
print(f"OK sm_80: {len(entries)} kernels, {len(txt)} bytes (shfl.sync + BF16 Tensor Core MMA enabled)")
PY

rm -rf /tmp/yolowpdf-kernels-target-sm_70 /tmp/yolowpdf-kernels-target-sm_80
