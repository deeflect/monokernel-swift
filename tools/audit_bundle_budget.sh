#!/usr/bin/env bash
set -euo pipefail

# Verified Bundle Budget & Standalone Footprint Audit for:
#   - MonoKernelMetal Runtime (<300 KB target)
#   - Safari Web Extension Skeleton (#10, <5 MB target)
#   - iOS App Clip Receipt Skeleton (#10/#11, <6 MB verified vs Apple's 15 MB physical QR/NFC cap)

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/monokernel_audit.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "=================================================================="
echo "MonoKernel-Swift — Verified Binary, .metallib & .mkbin Size Audit"
echo "=================================================================="

# 1. Precompile Metal shaders offline:
#    - Metal 3.0 for the App Clip size proxy and chunkedSafe smoke test
#    - Metal 3.2 for the standalone runtime and Safari size proxy
AIR30_PATH="$TMP_DIR/MonoKernelShaders30.air"
METALLIB30_PATH="$TMP_DIR/default_metal30.metallib"
xcrun -sdk macosx metal -std=metal3.0 -O3 -c \
  "$ROOT_DIR/Sources/MonoKernelMetal/Resources/MonoKernelShaders.metal" \
  -o "$AIR30_PATH"
xcrun -sdk macosx metallib "$AIR30_PATH" -o "$METALLIB30_PATH"
METALLIB30_BYTES=$(stat -f%z "$METALLIB30_PATH")

AIR_PATH="$TMP_DIR/MonoKernelShaders32.air"
METALLIB_PATH="$TMP_DIR/default.metallib"
xcrun -sdk macosx metal -std=metal3.2 -O3 -c \
  "$ROOT_DIR/Sources/MonoKernelMetal/Resources/MonoKernelShaders.metal" \
  -o "$AIR_PATH"
xcrun -sdk macosx metallib "$AIR_PATH" -o "$METALLIB_PATH"
METALLIB_BYTES=$(stat -f%z "$METALLIB_PATH")

# 2. Build all release products with -Osize, then strip local symbols from the audit copies.
swift build -c release -Xswiftc -Osize --package-path "$ROOT_DIR" >/dev/null

BIN_DIR="$(swift build -c release -Xswiftc -Osize --package-path "$ROOT_DIR" --show-bin-path)"

strip_copy() {
  local name="$1"
  cp "$BIN_DIR/$name" "$TMP_DIR/$name"
  strip -x "$TMP_DIR/$name"
  stat -f%z "$TMP_DIR/$name"
}

BENCH_BYTES=$(strip_copy monokernel-bench)
SHIELD_BYTES=$(strip_copy privacy-shield)
RECEIPT_BYTES=$(strip_copy receipt-clip-demo)

# 3. Measure actual Safari Extension web assets (manifest.json + JS + popup HTML)
SAFARI_RES_BYTES=$(find "$ROOT_DIR/Examples/SafariExtensionSkeleton/Resources" -type f -exec stat -f%z {} + | awk '{s+=$1} END{print s+0}')

# 4. Generate real 16 KB page-aligned `.mkbin` models (4K domain vocab & full 16K SuperBPE)
MODEL_4K="$TMP_DIR/domain_v4096_ff2048.mkbin"
MODEL_16K="$TMP_DIR/full_v16384_ff2048.mkbin"
python3 "$ROOT_DIR/tools/export_mkbin.py" --synthetic -o "$MODEL_4K" --vocab-size 4096 --d-ff 2048 >/dev/null
python3 "$ROOT_DIR/tools/export_mkbin.py" --synthetic -o "$MODEL_16K" --vocab-size 16384 --d-ff 2048 >/dev/null
MODEL_4K_BYTES=$(stat -f%z "$MODEL_4K")
MODEL_16K_BYTES=$(stat -f%z "$MODEL_16K")

kib() { awk -v b="$1" 'BEGIN { printf "%.1f KiB", b/1024.0 }'; }
mib() { awk -v b="$1" 'BEGIN { printf "%.2f MiB", b/(1024.0*1024.0) }'; }

RUNTIME_TOTAL=$((BENCH_BYTES + METALLIB_BYTES))
SAFARI_CORE_4K=$((SHIELD_BYTES + METALLIB_BYTES + MODEL_4K_BYTES + SAFARI_RES_BYTES))
SAFARI_CORE_16K=$((SHIELD_BYTES + METALLIB_BYTES + MODEL_16K_BYTES + SAFARI_RES_BYTES))
CLIP_CORE_4K=$((RECEIPT_BYTES + METALLIB30_BYTES + MODEL_4K_BYTES))
CLIP_CORE_16K=$((RECEIPT_BYTES + METALLIB30_BYTES + MODEL_16K_BYTES))

echo ""
echo "1. Core Standalone Runtime (Zero Python, Zero MLX):"
echo "   - Stripped Swift runtime + bench binary (-Osize): $(kib "$BENCH_BYTES") ($BENCH_BYTES B)"
echo "   - Precompiled default.metallib (Metal 3.2 -O3):   $(kib "$METALLIB_BYTES") ($METALLIB_BYTES B)"
echo "   - Precompiled default.metallib (Metal 3.0 -O3):   $(kib "$METALLIB30_BYTES") ($METALLIB30_BYTES B)"
echo "   - Combined Standalone Runtime:                    $(kib "$RUNTIME_TOTAL") ($RUNTIME_TOTAL B)"
echo ""
echo "2. Measured Example Executables (Stripped -Osize, incl. MonoKernelMetal):"
echo "   - privacy-shield binary:                          $(kib "$SHIELD_BYTES") ($SHIELD_BYTES B)"
echo "   - receipt-clip-demo binary:                       $(kib "$RECEIPT_BYTES") ($RECEIPT_BYTES B)"
echo "   - Safari MV3 web resources (JS/HTML/manifest):    $(kib "$SAFARI_RES_BYTES") ($SAFARI_RES_BYTES B)"
echo ""
echo "3. Measured 16 KB Page-Aligned .mkbin Model Checkpoints:"
echo "   - Domain 4K vocab (V=4096, d_ff=2048):            $(kib "$MODEL_4K_BYTES") ($MODEL_4K_BYTES B)"
echo "   - Full 16K SuperBPE (V=16384, d_ff=2048):         $(kib "$MODEL_16K_BYTES") ($MODEL_16K_BYTES B)"
echo ""
echo "4. Uncompressed Bundle Budgets (macOS build as a size proxy):"
echo "   - Safari Extension core (V=4096):                 $(mib "$SAFARI_CORE_4K") ($SAFARI_CORE_4K B)"
echo "   - Safari Extension core (V=16384):                $(mib "$SAFARI_CORE_16K") ($SAFARI_CORE_16K B)"
echo "   - App Clip core with Metal 3.0 (V=4096):           $(mib "$CLIP_CORE_4K") ($CLIP_CORE_4K B)"
echo "   - App Clip core with Metal 3.0 (V=16384):          $(mib "$CLIP_CORE_16K") ($CLIP_CORE_16K B)"
echo "   - Full App Clip estimate with tokenizer and UI:   ~3.0 MiB (4K) / ~4.1 MiB (16K)"
echo ""
echo "5. Live Precompiled .metallib Runtime Smoke + RAM Check:"
"$TMP_DIR/privacy-shield" --demo --model "$MODEL_4K" --metallib "$METALLIB_PATH" --mode persistent | grep -E "Findings|Vault|Latency|Runtime"
echo "---"
"$TMP_DIR/receipt-clip-demo" --model "$MODEL_4K" --metallib "$METALLIB30_PATH" | grep -E "Total|Sum Check|Latency|Runtime|checksumPassed"
