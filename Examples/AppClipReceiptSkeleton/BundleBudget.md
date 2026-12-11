# ScanSplit iOS App Clip (`#10` / `#11`) Bundle Budget

Run `./tools/audit_bundle_budget.sh` on macOS with Xcode and Python 3 with NumPy. The audit measures a stripped arm64 Mac executable, a precompiled Metal 3.0 shader for macOS, and synthetic weights as size proxies. The full iOS bundle is an estimate that includes the tokenizer, UI, and signature.

> **Apple Platform Cap:** **`15 MB` uncompressed** for universal physical QR / NFC / App Clip Code invocations on iOS 16+.

---

## 1. Uncompressed App Clip Footprint

The audit measures macOS proxies with the local toolchain. Full iOS bundle sizes are estimates.

| Component | Size (`V=4096`) | Size (`V=16384`) | Basis |
| --- | ---: | ---: | --- |
| Core Engine + `MonoKernelMetal` (`-Osize`, `strip -x`) | Audit output | Audit output | Stripped arm64 `receipt-clip-demo` binary |
| Precompiled `default.metallib` (Metal 3.0 `-O3`, iOS 16+ ICB) | Audit output | Audit output | Offline `xcrun metallib` |
| 16 KiB Page-Aligned `receipt_model.mkbin` (`mmap`, zero-copy) | **`768.0 KiB`** (`0.75 MiB`) | **`1,680.0 KiB`** (`1.64 MiB`) | Measured `export_mkbin.py` (`d_ff=2048`, 2-bit ternary + 4-bit emb) |
| Apple `Vision` (`VNRecognizeTextRequest`) & `VisionKit` Camera | **`0 KB`** (`0.00 MB`) | **`0 KB`** (`0.00 MB`) | OS-provided frameworks (`0` bundle cost!) |
| BPE Tokenizer LUT (`tokenizer.json` / flat binary LUT) | `~90 KB` (`0.09 MB`) | `~260 KB` (`0.25 MB`) | 4K domain vocab vs. 16K SuperBPE |
| SwiftUI App Clip Views (`ScanSplitClipApp.swift`) + `Info.plist` + SF Symbols + Code Signature | `~1.80 MB` | `~1.80 MB` | Conservative Xcode arm64 SwiftUI App Clip UI + AppIcon budget |
| **Estimated uncompressed App Clip** | Audit output | Audit output | Check against the `<6 MB` project budget |

The [standalone Metal 3.2 engine](../../README.md#measured-size-and-speed) totals 304.3 KiB on Apple M4 (16 GB).

---

## 2. iOS design and smoke-test coverage

| Requirement | How `AppClipReceiptSkeleton` Satisfies It |
| --- | --- |
| **Zero-copy `mmap` weight load (`<0.2 ms`)** | `MKBinMappedWeights` maps 16 KiB page-aligned `.mkbin` files directly into `MTLBuffer` via `makeBuffer(bytesNoCopy:)` (zero JSON parsing and zero heap copy when the no-copy path succeeds). |
| **iOS GPU Watchdog & Non-LOBE Safety** | Uses `MonoKernelExecutionMode.iosSafeDefault` (`.chunkedSafe(chunkSize: 16)`): pre-encoded `MTLIndirectCommandBuffer` with explicit barriers and **zero inter-threadgroup spinlocks** — safe on Apple A12–A18 GPUs and 120 Hz SpringBoard compositing. |
| **Metal 3.0 (`iOS 16+`) Compatibility** | The macOS audit smoke test ran `.chunkedSafe` with the `-std=metal3.0` shader and confirmed ICB was active. |
| **Vision OCR Memory / Jetsam Hygiene** | `VisionOCRBridge.swift` downsamples camera captures to `<=1280 px` via `CGImageSourceCreateThumbnailAtIndex` inside an explicit `autoreleasepool` torn down *before* Metal executes. |
| **Receipt checksum and split** | Swift parses the OCR rows, verifies `sum(items) + tax + svc + tip == total` in integer cents, and allocates proportional tax and tip with largest-remainder rounding. The audit runs this check with the macOS Metal 3.0 shader. |
| **App Clip Framework Compliance** | Uses ONLY permitted frameworks (`SwiftUI`, `Metal`, `Vision`, `VisionKit`, `ShareLink`, `StoreKit.SKOverlay`). Zero `EventKit`, `PhotoKit`, `Contacts`, or blocked `StoreKit` IAP. |

---

## 3. Running the macOS Demo

```bash
# Run the ScanSplit engine end-to-end on Apple Metal (.chunkedSafe ICB mode)
swift run -c release receipt-clip-demo

# Re-run the verified binary + .metallib + .mkbin bundle budget audit
./tools/audit_bundle_budget.sh

# Run full unit + cross-language parity + example tests
swift test
```
