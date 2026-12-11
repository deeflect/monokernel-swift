# MonoKernel Swift

MonoKernel Swift runs a two-layer Transformer offline from a Swift app on Apple Silicon, using a Metal GPU kernel with no Python or third-party inference dependencies. The runtime memory-maps a compatible `.mkbin` model and shares the mapping with Metal when the device supports it. Use the persistent dispatch for macOS experiments or the chunked path for an iOS app or App Clip. Python and NumPy support the exporter and tests.

## How it runs

```text
Swift app + prompt token IDs
  -> memory-map .mkbin weights
  -> Metal decodes in one persistent dispatch or in shorter chunks
  -> Swift receives the generated token IDs
```

![Metal execution modes on Apple M4: one persistent macOS dispatch at 1.34 ms GPU time, or three iOS-safe Metal ICB chunks at 2.10 ms.](assets/execution-modes.svg)

## Quickstart

On an Apple Silicon Mac with Xcode selected, run these commands from the checkout. `swift test` and the size audit require `python3` with NumPy. The benchmark and audit commands that precompile shaders also require the Xcode Metal toolchain.

```sh
swift test
swift run -c release monokernel-bench Tests/Fixtures/parity_v512_ff512.mkbin
swift run -c release privacy-shield --demo
swift run -c release receipt-clip-demo
```

For an app, add this Swift package, link its `MonoKernelMetal` product, and bundle an exported `.mkbin`. Use `.iosSafeDefault` in the App Clip. The token IDs must come from the model's vocabulary.

```swift
import Foundation
import MonoKernelMetal

func generate(modelURL: URL, promptIDs: [Int32]) throws -> [Int32] {
    let runtime = try MonoKernelRuntime(modelURL: modelURL, mode: .iosSafeDefault)
    return try runtime.generateTokens(promptIDs: promptIDs, maxTokens: 24).tokenIDs
}
```

## Model format and parity

A `.mkbin` starts with the `MKBIN001` magic and a 512-byte binary header containing the architecture and tensor directory. The format uses 64-byte-aligned tensor offsets and pads the file to a 16 KiB boundary. It stores 2-bit ternary projections and 4-bit embeddings. The runtime maps the file read-only with `mmap` and shares the mapping with Metal via `makeBuffer(bytesNoCopy:)`, with a copy fallback if the device rejects that mapping.

The [parity suite](Tests/MonoKernelMetalTests/ParityTests.swift) compares each generated token ID with checked-in expectations from an independent NumPy implementation. The suite passed **10 of 10** tests. All **267 of 267** token checks matched across five cases in `.persistent`, `.chunkedSafe(16)`, and `.chunkedSafe(4)`. A separate 16K-vocabulary test verified that both modes produced the same 32-token sequence in each of five measured runs.

## Measured size and speed

Measured on **Apple M4 (16 GB)**. The standalone engine uses a macOS arm64 release build with `-Osize` and `strip -x`. The weights are separate.

| Artifact | Bytes | Size |
| --- | ---: | ---: |
| Stripped `monokernel-bench` executable | 227,128 | 221.8 KiB |
| Precompiled `.metallib` | 84,462 | 82.5 KiB |
| **Zero-Python engine** | **311,590** | **304.3 KiB** |

Zero-copy `mmap` took **0.07–0.18 ms**.

| Vocabulary | Model file | Active weights |
| --- | ---: | ---: |
| 4K | 768.0 KB | 750.8 KB |
| 16K | 1,680.0 KB | 1,614.8 KB |

Warm generation of 32 tokens:

| Vocabulary | Mode | GPU | Wall | Throughput |
| --- | --- | ---: | ---: | ---: |
| 4K | `.persistent` (one dispatch) | 1.34 ms | 1.69 ms | 18,913 tok/s |
| 4K | `.chunkedSafe(16)` with ICB | 2.10 ms | 3.19 ms | 10,019 tok/s |
| 16K | `.persistent` (one dispatch) | 1.78 ms | 2.18 ms | 14,690 tok/s |
| 16K | `.chunkedSafe(16)` with ICB | 2.53 ms | 3.74 ms | 8,551 tok/s |

The warm 4K persistent run was **8.3×** faster than starting an empty `python3 -c "pass"` process on the same M4 (**14.05 ms**, median of 15 spawns). Peak process memory (`phys_footprint`) was **51.80 MB** for both vocabularies. The chunked path avoids cross-threadgroup spinlocks and uses direct dispatch when ICB is unavailable.

![On Apple M4, warm generation of 32 tokens takes 1.69 ms. Starting an empty Python process takes 14.05 ms. The App Clip estimate is 3.0–4.1 MiB.](assets/boot-comparison.svg)

To reproduce the size audit and run the warmed benchmark with a precompiled shader:

```sh
./tools/audit_bundle_budget.sh
mkdir -p .build/bench
python3 tools/export_mkbin.py --synthetic -o .build/bench/model.mkbin --vocab-size 4096 --d-ff 2048
xcrun -sdk macosx metal -std=metal3.2 -O3 -c Sources/MonoKernelMetal/Resources/MonoKernelShaders.metal -o .build/bench/shaders.air
xcrun -sdk macosx metallib .build/bench/shaders.air -o .build/bench/default.metallib
bin_dir=$(swift build -c release -Xswiftc -Osize --show-bin-path)
cp "$bin_dir/monokernel-bench" .build/bench/monokernel-bench
strip -x .build/bench/monokernel-bench
.build/bench/monokernel-bench .build/bench/model.mkbin 32 15 16 .build/bench/default.metallib
```

## Example bundle budgets

- **ScanSplit App Clip** uses Vision OCR and checks receipt totals in integer cents. Its `<6 MB` uncompressed project budget covers a 4K or 16K model plus the tokenizer, SwiftUI, icons, and signing. The audit does not produce a signed iOS archive. [App Clip budget](Examples/AppClipReceiptSkeleton/BundleBudget.md)
- **PasteGuard Safari extension** pairs local clipboard redaction and restore with a native messaging bridge. The size audit measures the Swift CLI, shader, synthetic model, and web resources. [Safari budget](Examples/SafariExtensionSkeleton/BundleBudget.md)

The included weights are synthetic fixtures for runtime checks and sizing. For model inference in an app, export a compatible trained checkpoint with [`tools/export_mkbin.py`](tools/export_mkbin.py).

## Related projects

- The [MonoKernel showcase](https://github.com/deeflect/monokernel) documents the persistent Metal kernels and includes reproducible demos and benchmarks.
- [Tresillo](https://github.com/deeflect/tresillo) applies low-bit Metal inference to offline drum and piano MIDI generation in an AUv3 extension.

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for copyright and [TRADEMARK.md](TRADEMARK.md) for use of the MonoKernel name. For a short overview, read [TLDR.md](TLDR.md).
