# PasteGuard Safari Web Extension (`#10`) Bundle Budget

Run `./tools/audit_bundle_budget.sh` on macOS with Xcode and Python 3 with NumPy. The audit measures a stripped arm64 CLI as a proxy for the extension handler. The full extension size includes estimates for the tokenizer, wrapper, icons, and signing.

## 1. Uncompressed Extension Bundle Budget

The audit measures macOS proxies with the local toolchain. Full extension bundle sizes are estimates.

| Component | Size (`V=4096`) | Size (`V=16384`) | Basis |
| --- | ---: | ---: | --- |
| Native Swift Engine + `MonoKernelMetal` (`-Osize`, `strip -x`) | Audit output | Audit output | Stripped arm64 `privacy-shield` binary |
| Precompiled `default.metallib` (`-std=metal3.2 -O3`) | Audit output | Audit output | Offline `xcrun metallib` |
| 16 KiB Page-Aligned `.mkbin` Weights (`mmap`, zero-copy) | **`768.0 KiB`** (`0.75 MiB`) | **`1,680.0 KiB`** (`1.64 MiB`) | Measured `export_mkbin.py` (`d_ff=2048`, 2-bit ternary + 4-bit emb) |
| MV3 Web Resources (`manifest.json`, `content.js`, `background.js`, `popup.*`) | **`8.7 KiB`** (`0.01 MiB`) | **`8.7 KiB`** (`0.01 MiB`) | Measured `Examples/SafariExtensionSkeleton/Resources/` (`8,861 B`) |
| Compact BPE Tokenizer LUT (`tokenizer.json` / flat LUT) | `~90 KB` (`0.09 MB`) | `~260 KB` (`0.25 MB`) | Compact 4K–16K vocabulary table |
| Extension Icons, `Info.plist`, Code Signature & Host Wrapper Overhead | `~650 KB` (`0.63 MB`) | `~650 KB` (`0.63 MB`) | Uses system SF Symbols / minimal PNGs |
| **Estimated uncompressed extension** | Audit output | Audit output | Check against the `<5 MB` project budget |

---

## 2. Runtime benchmarks

See the [release benchmark](../../README.md#measured-size-and-speed) for warmed 4K and 16K results and the 304.3 KiB standalone engine on Apple M4 (16 GB). The bundle audit runs the separate `privacy-shield --demo` smoke test for span redaction and exact restore.

---

## 3. Critical Safari Platform Engineering Rules (Built Into This Skeleton)

1. **ProseMirror / Lexical Synchronous Paste Trap (`Resources/content.js`):**
   - ChatGPT, Claude, and Gmail editors consume clipboard data synchronously inside `paste`. `content.js` calls `event.preventDefault()` **synchronously** before crossing the async `browser.runtime.sendMessage` → `background.js` → `sendNativeMessage` bridge, then inserts the redacted text via `insertText` with a 1-click "Restore raw" shadow-DOM toast.
2. **macOS vs. iOS Metal Background Guard (`Native/SafariWebExtensionHandler.swift`):**
   - **macOS:** `SFSafariWebExtensionHandler` is permitted to submit Metal compute work directly (see the linked runtime benchmark).
   - **iOS:** Headless non-UI `SFSafariWebExtensionHandler` processes are background extensions where iOS rejects Metal GPU work with `MTLCommandBufferError.Code.notPermitted`. `#if os(iOS)` automatically skips headless Metal submission and runs deterministic Swift guards (extensible with CPU/AMX `BNNSGraph`) so the extension never crashes.
3. **Metal Language Version Note:**
   - Precompile `default.metallib` with `-std=metal3.2` on macOS 15+ / iOS 18+ when using `.persistent` (requires `thread_scope_device` fences). For iOS 16–17 (`-std=metal3.0`), always use `.chunkedSafe(chunkSize: 16)` (`.iosSafeDefault`), which uses native Metal ICB dispatch barriers and zero cross-threadgroup spinlocks.
