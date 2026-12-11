# MonoKernel Swift in plain English

MonoKernel Swift runs a small language model on the GPU in an Apple device. Inference works offline. Model weights ship as a single `.mkbin` file, which lets the GPU read the mapped weights directly from shared memory.

- On **Apple M4 (16 GB)**, the stripped executable and precompiled shader total **304.3 KiB**. The 4K model file adds **768.0 KB**, and zero-copy mapping takes **0.07–0.18 ms**.
- The 4K model generates **32 tokens in 1.69 ms** wall time with one GPU dispatch, **8.3×** faster than the **14.05 ms** median for an empty Python process on the same M4. Chunked mode takes **3.19 ms** wall time. The 16K model takes **2.18 ms** with one dispatch or **3.74 ms** in chunked mode.
- The Swift suite passed **10/10** tests with **267/267** exact Python-to-Metal token checks.
- The receipt App Clip uses the camera to read a receipt and checks the total to the penny. Its size audit uses macOS proxy builds and estimates the iOS bundle against a **6 MB** project budget.

- The Safari example finds sensitive text before it is pasted and keeps a local copy so the original can be restored.

Try `swift test` on an Apple Silicon Mac with Xcode and Python 3 with NumPy. The [README](README.md) has the demo commands and benchmark steps. The project is released under [Apache 2.0](LICENSE).
