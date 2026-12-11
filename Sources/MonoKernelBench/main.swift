import Foundation
import Metal
import MonoKernelMetal

func median(_ xs: [Double]) -> Double {
    guard !xs.isEmpty else { return 0 }
    let s = xs.sorted()
    let mid = s.count / 2
    return s.count % 2 == 1 ? s[mid] : 0.5 * (s[mid - 1] + s[mid])
}

func run() throws {
    let args = CommandLine.arguments
    guard args.count >= 2 else {
        fputs("Usage: monokernel-bench <model.mkbin> [max_tokens=32] [iters=10] [chunk_size=16] [shaders.metallib]\n", stderr)
        exit(2)
    }

    let modelURL = URL(fileURLWithPath: args[1])
    let maxTokens = args.count >= 3 ? (Int(args[2]) ?? 32) : 32
    let iters = args.count >= 4 ? (Int(args[3]) ?? 10) : 10
    let chunkSize = args.count >= 5 ? (Int(args[4]) ?? 16) : 16
    let metallibURL = args.count >= 6 ? URL(fileURLWithPath: args[5]) : nil

    let ramBeforeMB = MonoKernelRuntime.currentPhysFootprintMB()

    guard let device = MTLCreateSystemDefaultDevice() else {
        fputs("Error: Metal device unavailable\n", stderr)
        exit(1)
    }

    let runtime = try MonoKernelRuntime(modelURL: modelURL, device: device, mode: .persistent, metallibURL: metallibURL)
    let cfg = runtime.config
    let ramAfterLoadMB = MonoKernelRuntime.currentPhysFootprintMB()

    // Use a 10-token prompt within vocab range & disable EOT stop (maxChars generous) so full `maxTokens` run.
    let v = Int32(cfg.vocabSize)
    let prompt: [Int32] = [1, 7, 19, 42, 63, 100, 127, 200, 255, 300].map { $0 % max(2, v - 1) + 1 }
    // Use an unlikely EOT token (vocabSize - 1) if we want full-length benchmark, or cfg.eotID
    let benchEOT = cfg.eotID

    // Warmup both modes
    let warmPers = try runtime.generateTokens(
        promptIDs: prompt, maxTokens: maxTokens, maxChars: 100_000, eotID: benchEOT, mode: .persistent
    )
    let ramAfterPersMB = MonoKernelRuntime.currentPhysFootprintMB()
    let warmSafe = try runtime.generateTokens(
        promptIDs: prompt, maxTokens: maxTokens, maxChars: 100_000, eotID: benchEOT, mode: .chunkedSafe(chunkSize: chunkSize)
    )
    let ramAfterSafeMB = MonoKernelRuntime.currentPhysFootprintMB()
    guard warmPers.tokenIDs == warmSafe.tokenIDs else {
        fputs("ERROR: persistent vs chunkedSafe token mismatch!\n", stderr)
        exit(1)
    }

    var persWall: [Double] = []
    var persGpu: [Double] = []
    var safeWall: [Double] = []
    var safeGpu: [Double] = []
    var lastPers = warmPers
    var lastSafe = warmSafe
    var peakRamMB = MonoKernelRuntime.currentPhysFootprintMB()

    for _ in 0..<iters {
        lastPers = try runtime.generateTokens(
            promptIDs: prompt, maxTokens: maxTokens, maxChars: 100_000, eotID: benchEOT, mode: .persistent
        )
        persWall.append(lastPers.wallTimeMs)
        persGpu.append(lastPers.gpuTimeMs)

        lastSafe = try runtime.generateTokens(
            promptIDs: prompt, maxTokens: maxTokens, maxChars: 100_000, eotID: benchEOT, mode: .chunkedSafe(chunkSize: chunkSize)
        )
        safeWall.append(lastSafe.wallTimeMs)
        safeGpu.append(lastSafe.gpuTimeMs)

        if lastPers.tokenIDs != lastSafe.tokenIDs {
            fputs("ERROR: persistent vs chunkedSafe diverged on measured iter!\n", stderr)
            exit(1)
        }
        peakRamMB = max(peakRamMB, MonoKernelRuntime.currentPhysFootprintMB())
    }

    let nTok = lastPers.tokenIDs.count
    let mPersWall = median(persWall)
    let mPersGpu = median(persGpu)
    let mSafeWall = median(safeWall)
    let mSafeGpu = median(safeGpu)

    print("MonoKernel-Swift Native Metal Benchmark (\(device.name))")
    print(String(
        format: "  Model:       V=%u, d_ff=%u, n_tg=%u, file=%.1f KB, active=%.1f KB, mmap=%.3f ms (zeroCopy=%@)",
        cfg.vocabSize, cfg.dFF, cfg.nThreadgroups,
        Double(runtime.weights.fileByteLength) / 1024.0,
        Double(runtime.weights.activeWeightBytes) / 1024.0,
        runtime.weights.loadTimeMs,
        runtime.weights.isZeroCopyMapped ? "true" : "false"
    ))
    print(String(
        format: "  Persistent:  %d tok in %.3f ms wall / %.3f ms GPU (%.0f tok/s, %d dispatch)",
        nTok, mPersWall, mPersGpu, Double(nTok) / (mPersWall / 1000.0), lastPers.dispatches
    ))
    print(String(
        format: "  ChunkedSafe: %d tok in %.3f ms wall / %.3f ms GPU (%.0f tok/s, %d chunks, chunk=%d, ICB=%@)",
        nTok, mSafeWall, mSafeGpu, Double(nTok) / (mSafeWall / 1000.0), lastSafe.dispatches, chunkSize,
        lastSafe.usedICB ? "true" : "false"
    ))
    print(String(
        format: "  Parity:      100%% EXACT (%d/%d tokens identical)",
        nTok, nTok
    ))
    print(String(
        format: "  RAM (phys_footprint): before=%.2f MB -> load=%.2f MB -> persistent=%.2f MB -> chunkedSafe=%.2f MB -> peak=%.2f MB",
        ramBeforeMB, ramAfterLoadMB, ramAfterPersMB, ramAfterSafeMB, peakRamMB
    ))
}

do {
    try run()
} catch {
    fputs("Error: \(error.localizedDescription)\n", stderr)
    exit(1)
}
