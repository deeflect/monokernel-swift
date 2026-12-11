import Darwin
import Foundation
import Metal

/// Execution strategy for MonoKernel Metal compute dispatch.
public enum MonoKernelExecutionMode: Equatable, CustomStringConvertible, Sendable {
    /// Single-dispatch persistent cooperative megakernel (`1` Metal dispatch per entire sequence).
    /// Fastest on macOS Apple Silicon (M1–M4); uses inter-threadgroup device barriers.
    case persistent

    /// iOS / App Clip / Extension watchdog-safe execution with ZERO inter-threadgroup spinlocks.
    /// Executes bounded chunks of `chunkSize` tokens per `MTLCommandBuffer` using a pre-encoded
    /// `MTLIndirectCommandBuffer` (ICB) when supported by the GPU (with automatic direct chunked
    /// dispatch fallback), ensuring Apple non-LOBE GPUs never deadlock and SpringBoard 120 Hz UI
    /// compositing can preempt cleanly between chunks.
    case chunkedSafe(chunkSize: Int = 16)

    /// Recommended default mode for iOS App Clips, Safari Extensions, Share Extensions, and AUv3.
    public static var iosSafeDefault: MonoKernelExecutionMode { .chunkedSafe(chunkSize: 16) }

    public var description: String {
        switch self {
        case .persistent:
            return "persistent"
        case let .chunkedSafe(chunkSize):
            return "chunkedSafe(chunk=\(chunkSize))"
        }
    }
}

/// Metrics and output tokens returned by a single MonoKernel generation call.
public struct MonoKernelGenerationResult: Sendable {
    public let tokenIDs: [Int32]
    public let promptTokenCount: Int
    public let wallTimeMs: Double
    public let gpuTimeMs: Double
    public let dispatches: Int
    public let executionMode: MonoKernelExecutionMode
    public let usedICB: Bool

    public var tokensPerSecond: Double {
        guard wallTimeMs > 0 else { return 0 }
        return Double(tokenIDs.count) / (wallTimeMs / 1000.0)
    }
}

public enum MonoKernelRuntimeError: Error, LocalizedError {
    case metalDeviceUnavailable
    case commandQueueUnavailable
    case shaderSourceNotFound
    case shaderCompilationFailed(String)
    case kernelFunctionNotFound(String)
    case pipelineCreationFailed(String)
    case bufferAllocationFailed(String)
    case invalidPrompt(String)
    case commandBufferFailed(String)

    public var errorDescription: String? {
        switch self {
        case .metalDeviceUnavailable:
            return "No Metal GPU device available on this system"
        case .commandQueueUnavailable:
            return "Failed to create MTLCommandQueue"
        case .shaderSourceNotFound:
            return "MonoKernelShaders.metal resource not found in bundle"
        case let .shaderCompilationFailed(msg):
            return "Metal shader compilation failed: \(msg)"
        case let .kernelFunctionNotFound(name):
            return "Metal kernel function '\(name)' not found in MTLLibrary"
        case let .pipelineCreationFailed(msg):
            return "Failed to create MTLComputePipelineState: \(msg)"
        case let .bufferAllocationFailed(name):
            return "Failed to allocate Metal buffer: \(name)"
        case let .invalidPrompt(msg):
            return "Invalid prompt: \(msg)"
        case let .commandBufferFailed(msg):
            return "Metal command buffer execution failed: \(msg)"
        }
    }
}

/// Binary layout matching `struct MonoKernelParams` in `MonoKernelShaders.metal`.
private struct MonoKernelParams {
    var n_tg: UInt32
    var n_blocks: UInt32
    var s_max: UInt32
    var n_prompt: UInt32
    var max_toks: UInt32
    var max_chars: UInt32
    var eot_id: UInt32
    var rope_log2_step: Float
}

/// Pre-compiled pipelines & reusable pre-encoded Metal Indirect Command Buffers for `.chunkedSafe`.
private final class SafeExecutionResources {
    let embedConvPrefill: MTLComputePipelineState
    let layer0Prefill: MTLComputePipelineState
    let prefillL1KV: MTLComputePipelineState
    let embedConvDecode: MTLComputePipelineState
    let layer0Decode: MTLComputePipelineState
    let reduceX: MTLComputePipelineState
    let layer1Decode: MTLComputePipelineState
    let lmHeadS1: MTLComputePipelineState
    let argmaxS2: MTLComputePipelineState
    let supportsICB: Bool

    var icbChunkSize: Int = 0
    var prefillICB: MTLIndirectCommandBuffer?
    var decodeICB: MTLIndirectCommandBuffer?

    init(device: MTLDevice, library: MTLLibrary) throws {
        func makePipeline(name: String, constants: MTLFunctionConstantValues? = nil, icb: Bool) throws -> MTLComputePipelineState {
            let fn: MTLFunction
            if let constants {
                do {
                    fn = try library.makeFunction(name: name, constantValues: constants)
                } catch {
                    throw MonoKernelRuntimeError.kernelFunctionNotFound("\(name) (\(error.localizedDescription))")
                }
            } else {
                guard let f = library.makeFunction(name: name) else {
                    throw MonoKernelRuntimeError.kernelFunctionNotFound(name)
                }
                fn = f
            }
            let desc = MTLComputePipelineDescriptor()
            desc.computeFunction = fn
            desc.supportIndirectCommandBuffers = icb
            do {
                return try device.makeComputePipelineState(descriptor: desc, options: [], reflection: nil)
            } catch {
                throw MonoKernelRuntimeError.pipelineCreationFailed("\(name): \(error.localizedDescription)")
            }
        }

        func layerConstants(_ layer: UInt32, isPrefill: Bool) -> MTLFunctionConstantValues {
            let c = MTLFunctionConstantValues()
            var v = layer
            var p = isPrefill
            c.setConstantValue(&v, type: .uint, index: 0)
            c.setConstantValue(&p, type: .bool, index: 1)
            return c
        }

        func buildAll(icb: Bool) throws -> (
            MTLComputePipelineState, MTLComputePipelineState, MTLComputePipelineState,
            MTLComputePipelineState, MTLComputePipelineState, MTLComputePipelineState,
            MTLComputePipelineState, MTLComputePipelineState, MTLComputePipelineState
        ) {
            return (
                try makePipeline(name: "mk_safe_embed_conv_prefill", icb: icb),
                try makePipeline(name: "mk_safe_layer_step", constants: layerConstants(0, isPrefill: true), icb: icb),
                try makePipeline(name: "mk_safe_prefill_l1_kv", icb: icb),
                try makePipeline(name: "mk_safe_embed_conv_decode", icb: icb),
                try makePipeline(name: "mk_safe_layer_step", constants: layerConstants(0, isPrefill: false), icb: icb),
                try makePipeline(name: "mk_safe_reduce_x", icb: icb),
                try makePipeline(name: "mk_safe_layer_step", constants: layerConstants(1, isPrefill: false), icb: icb),
                try makePipeline(name: "mk_safe_lm_head_s1", icb: icb),
                try makePipeline(name: "mk_safe_argmax_s2", icb: icb)
            )
        }

        // Prefer ICB-capable pipelines; fall back cleanly if a virtualized/older GPU lacks compute ICB.
        let built: (
            MTLComputePipelineState, MTLComputePipelineState, MTLComputePipelineState,
            MTLComputePipelineState, MTLComputePipelineState, MTLComputePipelineState,
            MTLComputePipelineState, MTLComputePipelineState, MTLComputePipelineState
        )
        let useICB: Bool
        if let icbBuilt = try? buildAll(icb: true) {
            built = icbBuilt
            useICB = true
        } else {
            built = try buildAll(icb: false)
            useICB = false
        }
        self.embedConvPrefill = built.0
        self.layer0Prefill = built.1
        self.prefillL1KV = built.2
        self.embedConvDecode = built.3
        self.layer0Decode = built.4
        self.reduceX = built.5
        self.layer1Decode = built.6
        self.lmHeadS1 = built.7
        self.argmaxS2 = built.8
        self.supportsICB = useICB
    }

    func invalidateICBs() {
        icbChunkSize = 0
        prefillICB = nil
        decodeICB = nil
    }
}

/// Standalone, zero-Python, zero-MLX Apple Metal runtime for MonoKernel 2-Layer models.
public final class MonoKernelRuntime {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let weights: MKBinMappedWeights
    public let executionMode: MonoKernelExecutionMode

    private let library: MTLLibrary
    private let persistentPipeline: MTLComputePipelineState
    private var safeResources: SafeExecutionResources?

    private let paramsBuffer: MTLBuffer
    private let stateBuffer: MTLBuffer
    private let kCacheBuffer: MTLBuffer
    private let vCacheBuffer: MTLBuffer
    private var promptBuffer: MTLBuffer
    private var outBuffer: MTLBuffer
    private var promptCapacity: Int
    private var outCapacity: Int
    private let convRingByteOffset: Int

    public var config: MonoKernelConfig { weights.config }

    /// Initialize runtime directly from a `.mkbin` file URL using zero-copy `mmap()`.
    public convenience init(
        modelURL: URL,
        device: MTLDevice? = nil,
        mode: MonoKernelExecutionMode = .persistent,
        metallibURL: URL? = nil
    ) throws {
        guard let dev = device ?? MTLCreateSystemDefaultDevice() else {
            throw MonoKernelRuntimeError.metalDeviceUnavailable
        }
        let mapped = try MKBinMappedWeights(url: modelURL, device: dev)
        try self.init(weights: mapped, device: dev, mode: mode, metallibURL: metallibURL)
    }

    /// Initialize runtime from already-mapped `.mkbin` weights.
    public init(
        weights: MKBinMappedWeights,
        device: MTLDevice? = nil,
        mode: MonoKernelExecutionMode = .persistent,
        metallibURL: URL? = nil
    ) throws {
        guard let dev = device ?? MTLCreateSystemDefaultDevice() else {
            throw MonoKernelRuntimeError.metalDeviceUnavailable
        }
        guard let queue = dev.makeCommandQueue() else {
            throw MonoKernelRuntimeError.commandQueueUnavailable
        }
        self.device = dev
        self.commandQueue = queue
        self.weights = weights
        self.executionMode = mode

        let lib = try Self.loadMetalLibrary(device: dev, metallibURL: metallibURL)
        self.library = lib

        let fnName = "monokernel_2l_turbo_v17_generate"
        guard let fn = lib.makeFunction(name: fnName) else {
            throw MonoKernelRuntimeError.kernelFunctionNotFound(fnName)
        }
        do {
            self.persistentPipeline = try dev.makeComputePipelineState(function: fn)
        } catch {
            throw MonoKernelRuntimeError.pipelineCreationFailed(error.localizedDescription)
        }

        let cfg = weights.config
        let nTG = Int(cfg.nThreadgroups)
        let sMax = Int(cfg.maxSeqLen)

        guard let pmsBuf = dev.makeBuffer(
            length: max(64, MemoryLayout<MonoKernelParams>.stride),
            options: .storageModeShared
        ) else {
            throw MonoKernelRuntimeError.bufferAllocationFailed("params_buf")
        }
        self.paramsBuffer = pmsBuf

        // State scratch layout (shared across persistent & chunkedSafe):
        // [0..63]:    control scalars + persistent atomic barrier
        // [64..191]:  stage-1 argmax (s1_v, s1_i)
        // [192..255]: x_buf (128 halves)
        // [256..]:    partials (4 * nTG * 64 uint32s) + conv_ring (512 uint32s) + h_buf (64 uint32s)
        let convRingWordOffset = 256 + 4 * nTG * 64
        self.convRingByteOffset = convRingWordOffset * MemoryLayout<UInt32>.stride
        let stateWords = max(16384, convRingWordOffset + 1024)
        let stateBytes = stateWords * MemoryLayout<UInt32>.stride
        guard let stateBuf = dev.makeBuffer(length: stateBytes, options: .storageModeShared) else {
            throw MonoKernelRuntimeError.bufferAllocationFailed("state_buf")
        }
        memset(stateBuf.contents(), 0, stateBytes)
        self.stateBuffer = stateBuf

        // KV caches: [2 layers, 2 kv_heads, S_max, 64] float16
        let kvBytes = Int(cfg.nLayers) * Int(cfg.nKVHeads) * sMax * 64 * MemoryLayout<UInt16>.stride
        guard let kBuf = dev.makeBuffer(length: kvBytes, options: .storageModeShared),
              let vBuf = dev.makeBuffer(length: kvBytes, options: .storageModeShared)
        else {
            throw MonoKernelRuntimeError.bufferAllocationFailed("kv_cache")
        }
        memset(kBuf.contents(), 0, kvBytes)
        memset(vBuf.contents(), 0, kvBytes)
        self.kCacheBuffer = kBuf
        self.vCacheBuffer = vBuf

        let initPromptCap = max(64, sMax)
        guard let pBuf = dev.makeBuffer(
            length: initPromptCap * MemoryLayout<Int32>.stride,
            options: .storageModeShared
        ) else {
            throw MonoKernelRuntimeError.bufferAllocationFailed("prompt_ids")
        }
        self.promptBuffer = pBuf
        self.promptCapacity = initPromptCap

        let initOutCap = max(128, sMax + 1)
        guard let oBuf = dev.makeBuffer(
            length: initOutCap * MemoryLayout<Int32>.stride,
            options: .storageModeShared
        ) else {
            throw MonoKernelRuntimeError.bufferAllocationFailed("out_buf")
        }
        self.outBuffer = oBuf
        self.outCapacity = initOutCap

        if case let .chunkedSafe(chunkSize) = mode {
            let safe = try ensureSafeResources()
            prepareICBsIfNeeded(safe: safe, chunkSize: max(1, chunkSize))
        }
    }

    /// Run autoregressive greedy generation on raw token IDs.
    ///
    /// Pass `mode` to override the runtime's default `executionMode` (for example, switching
    /// dynamically between `.persistent` and `.chunkedSafe(chunkSize: 16)` on the same loaded model).
    public func generateTokens(
        promptIDs: [Int32],
        maxTokens: Int = 64,
        maxChars: Int = 320,
        eotID: UInt32? = nil,
        mode: MonoKernelExecutionMode? = nil
    ) throws -> MonoKernelGenerationResult {
        let activeMode = mode ?? executionMode
        let cfg = weights.config
        let vocab = Int32(cfg.vocabSize)
        let effectiveEOT = eotID ?? cfg.eotID
        let safePrompt: [Int32] = promptIDs.isEmpty ? [Int32(effectiveEOT)] : promptIDs

        guard safePrompt.count < Int(cfg.maxSeqLen) else {
            throw MonoKernelRuntimeError.invalidPrompt(
                "Prompt length \(safePrompt.count) >= maxSeqLen \(cfg.maxSeqLen)"
            )
        }
        for id in safePrompt {
            guard id >= 0 && id < vocab else {
                throw MonoKernelRuntimeError.invalidPrompt("Token ID \(id) out of vocab range 0..<\(vocab)")
            }
        }

        let remaining = Int(cfg.maxSeqLen) - safePrompt.count
        let clampedMaxToks = max(0, min(maxTokens, remaining))
        if clampedMaxToks == 0 {
            return MonoKernelGenerationResult(
                tokenIDs: [],
                promptTokenCount: safePrompt.count,
                wallTimeMs: 0,
                gpuTimeMs: 0,
                dispatches: 0,
                executionMode: activeMode,
                usedICB: false
            )
        }

        try ensureCapacities(promptCount: safePrompt.count, outCount: clampedMaxToks + 1)

        // Copy prompt IDs into shared GPU buffer.
        let pDst = promptBuffer.contents().bindMemory(to: Int32.self, capacity: safePrompt.count)
        for i in 0..<safePrompt.count {
            pDst[i] = safePrompt[i]
        }

        var params = MonoKernelParams(
            n_tg: cfg.nThreadgroups,
            n_blocks: cfg.nEmbBlocks,
            s_max: cfg.maxSeqLen,
            n_prompt: UInt32(safePrompt.count),
            max_toks: UInt32(clampedMaxToks),
            max_chars: UInt32(max(1, maxChars)),
            eot_id: effectiveEOT,
            rope_log2_step: cfg.ropeLog2Step
        )
        memcpy(paramsBuffer.contents(), &params, MemoryLayout<MonoKernelParams>.stride)

        switch activeMode {
        case .persistent:
            return try runPersistent(
                params: &params,
                promptCount: safePrompt.count,
                clampedMaxToks: clampedMaxToks
            )
        case let .chunkedSafe(chunkSize):
            return try runChunkedSafe(
                chunkSize: max(1, chunkSize),
                safePrompt: safePrompt,
                clampedMaxToks: clampedMaxToks
            )
        }
    }

    /// End-to-end text generation using pure-Swift `SuperBPETokenizer`.
    public func generate(
        prompt: String,
        tokenizer: SuperBPETokenizer,
        maxTokens: Int = 64,
        maxChars: Int = 320,
        mode: MonoKernelExecutionMode? = nil
    ) throws -> (text: String, result: MonoKernelGenerationResult) {
        let promptIDs = tokenizer.encode(prompt).map { Int32($0) }
        let res = try generateTokens(
            promptIDs: promptIDs,
            maxTokens: maxTokens,
            maxChars: maxChars,
            eotID: tokenizer.eotID,
            mode: mode
        )
        var decoded = tokenizer.decode(res.tokenIDs.map { UInt32($0) }, skipSpecialTokens: true)
        if decoded.count > maxChars {
            decoded = String(decoded.prefix(maxChars))
        }
        return (decoded, res)
    }

    // MARK: - Memory Footprint Telemetry

    /// Current process physical memory footprint (`phys_footprint`) in megabytes via `task_vm_info`.
    public static func currentPhysFootprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return -1.0 }
        return Double(info.phys_footprint) / (1024.0 * 1024.0)
    }

    // MARK: - Persistent Megakernel Execution

    private func runPersistent(
        params: inout MonoKernelParams,
        promptCount: Int,
        clampedMaxToks: Int
    ) throws -> MonoKernelGenerationResult {
        memset(stateBuffer.contents(), 0, 64)
        outBuffer.contents().bindMemory(to: Int32.self, capacity: 1).pointee = 0

        let wallStart = DispatchTime.now().uptimeNanoseconds

        guard let cmdBuf = commandQueue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder()
        else {
            throw MonoKernelRuntimeError.commandBufferFailed("Failed to create command buffer/encoder")
        }

        enc.setComputePipelineState(persistentPipeline)
        enc.setBytes(&params, length: MemoryLayout<MonoKernelParams>.stride, index: 0)
        enc.setBuffer(promptBuffer, offset: 0, index: 1)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .tokLens), index: 2)
        enc.setBuffer(stateBuffer, offset: 0, index: 3)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .embW), index: 4)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .embS), index: 5)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .embB), index: 6)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .convW), index: 7)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .rnW), index: 8)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .wQkv), index: 9)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .sQkv), index: 10)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .wGu), index: 11)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .sGu), index: 12)
        enc.setBuffer(kCacheBuffer, offset: 0, index: 13)
        enc.setBuffer(vCacheBuffer, offset: 0, index: 14)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .aoSublnW), index: 15)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .ffSublnW), index: 16)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .wOC), index: 17)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .sO), index: 18)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .wDC), index: 19)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .sD), index: 20)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .nfW), index: 21)
        enc.setBuffer(outBuffer, offset: 0, index: 22)

        let gridSize = MTLSize(width: Int(weights.config.nThreadgroups), height: 1, depth: 1)
        let tgSize = MTLSize(width: 32, height: 8, depth: 1)
        enc.dispatchThreadgroups(gridSize, threadsPerThreadgroup: tgSize)
        enc.endEncoding()

        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()

        let wallEnd = DispatchTime.now().uptimeNanoseconds

        if let err = cmdBuf.error {
            throw MonoKernelRuntimeError.commandBufferFailed(err.localizedDescription)
        }
        if cmdBuf.status != .completed {
            throw MonoKernelRuntimeError.commandBufferFailed("Command buffer ended with status \(cmdBuf.status.rawValue)")
        }

        let generated = readGeneratedTokens(clampedMaxToks: clampedMaxToks)
        let wallMs = Double(wallEnd - wallStart) / 1_000_000.0
        let gpuMs = (cmdBuf.gpuEndTime > cmdBuf.gpuStartTime)
            ? (cmdBuf.gpuEndTime - cmdBuf.gpuStartTime) * 1000.0
            : 0.0

        return MonoKernelGenerationResult(
            tokenIDs: generated,
            promptTokenCount: promptCount,
            wallTimeMs: wallMs,
            gpuTimeMs: gpuMs,
            dispatches: 1,
            executionMode: .persistent,
            usedICB: false
        )
    }

    // MARK: - iOS Watchdog-Safe Chunked / Metal ICB Execution (Zero Spinlocks)

    private func runChunkedSafe(
        chunkSize: Int,
        safePrompt: [Int32],
        clampedMaxToks: Int
    ) throws -> MonoKernelGenerationResult {
        let safe = try ensureSafeResources()
        prepareICBsIfNeeded(safe: safe, chunkSize: chunkSize)

        // Reset control header + conv_ring (2048 bytes).
        memset(stateBuffer.contents(), 0, 64)
        memset(stateBuffer.contents().advanced(by: convRingByteOffset), 0, 8 * 128 * MemoryLayout<UInt16>.stride)

        let stateU32 = stateBuffer.contents().bindMemory(to: UInt32.self, capacity: 16)
        stateU32[2] = UInt32(safePrompt[safePrompt.count - 1])  // cur_tok
        stateU32[3] = 0                                         // n_gen
        stateU32[4] = 0                                         // char_cnt
        stateU32[5] = 0                                         // stop
        stateU32[6] = 0                                         // pos
        outBuffer.contents().bindMemory(to: Int32.self, capacity: 1).pointee = 0

        let useICB = (safe.prefillICB != nil && safe.decodeICB != nil)
        var totalGpuMs = 0.0
        var totalSubmissions = 0

        let wallStart = DispatchTime.now().uptimeNanoseconds

        // Phase 1: Prefill (n_prompt - 1 tokens) in bounded chunks of `chunkSize`.
        let prefillCount = max(0, safePrompt.count - 1)
        var prefillDone = 0
        while prefillDone < prefillCount {
            let steps = min(chunkSize, prefillCount - prefillDone)
            let gpuMs = try submitSafeChunk(
                safe: safe,
                isPrefill: true,
                steps: steps,
                useICB: useICB
            )
            totalGpuMs += gpuMs
            totalSubmissions += 1
            prefillDone += steps
        }

        // Phase 2: Autoregressive decode in bounded chunks of `chunkSize` tokens.
        var decodeDone = 0
        while decodeDone < clampedMaxToks {
            if stateU32[5] != 0 { break }
            let steps = min(chunkSize, clampedMaxToks - decodeDone)
            let gpuMs = try submitSafeChunk(
                safe: safe,
                isPrefill: false,
                steps: steps,
                useICB: useICB
            )
            totalGpuMs += gpuMs
            totalSubmissions += 1
            decodeDone += steps
            if stateU32[5] != 0 { break }
        }

        let wallEnd = DispatchTime.now().uptimeNanoseconds
        let generated = readGeneratedTokens(clampedMaxToks: clampedMaxToks)
        let wallMs = Double(wallEnd - wallStart) / 1_000_000.0

        return MonoKernelGenerationResult(
            tokenIDs: generated,
            promptTokenCount: safePrompt.count,
            wallTimeMs: wallMs,
            gpuTimeMs: totalGpuMs,
            dispatches: totalSubmissions,
            executionMode: .chunkedSafe(chunkSize: chunkSize),
            usedICB: useICB
        )
    }

    private func submitSafeChunk(
        safe: SafeExecutionResources,
        isPrefill: Bool,
        steps: Int,
        useICB: Bool
    ) throws -> Double {
        guard let cmdBuf = commandQueue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder()
        else {
            throw MonoKernelRuntimeError.commandBufferFailed("Failed to create safe command buffer/encoder")
        }

        if useICB, let icb = isPrefill ? safe.prefillICB : safe.decodeICB {
            enc.useResources([paramsBuffer, promptBuffer, weights.buffer], usage: .read)
            enc.useResources([stateBuffer, kCacheBuffer, vCacheBuffer, outBuffer], usage: [.read, .write])
            let cmdsPerStep = isPrefill ? 3 : 6
            enc.executeCommandsInBuffer(icb, range: 0..<(steps * cmdsPerStep))
        } else {
            encodeSafeDirect(enc: enc, safe: safe, isPrefill: isPrefill, steps: steps)
        }

        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()

        if let err = cmdBuf.error {
            throw MonoKernelRuntimeError.commandBufferFailed(err.localizedDescription)
        }
        if cmdBuf.status != .completed {
            throw MonoKernelRuntimeError.commandBufferFailed("Safe command buffer ended with status \(cmdBuf.status.rawValue)")
        }

        return (cmdBuf.gpuEndTime > cmdBuf.gpuStartTime)
            ? (cmdBuf.gpuEndTime - cmdBuf.gpuStartTime) * 1000.0
            : 0.0
    }

    private func prepareICBsIfNeeded(safe: SafeExecutionResources, chunkSize: Int) {
        guard safe.supportsICB else { return }
        if safe.icbChunkSize == chunkSize, safe.prefillICB != nil, safe.decodeICB != nil {
            return
        }

        let nTG = Int(weights.config.nThreadgroups)
        let grid1 = MTLSize(width: 1, height: 1, depth: 1)
        let gridN = MTLSize(width: nTG, height: 1, depth: 1)
        let tg32 = MTLSize(width: 32, height: 1, depth: 1)
        let tg128 = MTLSize(width: 32, height: 4, depth: 1)
        let tg256 = MTLSize(width: 32, height: 8, depth: 1)

        func makeICB(maxCommands: Int) -> MTLIndirectCommandBuffer? {
            let desc = MTLIndirectCommandBufferDescriptor()
            desc.commandTypes = [.concurrentDispatch]
            desc.inheritBuffers = false
            desc.inheritPipelineState = false
            desc.maxKernelBufferBindCount = 24
            return device.makeIndirectCommandBuffer(descriptor: desc, maxCommandCount: maxCommands, options: [])
        }

        guard let prefillICB = makeICB(maxCommands: chunkSize * 3),
              let decodeICB = makeICB(maxCommands: chunkSize * 6)
        else {
            safe.invalidateICBs()
            return
        }

        // Encode reusable prefill ICB (3 dispatches/step with explicit barriers; zero spinlocks).
        for step in 0..<chunkSize {
            let base = step * 3

            let c0 = prefillICB.indirectComputeCommandAt(base + 0)
            c0.setComputePipelineState(safe.embedConvPrefill)
            if step > 0 { c0.setBarrier() }
            c0.setKernelBuffer(paramsBuffer, offset: 0, at: 0)
            c0.setKernelBuffer(promptBuffer, offset: 0, at: 1)
            c0.setKernelBuffer(stateBuffer, offset: 0, at: 3)
            c0.setKernelBuffer(weights.buffer, offset: weights.offset(of: .embW), at: 4)
            c0.setKernelBuffer(weights.buffer, offset: weights.offset(of: .embS), at: 5)
            c0.setKernelBuffer(weights.buffer, offset: weights.offset(of: .embB), at: 6)
            c0.setKernelBuffer(weights.buffer, offset: weights.offset(of: .convW), at: 7)
            c0.setKernelBuffer(weights.buffer, offset: weights.offset(of: .rnW), at: 8)
            c0.concurrentDispatchThreadgroups(grid1, threadsPerThreadgroup: tg128)

            let c1 = prefillICB.indirectComputeCommandAt(base + 1)
            c1.setComputePipelineState(safe.layer0Prefill)
            c1.setBarrier()
            c1.setKernelBuffer(paramsBuffer, offset: 0, at: 0)
            c1.setKernelBuffer(stateBuffer, offset: 0, at: 3)
            c1.setKernelBuffer(weights.buffer, offset: weights.offset(of: .rnW), at: 8)
            c1.setKernelBuffer(weights.buffer, offset: weights.offset(of: .wQkv), at: 9)
            c1.setKernelBuffer(weights.buffer, offset: weights.offset(of: .sQkv), at: 10)
            c1.setKernelBuffer(weights.buffer, offset: weights.offset(of: .wGu), at: 11)
            c1.setKernelBuffer(weights.buffer, offset: weights.offset(of: .sGu), at: 12)
            c1.setKernelBuffer(kCacheBuffer, offset: 0, at: 13)
            c1.setKernelBuffer(vCacheBuffer, offset: 0, at: 14)
            c1.setKernelBuffer(weights.buffer, offset: weights.offset(of: .aoSublnW), at: 15)
            c1.setKernelBuffer(weights.buffer, offset: weights.offset(of: .ffSublnW), at: 16)
            c1.setKernelBuffer(weights.buffer, offset: weights.offset(of: .wOC), at: 17)
            c1.setKernelBuffer(weights.buffer, offset: weights.offset(of: .sO), at: 18)
            c1.setKernelBuffer(weights.buffer, offset: weights.offset(of: .wDC), at: 19)
            c1.setKernelBuffer(weights.buffer, offset: weights.offset(of: .sD), at: 20)
            c1.concurrentDispatchThreadgroups(gridN, threadsPerThreadgroup: tg256)

            let c2 = prefillICB.indirectComputeCommandAt(base + 2)
            c2.setComputePipelineState(safe.prefillL1KV)
            c2.setBarrier()
            c2.setKernelBuffer(paramsBuffer, offset: 0, at: 0)
            c2.setKernelBuffer(stateBuffer, offset: 0, at: 3)
            c2.setKernelBuffer(weights.buffer, offset: weights.offset(of: .rnW), at: 8)
            c2.setKernelBuffer(weights.buffer, offset: weights.offset(of: .wQkv), at: 9)
            c2.setKernelBuffer(weights.buffer, offset: weights.offset(of: .sQkv), at: 10)
            c2.setKernelBuffer(kCacheBuffer, offset: 0, at: 13)
            c2.setKernelBuffer(vCacheBuffer, offset: 0, at: 14)
            c2.concurrentDispatchThreadgroups(grid1, threadsPerThreadgroup: tg256)
        }

        // Encode reusable decode ICB (6 dispatches/step with explicit barriers; zero spinlocks).
        for step in 0..<chunkSize {
            let base = step * 6

            let d0 = decodeICB.indirectComputeCommandAt(base + 0)
            d0.setComputePipelineState(safe.embedConvDecode)
            if step > 0 { d0.setBarrier() }
            d0.setKernelBuffer(paramsBuffer, offset: 0, at: 0)
            d0.setKernelBuffer(stateBuffer, offset: 0, at: 3)
            d0.setKernelBuffer(weights.buffer, offset: weights.offset(of: .embW), at: 4)
            d0.setKernelBuffer(weights.buffer, offset: weights.offset(of: .embS), at: 5)
            d0.setKernelBuffer(weights.buffer, offset: weights.offset(of: .embB), at: 6)
            d0.setKernelBuffer(weights.buffer, offset: weights.offset(of: .convW), at: 7)
            d0.concurrentDispatchThreadgroups(grid1, threadsPerThreadgroup: tg128)

            func encodeLayer(_ cmd: MTLIndirectComputeCommand, pso: MTLComputePipelineState) {
                cmd.setComputePipelineState(pso)
                cmd.setBarrier()
                cmd.setKernelBuffer(paramsBuffer, offset: 0, at: 0)
                cmd.setKernelBuffer(stateBuffer, offset: 0, at: 3)
                cmd.setKernelBuffer(weights.buffer, offset: weights.offset(of: .rnW), at: 8)
                cmd.setKernelBuffer(weights.buffer, offset: weights.offset(of: .wQkv), at: 9)
                cmd.setKernelBuffer(weights.buffer, offset: weights.offset(of: .sQkv), at: 10)
                cmd.setKernelBuffer(weights.buffer, offset: weights.offset(of: .wGu), at: 11)
                cmd.setKernelBuffer(weights.buffer, offset: weights.offset(of: .sGu), at: 12)
                cmd.setKernelBuffer(kCacheBuffer, offset: 0, at: 13)
                cmd.setKernelBuffer(vCacheBuffer, offset: 0, at: 14)
                cmd.setKernelBuffer(weights.buffer, offset: weights.offset(of: .aoSublnW), at: 15)
                cmd.setKernelBuffer(weights.buffer, offset: weights.offset(of: .ffSublnW), at: 16)
                cmd.setKernelBuffer(weights.buffer, offset: weights.offset(of: .wOC), at: 17)
                cmd.setKernelBuffer(weights.buffer, offset: weights.offset(of: .sO), at: 18)
                cmd.setKernelBuffer(weights.buffer, offset: weights.offset(of: .wDC), at: 19)
                cmd.setKernelBuffer(weights.buffer, offset: weights.offset(of: .sD), at: 20)
                cmd.concurrentDispatchThreadgroups(gridN, threadsPerThreadgroup: tg256)
            }

            encodeLayer(decodeICB.indirectComputeCommandAt(base + 1), pso: safe.layer0Decode)

            let d2 = decodeICB.indirectComputeCommandAt(base + 2)
            d2.setComputePipelineState(safe.reduceX)
            d2.setBarrier()
            d2.setKernelBuffer(paramsBuffer, offset: 0, at: 0)
            d2.setKernelBuffer(stateBuffer, offset: 0, at: 3)
            d2.concurrentDispatchThreadgroups(grid1, threadsPerThreadgroup: tg128)

            encodeLayer(decodeICB.indirectComputeCommandAt(base + 3), pso: safe.layer1Decode)

            let d4 = decodeICB.indirectComputeCommandAt(base + 4)
            d4.setComputePipelineState(safe.lmHeadS1)
            d4.setBarrier()
            d4.setKernelBuffer(paramsBuffer, offset: 0, at: 0)
            d4.setKernelBuffer(stateBuffer, offset: 0, at: 3)
            d4.setKernelBuffer(weights.buffer, offset: weights.offset(of: .embW), at: 4)
            d4.setKernelBuffer(weights.buffer, offset: weights.offset(of: .embS), at: 5)
            d4.setKernelBuffer(weights.buffer, offset: weights.offset(of: .embB), at: 6)
            d4.setKernelBuffer(weights.buffer, offset: weights.offset(of: .nfW), at: 21)
            d4.concurrentDispatchThreadgroups(gridN, threadsPerThreadgroup: tg256)

            let d5 = decodeICB.indirectComputeCommandAt(base + 5)
            d5.setComputePipelineState(safe.argmaxS2)
            d5.setBarrier()
            d5.setKernelBuffer(paramsBuffer, offset: 0, at: 0)
            d5.setKernelBuffer(weights.buffer, offset: weights.offset(of: .tokLens), at: 2)
            d5.setKernelBuffer(stateBuffer, offset: 0, at: 3)
            d5.setKernelBuffer(outBuffer, offset: 0, at: 22)
            d5.concurrentDispatchThreadgroups(grid1, threadsPerThreadgroup: tg32)
        }

        safe.prefillICB = prefillICB
        safe.decodeICB = decodeICB
        safe.icbChunkSize = chunkSize
    }

    private func encodeSafeDirect(
        enc: MTLComputeCommandEncoder,
        safe: SafeExecutionResources,
        isPrefill: Bool,
        steps: Int
    ) {
        let nTG = Int(weights.config.nThreadgroups)
        let grid1 = MTLSize(width: 1, height: 1, depth: 1)
        let gridN = MTLSize(width: nTG, height: 1, depth: 1)
        let tg32 = MTLSize(width: 32, height: 1, depth: 1)
        let tg128 = MTLSize(width: 32, height: 4, depth: 1)
        let tg256 = MTLSize(width: 32, height: 8, depth: 1)

        // Bind all common buffers once on the serial compute encoder.
        enc.setBuffer(paramsBuffer, offset: 0, index: 0)
        enc.setBuffer(promptBuffer, offset: 0, index: 1)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .tokLens), index: 2)
        enc.setBuffer(stateBuffer, offset: 0, index: 3)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .embW), index: 4)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .embS), index: 5)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .embB), index: 6)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .convW), index: 7)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .rnW), index: 8)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .wQkv), index: 9)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .sQkv), index: 10)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .wGu), index: 11)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .sGu), index: 12)
        enc.setBuffer(kCacheBuffer, offset: 0, index: 13)
        enc.setBuffer(vCacheBuffer, offset: 0, index: 14)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .aoSublnW), index: 15)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .ffSublnW), index: 16)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .wOC), index: 17)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .sO), index: 18)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .wDC), index: 19)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .sD), index: 20)
        enc.setBuffer(weights.buffer, offset: weights.offset(of: .nfW), index: 21)
        enc.setBuffer(outBuffer, offset: 0, index: 22)

        if isPrefill {
            for _ in 0..<steps {
                enc.setComputePipelineState(safe.embedConvPrefill)
                enc.dispatchThreadgroups(grid1, threadsPerThreadgroup: tg128)
                enc.setComputePipelineState(safe.layer0Prefill)
                enc.dispatchThreadgroups(gridN, threadsPerThreadgroup: tg256)
                enc.setComputePipelineState(safe.prefillL1KV)
                enc.dispatchThreadgroups(grid1, threadsPerThreadgroup: tg256)
            }
        } else {
            for _ in 0..<steps {
                enc.setComputePipelineState(safe.embedConvDecode)
                enc.dispatchThreadgroups(grid1, threadsPerThreadgroup: tg128)
                enc.setComputePipelineState(safe.layer0Decode)
                enc.dispatchThreadgroups(gridN, threadsPerThreadgroup: tg256)
                enc.setComputePipelineState(safe.reduceX)
                enc.dispatchThreadgroups(grid1, threadsPerThreadgroup: tg128)
                enc.setComputePipelineState(safe.layer1Decode)
                enc.dispatchThreadgroups(gridN, threadsPerThreadgroup: tg256)
                enc.setComputePipelineState(safe.lmHeadS1)
                enc.dispatchThreadgroups(gridN, threadsPerThreadgroup: tg256)
                enc.setComputePipelineState(safe.argmaxS2)
                enc.dispatchThreadgroups(grid1, threadsPerThreadgroup: tg32)
            }
        }
    }

    // MARK: - Private Helpers

    private func ensureSafeResources() throws -> SafeExecutionResources {
        if let existing = safeResources {
            return existing
        }
        let created = try SafeExecutionResources(device: device, library: library)
        self.safeResources = created
        return created
    }

    private func readGeneratedTokens(clampedMaxToks: Int) -> [Int32] {
        let outPtr = outBuffer.contents().bindMemory(to: Int32.self, capacity: clampedMaxToks + 1)
        let nGen = max(0, min(clampedMaxToks, Int(outPtr[0])))
        var generated: [Int32] = []
        generated.reserveCapacity(nGen)
        for i in 0..<nGen {
            generated.append(outPtr[1 + i])
        }
        return generated
    }

    private func ensureCapacities(promptCount: Int, outCount: Int) throws {
        var reallocated = false
        if promptCount > promptCapacity {
            guard let buf = device.makeBuffer(
                length: promptCount * MemoryLayout<Int32>.stride,
                options: .storageModeShared
            ) else {
                throw MonoKernelRuntimeError.bufferAllocationFailed("prompt_ids")
            }
            promptBuffer = buf
            promptCapacity = promptCount
            reallocated = true
        }
        if outCount > outCapacity {
            guard let buf = device.makeBuffer(
                length: outCount * MemoryLayout<Int32>.stride,
                options: .storageModeShared
            ) else {
                throw MonoKernelRuntimeError.bufferAllocationFailed("out_buf")
            }
            outBuffer = buf
            outCapacity = outCount
            reallocated = true
        }
        if reallocated {
            safeResources?.invalidateICBs()
        }
    }

    private static func loadMetalLibrary(device: MTLDevice, metallibURL: URL? = nil) throws -> MTLLibrary {
        // 0. Explicit precompiled .metallib URL (zero runtime compiler overhead, lowest phys_footprint).
        if let url = metallibURL,
           let lib = try? device.makeLibrary(URL: url),
           lib.functionNames.contains("monokernel_2l_turbo_v17_generate") {
            return lib
        }

        // 1. Prefer precompiled default.metallib / MonoKernelShaders.metallib (zero shader compile time in Xcode App Clips / Extensions).
        if let url = Bundle.module.url(forResource: "MonoKernelShaders", withExtension: "metallib"),
           let lib = try? device.makeLibrary(URL: url),
           lib.functionNames.contains("monokernel_2l_turbo_v17_generate") {
            return lib
        }
        if let lib = try? device.makeDefaultLibrary(bundle: Bundle.module),
           lib.functionNames.contains("monokernel_2l_turbo_v17_generate") {
            return lib
        }
        if let mainLib = device.makeDefaultLibrary(),
           mainLib.functionNames.contains("monokernel_2l_turbo_v17_generate") {
            return mainLib
        }

        // 2. Fallback: compile MonoKernelShaders.metal directly from SwiftPM Bundle.module.
        guard let url = Bundle.module.url(forResource: "MonoKernelShaders", withExtension: "metal"),
              let source = try? String(contentsOf: url, encoding: .utf8)
        else {
            throw MonoKernelRuntimeError.shaderSourceNotFound
        }

        let opts = MTLCompileOptions()
        opts.fastMathEnabled = true
        if #available(macOS 15.0, iOS 18.0, *) {
            opts.languageVersion = .version3_2
        }
        do {
            return try device.makeLibrary(source: source, options: opts)
        } catch {
            throw MonoKernelRuntimeError.shaderCompilationFailed(error.localizedDescription)
        }
    }
}
