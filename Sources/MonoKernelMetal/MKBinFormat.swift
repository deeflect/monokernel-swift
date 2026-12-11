import Darwin
import Foundation
import Metal

/// Architecture configuration parsed directly from the `.mkbin` binary header (zero JSON!).
public struct MonoKernelConfig: Equatable, Sendable {
    public let version: UInt32
    public let flags: UInt32
    public let vocabSize: UInt32
    public let nLayers: UInt32
    public let dRes: UInt32
    public let dAttn: UInt32
    public let nHeads: UInt32
    public let nKVHeads: UInt32
    public let dFF: UInt32
    public let tileN: UInt32
    public let convKernelSize: UInt32
    public let maxSeqLen: UInt32
    public let embBits: UInt32
    public let embGroupSize: UInt32
    public let eotID: UInt32
    public let ropeTheta: Float

    /// Number of FlashFFN threadgroups (`d_ff / tile_n`).
    public var nFFThreadgroups: UInt32 { dFF / tileN }
    /// Total cooperative threadgroups (`4` split-head Attn + `nFFThreadgroups` FlashFFN).
    public var nThreadgroups: UInt32 { 4 + nFFThreadgroups }
    /// Number of 32-row coalesced embedding blocks (`vocab_size / 32`).
    public var nEmbBlocks: UInt32 { vocabSize / 32 }
    /// RoPE base-2 exponent step per lane (`-log2(rope_theta) / 32.0`).
    public var ropeLog2Step: Float { -log2f(ropeTheta) / 32.0 }

    public init(
        version: UInt32 = 1,
        flags: UInt32 = 0x3,
        vocabSize: UInt32 = 16384,
        nLayers: UInt32 = 2,
        dRes: UInt32 = 128,
        dAttn: UInt32 = 256,
        nHeads: UInt32 = 4,
        nKVHeads: UInt32 = 2,
        dFF: UInt32 = 2048,
        tileN: UInt32 = 128,
        convKernelSize: UInt32 = 8,
        maxSeqLen: UInt32 = 512,
        embBits: UInt32 = 4,
        embGroupSize: UInt32 = 64,
        eotID: UInt32 = 0,
        ropeTheta: Float = 10000.0
    ) {
        self.version = version
        self.flags = flags
        self.vocabSize = vocabSize
        self.nLayers = nLayers
        self.dRes = dRes
        self.dAttn = dAttn
        self.nHeads = nHeads
        self.nKVHeads = nKVHeads
        self.dFF = dFF
        self.tileN = tileN
        self.convKernelSize = convKernelSize
        self.maxSeqLen = maxSeqLen
        self.embBits = embBits
        self.embGroupSize = embGroupSize
        self.eotID = eotID
        self.ropeTheta = ropeTheta
    }
}

/// Ordered tensor slots stored inside a `.mkbin` binary weight container.
public enum MKBinTensorSlot: Int, CaseIterable, Sendable {
    case embW = 0
    case embS = 1
    case embB = 2
    case convW = 3
    case rnW = 4
    case wQkv = 5
    case sQkv = 6
    case wGu = 7
    case sGu = 8
    case aoSublnW = 9
    case ffSublnW = 10
    case wOC = 11
    case sO = 12
    case wDC = 13
    case sD = 14
    case nfW = 15
    case tokLens = 16

    public static let expectedCount: Int = 17
}

/// Byte offset and length of a single 64-byte-aligned tensor blob inside `.mkbin`.
public struct MKBinTensorSpan: Equatable, Sendable {
    public let offset: Int
    public let length: Int
}

public enum MKBinError: Error, LocalizedError {
    case openFailed(path: String, errno: Int32)
    case statFailed(path: String, errno: Int32)
    case fileTooSmall(size: Int)
    case mmapFailed(path: String, errno: Int32)
    case invalidMagic
    case unsupportedVersion(UInt32)
    case unsupportedConfig(String)
    case invalidTensorDirectory(String)
    case metalBufferCreationFailed

    public var errorDescription: String? {
        switch self {
        case let .openFailed(path, code):
            return "Failed to open .mkbin at \(path) (errno \(code))"
        case let .statFailed(path, code):
            return "Failed to stat .mkbin at \(path) (errno \(code))"
        case let .fileTooSmall(size):
            return ".mkbin file too small (\(size) bytes; header requires 512 bytes)"
        case let .mmapFailed(path, code):
            return "mmap() failed for \(path) (errno \(code))"
        case .invalidMagic:
            return "Invalid .mkbin magic bytes (expected 'MKBIN001')"
        case let .unsupportedVersion(v):
            return "Unsupported .mkbin format version \(v)"
        case let .unsupportedConfig(msg):
            return "Unsupported MonoKernel architecture config: \(msg)"
        case let .invalidTensorDirectory(msg):
            return "Invalid .mkbin tensor directory: \(msg)"
        case .metalBufferCreationFailed:
            return "Failed to wrap .mkbin memory in MTLBuffer"
        }
    }
}

/// Zero-copy `mmap`-backed `.mkbin` binary weight container wrapped in a single shared `MTLBuffer`.
///
/// Loading a 1.7 MB MonoKernel checkpoint takes `<0.2 ms` with zero JSON parsing, zero heap copies,
/// and instant clean-page backing directly into Apple Silicon unified memory.
public final class MKBinMappedWeights {
    public static let magicBytes: [UInt8] = Array("MKBIN001".utf8)
    public static let headerSize: Int = 512
    public static let tensorAlignment: Int = 64

    public let config: MonoKernelConfig
    public let spans: [MKBinTensorSpan]
    public let buffer: MTLBuffer
    public let fileByteLength: Int
    public let mappedByteLength: Int
    public let isZeroCopyMapped: Bool

    /// Timing of the last load operation in milliseconds (for benchmarking & telemetry).
    public let loadTimeMs: Double

    /// Convenience accessor for a tensor's byte offset inside `buffer`.
    @inline(__always)
    public func offset(of slot: MKBinTensorSlot) -> Int {
        spans[slot.rawValue].offset
    }

    /// Convenience accessor for a tensor's byte length inside `buffer`.
    @inline(__always)
    public func length(of slot: MKBinTensorSlot) -> Int {
        spans[slot.rawValue].length
    }

    /// Total active bytes across all weight tensors (excluding header padding and `tok_lens`).
    public var activeWeightBytes: Int {
        spans.prefix(MKBinTensorSlot.tokLens.rawValue).reduce(0) { $0 + $1.length }
    }

    /// Load a `.mkbin` file via read-only `mmap()` and wrap it zero-copy in an `MTLBuffer`.
    public init(url: URL, device: MTLDevice) throws {
        let t0 = DispatchTime.now().uptimeNanoseconds

        let path = url.path
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else {
            throw MKBinError.openFailed(path: path, errno: errno)
        }
        defer { close(fd) }

        var st = stat()
        guard fstat(fd, &st) == 0 else {
            throw MKBinError.statFailed(path: path, errno: errno)
        }
        let fileSize = Int(st.st_size)
        guard fileSize >= Self.headerSize else {
            throw MKBinError.fileTooSmall(size: fileSize)
        }

        let pageSize = Int(getpagesize())
        let alignedMapLen = ((fileSize + pageSize - 1) / pageSize) * pageSize

        let rawPtr = mmap(nil, alignedMapLen, PROT_READ, MAP_PRIVATE, fd, 0)
        guard rawPtr != MAP_FAILED, let mappedPtr = rawPtr else {
            throw MKBinError.mmapFailed(path: path, errno: errno)
        }

        // Parse and validate header before transferring ownership to the MTLBuffer deallocator.
        let parsed: (MonoKernelConfig, [MKBinTensorSpan])
        do {
            let rawBuf = UnsafeRawBufferPointer(start: mappedPtr, count: fileSize)
            parsed = try Self.parseHeader(rawBuf)
        } catch {
            munmap(mappedPtr, alignedMapLen)
            throw error
        }

        let mapLengthCopy = alignedMapLen
        if let zeroCopyBuf = device.makeBuffer(
            bytesNoCopy: mappedPtr,
            length: alignedMapLen,
            options: .storageModeShared,
            deallocator: { ptr, len in
                munmap(ptr, len)
            }
        ) {
            self.config = parsed.0
            self.spans = parsed.1
            self.buffer = zeroCopyBuf
            self.fileByteLength = fileSize
            self.mappedByteLength = mapLengthCopy
            self.isZeroCopyMapped = true
        } else {
            // Rare fallback if a platform/device rejects bytesNoCopy on read-only mmap:
            defer { munmap(mappedPtr, alignedMapLen) }
            guard let copiedBuf = device.makeBuffer(
                bytes: mappedPtr,
                length: fileSize,
                options: .storageModeShared
            ) else {
                throw MKBinError.metalBufferCreationFailed
            }
            self.config = parsed.0
            self.spans = parsed.1
            self.buffer = copiedBuf
            self.fileByteLength = fileSize
            self.mappedByteLength = fileSize
            self.isZeroCopyMapped = false
        }

        let t1 = DispatchTime.now().uptimeNanoseconds
        self.loadTimeMs = Double(t1 - t0) / 1_000_000.0
    }

    /// Load a `.mkbin` blob from an in-memory `Data` buffer (useful for embedded tests or network streams).
    public init(data: Data, device: MTLDevice) throws {
        let t0 = DispatchTime.now().uptimeNanoseconds
        guard data.count >= Self.headerSize else {
            throw MKBinError.fileTooSmall(size: data.count)
        }
        let parsed: (MonoKernelConfig, [MKBinTensorSpan]) = try data.withUnsafeBytes { rawBuf in
            try Self.parseHeader(rawBuf)
        }
        let mtlBuf: MTLBuffer? = data.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return nil }
            return device.makeBuffer(bytes: base, length: data.count, options: .storageModeShared)
        }
        guard let buffer = mtlBuf else {
            throw MKBinError.metalBufferCreationFailed
        }
        self.config = parsed.0
        self.spans = parsed.1
        self.buffer = buffer
        self.fileByteLength = data.count
        self.mappedByteLength = data.count
        self.isZeroCopyMapped = false
        let t1 = DispatchTime.now().uptimeNanoseconds
        self.loadTimeMs = Double(t1 - t0) / 1_000_000.0
    }

    // MARK: - Header Parser & Validator

    private static func readU32(_ buf: UnsafeRawBufferPointer, at offset: Int) -> UInt32 {
        buf.loadUnaligned(fromByteOffset: offset, as: UInt32.self).littleEndian
    }

    private static func readU64(_ buf: UnsafeRawBufferPointer, at offset: Int) -> UInt64 {
        buf.loadUnaligned(fromByteOffset: offset, as: UInt64.self).littleEndian
    }

    public static func parseHeader(_ buf: UnsafeRawBufferPointer) throws -> (MonoKernelConfig, [MKBinTensorSpan]) {
        guard buf.count >= headerSize else {
            throw MKBinError.fileTooSmall(size: buf.count)
        }
        for i in 0..<8 {
            if buf[i] != magicBytes[i] {
                throw MKBinError.invalidMagic
            }
        }
        let version = readU32(buf, at: 8)
        guard version == 1 else {
            throw MKBinError.unsupportedVersion(version)
        }
        let flags = readU32(buf, at: 12)
        let vocabSize = readU32(buf, at: 16)
        let nLayers = readU32(buf, at: 20)
        let dRes = readU32(buf, at: 24)
        let dAttn = readU32(buf, at: 28)
        let nHeads = readU32(buf, at: 32)
        let nKVHeads = readU32(buf, at: 36)
        let dFF = readU32(buf, at: 40)
        let tileN = readU32(buf, at: 44)
        let convKernelSize = readU32(buf, at: 48)
        let maxSeqLen = readU32(buf, at: 52)
        let embBits = readU32(buf, at: 56)
        let embGroupSize = readU32(buf, at: 60)
        let eotID = readU32(buf, at: 64)
        let ropeThetaBits = readU32(buf, at: 68)
        let tensorCount = readU32(buf, at: 72)

        let cfg = MonoKernelConfig(
            version: version,
            flags: flags,
            vocabSize: vocabSize,
            nLayers: nLayers,
            dRes: dRes,
            dAttn: dAttn,
            nHeads: nHeads,
            nKVHeads: nKVHeads,
            dFF: dFF,
            tileN: tileN,
            convKernelSize: convKernelSize,
            maxSeqLen: maxSeqLen,
            embBits: embBits,
            embGroupSize: embGroupSize,
            eotID: eotID,
            ropeTheta: Float(bitPattern: ropeThetaBits)
        )

        // Validate architecture invariants required by the MonoKernel V17 Metal megakernel.
        guard cfg.nLayers == 2 else {
            throw MKBinError.unsupportedConfig("nLayers=\(cfg.nLayers) (expected 2)")
        }
        guard cfg.dRes == 128 && cfg.dAttn == 256 && cfg.nHeads == 4 && cfg.nKVHeads == 2 else {
            throw MKBinError.unsupportedConfig("expected dRes=128, dAttn=256, nHeads=4, nKVHeads=2")
        }
        guard cfg.tileN == 128 && cfg.dFF >= 128 && cfg.dFF % cfg.tileN == 0 else {
            throw MKBinError.unsupportedConfig("dFF=\(cfg.dFF) must be a positive multiple of tileN=128")
        }
        guard cfg.vocabSize >= 32 && cfg.vocabSize % 32 == 0 else {
            throw MKBinError.unsupportedConfig("vocabSize=\(cfg.vocabSize) must be a multiple of 32")
        }
        guard cfg.convKernelSize == 8 && cfg.embBits == 4 && cfg.embGroupSize == 64 else {
            throw MKBinError.unsupportedConfig("expected convKernelSize=8, embBits=4, embGroupSize=64")
        }
        guard Int(tensorCount) == MKBinTensorSlot.expectedCount else {
            throw MKBinError.invalidTensorDirectory("tensorCount=\(tensorCount), expected \(MKBinTensorSlot.expectedCount)")
        }

        let expectedLengths = expectedTensorByteLengths(for: cfg)
        var spans: [MKBinTensorSpan] = []
        spans.reserveCapacity(MKBinTensorSlot.expectedCount)

        for i in 0..<MKBinTensorSlot.expectedCount {
            let entryBase = 96 + i * 16
            let off = Int(readU64(buf, at: entryBase))
            let len = Int(readU64(buf, at: entryBase + 8))
            guard off >= headerSize, off % tensorAlignment == 0 else {
                throw MKBinError.invalidTensorDirectory("slot \(i) offset \(off) not >= \(headerSize) and 64B-aligned")
            }
            guard len == expectedLengths[i] else {
                throw MKBinError.invalidTensorDirectory("slot \(i) length \(len) != expected \(expectedLengths[i])")
            }
            guard off + len <= buf.count else {
                throw MKBinError.invalidTensorDirectory("slot \(i) [\(off)..<\(off + len)] exceeds file size \(buf.count)")
            }
            spans.append(MKBinTensorSpan(offset: off, length: len))
        }

        return (cfg, spans)
    }

    public static func expectedTensorByteLengths(for cfg: MonoKernelConfig) -> [Int] {
        let nbEmb = Int(cfg.nEmbBlocks)
        let nL = Int(cfg.nLayers)
        let dFF = Int(cfg.dFF)
        let nbFF = dFF / 32
        let nFFTG = Int(cfg.nFFThreadgroups)
        let v = Int(cfg.vocabSize)

        return [
            nbEmb * 16 * 32 * 4,        // 0: emb_w   uint32 [V/32, 16, 32]
            nbEmb * 2 * 32 * 2,         // 1: emb_s   float16 [V/32, 2, 32]
            nbEmb * 2 * 32 * 2,         // 2: emb_b   float16 [V/32, 2, 32]
            8 * 128 * 2,                // 3: conv_w  float16 [8, 128]
            nL * 128 * 2,               // 4: rn_w    float16 [2, 128]
            nL * 16 * 8 * 32 * 4,       // 5: w_qkv   uint32 [2, 16, 8, 32]
            nL * 512 * 2,               // 6: s_qkv   float16 [2, 512]
            nL * nbFF * 16 * 32 * 4,    // 7: w_gu    uint32 [2, d_ff/32, 16, 32]
            nL * 2 * dFF * 2,           // 8: s_gu    float16 [2, 2, d_ff]
            nL * 256 * 2,               // 9: ao_subln_w float16 [2, 256]
            nL * dFF * 2,               // 10: ff_subln_w float16 [2, d_ff]
            nL * 4 * 4 * 128 * 4,       // 11: w_o_c  uint32 [2, 4, 4, 128]
            nL * 128 * 2,               // 12: s_o    float16 [2, 128]
            nL * nFFTG * 8 * 128 * 4,   // 13: w_d_c  uint32 [2, n_ff_tg, 8, 128]
            nL * 128 * 2,               // 14: s_d    float16 [2, 128]
            128 * 2,                    // 15: nf_w   float16 [128]
            v * 4,                      // 16: tok_lens uint32 [V]
        ]
    }
}
