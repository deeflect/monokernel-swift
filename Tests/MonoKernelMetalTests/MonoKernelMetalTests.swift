import Foundation
import Metal
import XCTest
@testable import MonoKernelMetal

final class MonoKernelMetalTests: XCTestCase {

    // MARK: - Deterministic Synthetic `.mkbin` Builder (Zero External Dependencies)

    private struct SplitMix64 {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }
        mutating func nextU32() -> UInt32 { UInt32(truncatingIfNeeded: next()) }
        mutating func nextFloat(range: ClosedRange<Float>) -> Float {
            let u = Float(next() >> 40) / Float(1 << 24)
            return range.lowerBound + u * (range.upperBound - range.lowerBound)
        }
    }

    private static func floatToF16Bits(_ value: Float) -> UInt16 {
        Float16(value).bitPattern
    }

    /// Build a valid, 16KB-page-aligned `.mkbin` file purely in Swift so `swift test` is 100% standalone.
    private static func writeSyntheticMKBin(
        to url: URL,
        vocabSize: UInt32 = 512,
        dFF: UInt32 = 512,
        maxSeqLen: UInt32 = 128,
        seed: UInt64 = 1337
    ) throws {
        let cfg = MonoKernelConfig(
            vocabSize: vocabSize,
            nLayers: 2,
            dRes: 128,
            dAttn: 256,
            nHeads: 4,
            nKVHeads: 2,
            dFF: dFF,
            tileN: 128,
            convKernelSize: 8,
            maxSeqLen: maxSeqLen,
            embBits: 4,
            embGroupSize: 64,
            eotID: 0,
            ropeTheta: 10000.0
        )

        var rng = SplitMix64(state: seed)
        let lengths = MKBinMappedWeights.expectedTensorByteLengths(for: cfg)

        func makeU32Blob(bytes: Int, ternaryCodesOnly: Bool) -> Data {
            var data = Data(count: bytes)
            data.withUnsafeMutableBytes { raw in
                let ptr = raw.bindMemory(to: UInt32.self)
                for i in 0..<ptr.count {
                    if ternaryCodesOnly {
                        // Pack 16 valid ternary codes in {0, 1, 2} representing {-1, 0, +1}.
                        var word: UInt32 = 0
                        let r = rng.next()
                        for k in 0..<16 {
                            let code = UInt32((r >> (k * 3)) % 3)
                            word |= code << (2 * k)
                        }
                        ptr[i] = word.littleEndian
                    } else {
                        ptr[i] = rng.nextU32().littleEndian
                    }
                }
            }
            return data
        }

        func makeF16Blob(bytes: Int, range: ClosedRange<Float>) -> Data {
            var data = Data(count: bytes)
            data.withUnsafeMutableBytes { raw in
                let ptr = raw.bindMemory(to: UInt16.self)
                for i in 0..<ptr.count {
                    ptr[i] = floatToF16Bits(rng.nextFloat(range: range)).littleEndian
                }
            }
            return data
        }

        var tokLens = Data(count: lengths[MKBinTensorSlot.tokLens.rawValue])
        tokLens.withUnsafeMutableBytes { raw in
            let ptr = raw.bindMemory(to: UInt32.self)
            for i in 0..<ptr.count {
                ptr[i] = (i == 0 ? UInt32(0) : UInt32(3)).littleEndian
            }
        }

        let blobs: [Data] = [
            makeU32Blob(bytes: lengths[0], ternaryCodesOnly: false),  // embW (4-bit nibbles)
            makeF16Blob(bytes: lengths[1], range: 0.02...0.08),       // embS
            makeF16Blob(bytes: lengths[2], range: -0.4...(-0.1)),     // embB
            makeF16Blob(bytes: lengths[3], range: -0.15...0.15),      // convW
            makeF16Blob(bytes: lengths[4], range: 0.9...1.1),         // rnW
            makeU32Blob(bytes: lengths[5], ternaryCodesOnly: true),   // wQkv
            makeF16Blob(bytes: lengths[6], range: 0.04...0.12),       // sQkv
            makeU32Blob(bytes: lengths[7], ternaryCodesOnly: true),   // wGu
            makeF16Blob(bytes: lengths[8], range: 0.04...0.12),       // sGu
            makeF16Blob(bytes: lengths[9], range: 0.9...1.1),         // aoSublnW
            makeF16Blob(bytes: lengths[10], range: 0.9...1.1),        // ffSublnW
            makeU32Blob(bytes: lengths[11], ternaryCodesOnly: true),  // wOC
            makeF16Blob(bytes: lengths[12], range: 0.03...0.08),      // sO
            makeU32Blob(bytes: lengths[13], ternaryCodesOnly: true),  // wDC
            makeF16Blob(bytes: lengths[14], range: 0.02...0.06),      // sD
            makeF16Blob(bytes: lengths[15], range: 0.9...1.1),        // nfW
            tokLens,                                                  // tokLens
        ]

        func alignUp(_ n: Int, _ a: Int) -> Int { ((n + a - 1) / a) * a }

        var cursor = MKBinMappedWeights.headerSize
        var spans: [(Int, Int)] = []
        for b in blobs {
            cursor = alignUp(cursor, MKBinMappedWeights.tensorAlignment)
            spans.append((cursor, b.count))
            cursor += b.count
        }
        let payloadEnd = cursor
        let totalBytes = alignUp(payloadEnd, 16384)

        var fileData = Data(count: totalBytes)
        fileData.withUnsafeMutableBytes { raw in
            let base = raw.baseAddress!
            for (i, byte) in MKBinMappedWeights.magicBytes.enumerated() {
                raw[i] = byte
            }
            func writeU32(_ v: UInt32, at off: Int) {
                var le = v.littleEndian
                memcpy(base.advanced(by: off), &le, 4)
            }
            func writeU64(_ v: UInt64, at off: Int) {
                var le = v.littleEndian
                memcpy(base.advanced(by: off), &le, 8)
            }
            writeU32(cfg.version, at: 8)
            writeU32(cfg.flags, at: 12)
            writeU32(cfg.vocabSize, at: 16)
            writeU32(cfg.nLayers, at: 20)
            writeU32(cfg.dRes, at: 24)
            writeU32(cfg.dAttn, at: 28)
            writeU32(cfg.nHeads, at: 32)
            writeU32(cfg.nKVHeads, at: 36)
            writeU32(cfg.dFF, at: 40)
            writeU32(cfg.tileN, at: 44)
            writeU32(cfg.convKernelSize, at: 48)
            writeU32(cfg.maxSeqLen, at: 52)
            writeU32(cfg.embBits, at: 56)
            writeU32(cfg.embGroupSize, at: 60)
            writeU32(cfg.eotID, at: 64)
            writeU32(cfg.ropeTheta.bitPattern, at: 68)
            writeU32(UInt32(MKBinTensorSlot.expectedCount), at: 72)
            writeU32(0, at: 76)
            writeU64(UInt64(payloadEnd), at: 80)
            writeU64(UInt64(totalBytes), at: 88)
            for (idx, (off, len)) in spans.enumerated() {
                writeU64(UInt64(off), at: 96 + idx * 16)
                writeU64(UInt64(len), at: 96 + idx * 16 + 8)
            }
            for ((off, _), blob) in zip(spans, blobs) {
                blob.withUnsafeBytes { src in
                    _ = memcpy(base.advanced(by: off), src.baseAddress!, blob.count)
                }
            }
        }
        try fileData.write(to: url)
    }

    // MARK: - Tests

    func testMKBinZeroCopyMmapLoadAndValidation() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("mkbin_test_\(UUID().uuidString).mkbin")
        defer { try? FileManager.default.removeItem(at: tmp) }

        try Self.writeSyntheticMKBin(to: tmp, vocabSize: 16384, dFF: 2048, maxSeqLen: 512)
        let weights = try MKBinMappedWeights(url: tmp, device: device)

        XCTAssertTrue(weights.isZeroCopyMapped, "Expected zero-copy mmap -> MTLBuffer(bytesNoCopy:)")
        XCTAssertEqual(weights.config.vocabSize, 16384)
        XCTAssertEqual(weights.config.dFF, 2048)
        XCTAssertEqual(weights.config.nThreadgroups, 20)
        XCTAssertEqual(weights.spans.count, MKBinTensorSlot.expectedCount)
        XCTAssertLessThan(weights.loadTimeMs, 10.0)
        print(
            String(
                format: "[MKBin] Zero-copy mmap loaded %.1f KB (%.1f KB active) in %.3f ms (zeroCopy=%@)",
                Double(weights.fileByteLength) / 1024.0,
                Double(weights.activeWeightBytes) / 1024.0,
                weights.loadTimeMs,
                weights.isZeroCopyMapped ? "true" : "false"
            )
        )

        // Bad magic should fail cleanly
        let badData = Data("NOTMKBIN".utf8) + Data(count: 600)
        XCTAssertThrowsError(try MKBinMappedWeights(data: badData, device: device))
    }

    func testPersistentMegakernelFullScale16K20TG() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("mkbin_full_\(UUID().uuidString).mkbin")
        defer { try? FileManager.default.removeItem(at: tmp) }

        try Self.writeSyntheticMKBin(to: tmp, vocabSize: 16384, dFF: 2048, maxSeqLen: 256, seed: 2025)
        let runtime = try MonoKernelRuntime(modelURL: tmp, device: device)

        // 1. Multi-token prompt (exercises 1-barrier-per-token 2-layer prefill + persistent decode)
        let prompt: [Int32] = [12, 45, 102, 777, 4096, 8192, 17, 300]
        let run1 = try runtime.generateTokens(promptIDs: prompt, maxTokens: 32, maxChars: 500)
        let run2 = try runtime.generateTokens(promptIDs: prompt, maxTokens: 32, maxChars: 500)

        XCTAssertEqual(run1.dispatches, 1)
        XCTAssertFalse(run1.tokenIDs.isEmpty, "Expected generated tokens")
        XCTAssertEqual(run1.tokenIDs, run2.tokenIDs, "Persistent Metal megakernel must be 100% deterministic")
        for tid in run1.tokenIDs {
            XCTAssertGreaterThanOrEqual(tid, 0)
            XCTAssertLessThan(tid, 16384)
        }

        // 2. Single-token prompt (exercises n_prompt == 1 barrier path)
        let singleRun = try runtime.generateTokens(promptIDs: [42], maxTokens: 16, maxChars: 200)
        XCTAssertEqual(singleRun.dispatches, 1)
        XCTAssertGreaterThan(singleRun.tokenIDs.count, 0)

        // 3. Tight maxChars early-stop check (each non-EOT token has len=3 -> maxChars=9 stops at <=3 tokens)
        let shortRun = try runtime.generateTokens(promptIDs: [5, 6, 7], maxTokens: 32, maxChars: 9)
        XCTAssertLessThanOrEqual(shortRun.tokenIDs.count, 3)

        let ramMB = MonoKernelRuntime.currentPhysFootprintMB()
        print(
            String(
                format: "[MonoKernel V17 16K/20TG] %d tokens in %.3f ms wall (%.3f ms GPU, %.0f tok/s, phys_footprint=%.1f MB)",
                run2.tokenIDs.count,
                run2.wallTimeMs,
                run2.gpuTimeMs,
                run2.tokensPerSecond,
                ramMB
            )
        )
    }

    func testSuperBPETokenizerRoundtripAndHFJSON() throws {
        // 1. Programmatic ByteLevel BPE roundtrip (ASCII, JSON, PII, Unicode emoji, special token)
        let tok = SuperBPETokenizer.makeByteLevelTestTokenizer(vocabSize: 512)
        XCTAssertEqual(tok.vocabSize, 512)
        XCTAssertEqual(tok.eotID, 0)

        let samples = [
            "Once upon a time, the little robot found sk-live-987654!",
            "{\"email\":\"alice@gmail.com\",\"amount\":42.50}",
            "Café naïve 🚀 日本語",
        ]
        for s in samples {
            let ids = tok.encode(s)
            XCTAssertFalse(ids.isEmpty)
            XCTAssertEqual(tok.decode(ids, skipSpecialTokens: true), s)
        }

        let withEOT = "hello<|endoftext|>world"
        let eotIDs = tok.encode(withEOT)
        XCTAssertTrue(eotIDs.contains(tok.eotID))
        XCTAssertEqual(tok.decode(eotIDs, skipSpecialTokens: true), "helloworld")
        XCTAssertEqual(tok.decode(eotIDs, skipSpecialTokens: false), withEOT)

        // 2. HuggingFace tokenizer.json loader (tests both string & array merge syntax)
        let hfJSON: [String: Any] = [
            "added_tokens": [
                ["id": 0, "content": "<|endoftext|>", "special": true],
            ],
            "pre_tokenizer": [
                "type": "ByteLevel",
                "add_prefix_space": false,
            ],
            "model": [
                "type": "BPE",
                "vocab": [
                    "<|endoftext|>": 0,
                    "h": 1, "i": 2, "!": 3, "hi": 4, "hi!": 5,
                ],
                "merges": [
                    "h i",
                    ["hi", "!"],
                ],
            ],
        ]
        let jsonData = try JSONSerialization.data(withJSONObject: hfJSON)
        let hfTok = try SuperBPETokenizer(jsonData: jsonData)
        XCTAssertEqual(hfTok.encode("hi!"), [5])
        XCTAssertEqual(hfTok.decode([5]), "hi!")
    }

    func testEndToEndTextGenerationWithTokenizer() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("mkbin_e2e_\(UUID().uuidString).mkbin")
        defer { try? FileManager.default.removeItem(at: tmp) }

        let tok = SuperBPETokenizer.makeByteLevelTestTokenizer(vocabSize: 512)
        try Self.writeSyntheticMKBin(to: tmp, vocabSize: 512, dFF: 512, maxSeqLen: 128, seed: 99)
        let runtime = try MonoKernelRuntime(modelURL: tmp, device: device)

        let (text, res) = try runtime.generate(
            prompt: "The receipt total is $14.20",
            tokenizer: tok,
            maxTokens: 16,
            maxChars: 80
        )
        XCTAssertEqual(res.dispatches, 1)
        XCTAssertGreaterThan(res.tokenIDs.count, 0)
        XCTAssertLessThanOrEqual(text.count, 80)
    }

    func testPythonExporterMKBinRoundtrip() throws {
        #if os(macOS)
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let scriptURL = repoRoot.appendingPathComponent("tools/export_mkbin.py")
        guard FileManager.default.fileExists(atPath: scriptURL.path) else {
            throw XCTSkip("tools/export_mkbin.py not found")
        }

        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("py_exported_\(UUID().uuidString).mkbin")
        defer { try? FileManager.default.removeItem(at: tmp) }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        proc.arguments = [
            "python3", scriptURL.path,
            "--synthetic",
            "-o", tmp.path,
            "--vocab-size", "512",
            "--d-ff", "512",
            "--max-seq-len", "128",
            "--seed", "77",
        ]
        try proc.run()
        proc.waitUntilExit()
        XCTAssertEqual(proc.terminationStatus, 0, "tools/export_mkbin.py exited non-zero")

        let runtime = try MonoKernelRuntime(modelURL: tmp, device: device)
        XCTAssertTrue(runtime.weights.isZeroCopyMapped)
        XCTAssertEqual(runtime.config.vocabSize, 512)
        XCTAssertEqual(runtime.config.dFF, 512)

        let out = try runtime.generateTokens(promptIDs: [1, 2, 3, 4], maxTokens: 16, maxChars: 128)
        XCTAssertEqual(out.dispatches, 1)
        XCTAssertGreaterThan(out.tokenIDs.count, 0)
        #endif
    }
}
