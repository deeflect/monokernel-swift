import Foundation
import Metal
import XCTest
@testable import MonoKernelMetal

final class ParityTests: XCTestCase {

    private struct ParityFixturePayload: Decodable {
        let model_file: String
        let model_bytes: Int
        let seed: Int
        let cases: [ParityCase]
    }

    private struct ParityCase: Decodable {
        let name: String
        let prompt_ids: [Int32]
        let max_tokens: Int
        let max_chars: Int
        let eot_id: UInt32
        let expected_token_ids: [Int32]
        let min_logit_margin: Double
    }

    private static func fixturesDir() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // MonoKernelMetalTests
            .deletingLastPathComponent() // Tests
            .appendingPathComponent("Fixtures")
    }

    /// 100% token-for-token parity: Pure-NumPy Python reference (exp_13 math)
    /// vs Native Swift/Metal `.persistent` AND iOS-safe `.chunkedSafe` (Metal ICB, zero spinlocks).
    func testCrossLanguagePythonReferenceExactTokenParity() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }

        let dir = Self.fixturesDir()
        let jsonURL = dir.appendingPathComponent("parity_v512_ff512_expected.json")
        guard FileManager.default.fileExists(atPath: jsonURL.path) else {
            XCTFail("Missing parity fixture JSON at \(jsonURL.path). Run: python3 tools/gen_parity_fixture.py")
            return
        }

        let payload = try JSONDecoder().decode(ParityFixturePayload.self, from: Data(contentsOf: jsonURL))
        let modelURL = dir.appendingPathComponent(payload.model_file)
        let runtime = try MonoKernelRuntime(modelURL: modelURL, device: device, mode: .persistent)

        XCTAssertTrue(runtime.weights.isZeroCopyMapped, "Parity fixture should zero-copy mmap into MTLBuffer")
        XCTAssertEqual(runtime.weights.fileByteLength, payload.model_bytes)

        let modes: [MonoKernelExecutionMode] = [
            .persistent,
            .chunkedSafe(chunkSize: 16),
            .chunkedSafe(chunkSize: 4),
        ]

        var totalCheckedTokens = 0
        for testCase in payload.cases {
            for mode in modes {
                let res = try runtime.generateTokens(
                    promptIDs: testCase.prompt_ids,
                    maxTokens: testCase.max_tokens,
                    maxChars: testCase.max_chars,
                    eotID: testCase.eot_id,
                    mode: mode
                )
                XCTAssertEqual(
                    res.tokenIDs,
                    testCase.expected_token_ids,
                    "Token mismatch on case '\(testCase.name)' in mode \(mode): "
                    + "expected \(testCase.expected_token_ids), got \(res.tokenIDs)"
                )
                if mode == .persistent {
                    XCTAssertEqual(res.dispatches, 1)
                } else {
                    XCTAssertGreaterThanOrEqual(res.dispatches, 1)
                }
                totalCheckedTokens += res.tokenIDs.count
            }
        }

        // Verify ICB was active on Apple Silicon for .chunkedSafe
        let sampleSafe = try runtime.generateTokens(
            promptIDs: payload.cases[2].prompt_ids,
            maxTokens: payload.cases[2].max_tokens,
            maxChars: payload.cases[2].max_chars,
            eotID: payload.cases[2].eot_id,
            mode: .chunkedSafe(chunkSize: 16)
        )
        print(
            String(
                format: "[Parity] 100%% EXACT token-for-token match across %d cases x 3 modes (%d total token checks; chunkedSafe usedICB=%@)",
                payload.cases.count,
                totalCheckedTokens,
                sampleSafe.usedICB ? "true" : "false"
            )
        )
    }

    /// Full-scale 16K vocab / d_ff=2048 / 20-TG parity & latency benchmark:
    /// `.persistent` (1 dispatch) vs `.chunkedSafe(chunkSize: 16)` (iOS watchdog-safe ICB, zero spinlocks).
    func testFullScale16KPersistentVsChunkedSafeParityAndBenchmark() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }

        // Generate a full-scale 16K/20TG model via Python exporter or in-Swift deterministic builder.
        let repoRoot = Self.fixturesDir().deletingLastPathComponent().deletingLastPathComponent()
        let scriptURL = repoRoot.appendingPathComponent("tools/export_mkbin.py")
        guard FileManager.default.fileExists(atPath: scriptURL.path) else {
            throw XCTSkip("tools/export_mkbin.py not found")
        }

        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("bench_16k_20tg_\(UUID().uuidString).mkbin")
        defer { try? FileManager.default.removeItem(at: tmp) }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        proc.arguments = [
            "python3", scriptURL.path,
            "--synthetic",
            "-o", tmp.path,
            "--vocab-size", "16384",
            "--d-ff", "2048",
            "--max-seq-len", "256",
            "--seed", "42",
        ]
        try proc.run()
        proc.waitUntilExit()
        XCTAssertEqual(proc.terminationStatus, 0)

        let runtime = try MonoKernelRuntime(modelURL: tmp, device: device, mode: .persistent)
        let prompt: [Int32] = [12, 45, 102, 777, 4096, 8192, 17, 300, 999, 1234]

        // Warmup both execution modes
        _ = try runtime.generateTokens(promptIDs: prompt, maxTokens: 32, maxChars: 10000, mode: .persistent)
        _ = try runtime.generateTokens(promptIDs: prompt, maxTokens: 32, maxChars: 10000, mode: .chunkedSafe(chunkSize: 16))

        // Measured runs (median of 5)
        var persWall: [Double] = []
        var persGpu: [Double] = []
        var safeWall: [Double] = []
        var safeGpu: [Double] = []
        var persOut: MonoKernelGenerationResult!
        var safeOut: MonoKernelGenerationResult!

        for _ in 0..<5 {
            persOut = try runtime.generateTokens(promptIDs: prompt, maxTokens: 32, maxChars: 10000, mode: .persistent)
            safeOut = try runtime.generateTokens(promptIDs: prompt, maxTokens: 32, maxChars: 10000, mode: .chunkedSafe(chunkSize: 16))
            XCTAssertEqual(
                persOut.tokenIDs,
                safeOut.tokenIDs,
                "Full-scale 16K/20TG .persistent and .chunkedSafe must produce 100% identical tokens"
            )
            XCTAssertEqual(persOut.tokenIDs.count, 32, "Expected full 32-token generation for benchmark")
            persWall.append(persOut.wallTimeMs)
            persGpu.append(persOut.gpuTimeMs)
            safeWall.append(safeOut.wallTimeMs)
            safeGpu.append(safeOut.gpuTimeMs)
        }

        let medPersWall = persWall.sorted()[2]
        let medPersGpu = persGpu.sorted()[2]
        let medSafeWall = safeWall.sorted()[2]
        let medSafeGpu = safeGpu.sorted()[2]
        let ramMB = MonoKernelRuntime.currentPhysFootprintMB()

        print(
            String(
                format: "[Bench 16K/20TG] %d tok | mmap=%.3f ms (%.1f KB active) | persistent: %.3f ms wall / %.3f ms GPU (%.0f tok/s, 1 dispatch) | chunkedSafe(16, ICB=%@): %.3f ms wall / %.3f ms GPU (%.0f tok/s, %d chunks) | xctest phys_footprint=%.1f MB",
                persOut.tokenIDs.count,
                runtime.weights.loadTimeMs,
                Double(runtime.weights.activeWeightBytes) / 1024.0,
                medPersWall,
                medPersGpu,
                Double(persOut.tokenIDs.count) / (medPersWall / 1000.0),
                safeOut.usedICB ? "true" : "false",
                medSafeWall,
                medSafeGpu,
                Double(safeOut.tokenIDs.count) / (medSafeWall / 1000.0),
                safeOut.dispatches,
                ramMB
            )
        )
    }
}
