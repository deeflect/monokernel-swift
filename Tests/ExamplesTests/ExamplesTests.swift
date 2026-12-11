import Foundation
import Metal
import XCTest
import MonoKernelMetal
import ReceiptClipEngine
@testable import PrivacyShieldCLI

final class ExamplesTests: XCTestCase {
    func testPrivacyShieldHybridScrubAndExactVaultRestore() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }

        let engine = try PrivacyShieldEngine.makeBuiltInDemoEngine(mode: .chunkedSafe(chunkSize: 16))
        try engine.warmUp(mode: .chunkedSafe(chunkSize: 16))

        let sample =
            "Hey support, Dr. Priya Nair (DOB 04/12/1984) at 418 Mercer St Apt 4B "
            + "can't log in with acct_live_98xK2pQ, key sk-proj-9fK2mN8pQ3rT5vW7xY0z, "
            + "or card 4242-4242-4242-4242. Order 1234567890123456 failed; email priya@example.org."

        let result = try engine.scrub(sample, maxNeuralTokens: 6, includeVault: true)

        // All real sensitive values must be redacted.
        XCTAssertFalse(result.redactedText.contains("Dr. Priya Nair"))
        XCTAssertFalse(result.redactedText.contains("04/12/1984"))
        XCTAssertFalse(result.redactedText.contains("418 Mercer St Apt 4B"))
        XCTAssertFalse(result.redactedText.contains("acct_live_98xK2pQ"))
        XCTAssertFalse(result.redactedText.contains("sk-proj-9fK2mN8pQ3rT5vW7xY0z"))
        XCTAssertFalse(result.redactedText.contains("4242-4242-4242-4242"))
        XCTAssertFalse(result.redactedText.contains("priya@example.org"))

        // Non-Luhn 16-digit order number must NOT be falsely redacted as a credit card!
        XCTAssertTrue(result.redactedText.contains("1234567890123456"))

        // Reversible local vault must restore the exact original text.
        let vault = try XCTUnwrap(result.vault)
        XCTAssertEqual(vault.restore(result.redactedText), sample)

        // Verify real Apple Metal execution happened in iOS-safe ICB mode.
        XCTAssertGreaterThan(result.neuralTokenIDs.count, 0)
        XCTAssertTrue(result.usedICB, "Expected Metal ICB active on Apple Silicon")
        XCTAssertLessThan(result.metalGpuTimeMs, 10.0)

        print(
            String(
                format: "[PrivacyShield] %d spans redacted in %.3f ms total (Metal GPU=%.3f ms, ICB=%@, RAM=%.2f MB)",
                result.findings.count,
                result.totalTimeMs,
                result.metalGpuTimeMs,
                result.usedICB ? "true" : "false",
                result.physFootprintMB
            )
        )
    }

    func testPrivacyShieldLuhnValidation() {
        XCTAssertTrue(PrivacyShieldEngine.passesLuhn("4242424242424242"))
        XCTAssertFalse(PrivacyShieldEngine.passesLuhn("1234567890123456"))
        XCTAssertFalse(PrivacyShieldEngine.passesLuhn("4242"))
    }

    func testReceiptClipExtractionChecksumAndPennyExactSplit() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }

        let engine = try ReceiptClipEngine.makeBuiltInDemoEngine(chunkSize: 16)
        try engine.warmUp()

        let result = try engine.extract(observations: ReceiptClipEngine.sampleThermalReceipt)
        XCTAssertEqual(result.merchant, "IZAKAYA KOTO NYC")
        XCTAssertEqual(result.items.count, 4)
        XCTAssertEqual(result.subtotalCents, 7600)
        XCTAssertEqual(result.serviceChargeCents, 1368)
        XCTAssertEqual(result.taxCents, 675)
        XCTAssertEqual(result.reportedTotalCents, 9643)
        XCTAssertEqual(result.computedTotalCents, 9643)
        XCTAssertTrue(result.checksumPassed)
        XCTAssertEqual(result.checksumDeltaCents, 0)
        XCTAssertTrue(result.usedICB)
        XCTAssertGreaterThan(result.neuralTokensGenerated, 0)

        // Allergen flags detected cleanly
        let padThai = try XCTUnwrap(result.items.first { $0.name.contains("PAD THAI") })
        XCTAssertTrue(padThai.allergenFlags.contains("peanuts"))
        let ramen = try XCTUnwrap(result.items.first { $0.name.contains("RAMEN") })
        XCTAssertTrue(ramen.allergenFlags.contains("pork"))
        XCTAssertTrue(ramen.allergenFlags.contains("gluten"))

        // 3-way split with shared dish must equal grand total to the exact penny!
        let shares = ReceiptClipEngine.splitProportionally(
            receipt: result,
            claims: [
                "Maya": ["item_1", "item_2"],
                "Sam": ["item_1", "item_3"],
                "Alex": ["item_4"],
            ]
        )
        XCTAssertEqual(shares.count, 3)
        XCTAssertEqual(shares.reduce(0) { $0 + $1.totalCents }, result.computedTotalCents)

        // Corrupted OCR ($18.50 -> $1850) must fail checksum with exact delta
        let corrupted = try engine.extract(observations: ReceiptClipEngine.sampleCorruptedOCRReceipt)
        XCTAssertFalse(corrupted.checksumPassed)
        XCTAssertEqual(corrupted.checksumDeltaCents, 185000 - 1850)

        print(
            String(
                format: "[ScanSplit] %d items extracted in %.3f ms total (Metal ICB GPU=%.3f ms, checksum=PASS, RAM=%.2f MB)",
                result.items.count,
                result.totalTimeMs,
                result.metalGpuTimeMs,
                result.physFootprintMB
            )
        )
    }
}
