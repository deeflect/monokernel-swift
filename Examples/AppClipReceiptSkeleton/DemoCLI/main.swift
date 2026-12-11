import Foundation
import MonoKernelMetal
import ReceiptClipEngine

func run() throws {
    let args = Array(CommandLine.arguments.dropFirst())
    var modelPath: String?
    var metallibPath: String?
    var jsonOutput = false
    var chunkSize = 16

    var i = 0
    while i < args.count {
        switch args[i] {
        case "--model":
            i += 1
            if i < args.count { modelPath = args[i] }
        case "--metallib":
            i += 1
            if i < args.count { metallibPath = args[i] }
        case "--chunk-size":
            i += 1
            if i < args.count, let v = Int(args[i]) { chunkSize = max(1, v) }
        case "--json":
            jsonOutput = true
        default:
            break
        }
        i += 1
    }

    let metallibURL = metallibPath.map { URL(fileURLWithPath: $0) }
    let engine: ReceiptClipEngine
    if let modelPath {
        engine = try ReceiptClipEngine(
            modelURL: URL(fileURLWithPath: modelPath),
            mode: .chunkedSafe(chunkSize: chunkSize),
            metallibURL: metallibURL,
            usingSyntheticWeights: false
        )
    } else {
        engine = try ReceiptClipEngine.makeBuiltInDemoEngine(
            chunkSize: chunkSize,
            metallibURL: metallibURL
        )
    }

    try engine.warmUp()

    // Case 1: Realistic crumpled thermal receipt (2D Vision OCR boxes -> Metal ICB -> checksum -> split)
    let clean = try engine.extract(observations: ReceiptClipEngine.sampleThermalReceipt)
    let shares = ReceiptClipEngine.splitProportionally(
        receipt: clean,
        claims: [
            "Maya": ["item_1", "item_2"],          // shares Spicy Tuna Roll + Pork Ramen
            "Sam": ["item_1", "item_3"],           // shares Spicy Tuna Roll + Pad Thai
            "Alex": ["item_4"],                    // Matcha Tiramisu
        ]
    )
    let splitSum = shares.reduce(0) { $0 + $1.totalCents }

    // Case 2: Corrupted OCR receipt ($18.50 misread as $1850) -> deterministic checksum catches mismatch!
    let corrupted = try engine.extract(observations: ReceiptClipEngine.sampleCorruptedOCRReceipt)

    if jsonOutput {
        struct DemoOutput: Encodable {
            let cleanReceipt: ReceiptExtractionResult
            let proportionalSplit: [DinerSplitShare]
            let splitMatchesGrandTotal: Bool
            let corruptedOCRChecksumTest: ReceiptExtractionResult
        }
        let payload = DemoOutput(
            cleanReceipt: clean,
            proportionalSplit: shares,
            splitMatchesGrandTotal: splitSum == clean.computedTotalCents,
            corruptedOCRChecksumTest: corrupted
        )
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try enc.encode(payload)
        print(String(decoding: data, as: UTF8.self))
        return
    }

    print("============================================================")
    print("ScanSplit App Clip Engine — Offline Metal ICB Demo")
    print("------------------------------------------------------------")
    print("Merchant : \(clean.merchant)")
    for item in clean.items {
        let flags = item.allergenFlags.isEmpty ? "" : "  [\(item.allergenFlags.joined(separator: ", "))]"
        let qtyCol = "\(item.quantity)x".padding(toLength: 3, withPad: " ", startingAt: 0)
        let nameCol = item.name.padding(toLength: 24, withPad: " ", startingAt: 0)
        let priceStr = item.formattedPrice
        let priceCol = String(repeating: " ", count: max(0, 8 - priceStr.count)) + priceStr
        print("  \(qtyCol) \(nameCol) \(priceCol)\(flags)")
    }
    print("------------------------------------------------------------")
    print("Subtotal : \(ReceiptClipEngine.formatCents(clean.subtotalCents))")
    print("Svc Chg  : \(ReceiptClipEngine.formatCents(clean.serviceChargeCents))")
    print("Tax      : \(ReceiptClipEngine.formatCents(clean.taxCents))")
    print(
        "Total    : \(ReceiptClipEngine.formatCents(clean.reportedTotalCents)) "
        + "(computed \(ReceiptClipEngine.formatCents(clean.computedTotalCents)) · checksum = \(clean.checksumPassed ? "EXACT PASS" : "MISMATCH"))"
    )
    print("------------------------------------------------------------")
    print("3-Way Proportional Split (Largest-Remainder Exact Cents):")
    print(ReceiptClipEngine.formatShareText(receipt: clean, shares: shares))
    print(
        "Sum Check: \(ReceiptClipEngine.formatCents(splitSum)) == \(ReceiptClipEngine.formatCents(clean.computedTotalCents)) "
        + "(\(splitSum == clean.computedTotalCents ? "PENNY-EXACT" : "DRIFT"))"
    )
    print("------------------------------------------------------------")
    print(
        String(
            format: "Latency  : total=%.3f ms (Metal ICB wall=%.3f ms / GPU=%.3f ms + Swift 2D parse=%.3f ms) · mmap=%.3f ms",
            clean.totalTimeMs,
            clean.metalWallTimeMs,
            clean.metalGpuTimeMs,
            clean.parseTimeMs,
            clean.mmapLoadTimeMs
        )
    )
    print(
        String(
            format: "Runtime  : mode=%@ · ICB=%@ · model=%.1f KB · RAM=%.2f MB phys_footprint",
            clean.executionMode,
            clean.usedICB ? "true" : "false",
            Double(clean.modelBytes) / 1024.0,
            clean.physFootprintMB
        )
    )
    print("============================================================")
    print("Corrupted OCR Safety Check ($18.50 misread as $1850):")
    print(
        "  checksumPassed=\(corrupted.checksumPassed) · delta=\(ReceiptClipEngine.formatCents(corrupted.checksumDeltaCents)) "
        + "(UI flags item in yellow for 1-tap fix!)"
    )
}

do {
    try run()
} catch {
    fputs("Error: \(error.localizedDescription)\n", stderr)
    exit(1)
}
