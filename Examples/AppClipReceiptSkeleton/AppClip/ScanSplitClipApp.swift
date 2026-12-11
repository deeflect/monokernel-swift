#if os(iOS)
import StoreKit
import SwiftUI
import VisionKit
import MonoKernelMetal

/// ScanSplit — Zero-Install `<15 MB` iOS App Clip (`<6 MB` actual uncompressed budget).
///
/// Permitted App Clip Frameworks ONLY:
/// - `SwiftUI`, `Metal` (foreground GPU via `.iosSafeDefault` ICB), `Vision` / `VisionKit` (`0 KB`),
///   `ShareLink`, and `StoreKit.SKOverlay` (parent app install banner — NO IAP!).
/// - Explicitly avoids blocked App Clip frameworks (`EventKit`, `PhotoKit`, `Contacts`, `CallKit`).
@main
struct ScanSplitClipApp: App {
    @StateObject private var model = ScanSplitViewModel()

    var body: some Scene {
        WindowGroup {
            ScanSplitRootView(model: model)
                .onContinueUserActivity(NSUserActivityTypeBrowsingWeb) { activity in
                    model.handleAppClipInvocation(url: activity.webpageURL)
                }
        }
    }
}

@MainActor
final class ScanSplitViewModel: ObservableObject {
    @Published var venueSlug: String?
    @Published var receipt: ReceiptExtractionResult?
    @Published var selectedItemIDs: Set<String> = []
    @Published var dinerCount: Int = 2
    @Published var errorMessage: String?
    @Published var showScanner: Bool = false
    @Published var showParentAppOverlay: Bool = false

    private var engine: ReceiptClipEngine?

    init() {
        loadEngine()
    }

    func loadEngine() {
        do {
            // Production App Clip loads bundled `receipt_model.mkbin` via zero-copy mmap (<0.2 ms)
            // and executes in `.iosSafeDefault` (.chunkedSafe(chunkSize: 16), zero spinlocks).
            if Bundle.main.url(forResource: "receipt_model", withExtension: "mkbin") != nil {
                let eng = try ReceiptClipEngine.fromBundle(.main, mode: .iosSafeDefault)
                try eng.warmUp()
                self.engine = eng
            } else {
                // Dev fallback if running template before adding a trained .mkbin to the Xcode target.
                let eng = try ReceiptClipEngine.makeBuiltInDemoEngine(chunkSize: 16)
                try eng.warmUp()
                self.engine = eng
            }
        } catch {
            self.errorMessage = error.localizedDescription
        }
    }

    func handleAppClipInvocation(url: URL?) {
        guard let url else { return }
        // Example QR URL: https://scansplit.example/t/izakaya-koto-14
        venueSlug = url.lastPathComponent
    }

    func runSampleReceipt() {
        extract(observations: ReceiptClipEngine.sampleThermalReceipt)
    }

    func handleScannedImageData(_ data: Data) {
        do {
            // Vision OCR runs inside an autoreleasepool before Metal executes (Jetsam-safe).
            let observations = try VisionOCRBridge.recognizeReceipt(imageData: data)
            extract(observations: observations)
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func extract(observations: [OCRTextObservation]) {
        guard let engine else {
            errorMessage = "MonoKernel engine unavailable"
            return
        }
        do {
            let result = try engine.extract(observations: observations)
            receipt = result
            selectedItemIDs = Set(result.items.prefix(2).map(\.id))
            errorMessage = nil
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    var splitShares: [DinerSplitShare] {
        guard let receipt else { return [] }
        let mine = Array(selectedItemIDs)
        let remaining = receipt.items.map(\.id).filter { !selectedItemIDs.contains($0) }
        return ReceiptClipEngine.splitProportionally(
            receipt: receipt,
            claims: [
                "You": mine,
                "Friends": remaining,
            ]
        )
    }
}

struct ScanSplitRootView: View {
    @ObservedObject var model: ScanSplitViewModel

    var body: some View {
        NavigationStack {
            List {
                if let error = model.errorMessage {
                    Section {
                        Label(error, systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(.red)
                    }
                }

                Section {
                    Button {
                        model.showScanner = true
                    } label: {
                        Label("Scan Receipt with Camera", systemImage: "doc.viewfinder")
                    }

                    Button {
                        model.runSampleReceipt()
                    } label: {
                        Label("Run Offline Metal Demo (<2 ms)", systemImage: "bolt.fill")
                    }
                } header: {
                    Text(model.venueSlug.map { "Table: \($0)" } ?? "100% Offline · Zero-Install App Clip")
                }

                if let receipt = model.receipt {
                    if !receipt.checksumPassed {
                        Section {
                            Label(
                                "OCR decimal mismatch (\(ReceiptClipEngine.formatCents(receipt.checksumDeltaCents))) — tap item to fix",
                                systemImage: "exclamationmark.circle.fill"
                            )
                            .foregroundStyle(.orange)
                        }
                    }

                    Section("\(receipt.merchant) · Tap Your Items") {
                        ForEach(receipt.items) { item in
                            Button {
                                if model.selectedItemIDs.contains(item.id) {
                                    model.selectedItemIDs.remove(item.id)
                                } else {
                                    model.selectedItemIDs.insert(item.id)
                                }
                            } label: {
                                HStack {
                                    Image(systemName: model.selectedItemIDs.contains(item.id)
                                          ? "checkmark.circle.fill" : "circle")
                                        .foregroundStyle(.tint)
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text("\(item.quantity)x \(item.name)")
                                            .foregroundStyle(.primary)
                                        if !item.allergenFlags.isEmpty {
                                            Text(item.allergenFlags.joined(separator: " · "))
                                                .font(.caption2)
                                                .foregroundStyle(.secondary)
                                        }
                                    }
                                    Spacer()
                                    Text(item.formattedPrice)
                                        .monospacedDigit()
                                }
                            }
                        }
                    }

                    Section("Proportional Split (Exact Integer Cents)") {
                        ForEach(model.splitShares) { share in
                            HStack {
                                Text(share.dinerName)
                                Spacer()
                                Text(ReceiptClipEngine.formatCents(share.totalCents))
                                    .bold()
                                    .monospacedDigit()
                            }
                        }

                        ShareLink(
                            item: ReceiptClipEngine.formatShareText(
                                receipt: receipt,
                                shares: model.splitShares
                            )
                        ) {
                            Label("Share Split Summary", systemImage: "square.and.arrow.up")
                        }
                    }

                    Section("On-Device Metal Telemetry") {
                        LabeledContent("Metal ICB Latency") {
                            Text(String(format: "%.2f ms (GPU %.2f ms)", receipt.metalWallTimeMs, receipt.metalGpuTimeMs))
                        }
                        LabeledContent("Zero-Copy mmap Load") {
                            Text(String(format: "%.3f ms", receipt.mmapLoadTimeMs))
                        }
                        LabeledContent("Mode") {
                            Text("\(receipt.executionMode) · ICB=\(receipt.usedICB ? "on" : "off")")
                        }
                    }
                }
            }
            .navigationTitle("ScanSplit Clip")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Full App") { model.showParentAppOverlay = true }
                }
            }
            .sheet(isPresented: $model.showScanner) {
                DocumentCameraBridge { imageData in
                    model.showScanner = false
                    model.handleScannedImageData(imageData)
                }
            }
            .appStoreOverlay(isPresented: $model.showParentAppOverlay) {
                SKOverlay.AppClipConfiguration(position: .bottom)
            }
        }
    }
}

/// Thin VisionKit document camera bridge (OS-provided `0 KB` bundle overhead).
private struct DocumentCameraBridge: UIViewControllerRepresentable {
    let onScanJPEG: (Data) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(onScanJPEG: onScanJPEG) }

    func makeUIViewController(context: Context) -> VNDocumentCameraViewController {
        let vc = VNDocumentCameraViewController()
        vc.delegate = context.coordinator
        return vc
    }

    func updateUIViewController(_ uiViewController: VNDocumentCameraViewController, context: Context) {}

    final class Coordinator: NSObject, VNDocumentCameraViewControllerDelegate {
        let onScanJPEG: (Data) -> Void
        init(onScanJPEG: @escaping (Data) -> Void) { self.onScanJPEG = onScanJPEG }

        func documentCameraViewController(
            _ controller: VNDocumentCameraViewController,
            didFinishWith scan: VNDocumentCameraScan
        ) {
            guard scan.pageCount > 0,
                  let jpeg = scan.imageOfPage(at: 0).jpegData(compressionQuality: 0.82)
            else { return }
            onScanJPEG(jpeg)
        }
    }
}
#endif
