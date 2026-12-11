import Foundation
#if canImport(Vision) && canImport(ImageIO) && canImport(CoreGraphics)
import CoreGraphics
import ImageIO
import Vision

/// Zero-bundle-cost Apple Vision OCR bridge (`0 KB` app size — OS-provided framework!).
///
/// Memory / Jetsam Hygiene:
/// - Downsamples camera/receipt images to `<= 1280 px` via `CGImageSourceCreateThumbnailAtIndex`
///   instead of decoding a raw 12 MP `UIImage` (`36 MB` dirty RAM).
/// - Runs `VNRecognizeTextRequest` inside an explicit `autoreleasepool` so Vision's temporary
///   Espresso/ANE buffers are freed *before* `MonoKernelRuntime` runs on Metal.
public enum VisionOCRBridge {
    public enum OCRError: Error, LocalizedError {
        case imageDecodeFailed
        case recognitionFailed(String)

        public var errorDescription: String? {
            switch self {
            case .imageDecodeFailed:
                return "Failed to downsample receipt image via CGImageSource"
            case let .recognitionFailed(msg):
                return "Vision OCR failed: \(msg)"
            }
        }
    }

    /// Downsample compressed image data (`JPEG`/`HEIC`/`PNG`) and extract 2D `(x, y)` OCR observations.
    public static func recognizeReceipt(
        imageData: Data,
        maxPixelDimension: Int = 1280
    ) throws -> [OCRTextObservation] {
        var extracted: [OCRTextObservation] = []
        var capturedError: Error?

        autoreleasepool {
            guard let source = CGImageSourceCreateWithData(imageData as CFData, nil) else {
                capturedError = OCRError.imageDecodeFailed
                return
            }
            let thumbOptions: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: maxPixelDimension,
                kCGImageSourceShouldCacheImmediately: false,
            ]
            guard let cgImage = CGImageSourceCreateThumbnailAtIndex(source, 0, thumbOptions as CFDictionary) else {
                capturedError = OCRError.imageDecodeFailed
                return
            }

            let request = VNRecognizeTextRequest()
            request.recognitionLevel = .accurate
            request.usesLanguageCorrection = true

            let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
            do {
                try handler.perform([request])
                let results = request.results ?? []
                extracted.reserveCapacity(results.count)
                for obs in results {
                    guard let top = obs.topCandidates(1).first else { continue }
                    let box = obs.boundingBox
                    extracted.append(
                        OCRTextObservation(
                            text: top.string,
                            x: Float(box.origin.x),
                            y: Float(box.origin.y),
                            width: Float(box.size.width),
                            height: Float(box.size.height),
                            confidence: top.confidence
                        )
                    )
                }
            } catch {
                capturedError = OCRError.recognitionFailed(error.localizedDescription)
            }
        }

        if let capturedError {
            throw capturedError
        }
        return extracted
    }
}
#endif
