// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "monokernel-swift",
    platforms: [
        .macOS(.v13),
        .iOS(.v16),
    ],
    products: [
        .library(
            name: "MonoKernelMetal",
            targets: ["MonoKernelMetal"]
        ),
        .library(
            name: "ReceiptClipEngine",
            targets: ["ReceiptClipEngine"]
        ),
        .executable(
            name: "monokernel-bench",
            targets: ["MonoKernelBench"]
        ),
        .executable(
            name: "privacy-shield",
            targets: ["PrivacyShieldCLI"]
        ),
        .executable(
            name: "receipt-clip-demo",
            targets: ["AppClipReceiptDemo"]
        ),
    ],
    targets: [
        .target(
            name: "MonoKernelMetal",
            dependencies: [],
            resources: [
                .copy("Resources/MonoKernelShaders.metal"),
            ],
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("Foundation"),
            ]
        ),
        .executableTarget(
            name: "MonoKernelBench",
            dependencies: ["MonoKernelMetal"]
        ),
        .executableTarget(
            name: "PrivacyShieldCLI",
            dependencies: ["MonoKernelMetal"],
            path: "Examples/PrivacyShieldCLI"
        ),
        .target(
            name: "ReceiptClipEngine",
            dependencies: ["MonoKernelMetal"],
            path: "Examples/AppClipReceiptSkeleton/Engine"
        ),
        .executableTarget(
            name: "AppClipReceiptDemo",
            dependencies: ["ReceiptClipEngine", "MonoKernelMetal"],
            path: "Examples/AppClipReceiptSkeleton/DemoCLI"
        ),
        .testTarget(
            name: "MonoKernelMetalTests",
            dependencies: ["MonoKernelMetal"]
        ),
        .testTarget(
            name: "ExamplesTests",
            dependencies: ["MonoKernelMetal", "PrivacyShieldCLI", "ReceiptClipEngine"]
        ),
    ]
)
