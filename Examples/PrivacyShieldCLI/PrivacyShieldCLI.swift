import Foundation
import MonoKernelMetal

@main
struct PrivacyShieldCLI {
    private static let demoSamples: [(label: String, text: String)] = [
        (
            "ChatGPT Support Paste (HIPAA + Card + Secret)",
            "Hey support, Dr. Priya Nair (DOB 04/12/1984) at 418 Mercer St Apt 4B can't log in with acct_live_98xK2pQ or card 4242-4242-4242-4242. Reply to priya.nair@clinic-example.org or 415-555-0192."
        ),
        (
            "Developer Paste (API Keys + AWS + GitHub PAT + IP)",
            "Debug prod: OPENAI_API_KEY=sk-proj-9fK2mN8pQ3rT5vW7xY0zA1bC4dE6gH8j AWS=AKIAIOSFODNN7EXAMPLE GH=ghp_1234567890abcdefghijklmnop host=10.42.8.19 order=1234567890123456"
        ),
    ]

    static func main() {
        do {
            try run()
        } catch {
            fputs("Error: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    private static func run() throws {
        let args = Array(CommandLine.arguments.dropFirst())
        var demoMode = false
        var jsonOutput = false
        var verifyRestore = true
        var includeVault = true
        var inputText: String?
        var modelPath: String?
        var metallibPath: String?
        var mode: MonoKernelExecutionMode = .persistent

        var i = 0
        while i < args.count {
            let arg = args[i]
            switch arg {
            case "--demo":
                demoMode = true
            case "--json":
                jsonOutput = true
            case "--no-vault":
                includeVault = false
                verifyRestore = false
            case "--restore":
                verifyRestore = true
            case "--text", "-t":
                i += 1
                guard i < args.count else { throw CLIError.missingValue(arg) }
                inputText = args[i]
            case "--model":
                i += 1
                guard i < args.count else { throw CLIError.missingValue(arg) }
                modelPath = args[i]
            case "--metallib":
                i += 1
                guard i < args.count else { throw CLIError.missingValue(arg) }
                metallibPath = args[i]
            case "--mode":
                i += 1
                guard i < args.count else { throw CLIError.missingValue(arg) }
                switch args[i].lowercased() {
                case "persistent":
                    mode = .persistent
                case "chunked-safe", "chunkedsafe", "ios-safe":
                    mode = .chunkedSafe(chunkSize: 16)
                default:
                    throw CLIError.invalidMode(args[i])
                }
            case "--help", "-h":
                printUsage()
                return
            default:
                if !arg.hasPrefix("-"), inputText == nil {
                    inputText = arg
                } else {
                    throw CLIError.unknownFlag(arg)
                }
            }
            i += 1
        }

        // Read stdin if piped and neither --demo nor --text was provided.
        if !demoMode, inputText == nil {
            if isatty(STDIN_FILENO) == 0 {
                let stdinData = FileHandle.standardInput.readDataToEndOfFile()
                if let str = String(data: stdinData, encoding: .utf8), !str.isEmpty {
                    inputText = str.trimmingCharacters(in: .newlines)
                }
            } else {
                demoMode = true
            }
        }

        let metallibURL = metallibPath.map { URL(fileURLWithPath: $0) }
        let engine: PrivacyShieldEngine
        if let modelPath {
            engine = try PrivacyShieldEngine(
                modelURL: URL(fileURLWithPath: modelPath),
                mode: mode,
                metallibURL: metallibURL,
                usingSyntheticWeights: false
            )
        } else {
            engine = try PrivacyShieldEngine.makeBuiltInDemoEngine(
                mode: mode,
                metallibURL: metallibURL
            )
        }

        // Warm up Metal pipeline once so reported latency reflects steady-state interactive paste speed.
        try engine.warmUp(mode: mode)

        if demoMode {
            var results: [PrivacyShieldResult] = []
            for (idx, sample) in demoSamples.enumerated() {
                let res = try engine.scrub(
                    sample.text,
                    maxNeuralTokens: 6,
                    includeVault: includeVault,
                    mode: mode
                )
                results.append(res)
                if !jsonOutput {
                    printHumanResult(
                        title: "[\(idx + 1)/\(demoSamples.count)] \(sample.label)",
                        original: sample.text,
                        result: res,
                        verifyRestore: verifyRestore
                    )
                }
            }
            if jsonOutput {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                let data = try encoder.encode(results)
                print(String(decoding: data, as: UTF8.self))
            }
            return
        }

        let text = inputText ?? ""
        let result = try engine.scrub(
            text,
            maxNeuralTokens: 6,
            includeVault: includeVault,
            mode: mode
        )
        if jsonOutput {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(result)
            print(String(decoding: data, as: UTF8.self))
        } else {
            printHumanResult(
                title: "PrivacyShield Offline Redaction",
                original: text,
                result: result,
                verifyRestore: verifyRestore
            )
        }
    }

    private static func printHumanResult(
        title: String,
        original: String,
        result: PrivacyShieldResult,
        verifyRestore: Bool
    ) {
        print("============================================================")
        print(title)
        print("------------------------------------------------------------")
        print("Original : \(original)")
        print("Redacted : \(result.redactedText)")
        print("Findings : \(result.findings.count) sensitive span(s)")
        for f in result.findings {
            let ph = f.placeholder.padding(toLength: 12, withPad: " ", startingAt: 0)
            print(
                String(
                    format: "  - %@ (%@, conf=%.2f, chars=%d..<%d)",
                    ph,
                    f.detector,
                    f.confidence,
                    f.startChar,
                    f.endChar
                )
            )
        }
        if verifyRestore, let vault = result.vault {
            let restored = vault.restore(result.redactedText)
            let exact = (restored == original)
            print("Vault    : \(vault.entries.count) local key(s) · round-trip restore = \(exact ? "EXACT MATCH" : "MISMATCH")")
        }
        print(
            String(
                format: "Latency  : total=%.3f ms (Swift guard=%.3f ms + Metal GPU=%.3f ms / wall=%.3f ms) · mmap=%.3f ms",
                result.totalTimeMs,
                result.guardTimeMs,
                result.metalGpuTimeMs,
                result.metalWallTimeMs,
                result.mmapLoadTimeMs
            )
        )
        print(
            String(
                format: "Runtime  : mode=%@ · ICB=%@ · model=%.1f KB (%@) · RAM=%.2f MB phys_footprint",
                result.executionMode,
                result.usedICB ? "true" : "false",
                Double(result.modelBytes) / 1024.0,
                result.usingSyntheticWeights ? "synthetic demo fixture" : "custom .mkbin",
                result.physFootprintMB
            )
        )
    }

    private static func printUsage() {
        print("""
        privacy-shield — Offline <2 ms PII & API-Key Scrubber (MonoKernelMetal, Zero Python)

        Usage:
          privacy-shield --demo [--mode persistent|chunked-safe] [--json]
          privacy-shield --text "<text>" [--mode persistent|chunked-safe] [--json] [--no-vault]
          echo "<text>" | privacy-shield [--json]

        Options:
          --demo                 Run built-in HIPAA + developer secret demo cases
          --text, -t <string>    Input text to scrub locally
          --model <path.mkbin>   Use a custom .mkbin checkpoint (defaults to built-in synthetic fixture)
          --metallib <path>      Use a precompiled default.metallib
          --mode <mode>          Execution mode: persistent (default) | chunked-safe (iOS ICB-safe)
          --json                 Emit Safari Native Messaging compatible JSON
          --no-vault             Omit reversible placeholder vault from output
        """)
    }

    private enum CLIError: Error, LocalizedError {
        case missingValue(String)
        case invalidMode(String)
        case unknownFlag(String)

        var errorDescription: String? {
            switch self {
            case let .missingValue(flag): return "Missing value for option \(flag)"
            case let .invalidMode(m): return "Invalid --mode '\(m)' (expected 'persistent' or 'chunked-safe')"
            case let .unknownFlag(flag): return "Unknown option: \(flag)"
            }
        }
    }
}
