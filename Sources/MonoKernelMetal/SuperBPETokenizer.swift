import Foundation

public enum SuperBPETokenizerError: Error, LocalizedError {
    case invalidJSON(String)
    case missingModelSection
    case emptyVocabulary

    public var errorDescription: String? {
        switch self {
        case let .invalidJSON(msg): return "Invalid tokenizer JSON: \(msg)"
        case .missingModelSection: return "tokenizer.json missing 'model.vocab'"
        case .emptyVocabulary: return "Tokenizer vocabulary is empty"
        }
    }
}

/// Pure-Swift ByteLevel / SuperBPE tokenizer (zero Python, zero Rust `tokenizers` dependency).
///
/// Compatible with HuggingFace `tokenizers` JSON files (`tokenizer.json` / `superbpe2s_16384.json`)
/// as well as compact programmatic byte-level vocabularies for offline App Clips and tests.
public final class SuperBPETokenizer: Sendable {
    private struct PairKey: Hashable, Sendable {
        let left: String
        let right: String
    }

    public let vocabSize: Int
    public let eotToken: String
    public let eotID: UInt32
    public let addPrefixSpace: Bool

    private let tokenToID: [String: UInt32]
    private let idToToken: [String]
    private let mergeRanks: [PairKey: Int]
    private let specialTokens: [String: UInt32]
    private let specialIDs: Set<UInt32>
    private let byteEncoder: [UInt8: Character]
    private let byteDecoder: [Character: UInt8]

    /// Load directly from a HuggingFace `tokenizer.json` file.
    public convenience init(contentsOf url: URL, eotToken: String = "<|endoftext|>") throws {
        let data = try Data(contentsOf: url)
        try self.init(jsonData: data, eotToken: eotToken)
    }

    /// Load from HuggingFace `tokenizer.json` data.
    public init(jsonData: Data, eotToken: String = "<|endoftext|>") throws {
        guard let root = try JSONSerialization.jsonObject(with: jsonData) as? [String: Any] else {
            throw SuperBPETokenizerError.invalidJSON("Root object must be a dictionary")
        }
        guard let model = root["model"] as? [String: Any],
              let rawVocab = model["vocab"] as? [String: Any]
        else {
            throw SuperBPETokenizerError.missingModelSection
        }

        var t2i: [String: UInt32] = [:]
        t2i.reserveCapacity(rawVocab.count + 8)
        var maxID = -1
        for (tok, val) in rawVocab {
            if let num = val as? NSNumber {
                let id = num.intValue
                guard id >= 0 else { continue }
                t2i[tok] = UInt32(id)
                if id > maxID { maxID = id }
            }
        }

        var specials: [String: UInt32] = [:]
        var specialSet: Set<UInt32> = []
        if let added = root["added_tokens"] as? [[String: Any]] {
            for entry in added {
                guard let content = entry["content"] as? String,
                      let idNum = entry["id"] as? NSNumber
                else { continue }
                let id = UInt32(idNum.intValue)
                t2i[content] = id
                if Int(id) > maxID { maxID = Int(id) }
                if (entry["special"] as? Bool) == true || content == eotToken {
                    specials[content] = id
                    specialSet.insert(id)
                }
            }
        }

        guard maxID >= 0 else {
            throw SuperBPETokenizerError.emptyVocabulary
        }

        var i2t = Array(repeating: "", count: maxID + 1)
        for (tok, id) in t2i {
            i2t[Int(id)] = tok
        }

        var ranks: [PairKey: Int] = [:]
        if let rawMerges = model["merges"] as? [Any] {
            ranks.reserveCapacity(rawMerges.count)
            for (idx, item) in rawMerges.enumerated() {
                if let pairStr = item as? String {
                    let parts = pairStr.split(separator: " ", maxSplits: 1, omittingEmptySubsequences: false)
                    if parts.count == 2 {
                        ranks[PairKey(left: String(parts[0]), right: String(parts[1]))] = idx
                    }
                } else if let pairArr = item as? [String], pairArr.count == 2 {
                    ranks[PairKey(left: pairArr[0], right: pairArr[1])] = idx
                }
            }
        }

        var prefixSpace = false
        if let preTok = root["pre_tokenizer"] as? [String: Any] {
            if let v = preTok["add_prefix_space"] as? Bool {
                prefixSpace = v
            } else if let seq = preTok["pretokenizers"] as? [[String: Any]] {
                for step in seq {
                    if let v = step["add_prefix_space"] as? Bool, v {
                        prefixSpace = true
                    }
                }
            }
        }

        let (enc, dec) = Self.buildByteLevelTables()
        self.byteEncoder = enc
        self.byteDecoder = dec
        self.tokenToID = t2i
        self.idToToken = i2t
        self.mergeRanks = ranks
        self.specialTokens = specials
        self.specialIDs = specialSet
        self.vocabSize = i2t.count
        self.eotToken = eotToken
        self.eotID = t2i[eotToken] ?? 0
        self.addPrefixSpace = prefixSpace
    }

    /// Programmatic initializer for standalone tests or embedded vocabularies.
    public init(
        vocab: [String],
        merges: [(String, String)] = [],
        eotToken: String = "<|endoftext|>",
        specialTokens: Set<String> = ["<|endoftext|>"],
        addPrefixSpace: Bool = false
    ) {
        let (enc, dec) = Self.buildByteLevelTables()
        self.byteEncoder = enc
        self.byteDecoder = dec

        var t2i: [String: UInt32] = [:]
        t2i.reserveCapacity(vocab.count)
        for (idx, tok) in vocab.enumerated() {
            t2i[tok] = UInt32(idx)
        }

        var specMap: [String: UInt32] = [:]
        var specIDs: Set<UInt32> = []
        for s in specialTokens {
            if let id = t2i[s] {
                specMap[s] = id
                specIDs.insert(id)
            }
        }

        var ranks: [PairKey: Int] = [:]
        ranks.reserveCapacity(merges.count)
        for (idx, pair) in merges.enumerated() {
            ranks[PairKey(left: pair.0, right: pair.1)] = idx
        }

        self.tokenToID = t2i
        self.idToToken = vocab
        self.mergeRanks = ranks
        self.specialTokens = specMap
        self.specialIDs = specIDs
        self.vocabSize = vocab.count
        self.eotToken = eotToken
        self.eotID = t2i[eotToken] ?? 0
        self.addPrefixSpace = addPrefixSpace
    }

    /// Create a deterministic ByteLevel BPE tokenizer (with `<|endoftext|>` at ID 0, all 256 bytes,
    /// and common English/JSON/PII superword merges up to `vocabSize`, multiple of 32).
    public static func makeByteLevelTestTokenizer(vocabSize: Int = 512) -> SuperBPETokenizer {
        let target = max(288, ((vocabSize + 31) / 32) * 32)
        let (enc, _) = buildByteLevelTables()

        var vocab: [String] = ["<|endoftext|>"]
        vocab.reserveCapacity(target)
        for b in 0..<256 {
            vocab.append(String(enc[UInt8(b)]!))
        }

        var merges: [(String, String)] = []
        let seedPairs: [(String, String)] = [
            (" ", "t"), ("t", "h"), ("th", "e"), (" ", "a"), ("i", "n"),
            ("e", "r"), ("o", "n"), ("r", "e"), ("a", "n"), (" ", "the"),
            ("s", "k"), ("sk", "-"), ("@", "g"), ("c", "o"), ("co", "m"),
            ("{", "\""), ("\"", ":"), ("\"", ","), (" ", "is"), (" ", "to"),
            ("e", "d"), ("i", "s"), ("t", "o"), ("o", "f"), ("a", "t"),
            ("e", "n"), ("a", "l"), ("i", "t"), ("o", "r"), ("a", "s"),
        ]

        func toByteStr(_ s: String) -> String {
            String(s.utf8.map { enc[$0]! })
        }

        var seen = Set(vocab)
        for (a, b) in seedPairs {
            guard vocab.count < target else { break }
            let ba = toByteStr(a)
            let bb = toByteStr(b)
            let merged = ba + bb
            if seen.contains(ba) && seen.contains(bb) && !seen.contains(merged) {
                merges.append((ba, bb))
                vocab.append(merged)
                seen.insert(merged)
            }
        }

        var padIdx = 0
        while vocab.count < target {
            let tok = "<|extra_\(padIdx)|>"
            padIdx += 1
            if !seen.contains(tok) {
                vocab.append(tok)
                seen.insert(tok)
            }
        }

        return SuperBPETokenizer(vocab: vocab, merges: merges, eotToken: "<|endoftext|>")
    }

    /// Encode UTF-8 text into token IDs.
    public func encode(_ text: String) -> [UInt32] {
        guard !text.isEmpty else { return [] }

        var ids: [UInt32] = []
        ids.reserveCapacity(max(8, text.utf8.count / 2))

        // Split around special tokens first.
        let segments = splitSpecialTokens(text)
        for (segment, specialID) in segments {
            if let sid = specialID {
                ids.append(sid)
                continue
            }
            guard !segment.isEmpty else { continue }
            let input = (addPrefixSpace && !segment.hasPrefix(" ")) ? (" " + segment) : segment
            let byteChars: [String] = input.utf8.map { String(byteEncoder[$0]!) }
            let merged = applyBPE(byteChars)
            for piece in merged {
                if let id = tokenToID[piece] {
                    ids.append(id)
                } else {
                    // Fallback: emit raw byte tokens if piece is out-of-vocab.
                    for ch in piece {
                        if let bid = tokenToID[String(ch)] {
                            ids.append(bid)
                        }
                    }
                }
            }
        }
        return ids
    }

    /// Decode token IDs back to UTF-8 text.
    public func decode(_ ids: [UInt32], skipSpecialTokens: Bool = true) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 4)

        for id in ids {
            let idx = Int(id)
            guard idx >= 0 && idx < idToToken.count else { continue }
            if skipSpecialTokens && specialIDs.contains(id) {
                continue
            }
            let tok = idToToken[idx]
            if specialIDs.contains(id) {
                bytes.append(contentsOf: tok.utf8)
            } else {
                for ch in tok {
                    if let b = byteDecoder[ch] {
                        bytes.append(b)
                    } else {
                        bytes.append(contentsOf: String(ch).utf8)
                    }
                }
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// Character length of each token when decoded (matches `tok_lens` buffer used by Metal early stop).
    public func tokenCharLengths() -> [UInt32] {
        var lens: [UInt32] = []
        lens.reserveCapacity(vocabSize)
        for i in 0..<vocabSize {
            let s = decode([UInt32(i)], skipSpecialTokens: true)
            lens.append(UInt32(s.count))
        }
        return lens
    }

    public func id(for token: String) -> UInt32? {
        tokenToID[token]
    }

    public func token(for id: UInt32) -> String? {
        let i = Int(id)
        guard i >= 0 && i < idToToken.count else { return nil }
        return idToToken[i]
    }

    // MARK: - Private BPE & ByteLevel Helpers

    private func splitSpecialTokens(_ text: String) -> [(String, UInt32?)] {
        guard !specialTokens.isEmpty else { return [(text, nil)] }
        let sortedSpecials = specialTokens.keys.sorted { $0.count > $1.count }
        var result: [(String, UInt32?)] = []
        var cursor = text.startIndex
        var normalStart = cursor

        while cursor < text.endIndex {
            var matched: (String, UInt32)? = nil
            for sp in sortedSpecials {
                if text[cursor...].hasPrefix(sp), let sid = specialTokens[sp] {
                    matched = (sp, sid)
                    break
                }
            }
            if let (sp, sid) = matched {
                if normalStart < cursor {
                    result.append((String(text[normalStart..<cursor]), nil))
                }
                result.append((sp, sid))
                cursor = text.index(cursor, offsetBy: sp.count)
                normalStart = cursor
            } else {
                cursor = text.index(after: cursor)
            }
        }
        if normalStart < text.endIndex {
            result.append((String(text[normalStart..<text.endIndex]), nil))
        }
        return result
    }

    private func applyBPE(_ initial: [String]) -> [String] {
        guard initial.count > 1, !mergeRanks.isEmpty else { return initial }
        var word = initial
        while word.count > 1 {
            var bestRank = Int.max
            var bestPair: PairKey? = nil
            for i in 0..<(word.count - 1) {
                let key = PairKey(left: word[i], right: word[i + 1])
                if let r = mergeRanks[key], r < bestRank {
                    bestRank = r
                    bestPair = key
                }
            }
            guard let pair = bestPair else { break }
            let mergedToken = pair.left + pair.right
            var next: [String] = []
            next.reserveCapacity(word.count)
            var i = 0
            while i < word.count {
                if i + 1 < word.count && word[i] == pair.left && word[i + 1] == pair.right {
                    next.append(mergedToken)
                    i += 2
                } else {
                    next.append(word[i])
                    i += 1
                }
            }
            word = next
        }
        return word
    }

    /// Standard GPT-2 / HuggingFace ByteLevel bijective byte <-> Unicode scalar mapping.
    private static func buildByteLevelTables() -> ([UInt8: Character], [Character: UInt8]) {
        var bs: [Int] = []
        bs.append(contentsOf: 33...126)   // '!' .. '~'
        bs.append(contentsOf: 161...172)  // '¡' .. '¬'
        bs.append(contentsOf: 174...255)  // '®' .. 'ÿ'
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var enc: [UInt8: Character] = [:]
        var dec: [Character: UInt8] = [:]
        enc.reserveCapacity(256)
        dec.reserveCapacity(256)
        for (b, c) in zip(bs, cs) {
            let ch = Character(UnicodeScalar(c)!)
            enc[UInt8(b)] = ch
            dec[ch] = UInt8(b)
        }
        return (enc, dec)
    }
}
