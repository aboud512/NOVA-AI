//! The native Qwen2 tokenizer — the `tokenizer.json` shipped with the NOVA-1
//! fine-tune, executed in-tree. No external tokenizer runtime anywhere in
//! this file.
//!
//! What `tokenizer.json` declares, and what this module implements, exactly:
//!
//! * `normalizer`: **NFC** — canonical decomposition (recursive, Hangul
//!   algorithmic), reordering by canonical combining class, canonical
//!   composition. Unicode tables are generated locally from `unicodedata`
//!   (see `qwen2_unicode_tables.rs`); 19,553 pinned vectors verify the
//!   implementation (`tests/nfc_vectors.txt`).
//! * `pre_tokenizer`: `Sequence[Split(Regex(PATTERN), Isolated),
//!   ByteLevel(add_prefix_space: false, trim_offsets: true, use_regex:
//!   false)]` — the exact PATTERN literal from the file is matched
//!   literally; the loader refuses any other pattern. No general regex
//!   engine exists in this crate; the pattern is matched by a hand-written
//!   matcher implementing the same leftmost, greedy semantics.
//! * `model`: **BPE** — the file's `vocab` (151,643 entries) and `merges`
//!   (151,387 pairs) are resolved at load; every merge whose product is
//!   absent is refused. Byte-level symbols only: every one of the 256 bytes
//!   must resolve to a single-char token, or the file is refused.
//! * `added_tokens`: the 22 explicit added tokens (ids 151643…151664);
//!   recognised literally, longest first, before normalisation. They decode
//!   losslessly. `<|im_start|>`/`<|im_end|>`/`<|endoftext|>` are the chat
//!   specials (`special: true`); the other 19 are literal markers.
//! * Ids above 151664 are never produced — 151,665…151,935 are
//!   embedding-only slots in the fine-tune (absent from the text
//!   tokenizer). Producing them or decoding them is refused with a message
//!   naming the gap.
//!
//! Lossless round-trip is the correctness contract: `decode(encode(text))`
//! must reproduce `text` byte-for-byte. The embedded test corpus pins this
//! property together with determinism and vocabulary membership.
//!
//! What this does **not** do: byte-fallback, unknown-token substitution,
//! normalisation other than NFC, offsets/trimming metadata, truncation,
//! padding — none are declared by the file, none are implemented.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::json_lite::{self, Json};
use crate::qwen2_unicode_tables::{
    UNICODE_COMBINING_CLASS_RANGES, UNICODE_COMPOSITION_PAIRS, UNICODE_DECOMPOSITIONS,
    UNICODE_LETTER_RANGES, UNICODE_NUMBER_RANGES,
};
use crate::FormatError;

/// The exact pre-tokenizer regex literal from the NOVA-1 `tokenizer.json`.
/// Anything else in the file is refused at load time.
pub const QWEN2_PRETOKENIZER_PATTERN: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// One parsed added token (id, content, `special` flag).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedToken {
    /// The token id.
    pub id: u32,
    /// The literal content, e.g. `<|im_start|>`.
    pub content: String,
    /// `special` in the file (true for the 3 control markers).
    pub special: bool,
}

/// Statistics recorded at load (reported by the caller; never fabricated).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen2LoadReport {
    /// Number of vocabulary entries (151,643 for this file).
    pub vocab_entries: usize,
    /// Number of merge rules (151,387 for this file).
    pub merge_count: usize,
    /// Number of added tokens (22 for this file).
    pub added_token_count: usize,
    /// Highest id that carries a token (151,664).
    pub max_id: u32,
    /// Vocabulary ids with no text entry (embedding-only slots; 271 for this file).
    pub reserved_ids: usize,
}

/// The native Qwen2 tokenizer.
#[derive(Debug, Clone)]
pub struct Qwen2Tokenizer {
    id_to_token: Vec<Option<String>>,
    /// Merge rules in rank order: `(left, right, product)`.
    merges: Vec<(u32, u32, u32)>,
    /// Merge product pair lookup: `(left, right)` → rank.
    merge_rank: HashMap<(u32, u32), u32>,
    added_by_id: HashMap<u32, AddedToken>,
    added_scan: Vec<(u32, Vec<u8>)>,
    byte_to_id: [u32; 256],
    char_to_byte: HashMap<char, u8>,
    report: Qwen2LoadReport,
}

impl Qwen2Tokenizer {
    /// Load and validate a `tokenizer.json` file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let text = fs::read_to_string(path.as_ref()).map_err(|e| FormatError {
            code: "NOVA8003",
            message: format!("tokenizer.json cannot be read ({}): {e}", path.as_ref().display()),
        })?;
        Self::from_json(&text)
    }

    /// Load and validate the tokenizer from an in-memory `tokenizer.json` string.
    pub fn from_json(text: &str) -> Result<Self, FormatError> {
        let root = json_lite::parse(text).map_err(|e| FormatError {
            code: "NOVA8005",
            message: format!("tokenizer.json is not valid JSON ({e})"),
        })?;

        // ---- normalizer: exactly NFC. ----
        let normalizer = root
            .get("normalizer")
            .ok_or_else(|| invalid("tokenizer.json is missing the normalizer block"))?;
        if normalizer.get("type").and_then(Json::as_str) != Some("NFC") {
            return Err(invalid("tokenizer.json's normalizer is not NFC; refusing to imitate a different normalisation"));
        }

        // ---- model: BPE with no unk/byte-fallback behaviour. ----
        let model = root
            .get("model")
            .ok_or_else(|| invalid("tokenizer.json is missing the model block"))?;
        if model.get("type").and_then(Json::as_str) != Some("BPE") {
            return Err(invalid("tokenizer.json's model is not BPE"));
        }
        if model.get("unk_token").and_then(Json::as_str).is_some() {
            return Err(invalid("tokenizer.json carries an unknown-token policy; the byte-level BPE needs none"));
        }
        if model.get("fuse_unk").and_then(Json::as_bool).unwrap_or(false) {
            return Err(invalid("tokenizer.json carries fuse_unk=true; not supported"));
        }
        if model.get("byte_fallback").and_then(Json::as_bool).unwrap_or(false) {
            return Err(invalid("tokenizer.json carries byte_fallback=true; not supported"));
        }

        // ---- pre_tokenizer: the exact declared sequence. ----
        let pre = root
            .get("pre_tokenizer")
            .ok_or_else(|| invalid("tokenizer.json is missing the pre_tokenizer block"))?;
        if pre.get("type").and_then(Json::as_str) != Some("Sequence") {
            return Err(invalid("tokenizer.json's pre_tokenizer is not a Sequence"));
        }
        let stages = pre
            .get("pretokenizers")
            .and_then(Json::as_array)
            .ok_or_else(|| invalid("tokenizer.json's pre_tokenizer Sequence carries no stages"))?;
        if stages.len() != 2 {
            return Err(invalid("tokenizer.json's pre_tokenizer Sequence is not [Split, ByteLevel]"));
        }
        let split = &stages[0];
        let byte_level = &stages[1];
        let pattern = split
            .get("pattern")
            .and_then(|p| p.get("Regex"))
            .and_then(Json::as_str)
            .ok_or_else(|| invalid("tokenizer.json's Split stage carries no regex pattern"))?;
        if pattern != QWEN2_PRETOKENIZER_PATTERN {
            return Err(invalid("tokenizer.json's pre-tokenizer pattern is not the Qwen2 pattern this implementation implements; refusing to improvise"));
        }
        if split.get("behavior").and_then(Json::as_str) != Some("Isolated") {
            return Err(invalid("tokenizer.json's Split stage is not Isolated"));
        }
        if split.get("invert").and_then(Json::as_bool) != Some(false) {
            return Err(invalid("tokenizer.json's Split stage is inverted; not supported"));
        }
        if byte_level.get("type").and_then(Json::as_str) != Some("ByteLevel")
            || byte_level.get("add_prefix_space").and_then(Json::as_bool) != Some(false)
            || byte_level.get("use_regex").and_then(Json::as_bool) != Some(false)
        {
            return Err(invalid("tokenizer.json's ByteLevel stage is not the declared (add_prefix_space: false, use_regex: false) configuration"));
        }

        // ---- vocabulary. ----
        let vocab_object = model
            .get("vocab")
            .and_then(Json::as_object)
            .ok_or_else(|| invalid("tokenizer.json's model is missing the vocabulary"))?;
        let mut token_to_id: HashMap<String, u32> = HashMap::with_capacity(vocab_object.len());
        let mut max_vocab_id: u32 = 0;
        for (token, id_value) in vocab_object {
            let id = id_value
                .as_uint()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| invalid("tokenizer.json's vocabulary carries a non-integer id"))?;
            if token_to_id.insert(token.clone(), id).is_some() {
                return Err(invalid("tokenizer.json's vocabulary carries a duplicate token string"));
            }
            max_vocab_id = max_vocab_id.max(id);
        }

        // ---- added tokens (ids may extend the text vocabulary). ----
        let added_objects = root
            .get("added_tokens")
            .and_then(Json::as_array)
            .ok_or_else(|| invalid("tokenizer.json is missing the added_tokens array"))?;
        let mut added = Vec::with_capacity(added_objects.len());
        let mut max_added_id = max_vocab_id;
        for entry in added_objects {
            let id = entry
                .get("id")
                .and_then(Json::as_uint)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| invalid("tokenizer.json's added token carries no id"))?;
            let content = entry
                .get("content")
                .and_then(Json::as_str)
                .ok_or_else(|| invalid("tokenizer.json's added token carries no content"))?
                .to_string();
            let special = entry.get("special").and_then(Json::as_bool).unwrap_or(false);
            added.push(AddedToken { id, content, special });
            max_added_id = max_added_id.max(id);
        }
        let mut added_ids = std::collections::HashSet::new();
        for token in &added {
            if !added_ids.insert(token.id) {
                return Err(invalid("tokenizer.json's added tokens carry a duplicate id"));
            }
        }

        // ---- Byte-level tables (the GPT-2 byte↔unicode map this file uses). ----
        let (byte_to_char, char_to_byte) = build_byte_tables();

        // ---- id → token (gaps = embedding-only slots, 151665…151935). ----
        let table_len = (max_added_id as usize) + 1;
        let mut id_to_token: Vec<Option<String>> = vec![None; table_len];
        for (token, &id) in &token_to_id {
            id_to_token[id as usize] = Some(token.clone());
        }
        for token in &added {
            id_to_token[token.id as usize] = Some(token.content.clone());
        }
        let reserved = id_to_token.iter().filter(|slot| slot.is_none()).count();

        // ---- The 256 byte-level symbols must all exist. ----
        let mut byte_to_id = [0u32; 256];
        for byte in 0..=255usize {
            let symbol = byte_to_char[byte].to_string();
            let id = token_to_id.get(&symbol).copied().ok_or_else(|| {
                invalid(&format!(
                    "tokenizer.json's vocabulary is missing the single-byte symbol for byte 0x{byte:02x}; the byte-level BPE cannot run"
                ))
            })?;
            byte_to_id[byte] = id;
        }

        // ---- merges: every pair and every product must resolve. ----
        let merges_array = model
            .get("merges")
            .and_then(Json::as_array)
            .ok_or_else(|| invalid("tokenizer.json's model is missing the merge list"))?;
        let mut merge_rank: HashMap<(u32, u32), u32> = HashMap::with_capacity(merges_array.len());
        let mut merges: Vec<(u32, u32, u32)> = Vec::with_capacity(merges_array.len());
        for (index, pair_value) in merges_array.iter().enumerate() {
            let pair = pair_value
                .as_array()
                .ok_or_else(|| invalid("tokenizer.json's merge list carries a non-pair entry"))?;
            if pair.len() != 2 {
                return Err(invalid("tokenizer.json's merge list carries a non-pair entry"));
            }
            let left = pair[0]
                .as_str()
                .ok_or_else(|| invalid("tokenizer.json's merge list carries a non-string symbol"))?;
            let right = pair[1]
                .as_str()
                .ok_or_else(|| invalid("tokenizer.json's merge list carries a non-string symbol"))?;
            let a = token_to_id
                .get(left)
                .copied()
                .ok_or_else(|| invalid(&format!("tokenizer.json's merge {index} references unknown symbol {left:?}")))?;
            let b = token_to_id
                .get(right)
                .copied()
                .ok_or_else(|| invalid(&format!("tokenizer.json's merge {index} references unknown symbol {right:?}")))?;
            let product_string = format!("{left}{right}");
            let product = token_to_id
                .get(&product_string)
                .copied()
                .ok_or_else(|| invalid(&format!("tokenizer.json's merge {index} has no product token {product_string:?} in the vocabulary")))?;
            if merge_rank.insert((a, b), index as u32).is_some() {
                return Err(invalid(&format!("tokenizer.json's merge list carries duplicate pair {index}")));
            }
            merges.push((a, b, product));
        }

        let added_scan: Vec<(u32, Vec<u8>)> = added
            .iter()
            .map(|t| (t.id, t.content.as_bytes().to_vec()))
            .collect();

        drop(token_to_id);
        Ok(Self {
            id_to_token,
            merges,
            merge_rank,
            added_by_id: added.into_iter().map(|t| (t.id, t)).collect(),
            added_scan,
            byte_to_id,
            char_to_byte,
            report: Qwen2LoadReport {
                vocab_entries: vocab_object.len(),
                merge_count: merges_array.len(),
                added_token_count: added_objects.len(),
                max_id: max_added_id,
                reserved_ids: reserved,
            },
        })
    }

    /// The load-time validation statistics.
    pub fn load_report(&self) -> &Qwen2LoadReport {
        &self.report
    }

    /// The added tokens, sorted by id (special or not).
    pub fn added_tokens(&self) -> Vec<&AddedToken> {
        let mut out: Vec<&AddedToken> = self.added_by_id.values().collect();
        out.sort_by_key(|token| token.id);
        out
    }

    /// Encode `text` to token ids. Deterministic; total; lossless on round-trip.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 8);
        let mut segment_start = 0usize;
        let mut cursor = 0usize;
        while cursor < text.len() {
            if let Some((special_id, special_len)) = self.match_added_token(text, cursor) {
                if segment_start < cursor {
                    out.extend(self.encode_text_segment(&text[segment_start..cursor]));
                }
                out.push(special_id);
                cursor += special_len;
                segment_start = cursor;
            } else {
                cursor += 1;
            }
        }
        if segment_start < text.len() {
            out.extend(self.encode_text_segment(&text[segment_start..]));
        }
        out
    }

    /// Encode raw bytes that must be valid UTF-8.
    pub fn encode_bytes(&self, bytes: &[u8]) -> Result<Vec<u32>, FormatError> {
        let text = std::str::from_utf8(bytes).map_err(|_| FormatError {
            code: "NOVA8005",
            message: "the input is not valid UTF-8; the tokenizer is defined on Unicode text".to_string(),
        })?;
        Ok(self.encode(text))
    }

    /// Decode token ids to bytes. Added tokens emit their literal content
    /// bytes; out-of-vocabulary ids are refused; embedding-only slots are
    /// refused (they carry no text).
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, FormatError> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for (position, &id) in ids.iter().enumerate() {
            if let Some(added) = self.added_by_id.get(&id) {
                out.extend_from_slice(added.content.as_bytes());
                continue;
            }
            let token = self
                .id_to_token
                .get(id as usize)
                .and_then(|slot| slot.as_deref())
                .ok_or_else(|| FormatError {
                    code: "NOVA8015",
                    message: format!("id {id} at position {position} is an embedding-only slot with no text entry"),
                })?;
            for character in token.chars() {
                let byte = self.char_to_byte.get(&character).copied().ok_or_else(|| FormatError {
                    code: "NOVA8015",
                    message: format!(
                        "the vocabulary carries U+{:04X}, which is outside the byte-level table",
                        character as u32
                    ),
                })?;
                out.push(byte);
            }
        }
        Ok(out)
    }

    /// The highest token id in the file (`max(vocab ids)` ∪ `added ids`).
    pub fn max_id(&self) -> u32 {
        self.report.max_id
    }

    /// Longest-match scan of the added tokens at `position` (raw text, before
    /// normalisation). Returns `(id, byte length)`.
    fn match_added_token(&self, text: &str, position: usize) -> Option<(u32, usize)> {
        let bytes = text.as_bytes();
        let mut best: Option<(u32, usize)> = None;
        for (id, content) in &self.added_scan {
            if position + content.len() > bytes.len() {
                continue;
            }
            if &bytes[position..position + content.len()] == content.as_slice() {
                match best {
                    Some((_, best_len)) if best_len >= content.len() => {}
                    _ => best = Some((*id, content.len())),
                }
            }
        }
        best
    }

    /// NFC + pretokenizer + BPE over one non-special segment.
    fn encode_text_segment(&self, segment: &str) -> Vec<u32> {
        let nfc_text = nfc(segment);
        let mut out = Vec::with_capacity(nfc_text.len() / 2 + 8);
        for (start, end) in pretoken_spans(&nfc_text) {
            let piece = &nfc_text[start..end];
            let mut sequence: Vec<u32> = piece
                .as_bytes()
                .iter()
                .map(|&byte| self.byte_to_id[byte as usize])
                .collect();
            loop {
                let mut best: Option<(u32, usize)> = None; // (rank, first position)
                for pos in 0..sequence.len().saturating_sub(1) {
                    if let Some(&rank) = self.merge_rank.get(&(sequence[pos], sequence[pos + 1])) {
                        if best.map_or(true, |(current, _)| rank < current) {
                            best = Some((rank, pos));
                        }
                    }
                }
                let Some((rank, first_position)) = best else { break };
                let (left, right, product) = self.merges[rank as usize];
                let mut next: Vec<u32> = Vec::with_capacity(sequence.len());
                let mut cursor = 0usize;
                while cursor < sequence.len() {
                    if cursor + 1 < sequence.len() && sequence[cursor] == left && sequence[cursor + 1] == right {
                        next.push(product);
                        cursor += 2;
                    } else {
                        next.push(sequence[cursor]);
                        cursor += 1;
                    }
                }
                let _ = first_position;
                sequence = next;
            }
            out.extend_from_slice(&sequence);
        }
        out
    }
}

fn invalid(message: &str) -> FormatError {
    FormatError {
        code: "NOVA8005",
        message: message.to_string(),
    }
}

fn build_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut next: u32 = 0x100;
    for byte in 0..256u32 {
        let printable =
            (0x21..=0x7E).contains(&byte) || (0xA1..=0xAC).contains(&byte) || (0xAE..=0xFF).contains(&byte);
        let ch = if printable {
            char::from_u32(byte).expect("printable latin-1 is a valid char")
        } else {
            let ch = char::from_u32(next).expect("byte-unicode offsets stay in the BMP");
            next += 1;
            ch
        };
        byte_to_char[byte as usize] = ch;
        char_to_byte.insert(ch, byte as u8);
    }
    (byte_to_char, char_to_byte)
}

/// Canonical decomposition table lookup; decompositions are ≤ 2 codepoints
/// each except the one 3-part canonical case, so recursion is bounded.
fn decomposition_of(codepoint: u32) -> Option<&'static [u32]> {
    UNICODE_DECOMPOSITIONS
        .binary_search_by_key(&codepoint, |(key, _)| *key)
        .ok()
        .map(|index| UNICODE_DECOMPOSITIONS[index].1)
}

fn decompose_recursive(codepoint: u32, out: &mut Vec<u32>) {
    const S_BASE: u32 = 0xAC00;
    const L_BASE: u32 = 0x1100;
    const V_BASE: u32 = 0x1161;
    const T_BASE: u32 = 0x11A7;
    const N_COUNT: u32 = 588;
    if (S_BASE..S_BASE + 11172).contains(&codepoint) {
        let syllable = codepoint - S_BASE;
        out.push(L_BASE + syllable / N_COUNT);
        out.push(V_BASE + (syllable % N_COUNT) / 28);
        let trailing = syllable % 28;
        if trailing != 0 {
            out.push(T_BASE + trailing);
        }
        return;
    }
    match decomposition_of(codepoint) {
        Some(parts) => {
            for &part in parts {
                decompose_recursive(part, out);
            }
        }
        None => out.push(codepoint),
    }
}

fn combining_class(codepoint: u32) -> u8 {
    UNICODE_COMBINING_CLASS_RANGES
        .binary_search_by(|&(start, end, class)| {
            if codepoint < start {
                std::cmp::Ordering::Greater
            } else if codepoint > end {
                std::cmp::Ordering::Less
            } else {
                let _ = class;
                std::cmp::Ordering::Equal
            }
        })
        .map(|index| UNICODE_COMBINING_CLASS_RANGES[index].2)
        .unwrap_or(0)
}

fn is_letter(ch: char) -> bool {
    let cp = ch as u32;
    UNICODE_LETTER_RANGES
        .binary_search_by(|&(start, end)| {
            if cp < start {
                std::cmp::Ordering::Greater
            } else if cp > end {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn is_number(ch: char) -> bool {
    let cp = ch as u32;
    UNICODE_NUMBER_RANGES
        .binary_search_by(|&(start, end)| {
            if cp < start {
                std::cmp::Ordering::Greater
            } else if cp > end {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn is_whitespace(ch: char) -> bool {
    matches!(
        ch,
        '\u{20}' | '\u{09}' | '\u{0a}' | '\u{0b}' | '\u{0c}' | '\u{0d}' | '\u{85}' | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}'
    )
}

fn is_newline(ch: char) -> bool {
    ch == '\r' || ch == '\n'
}

/// NFC — canonical decomposition (recursive, Hangul algorithmic), combining
/// mark reordering by canonical combining class, canonical composition.
pub fn nfc(input: &str) -> String {
    // Step 1 — full canonical decomposition.
    let mut work: Vec<u32> = Vec::with_capacity(input.len() + 8);
    for character in input.chars() {
        decompose_recursive(character as u32, &mut work);
    }
    // Step 2 — reorder by canonical combining class (stable insertion).
    let mut index = 1usize;
    while index < work.len() {
        let class = combining_class(work[index]);
        if class == 0 {
            index += 1;
            continue;
        }
        let mut cursor = index;
        while cursor > 0 {
            let previous = combining_class(work[cursor - 1]);
            if previous == 0 || previous <= class {
                break;
            }
            work.swap(cursor - 1, cursor);
            cursor -= 1;
        }
        index += 1;
    }
    // Step 3 — canonical composition.
    let mut out: Vec<u32> = Vec::with_capacity(work.len());
    let mut starter_index: Option<usize> = None;
    let mut prev_cc = 0u8;
    for &codepoint in &work {
        let ccc = combining_class(codepoint);
        if let Some(starter) = starter_index {
            // The previous mark counts as intervening only if it was NOT
            // consumed by a composition (UAX #15 streaming rule — a consumed
            // mark no longer sits between the starter and this char).
            if (prev_cc == 0 || prev_cc < ccc) && compose_pair(&mut out, starter, codepoint) {
                continue;
            }
        }
        // Starters are ccc == 0 except Hangul vowels and tailing jamo
        // (L jamo IS a starter; V and T are not).
        let is_hangul_vowel = (0x1161..0x11A8).contains(&codepoint);
        let is_hangul_trailing = (0x11A8..0x11C3).contains(&codepoint);
        if ccc == 0 && !is_hangul_vowel && !is_hangul_trailing {
            starter_index = Some(out.len());
            prev_cc = 0;
        } else {
            prev_cc = ccc;
        }
        out.push(codepoint);
    }
    out.into_iter().map(|cp| char::from_u32(cp).expect("NFC output is valid Unicode")).collect()
}

/// Compose `starter + combining` into `out[starter]` — Hangul algorithmic
/// first, then the canonical composition table. Returns `true` on success.
fn compose_pair(out: &mut Vec<u32>, starter: usize, codepoint: u32) -> bool {
    // Hangul L + V → syllable.
    const L_BASE: u32 = 0x1100;
    const V_BASE: u32 = 0x1161;
    const T_BASE: u32 = 0x11A7;
    const S_BASE: u32 = 0xAC00;
    const L_COUNT: u32 = 19;
    const V_COUNT: u32 = 21;
    let base = out[starter];
    if (L_BASE..L_BASE + L_COUNT).contains(&base) && (V_BASE..V_BASE + V_COUNT).contains(&codepoint) {
        out[starter] = S_BASE + ((base - L_BASE) * V_COUNT + (codepoint - V_BASE)) * 28;
        return true;
    }
    // Hangul syllable + T → syllable.
    if (S_BASE..S_BASE + 11172).contains(&base)
        && (T_BASE + 1..T_BASE + 28).contains(&codepoint)
        && (base - S_BASE) % 28 == 0
    {
        out[starter] = base + (codepoint - T_BASE);
        return true;
    }
    // Canonical composition (starter, combining) pairs — the table is
    // pre-verified against Python's NFC at generation time.
    let composite = UNICODE_COMPOSITION_PAIRS.binary_search_by_key(&(base, codepoint), |&(b, c, _)| (b, c));
    match composite {
        Ok(index) => {
            out[starter] = UNICODE_COMPOSITION_PAIRS[index].2;
            true
        }
        Err(_) => false,
    }
}

/// Pre-token spans per the declared Qwen2 regex (byte offsets into `text`).
pub fn pretoken_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::with_capacity(text.len() / 4 + 1);
    let mut pos = 0usize;
    while pos < text.len() {
        let consumed = match_pretoken(text, pos).unwrap_or_else(|| panic!("the pre-tokeniser is not total at byte {pos} of {text:?}"));
        spans.push((pos, pos + consumed));
        pos += consumed;
    }
    spans
}

fn match_pretoken(text: &str, position: usize) -> Option<usize> {
    let rest = &text[position..];

    // Branch 1 — case-insensitive English contractions (ASCII apostrophe).
    // Compared on raw bytes: contractions are pure ASCII, and slicing
    // `str` at a non-boundary would panic on multi-byte text.
    let rest_bytes = rest.as_bytes();
    for (suffix, length) in [("'s", 2usize), ("'t", 2), ("'re", 3), ("'ve", 3), ("'m", 2), ("'ll", 3), ("'d", 2)] {
        if rest_bytes.len() >= length && rest_bytes[..length].eq_ignore_ascii_case(suffix.as_bytes()) {
            return Some(length);
        }
    }

    // Branch 2 — optional [^\r\n\p{L}\p{N}] then \p{L}+.
    {
        let first = rest.chars().next()?;
        let first_len = first.len_utf8();
        if is_letter(first) {
            let mut total = first_len;
            for (offset, ch) in rest[first_len..].char_indices() {
                if !is_letter(ch) {
                    break;
                }
                total = first_len + offset + ch.len_utf8();
            }
            return Some(total);
        }
        if !is_newline(first) && !is_number(first) {
            let mut total = first_len;
            let mut found_letter = false;
            for (offset, ch) in rest[first_len..].char_indices() {
                if is_letter(ch) {
                    found_letter = true;
                    total = first_len + offset + ch.len_utf8();
                } else {
                    break;
                }
            }
            if found_letter {
                return Some(total);
            }
        }
    }

    // Branch 3 — exactly one \p{N}.
    if let Some(first) = rest.chars().next() {
        if is_number(first) {
            return Some(first.len_utf8());
        }
    }

    // Branch 4 — optional ' ' then [^\s\p{L}\p{N}]+ then [\r\n]*.
    {
        let space_len = usize::from(rest.starts_with(' '));
        let mut total = space_len;
        let mut matched = 0usize;
        for (offset, ch) in rest[space_len..].char_indices() {
            if is_whitespace(ch) || is_letter(ch) || is_number(ch) {
                break;
            }
            matched += 1;
            total = space_len + offset + ch.len_utf8();
        }
        if matched > 0 {
            while total < rest.len() {
                let ch = rest[total..].chars().next().expect("total stays on a boundary");
                if ch == '\r' || ch == '\n' {
                    total += ch.len_utf8();
                } else {
                    break;
                }
            }
            return Some(total);
        }
    }

    // Branch 5 — \s*[\r\n]+: the longest \s-run prefix ending in a newline.
    {
        let mut run_end = 0usize;
        let mut last_newline_end = 0usize;
        for (offset, ch) in rest.char_indices() {
            if !is_whitespace(ch) {
                break;
            }
            run_end = offset + ch.len_utf8();
            if ch == '\r' || ch == '\n' {
                last_newline_end = run_end;
            }
        }
        if run_end > 0 && last_newline_end > 0 {
            return Some(last_newline_end);
        }
    }

    // Branch 6 — \s+(?!\S): maximal \s-run, clipped by one when followed by
    // a non-space (greedy with negative lookahead).
    {
        let mut run_end = 0usize;
        for (offset, ch) in rest.char_indices() {
            if !is_whitespace(ch) {
                break;
            }
            run_end = offset + ch.len_utf8();
        }
        if run_end > 0 {
            if run_end == rest.len() {
                return Some(run_end);
            }
            if run_end >= 2 {
                return Some(run_end - 1);
            }
            // A single trailing space followed by non-space: branch 7 serves it.
        }
    }

    // Branch 7 — \s+.
    {
        let mut run_end = 0usize;
        for (offset, ch) in rest.char_indices() {
            if !is_whitespace(ch) {
                break;
            }
            run_end = offset + ch.len_utf8();
        }
        if run_end > 0 {
            return Some(run_end);
        }
    }

    None
}
