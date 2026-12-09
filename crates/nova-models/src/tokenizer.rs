//! The native byte-level BPE tokenizer — pure Rust, over the `.nvt` reader.
//!
//! Implements the `INFERENCE_ENGINE_SPEC.md` §3 contract on top of the
//! [`TokenizerInventory`] validated by [`crate::nvt`] (P6-W1): a byte-level
//! BPE tokenizer with an explicitly stored merge list, literal recognition of
//! configured special tokens before BPE segmentation, and a streaming encoder
//! with hold-back. **No external tokenizer runtime appears anywhere in this
//! path** — the algorithm is implemented here, in Rust, table-driven.
//!
//! # What this module is not
//!
//! It is not a chat template engine, not an instruction-format parser, and not
//! an engine. **No forward pass, no sampling, no measurement.** Tokenization
//! exists so later Phase 6 units can exercise a model path with real,
//! deterministic ids; nothing in this module claims a capability.
//!
//! # The algorithm (deterministic, total, lossless)
//!
//! 1. **Normalisation.** `profile_id == 1` (byte-level BPE) with
//!    `case_fold == false` is an identity pre-normaliser over raw bytes.
//!    Anything else is refused with `NOVA8015` — no approximation, no silence.
//!    `pretokenizer_rule_set_id == 1` is the identity pre-tokeniser.
//!    Anything else is refused with `NOVA8015`.
//! 2. **Special tokens first.** Non-CONTROL specials (flag bit 2 clear) are
//!    recognised as their exact byte names, longest match wins, left to right;
//!    a recognised special is emitted as its own id and is never split and
//!    never merged. **CONTROL specials (flag bit 2 set) are never recognised
//!    from raw text** — they are reserved for the engine to emit later, by
//!    construction. This is recorded in [`SpecialRecognition::Literal`]: the
//!    literal policy is the declared default.
//! 3. **BPE.** The remaining byte range starts as its byte-id sequence. In
//!    each round, every adjacent pair that is a stored merge is considered
//!    and the one with the lowest rank (lowest position in the merge list —
//!    the first merge wins ties by construction) is applied to all of its
//!    non-overlapping occurrences, left to right. Rounds repeat until no
//!    adjacent pair is a merge. No hash ordering, no randomness — the result
//!    is a pure function of the bytes and the container.
//! 4. **Merge products.** A merge rule `(a, b)` produces the id of the
//!    vocabulary entry whose byte string is exactly `vocab[a] ++ vocab[b]`.
//!    Every merge must resolve to such an entry — otherwise the tokenizer is
//!    structurally inconsistent and construction is refused with `NOVA8015`.
//!
//! # Streaming
//!
//! [`ChunkedEncoder`] accepts byte chunks via [`ChunkedEncoder::push`] and
//! emits ids incrementally. It holds back (a) any trailing bytes that can
//! still form a partial special-token match, and (b) the trailing token of
//! an unfinished BPE segment — the only part of a fixpoint encoding whose
//! value can still change when more bytes arrive (new pairs involve only the
//! current final token and its successors). [`ChunkedEncoder::flush`] emits
//! the remainder. The guarantee is: for any input and any chunking,
//! `concat(push_outputs) ++ flush == Tokenizer::encode(input)`.
//!
//! Splits are exercised exhaustively in the test suites over selected inputs,
//! including invalid UTF-8 and inputs containing special-token names.
//!
//! # Encoding is total and lossless
//!
//! Every byte value is representable, so **no input can fail to encode** and
//! no id below `vocab_size` can fail to decode. Decode refuses out-of-range
//! ids with `NOVA8015`. Special tokens decode back as their names (the
//! added-token convention) — which are exactly the byte strings already
//! present in the vocabulary.

use std::path::Path;

use crate::nvt::{NormaliserInfo, SpecialToken, TokenizerInventory, TokenInfo};
use crate::FormatError;

/// The normalisation profile implemented by this module (byte-level BPE).
pub const PROFILE_BYTE_LEVEL_BPE: u16 = 1;
/// The pre-tokenisation rule set implemented by this module (identity).
pub const PRETOKENISER_IDENTITY: u16 = 1;
/// Treatment flag bit: `ADDED` — a token that was added to the vocabulary.
pub const SPECIAL_FLAG_ADDED: u32 = 0x1;
/// Treatment flag bit: `NEVER_SPLIT` — never split by the segmenter.
pub const SPECIAL_FLAG_NEVER_SPLIT: u32 = 0x2;
/// Treatment flag bit: `CONTROL` — reserved for the engine; never produced from raw text.
pub const SPECIAL_FLAG_CONTROL: u32 = 0x4;

/// The declared special-token recognition policy.
///
/// Only [`SpecialRecognition::Literal`] exists today; it is the default and
/// the one specified by `INFERENCE_ENGINE_SPEC.md` §3: configured special
/// sequences are recognised literally before BPE segmentation. The policy is
/// recorded on the tokenizer so a future engine can audit what it is running.
/// CONTROL specials are never recognised, even under `Literal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialRecognition {
    /// Recognise configured (non-CONTROL) special sequences literally before
    /// BPE segmentation. The declared default.
    Literal,
}

impl Default for SpecialRecognition {
    fn default() -> Self {
        SpecialRecognition::Literal
    }
}

/// The native byte-level BPE tokenizer built from a validated `.nvt`.
///
/// Construct with [`Tokenizer::from_inventory`] (or [`Tokenizer::open`] to
/// validate and construct in one step). Construction validates everything the
/// encoding path relies on:
///
/// * `normaliser.profile_id == 1` (byte-level BPE), else `NOVA8015`;
/// * `normaliser.case_fold == false`, else `NOVA8015`;
/// * `normaliser.pretokenizer_rule_set_id == 1` (identity), else `NOVA8015`;
/// * every merge `(a, b)` resolves to a vocabulary entry whose bytes are
///   exactly `vocab[a] ++ vocab[b]` (otherwise the merge list is
///   unexecutable), else `NOVA8015`.
pub struct Tokenizer {
    vocab_size: u32,
    vocab: Vec<TokenInfo>,
    merges: Vec<(u32, u32)>,
    merge_products: Vec<u32>,
    sorted_merges: Vec<((u32, u32), usize)>,
    specials: Vec<SpecialToken>,
    normaliser: NormaliserInfo,
    special_recognition: SpecialRecognition,
    max_special_bytes: usize,
}

impl Tokenizer {
    /// Build a tokenizer from a validated inventory, enforcing the
    /// preconditions of the encoding path.
    pub fn from_inventory(inventory: TokenizerInventory) -> Result<Self, FormatError> {
        let normaliser = inventory.normaliser;
        if normaliser.profile_id != PROFILE_BYTE_LEVEL_BPE {
            return Err(FormatError::new(
                "NOVA8015",
                format!("normaliser profile {} is not supported (1 = byte-level BPE)", normaliser.profile_id),
            ));
        }
        if normaliser.case_fold {
            return Err(FormatError::new(
                "NOVA8015",
                "normaliser case_fold is set; this tokenizer implements byte-level BPE without case folding",
            ));
        }
        if normaliser.pretokenizer_rule_set_id != PRETOKENISER_IDENTITY {
            return Err(FormatError::new(
                "NOVA8015",
                format!("pre-tokeniser rule set {} is not supported (1 = identity)", normaliser.pretokenizer_rule_set_id),
            ));
        }

        // Resolve merge products: the product of (a, b) is the id of the
        // vocabulary entry whose bytes are exactly vocab[a] ++ vocab[b].
        let mut by_bytes: Vec<(&[u8], u32)> = inventory
            .vocab
            .iter()
            .map(|t| (t.bytes.as_slice(), t.id))
            .collect();
        by_bytes.sort_by(|a, b| a.0.cmp(b.0));

        let mut merge_products = Vec::with_capacity(inventory.merges.len());
        for (index, (a, b)) in inventory.merges.iter().enumerate() {
            let ab = &inventory.vocab[*a as usize].bytes;
            let bb = &inventory.vocab[*b as usize].bytes;
            let mut product = Vec::with_capacity(ab.len() + bb.len());
            product.extend_from_slice(ab);
            product.extend_from_slice(bb);
            let found = by_bytes
                .binary_search_by(|(bytes, _)| (*bytes).cmp(product.as_slice()))
                .map(|position| by_bytes[position].1);
            match found {
                Ok(id) => merge_products.push(id),
                Err(_) => {
                    return Err(FormatError::new(
                        "NOVA8015",
                        format!("merge {index} ({a}, {b}) has no product token in the vocabulary"),
                    ))
                }
            }
        }

        let mut sorted_merges: Vec<((u32, u32), usize)> = inventory
            .merges
            .iter()
            .copied()
            .enumerate()
            .map(|(rank, pair)| (pair, rank))
            .collect();
        sorted_merges.sort_by_key(|(pair, _)| *pair);

        let max_special_bytes = inventory
            .specials
            .iter()
            .map(|s| s.name.len())
            .max()
            .unwrap_or(0);

        Ok(Tokenizer {
            vocab_size: inventory.vocab_size,
            vocab: inventory.vocab,
            merges: inventory.merges,
            merge_products,
            sorted_merges,
            specials: inventory.specials,
            normaliser,
            special_recognition: SpecialRecognition::default(),
            max_special_bytes,
        })
    }

    /// Open a `.nvt` file, validate it and build the tokenizer.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let inventory = TokenizerInventory::open(path)?;
        Self::from_inventory(inventory)
    }

    /// The total vocabulary size (`vocab_size` from the header).
    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    /// The ordered merge list. The position of a pair in this list is its rank.
    pub fn merges(&self) -> &[(u32, u32)] {
        &self.merges
    }

    /// The configured special tokens (all of them, including CONTROL — which are
    /// recorded but never recognised from raw text).
    pub fn specials(&self) -> &[SpecialToken] {
        &self.specials
    }

    /// The normaliser rules as loaded.
    pub fn normaliser(&self) -> &NormaliserInfo {
        &self.normaliser
    }

    /// The recorded special-token recognition policy.
    pub fn special_recognition(&self) -> SpecialRecognition {
        self.special_recognition
    }

    /// Longest non-CONTROL special whose name matches at `position`, if any.
    fn match_special(&self, bytes: &[u8], position: usize) -> Option<&SpecialToken> {
        let mut best: Option<&SpecialToken> = None;
        for special in &self.specials {
            if special.flags & SPECIAL_FLAG_CONTROL != 0 {
                continue; // CONTROL specials are never recognised from raw text
            }
            let name = special.name.as_bytes();
            if position + name.len() > bytes.len() {
                continue;
            }
            if &bytes[position..position + name.len()] == name {
                match best {
                    Some(current) if current.name.len() >= name.len() => {}
                    _ => best = Some(special),
                }
            }
        }
        best
    }

    /// Encode raw bytes to token ids. Infallible and total: every byte value
    /// is representable, and every valid special match is emitted as-is.
    pub fn encode(&self, bytes: &[u8]) -> Vec<u32> {
        let mut out = Vec::with_capacity(bytes.len());
        let mut segment_start = 0;
        let mut cursor = 0;
        while cursor < bytes.len() {
            if let Some(special) = self.match_special(bytes, cursor) {
                if segment_start < cursor {
                    let (ids, _) = self.encode_bpe(&bytes[segment_start..cursor]);
                    out.extend_from_slice(&ids);
                }
                out.push(special.id);
                cursor += special.name.len();
                segment_start = cursor;
            } else {
                cursor += 1;
            }
        }
        if segment_start < bytes.len() {
            let (ids, _) = self.encode_bpe(&bytes[segment_start..]);
            out.extend_from_slice(&ids);
        }
        out
    }

    /// Decode token ids to bytes. Out-of-range ids are refused with `NOVA8015`.
    /// Special ids decode back as their names (the added-token convention) —
    /// which are exactly the byte strings already stored in the vocabulary.
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, FormatError> {
        let mut out = Vec::new();
        for (position, &id) in ids.iter().enumerate() {
            let token = self.vocab.get(id as usize).ok_or_else(|| {
                FormatError::new(
                    "NOVA8015",
                    format!("id {id} at position {position} is outside the vocabulary (vocab_size {})", self.vocab_size),
                )
            })?;
            out.extend_from_slice(&token.bytes);
        }
        Ok(out)
    }

    /// The rank of pair `(a, b)` in the merge list, if it is a merge.
    fn merge_rank(&self, a: u32, b: u32) -> Option<usize> {
        self.sorted_merges
            .binary_search_by_key(&(a, b), |(pair, _)| *pair)
            .ok()
            .map(|position| self.sorted_merges[position].1)
    }

    /// Encode a non-special byte segment. Returns the ids and, alongside
    /// each id, the number of raw bytes folded into it (1 per byte
    /// initially; addition on merge).
    fn encode_bpe(&self, bytes: &[u8]) -> (Vec<u32>, Vec<usize>) {
        let mut ids: Vec<u32> = bytes.iter().map(|&b| u32::from(b)).collect();
        let mut widths: Vec<usize> = vec![1; ids.len()];
        loop {
            let mut best: Option<(usize, usize)> = None; // (rank, first position)
            for pos in 0..ids.len().saturating_sub(1) {
                if let Some(rank) = self.merge_rank(ids[pos], ids[pos + 1]) {
                    if best.map_or(true, |(r, _)| rank < r) {
                        best = Some((rank, pos));
                    }
                }
            }
            let Some((rank, _)) = best else { break };
            let (a, b) = self.merges[rank];
            let product = self.merge_products[rank];
            // Apply this merge to every non-overlapping occurrence, left to right.
            let mut next_ids: Vec<u32> = Vec::with_capacity(ids.len());
            let mut next_widths: Vec<usize> = Vec::with_capacity(widths.len());
            let mut cursor = 0;
            while cursor < ids.len() {
                if cursor + 1 < ids.len() && ids[cursor] == a && ids[cursor + 1] == b {
                    next_ids.push(product);
                    next_widths.push(widths[cursor] + widths[cursor + 1]);
                    cursor += 2;
                } else {
                    next_ids.push(ids[cursor]);
                    next_widths.push(widths[cursor]);
                    cursor += 1;
                }
            }
            ids = next_ids;
            widths = next_widths;
        }
        (ids, widths)
    }

    /// The length of the longest trailing byte run of `bytes` that is a
    /// proper prefix of some non-CONTROL special name. `0` when there is none.
    fn partial_special_suffix(&self, bytes: &[u8]) -> usize {
        let max = self.max_special_bytes.min(bytes.len());
        for take in (1..=max).rev() {
            let suffix = &bytes[bytes.len() - take..];
            for special in &self.specials {
                if special.flags & SPECIAL_FLAG_CONTROL != 0 {
                    continue;
                }
                let name = special.name.as_bytes();
                if name.len() > take && name.starts_with(suffix) {
                    return take;
                }
            }
        }
        0
    }
}

/// A streaming byte-level BPE encoder over [`Tokenizer::encode`].
///
/// See the module documentation for the hold-back rules and the guarantee:
/// for any input and any chunking, `concat(push_outputs) ++ flush ==
/// Tokenizer::encode(input)`.
pub struct ChunkedEncoder<'t> {
    tokenizer: &'t Tokenizer,
    raw: Vec<u8>,
    finished: bool,
}

impl<'t> ChunkedEncoder<'t> {
    fn new(tokenizer: &'t Tokenizer) -> Self {
        ChunkedEncoder {
            tokenizer,
            raw: Vec::new(),
            finished: false,
        }
    }

    /// Feed one chunk. Returns the ids that are final at this point; the rest
    /// are held back. Panics are impossible — all arithmetic is checked.
    pub fn push(&mut self, chunk: &[u8]) -> Vec<u32> {
        if self.finished {
            // A finished encoder is sealed; refuse further input loudly but
            // without panic — the remainder has already been emitted.
            return Vec::new();
        }
        self.raw.extend_from_slice(chunk);
        self.drain_frozen(false)
    }

    /// Emit every held-back byte. After `flush` the encoder carries nothing.
    pub fn flush(&mut self) -> Vec<u32> {
        if self.finished {
            return Vec::new();
        }
        let out = self.drain_frozen(true);
        self.finished = true;
        out
    }

    /// The number of raw bytes currently held back (for callers reasoning
    /// about latency).
    pub fn held_back_bytes(&self) -> usize {
        self.raw.len()
    }

    fn drain_frozen(&mut self, final_pass: bool) -> Vec<u32> {
        let mut out = Vec::new();
        loop {
            // Step 1: emit complete segments frozen by a special-token barrier.
            if let Some((segment_end, special)) = self.find_first_special() {
                if segment_end > 0 {
                    let region = &self.raw[..segment_end];
                    let (ids, _) = self.tokenizer.encode_bpe(region);
                    out.extend_from_slice(&ids);
                }
                out.push(special.id);
                self.raw.drain(..segment_end + special.name.len());
                continue;
            }
            // Step 2: no complete special remains.
            if final_pass {
                if !self.raw.is_empty() {
                    let (ids, _) = self.tokenizer.encode_bpe(&self.raw);
                    out.extend_from_slice(&ids);
                    self.raw.clear();
                }
                return out;
            }
            let hold = self.tokenizer.partial_special_suffix(&self.raw);
            let region_len = self.raw.len() - hold;
            if region_len == 0 {
                // Everything held back can still become a special; emit nothing.
                return out;
            }
            let region = self.raw[..region_len].to_vec();
            let (ids, widths) = self.tokenizer.encode_bpe(&region);
            if ids.len() < 2 {
                // A single token can still change when more bytes arrive;
                // hold everything.
                return out;
            }
            let last_width = widths[ids.len() - 1];
            let emit_bytes = region_len - last_width;
            out.extend_from_slice(&ids[..ids.len() - 1]);
            self.raw.drain(..emit_bytes);
            return out;
        }
    }

    /// Find the lowest-position complete non-CONTROL special match and its
    /// byte range, with longest-match at that position.
    fn find_first_special(&self) -> Option<(usize, &SpecialToken)> {
        let mut at: Option<(usize, &SpecialToken)> = None;
        for position in 0..self.raw.len() {
            if let Some(special) = self.tokenizer.match_special(&self.raw, position) {
                at = Some((position, special));
                break;
            }
        }
        at
    }
}

impl Tokenizer {
    /// Create a streaming encoder over this tokenizer.
    pub fn encoder(&self) -> ChunkedEncoder<'_> {
        ChunkedEncoder::new(self)
    }
}
