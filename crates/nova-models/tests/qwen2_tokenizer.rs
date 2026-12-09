//! Tests for the native Qwen2 tokenizer (`qwen2_tokenizer`).
//!
//! * The NFC implementation is verified against 19,553 vectors generated
//!   locally from Python's `unicodedata` (`tests/nfc_vectors.txt`).
//! * The BPE machinery is verified against a synthetic mini `tokenizer.json`
//!   built in this file (never committed as a fixture, built in memory).
//! * The real `NOVA-1/tokenizer.json` is exercised only when the file is
//!   present (it is gitignored and never leaves this host); otherwise those
//!   cases print a note and pass — they are never silently skipped.

use nova_models::qwen2_tokenizer::{nfc, pretoken_spans, Qwen2Tokenizer, QWEN2_PRETOKENIZER_PATTERN};

fn byte_to_char_test(byte: u32) -> char {
    let printable = (0x21..=0x7E).contains(&byte) || (0xA1..=0xAC).contains(&byte) || (0xAE..=0xFF).contains(&byte);
    if printable {
        char::from_u32(byte).expect("latin-1")
    } else {
        // GPT-2 style: non-printables map to 0x100 + n (n = index among non-printables).
        let mut next = 0x100u32;
        for candidate in 0..256u32 {
            let is_printable = (0x21..=0x7E).contains(&candidate)
                || (0xA1..=0xAC).contains(&candidate)
                || (0xAE..=0xFF).contains(&candidate);
            if !is_printable {
                if candidate == byte {
                    return char::from_u32(next).expect("BMP");
                }
                next += 1;
            }
        }
        unreachable!()
    }
}

fn mini_tokenizer_json() -> String {
    mini_tokenizer_json_with_pattern(QWEN2_PRETOKENIZER_PATTERN)
}

fn mini_tokenizer_json_with_pattern(pattern: &str) -> String {
    let mut vocab = String::new();
    for byte in 0..256u32 {
        let symbol = byte_to_char_test(byte).to_string();
        let escaped = symbol.replace('\\', "\\\\").replace('"', "\\\"");
        vocab.push_str(&format!("\"{}\": {},", escaped, byte));
    }
    vocab.push_str("\"ab\": 256,\"abc\": 257,\"Ġt\": 258,\"Ġte\": 259,\"Ġtes\": 260,\"Ġtest\": 261");
    let json_pattern = pattern.replace('\\', "\\\\");
    format!(
        r#"{{
  "version": "1.0",
  "added_tokens": [
    {{"id": 400, "content": "<|im_start|>", "special": true, "normalized": false}},
    {{"id": 401, "content": "<|im_end|>", "special": true, "normalized": false}},
    {{"id": 402, "content": "<marker>", "special": false, "normalized": false}}
  ],
  "normalizer": {{"type": "NFC"}},
  "pre_tokenizer": {{"type": "Sequence", "pretokenizers": [
    {{"type": "Split", "pattern": {{"Regex": "{pattern}"}}, "behavior": "Isolated", "invert": false}},
    {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}}
  ]}},
  "post_processor": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}},
  "decoder": {{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}},
  "model": {{
    "type": "BPE",
    "dropout": null,
    "unk_token": null,
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": false,
    "byte_fallback": false,
    "ignore_merges": false,
    "vocab": {{{vocab}}},
    "merges": [["a", "b"], ["ab", "c"], ["Ġ", "t"], ["Ġt", "e"], ["Ġte", "s"], ["Ġtes", "t"]]
  }}
}}"#,
        pattern = json_pattern
    )
}

#[test]
fn nfc_matches_the_pinned_vectors() {
    let vectors = NOVA_NFC_VECTORS;
    let mut checked = 0usize;
    for (index, line) in vectors.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let (input, expected) = line.split_once("=>").expect("each vector carries =>");
        let input_bytes: Vec<u8> = input
            .split_whitespace()
            .map(|byte| u8::from_str_radix(byte, 16).expect("hex byte"))
            .collect();
        let expected_bytes: Vec<u8> = expected
            .split_whitespace()
            .map(|byte| u8::from_str_radix(byte, 16).expect("hex byte"))
            .collect();
        let input_text = std::str::from_utf8(&input_bytes).expect("vectors are valid UTF-8");
        let output = nfc(input_text);
        assert_eq!(
            output.as_bytes(),
            expected_bytes.as_slice(),
            "vector {index} diverged: input {input_bytes:02x?}"
        );
        checked += 1;
    }
    assert!(checked > 19_000, "the vectors must actually be exercised, not skipped");
}

#[test]
fn mini_tokenizer_loads_and_validates() {
    let tokenizer = Qwen2Tokenizer::from_json(&mini_tokenizer_json()).expect("the mini tokenizer loads");
    let report = tokenizer.load_report();
    assert_eq!(report.vocab_entries, 256 + 6);
    assert_eq!(report.merge_count, 6);
    assert_eq!(report.added_token_count, 3);
    assert_eq!(report.max_id, 402);
}

#[test]
fn mini_tokenizer_bpe_is_rank_ordered() {
    let tokenizer = Qwen2Tokenizer::from_json(&mini_tokenizer_json()).expect("loads");
    assert_eq!(tokenizer.encode("ab"), vec![256]);
    assert_eq!(tokenizer.encode("abc"), vec![257]);
    // No single rule applies — bytes pass through (a b c, ids 97 98 99).
    assert_eq!(tokenizer.encode("ac"), vec![97, 99]);
}

#[test]
fn mini_tokenizer_specials_are_recognised_literally() {
    let tokenizer = Qwen2Tokenizer::from_json(&mini_tokenizer_json()).expect("loads");
    assert_eq!(tokenizer.encode("<|im_start|>abc"), vec![400, 257]);
    assert_eq!(tokenizer.encode("abc<|im_end|>"), vec![257, 401]);
    assert_eq!(tokenizer.encode("<marker>abc<marker>"), vec![402, 257, 402]);
    // Specials inside other text are recognised too.
    assert_eq!(tokenizer.encode("a <|im_start|> b"), vec![97, 32, 400, 32, 98]);
}

#[test]
fn mini_tokenizer_nfc_is_applied_before_bpe() {
    let tokenizer = Qwen2Tokenizer::from_json(&mini_tokenizer_json()).expect("loads");
    // e + combining acute == é (U+00E9) — both must encode identically.
    let decomposed = tokenizer.encode("e\u{301}");
    let precomposed = tokenizer.encode("é");
    assert_eq!(decomposed, precomposed);
}

#[test]
fn mini_tokenizer_round_trip_is_lossless() {
    let tokenizer = Qwen2Tokenizer::from_json(&mini_tokenizer_json()).expect("loads");
    let corpus = [
        "hello world",
        "a  b",
        "the quick brown fox",
        "<|im_start|>user\nمرحبا<|im_end|>\n",
        "multi\n\nnewlines",
        "digits 0123456789",
        "punctuation !@#$%^&*()-_=+",
        "under_score-and-dash",
        "",
        "space at end ",
        " space at start",
    ];
    for text in corpus {
        let ids = tokenizer.encode(text);
        let decoded = tokenizer.decode(&ids).expect("decode works");
        assert_eq!(decoded, text.as_bytes(), "round trip diverged for {text:?}");
    }
}

#[test]
fn mini_tokenizer_contract_refusals() {
    // Non-NFC normalizer.
    let bad_normalizer = mini_tokenizer_json().replace("\"type\": \"NFC\"", "\"type\": \"NFD\"");
    assert!(Qwen2Tokenizer::from_json(&bad_normalizer).is_err());
    // A different pre-tokenizer pattern.
    let bad_pattern = mini_tokenizer_json_with_pattern("\\p{L}+");
    assert!(Qwen2Tokenizer::from_json(&bad_pattern).is_err());
    // A merge whose product is missing.
    let bad_merge_product = mini_tokenizer_json().replace("[\"a\", \"b\"]", "[\"a\", \"zz\"]");
    assert!(Qwen2Tokenizer::from_json(&bad_merge_product).is_err());
    // A merge whose left symbol is unknown.
    let bad_merge_left = mini_tokenizer_json().replace("[\"a\", \"b\"]", "[\"zzz\", \"b\"]");
    assert!(Qwen2Tokenizer::from_json(&bad_merge_left).is_err());
    // A missing byte-level symbol.
    let vocab_removed = mini_tokenizer_json().replacen("\"!\": 33,", "", 1); // '!' disappears from the vocab
    assert!(Qwen2Tokenizer::from_json(&vocab_removed).is_err());
}

#[test]
fn pretoken_spans_cover_the_input() {
    // The matcher is total; every position consumes ≥ 1 byte; the spans tile the text.
    let texts = [
        "Hello, world!",
        "the  quick\n\nbrown\tfox  ",
        "مرحبا بالعالم",
        "a-b_c=1+1/2",
        "'s 't 're 've 'm 'll 'd",
        "trailing spaces   ",
        " mixed  Arabic\nEnglish  text",
        "\t\n \r\n",
        "emoji 🎉 test",
    ];
    for text in texts {
        let spans = std::panic::catch_unwind(|| pretoken_spans(text))
            .unwrap_or_else(|_| panic!("matcher panicked on {text:?}"));
        let mut cursor = 0usize;
        for (start, end) in &spans {
            assert_eq!(*start, cursor, "span gap in {text:?}");
            assert!(*end > *start);
            cursor = *end;
        }
        assert_eq!(cursor, text.len(), "spans do not cover {text:?}");
    }
}

#[test]
fn the_real_tokenizer_json_loads_and_round_trips() {
    const REAL_PATH: &str = "NOVA-1/tokenizer.json";
    if !std::path::Path::new(REAL_PATH).exists() {
        eprintln!("note: NOVA-1/tokenizer.json absent on this host — real-file tokenizer checks are NOT run here");
        return;
    }
    let tokenizer = Qwen2Tokenizer::load(REAL_PATH).expect("the real tokenizer.json loads");
    let report = tokenizer.load_report();
    assert_eq!(report.vocab_entries, 151_643);
    assert_eq!(report.merge_count, 151_387);
    assert_eq!(report.added_token_count, 22);
    assert_eq!(report.max_id, 151_664);
    // ids 151665..151935 are embedding-only slots — none are produced or decoded.
    let reserved = report.reserved_ids;
    assert!(reserved >= 271);

    let corpus = [
        "Hello world",
        "The quick brown fox jumps over the lazy dog.",
        "مرحبا بالعالم",
        "النص العربي مكتوب بالكامل بدون تشكيل",
        "a mixed النص الإنجليزي sentence",
        "multi\n\nnewlines\tand\ttabs",
        "digits 0123456789",
        "symbols !@#$%^&*()-_=+[]{}|;:'\",.<>/?`~",
        "emoji 🎉 test",
        "trailing spaces   ",
        " leading spaces",
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nمرحبا<|im_end|>\n<|im_start|>assistant\n",
        "\u{0644}\u{0627}\u{0631}\u{0621}\u{003A}combining marks here\u{0654}\u{0655}",
    ];
    for text in corpus {
        let first = tokenizer.encode(text);
        let second = tokenizer.encode(text);
        assert_eq!(first, second, "encoding is not deterministic for {text:?}");
        for &id in &first {
            assert!(id as usize <= 151_664, "produced an embedding-only id {id} for {text:?}");
        }
        let decoded = tokenizer.decode(&first).expect("decode works");
        assert_eq!(decoded.as_slice(), text.as_bytes(), "round trip diverged for {text:?}");
    }

    // Added tokens are recognised from raw text, not normalised or BPE'd.
    let chat_prefix = tokenizer.encode("<|im_start|>system\n");
    assert_eq!(chat_prefix[0], 151_644, "<|im_start|> must map to its literal id");
    let ids = tokenizer.encode("<|im_end|>");
    assert_eq!(ids, vec![151_645]);
}

#[test]
fn embedding_only_ids_decode_to_nothing() {
    const REAL_PATH: &str = "NOVA-1/tokenizer.json";
    if !std::path::Path::new(REAL_PATH).exists() {
        eprintln!("note: NOVA-1/tokenizer.json absent on this host — refusal checks are NOT run here");
        return;
    }
    let tokenizer = Qwen2Tokenizer::load(REAL_PATH).expect("loads");
    let error = tokenizer.decode(&[151_700]).unwrap_err();
    assert_eq!(error.code, "NOVA8015");
}

const NOVA_NFC_VECTORS: &str = include_str!("nfc_vectors.txt");
