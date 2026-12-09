//! Tokenizer suites: byte-level BPE behaviour, the streaming contract, and
//! the refusal paths. Containers are built from the synthetic fixtures into
//! memory images — nothing is committed.

mod common;

use common::{reseal_section, section_payload_range};
use nova_models::fixture::{
    build_synthetic_tokenizer, TINY_SEED, SPECIAL_UNK_ID, SPECIAL_EOS_ID, TOKENIZER_VOCAB_SIZE, MERGE_COUNT,
};
use nova_models::{SpecialRecognition, Tokenizer, TokenizerInventory};
use nova_models::NvtReaderConfig;

fn fixture_tokenizer() -> Tokenizer {
    let bytes = build_synthetic_tokenizer(TINY_SEED);
    let inventory = TokenizerInventory::from_bytes(&bytes, &NvtReaderConfig::default())
        .expect("fixture tokenizer validates");
    Tokenizer::from_inventory(inventory).expect("fixture tokenizer constructs")
}

/// The fixture image with both specials' CONTROL bits cleared:
/// `<unk>` 0x5 → 0x1 (ADDED), `<eos>` 0x4 → 0x0 (none). Both become ordinary
/// literal-recognised specials — the only way the literal path is reachable
/// from the fixture, whose own specials are CONTROL-reserved.
fn literal_specials_image() -> Vec<u8> {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    let (offset, _size) = section_payload_range(&bytes, "SPECIAL");
    // First entry: name len u32 | name | id u32 | flags u32
    let unk_flags = offset + 4 + 5 + 4; // "<unk>" is 5 bytes, then id u32
    bytes[unk_flags..unk_flags + 4].copy_from_slice(&0x1u32.to_le_bytes());
    let eos_start = unk_flags + 4;
    let eos_name_len = u32::from_le_bytes(bytes[eos_start..eos_start + 4].try_into().unwrap()) as usize;
    let eos_flags = eos_start + 4 + eos_name_len + 4;
    bytes[eos_flags..eos_flags + 4].copy_from_slice(&0x0u32.to_le_bytes());
    reseal_section(&mut bytes, "SPECIAL");
    bytes
}

fn literal_specials_tokenizer() -> Tokenizer {
    let bytes = literal_specials_image();
    let inventory = TokenizerInventory::from_bytes(&bytes, &NvtReaderConfig::default())
        .expect("edited tokenizer validates");
    Tokenizer::from_inventory(inventory).expect("edited tokenizer constructs")
}

/// Split a byte slice at every offset and return the pairs `(prefix, rest)`.
fn all_splits(bytes: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)> {
    (0..=bytes.len())
        .map(|i| (bytes[..i].to_vec(), bytes[i..].to_vec()))
        .collect()
}

#[test]
fn special_recognition_policy_is_recorded_as_literal() {
    let tokenizer = fixture_tokenizer();
    assert_eq!(tokenizer.special_recognition(), SpecialRecognition::Literal);
    assert_eq!(SpecialRecognition::default(), SpecialRecognition::Literal);
}

// ---------- the required named tests ----------

#[test]
fn encode_decode_are_inverse_over_random_bytes() {
    let mut rng = Splitmix64::new(TINY_SEED);
    let tokenizer = fixture_tokenizer();
    for case in 0..512 {
        let len = (rng.next_u64() % 192) as usize;
        let input: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        let ids = tokenizer.encode(&input);
        let decoded = tokenizer.decode(&ids).expect("ids are always decodable");
        assert_eq!(decoded, input, "case {case}: decode(encode(b)) must be b");
    }
    // A large single case.
    let input: Vec<u8> = (0..8192).map(|_| rng.next_u64() as u8).collect();
    let ids = tokenizer.encode(&input);
    assert_eq!(tokenizer.decode(&ids).expect("ids decode"), input);
}

#[test]
fn invalid_utf8_sequences_roundtrip_exactly() {
    let tokenizer = fixture_tokenizer();
    let samples: Vec<&[u8]> = vec![
        b"\x80",
        b"\xc0\xaf",
        b"\xff\xfe",
        b"\xf0\x28\x8c\x28",
        b"\xed\xa0\x80",
        b"\xed\x9f\xbf",
        b"\xc2",
        b"\xe2\x82",
        b"\xf8\x88\x80\x80\x80",
        b"\xc3\x28",
        b"\xa0\xa1",
        b"\xed\xa0\x80\xed\xbf\xbf",
    ];
    for sample in &samples {
        let ids = tokenizer.encode(sample);
        let decoded = tokenizer.decode(&ids).expect("invalid utf-8 round-trips");
        assert_eq!(decoded, *sample, "sample {sample:?} must round-trip byte-exactly");
    }
    // And over random windows of every sample.
    let mut rng = Splitmix64::new(0xA5A5);
    for sample in &samples {
        for _ in 0..32 {
            let start = (rng.next_u64() as usize) % (sample.len() + 1);
            let end = start + (rng.next_u64() as usize) % (sample.len() + 1 - start);
            let window = &sample[start..end];
            let ids = tokenizer.encode(window);
            assert_eq!(tokenizer.decode(&ids).expect("window decodes"), window);
        }
    }
}

#[test]
fn special_tokens_are_recognized_literally_and_never_split() {
    let tokenizer = literal_specials_tokenizer();

    // Whole special alone.
    assert_eq!(tokenizer.encode(b"<unk>"), vec![SPECIAL_UNK_ID]);
    assert_eq!(tokenizer.encode(b"<eos>"), vec![SPECIAL_EOS_ID]);
    // Embedded in ordinary bytes — never split, never merged into neighbours.
    assert_eq!(tokenizer.encode(b"a<eos>b"), vec![b'a' as u32, SPECIAL_EOS_ID, b'b' as u32]);
    assert_eq!(tokenizer.encode(b"<unk><eos>"), vec![SPECIAL_UNK_ID, SPECIAL_EOS_ID]);
    // Touching invalid UTF-8 on both sides.
    assert_eq!(
        tokenizer.encode(b"\xff<eos>\xfe"),
        vec![0xff, SPECIAL_EOS_ID, 0xfe]
    );
    // Adjacent special-like text that is NOT a special stays ordinary bytes.
    assert_eq!(
        tokenizer.encode(b"<eo>"),
        vec![60, 101, 111, 62]
    );
    // Longest match wins: "<" alone cannot be a special, "<eos>" can and is.
    assert_eq!(tokenizer.encode(b"<<eos>>"), vec![60, SPECIAL_EOS_ID, 62]);
    // Decode of a special id emits exactly the special's name bytes.
    assert_eq!(tokenizer.decode(&[SPECIAL_EOS_ID]).expect("special decodes"), b"<eos>");
    assert_eq!(tokenizer.decode(&[SPECIAL_UNK_ID]).expect("special decodes"), b"<unk>");
}

#[test]
fn control_specials_are_never_produced_from_raw_text() {
    let tokenizer = fixture_tokenizer(); // both fixture specials are CONTROL
    for input in [
        b"<unk>".as_slice(),
        b"<eos>".as_slice(),
        b"a<unk>b".as_slice(),
        b"<unk><eos>".as_slice(),
        b"\xff<eos>\xfe".as_slice(),
    ] {
        let ids = tokenizer.encode(input);
        assert!(
            !ids.contains(&SPECIAL_UNK_ID),
            "CONTROL special <unk> was produced from raw text: {input:?} -> {ids:?}"
        );
        assert!(
            !ids.contains(&SPECIAL_EOS_ID),
            "CONTROL special <eos> was produced from raw text: {input:?} -> {ids:?}"
        );
        // The same bytes round-trip losslessly as ordinary BPE bytes.
        assert_eq!(tokenizer.decode(&ids).expect("CONTROL input decodes"), input);
    }
    // Even through the streaming encoder, CONTROL ids never appear.
    let mut streaming = tokenizer.encoder();
    let chunks: Vec<&[u8]> = vec![b"<", b"eos", b">"];
    let mut ids = Vec::new();
    for chunk in chunks {
        ids.extend(streaming.push(chunk));
    }
    ids.extend(streaming.flush());
    assert_eq!(ids, tokenizer.encode(b"<eos>"));
    assert!(!ids.contains(&SPECIAL_EOS_ID));
}

#[test]
fn merges_apply_in_rank_order_deterministically() {
    let tokenizer = fixture_tokenizer();
    let inventory_merges = tokenizer.merges().to_vec();
    assert_eq!(inventory_merges.len(), MERGE_COUNT as usize);

    // Each merge's product appears iff its pair appears.
    for (rank, (a, b)) in inventory_merges.iter().enumerate() {
        let va = tokenizer.decode(&[*a]).expect("a is valid");
        let vb = tokenizer.decode(&[*b]).expect("b is valid");
        let input: Vec<u8> = [va.as_slice(), vb.as_slice()].concat();
        let ids = tokenizer.encode(&input);
        assert_eq!(
            ids,
            vec![256 + rank as u32],
            "merge at rank {rank} ({a}, {b}) must produce id {}",
            256 + rank
        );
    }

    // Rank order beats positional order: in [58, 154, 223] the pair
    // (154, 223) has rank 0 and the pair (58, 154) has rank 3; rank 0 wins
    // even though it starts later. The naive left-to-right result [259, 223]
    // is wrong; the ranked result is [58, 256].
    assert_eq!(tokenizer.encode(&[58, 154, 223]), vec![58, 256]);
    // And the (58, 154) merge applies on the *next* round after rank 0:
    // [58, 154, 154, 223] -> rank 0 merges the last pair -> [58, 154, 256] -> rank 3 -> [259, 256].
    assert_eq!(tokenizer.encode(&[58, 154, 154, 223]), vec![259, 256]);
    // Multi-round application in one input: [178, 228, 164, 16] -> rank 1 then rank 2 -> [257, 258].
    assert_eq!(tokenizer.encode(&[178, 228, 164, 16]), vec![257, 258]);

    // Re-encoding the same input is bit-for-bit identical.
    let sample: Vec<u8> = (0..=255u8).collect();
    assert_eq!(tokenizer.encode(&sample), tokenizer.encode(&sample));
}

#[test]
fn streaming_matches_one_shot_for_every_chunk_boundary() {
    for tokenizer in [fixture_tokenizer(), literal_specials_tokenizer()] {
        let samples: Vec<&[u8]> = vec![
            b"",
            b"a",
            b"ab",
            b"hello world",
            b"\xff\xfe\xfa",
            b"\xc0\xaf\xed\xa0\x80",
            b"<eos>",
            b"a<eos>b",
            b"<unk>text<eos>tail",
            b"\xff<eos>\xfe",
            b"xx<eos>yy<unk>zz",
        ];
        for sample in samples {
            let expected = tokenizer.encode(sample);
            for (prefix, rest) in all_splits(sample) {
                let mut streaming = tokenizer.encoder();
                let mut ids = streaming.push(&prefix);
                ids.extend(streaming.push(&rest));
                ids.extend(streaming.flush());
                assert_eq!(
                    ids, expected,
                    "sample {sample:?} split at {} diverges: {ids:?} != {expected:?}",
                    prefix.len()
                );
            }
        }
    }
}

#[test]
fn streaming_flush_emits_the_remainder() {
    let tokenizer = literal_specials_tokenizer();

    // Flush on an untouched encoder emits nothing.
    let mut streaming = tokenizer.encoder();
    assert_eq!(streaming.flush(), Vec::<u32>::new());

    // Pushing nothing and flushing emits nothing.
    let mut streaming = tokenizer.encoder();
    assert_eq!(streaming.push(b""), Vec::<u32>::new());
    assert_eq!(streaming.flush(), Vec::<u32>::new());

    // Push may hold back a trailing partial special; flush releases it.
    let mut streaming = tokenizer.encoder();
    let first = streaming.push(b"ab<eo");
    let rest = streaming.flush();
    let mut concatenated = first;
    concatenated.extend(rest);
    assert_eq!(concatenated, tokenizer.encode(b"ab<eo"));

    // flush is idempotent: a second flush emits nothing.
    let mut streaming = tokenizer.encoder();
    let held = streaming.push(b"hello");
    let first_flush = streaming.flush();
    let second_flush = streaming.flush();
    assert_eq!(second_flush, Vec::<u32>::new());

    // The two pieces equal the one-shot encoding of the whole input.
    let mut concatenated = held;
    concatenated.extend(first_flush);
    assert_eq!(concatenated, tokenizer.encode(b"hello"));

    // Sanity: pushes reconstruct the one-shot encoding across arbitrary splits.
    let mut streaming = tokenizer.encoder();
    let a = streaming.push(b"hel");
    let b = streaming.push(b"lo");
    let c = streaming.flush();
    let mut concatenated = a;
    concatenated.extend(b);
    concatenated.extend(c);
    assert_eq!(concatenated, tokenizer.encode(b"hello"));
}

#[test]
fn unknown_id_on_decode_refuses_with_nova8015() {
    let tokenizer = fixture_tokenizer();
    for bad in [TOKENIZER_VOCAB_SIZE, TOKENIZER_VOCAB_SIZE + 1, u32::MAX] {
        match tokenizer.decode(&[bad]) {
            Ok(_) => panic!("id {bad} was accepted"),
            Err(error) => {
                assert_eq!(error.code, "NOVA8015");
            }
        }
    }
    // A valid id adjacent to the boundary still works.
    assert_eq!(
        tokenizer.decode(&[TOKENIZER_VOCAB_SIZE - 1]).expect("last id decodes"),
        b"<eos>"
    );
}

#[test]
fn unknown_normaliser_profile_refuses_with_nova8015() {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    let (offset, _) = section_payload_range(&bytes, "NORMALISER");
    bytes[offset..offset + 2].copy_from_slice(&2u16.to_le_bytes()); // profile = 2
    reseal_section(&mut bytes, "NORMALISER");
    let inventory = TokenizerInventory::from_bytes(&bytes, &NvtReaderConfig::default())
        .expect("the container itself remains structurally valid");
    match Tokenizer::from_inventory(inventory) {
        Ok(_) => panic!("an unknown normaliser profile was accepted"),
        Err(error) => assert_eq!(error.code, "NOVA8015"),
    }
}

#[test]
fn unknown_pretokenizer_rule_set_refuses_with_nova8015() {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    let (offset, _) = section_payload_range(&bytes, "NORMALISER");
    bytes[offset + 3..offset + 5].copy_from_slice(&0u16.to_le_bytes()); // pretok = 0 (out of our supported set)
    reseal_section(&mut bytes, "NORMALISER");
    let inventory = TokenizerInventory::from_bytes(&bytes, &NvtReaderConfig::default())
        .expect("the container itself remains structurally valid");
    match Tokenizer::from_inventory(inventory) {
        Ok(_) => panic!("an unknown pre-tokeniser rule set was accepted"),
        Err(error) => assert_eq!(error.code, "NOVA8015"),
    }
}

#[test]
fn case_fold_true_refuses_with_nova8015() {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    let (offset, _) = section_payload_range(&bytes, "NORMALISER");
    bytes[offset + 2] = 1; // case_fold = true
    reseal_section(&mut bytes, "NORMALISER");
    let inventory = TokenizerInventory::from_bytes(&bytes, &NvtReaderConfig::default())
        .expect("the container itself remains structurally valid");
    match Tokenizer::from_inventory(inventory) {
        Ok(_) => panic!("case_fold = true was accepted"),
        Err(error) => assert_eq!(error.code, "NOVA8015"),
    }
}

#[test]
fn encode_is_deterministic_across_runs() {
    let a = fixture_tokenizer();
    let b = fixture_tokenizer();
    let sample: Vec<u8> = (0..=255u8).cycle().take(4096).collect();
    let first = a.encode(&sample);
    for _ in 0..32 {
        assert_eq!(a.encode(&sample), first);
        assert_eq!(b.encode(&sample), first);
    }
    // And through the streaming path feeding one byte at a time.
    let mut streaming = a.encoder();
    let mut ids = Vec::new();
    for byte in &sample {
        ids.extend(streaming.push(&[*byte]));
    }
    ids.extend(streaming.flush());
    assert_eq!(ids, first);
}

#[test]
fn special_split_at_every_offset_holds_back_correctly() {
    let tokenizer = literal_specials_tokenizer();
    let sample = b"xx<eos>yy";
    let expected = tokenizer.encode(sample);
    for (prefix, rest) in all_splits(sample) {
        let mut streaming = tokenizer.encoder();
        let mut ids = streaming.push(&prefix);
        ids.extend(streaming.push(&rest));
        ids.extend(streaming.flush());
        assert_eq!(ids, expected, "split at {} lost the special", prefix.len());
    }
    // Feeding the special byte by byte never produces a special id until the last byte lands.
    let mut streaming = tokenizer.encoder();
    let mut ids = Vec::new();
    for byte in b"<eos>" {
        let out = streaming.push(&[*byte]);
        assert!(!out.contains(&SPECIAL_EOS_ID) || byte == &b'>');
        ids.extend(out);
    }
    ids.extend(streaming.flush());
    assert_eq!(ids, vec![SPECIAL_EOS_ID]);

    // Same, surrounding ordinary bytes.
    let mut streaming = tokenizer.encoder();
    let mut ids = Vec::new();
    for byte in b"a<eos>b" {
        ids.extend(streaming.push(&[*byte]));
    }
    ids.extend(streaming.flush());
    assert_eq!(ids, tokenizer.encode(b"a<eos>b"));
}

// ---------- fixed reference vectors ----------
//
// Invented for this suite from the synthetic fixture (seed 20260813) and
// verified by running the implementation. They pin the exact ids so any
// future drift in the algorithm fails loudly. Both directions are covered.

#[test]
fn fixed_encode_vectors() {
    let tokenizer = fixture_tokenizer();
    let cases: Vec<(&[u8], Vec<u32>)> = vec![
        (b"", vec![]),
        (b"a", vec![97]),
        (&[154, 223], vec![256]),
        (&[58, 154], vec![259]),
        (&[178, 228], vec![257]),
        (&[164, 16], vec![258]),
        (&[58, 154, 223], vec![58, 256]),
        (&[154, 223, 178, 228], vec![256, 257]),
        (&[178, 228, 164, 16], vec![257, 258]),
        (&[154], vec![154]),
        (&[255, 254], vec![255, 254]),
        (&[0, 164, 16], vec![0, 258]),
        (b"\xc0\xaf", vec![192, 175]),
        (b"\xed\xa0\x80", vec![237, 160, 128]),
        (b"<unk>", vec![60, 117, 110, 107, 62]),
        (b"<eos>", vec![60, 101, 111, 115, 62]),
        (&[58, 154, 223, 178, 228, 164, 16], vec![58, 256, 257, 258]),
        (&[164, 16, 16], vec![258, 16]),
        (&[58, 154, 154, 223], vec![259, 256]),
        (&[10, 154, 223, 10], vec![10, 256, 10]),
        (&[58, 154, 223, 154, 223], vec![58, 256, 256]),
        (b"\x00\x01\x02", vec![0, 1, 2]),
    ];
    for (input, expected) in cases {
        assert_eq!(tokenizer.encode(input), expected, "encode({input:?})");
    }
}

#[test]
fn fixed_decode_vectors() {
    let tokenizer = fixture_tokenizer();
    let cases: Vec<(Vec<u32>, Vec<u8>)> = vec![
        (vec![], vec![]),
        (vec![0], vec![0]),
        (vec![97], b"a".to_vec()),
        (vec![256], vec![154, 223]),
        (vec![259], vec![58, 154]),
        (vec![257], vec![178, 228]),
        (vec![258], vec![164, 16]),
        (vec![104, 101, 108, 108, 111], b"hello".to_vec()),
        (vec![255], vec![255]),
        (vec![261], b"<eos>".to_vec()),
        (vec![260], b"<unk>".to_vec()),
        (vec![58, 154, 154, 223], vec![58, 154, 154, 223]),
        (vec![256, 257, 258, 259], vec![154, 223, 178, 228, 164, 16, 58, 154]),
        (vec![60, 101, 111, 115, 62], b"<eos>".to_vec()),
    ];
    for (ids, expected) in cases {
        assert_eq!(tokenizer.decode(&ids).expect("decodes"), expected, "decode({ids:?})");
    }
    // Encode then decode of the fixed encode inputs — byte-exact.
    let roundtrip: Vec<&[u8]> = vec![
        b"a",
        &[154, 223],
        &[58, 154, 223],
        b"\xc0\xaf",
        b"<unk>",
    ];
    for input in roundtrip {
        assert_eq!(tokenizer.decode(&tokenizer.encode(input)).unwrap(), input);
    }
}

// ---------- local deterministic RNG for the random suites ----------

struct Splitmix64(u64);

impl Splitmix64 {
    fn new(seed: u64) -> Self {
        Splitmix64(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}
