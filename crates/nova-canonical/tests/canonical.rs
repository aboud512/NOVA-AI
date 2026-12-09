//! Conformance tests for the canonical JSON representation.
//!
//! These tests pin the canonical rules of ADR-0024: totality, determinism and
//! losslessness, plus the specific choices this crate makes — key order,
//! escaping, number form, duplicate-key handling and the absence of any
//! non-deterministic input.

use nova_canonical::{
    parse, parse_with_limits, to_canonical_string, to_string_with, Format, ParseErrorKind,
    ParseLimits, Value,
};

fn obj(entries: Vec<(&str, Value)>) -> Value {
    Value::object(
        entries
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v)),
    )
}

#[test]
fn object_key_order_is_canonicalized() {
    // Keys are written in ascending byte order of their UTF-8 encoding, not
    // in the order they were inserted.
    let value = obj(vec![
        ("zebra", Value::Int(1)),
        ("alpha", Value::Int(2)),
        ("Middle", Value::Int(3)),
        ("_under", Value::Int(4)),
    ]);
    let rendered = to_canonical_string(&value);
    assert_eq!(
        rendered,
        "{\"Middle\":3,\"_under\":4,\"alpha\":2,\"zebra\":1}"
    );

    // The same members in a different insertion order render identically.
    let reordered = obj(vec![
        ("alpha", Value::Int(2)),
        ("zebra", Value::Int(1)),
        ("_under", Value::Int(4)),
        ("Middle", Value::Int(3)),
    ]);
    assert_eq!(to_canonical_string(&reordered), rendered);

    // Byte order, not a locale-aware or case-insensitive order: uppercase
    // sorts before lowercase, and '_' (0x5f) sorts before lowercase letters.
    let mut keys: Vec<&str> = value
        .as_object_keys()
        .into_iter()
        .map(|k| Box::leak(k.into_boxed_str()) as &str)
        .collect();
    keys.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    assert_eq!(keys, vec!["Middle", "_under", "alpha", "zebra"]);
}

#[test]
fn arrays_keep_order() {
    let value = Value::Array(vec![
        Value::Int(3),
        Value::Int(1),
        Value::Int(2),
        Value::Str("b".into()),
        Value::Array(vec![Value::Int(1), Value::Int(2)]),
    ]);
    assert_eq!(
        to_canonical_string(&value),
        "[3,1,2,\"b\",[1,2]]"
    );

    // An empty array and an empty object are distinct and compact.
    assert_eq!(to_canonical_string(&Value::Array(vec![])), "[]");
    assert_eq!(to_canonical_string(&obj(vec![])), "{}");
}

#[test]
fn strings_escape_deterministically() {
    let value = Value::string("quote:\" backslash:\\ newline:\n tab:\t cr:\r bell:\u{7}");
    let rendered = to_canonical_string(&value);
    assert_eq!(
        rendered,
        "\"quote:\\\" backslash:\\\\ newline:\\n tab:\\t cr:\\r bell:\\u0007\""
    );

    // The same string always renders to the same bytes.
    assert_eq!(rendered, to_canonical_string(&value));

    // Non-ASCII text is written as itself, in UTF-8.
    assert_eq!(
        to_canonical_string(&Value::string("مرحبا \u{1f600}")),
        "\"مرحبا \u{1f600}\""
    );

    // A solidus needs no escaping, and a string round-trips.
    let parsed = parse(r#""a/b""#).expect("valid");
    assert_eq!(parsed, Value::string("a/b"));
    assert_eq!(to_canonical_string(&parsed), r#""a/b""#);
}

#[test]
fn integers_are_stable() {
    assert_eq!(to_canonical_string(&Value::Int(0)), "0");
    assert_eq!(to_canonical_string(&Value::Int(-1)), "-1");
    assert_eq!(to_canonical_string(&Value::Int(42)), "42");
    assert_eq!(
        to_canonical_string(&Value::Int(i64::MAX)),
        "9223372036854775807"
    );
    assert_eq!(
        to_canonical_string(&Value::Int(i64::MIN)),
        "-9223372036854775808"
    );

    // An integer never gains a decimal point or an exponent.
    let rendered = to_canonical_string(&Value::Int(100));
    assert_eq!(rendered, "100");
    assert!(!rendered.contains('.') && !rendered.contains('e'));
}

#[test]
fn floats_use_the_shortest_round_trip_form() {
    // A float is always distinguishable from an integer.
    assert_eq!(to_canonical_string(&Value::Float(100.0)), "100.0");
    assert_ne!(
        to_canonical_string(&Value::Float(100.0)),
        to_canonical_string(&Value::Int(100))
    );

    // The shortest form that parses back to the same value.
    for value in [
        0.1f64,
        0.30000000000000004,
        1e-7,
        1e21,
        -0.0,
        5e-324,
        1.7976931348623157e308,
        2.2250738585072014e-308,
        1.5,
    ] {
        let rendered = to_canonical_string(&Value::Float(value));
        let parsed: f64 = rendered
            .parse()
            .unwrap_or_else(|_| panic!("`{}` must be a number", rendered));
        assert_eq!(
            parsed.to_bits(),
            value.to_bits(),
            "`{}` must round-trip exactly",
            rendered
        );
        // And it must be a float, never an integer.
        assert!(
            rendered.contains('.') || rendered.contains('e') || rendered.contains('E'),
            "`{}` must not look like an integer",
            rendered
        );
    }

    // A value that needs all 17 significant digits keeps all of them.
    assert_eq!(
        to_canonical_string(&Value::Float(0.30000000000000004)),
        "0.30000000000000004"
    );
}

#[test]
fn bool_remains_bool() {
    assert_eq!(to_canonical_string(&Value::Bool(true)), "true");
    assert_eq!(to_canonical_string(&Value::Bool(false)), "false");

    // A boolean never becomes a string or a number.
    assert_ne!(
        to_canonical_string(&Value::Bool(true)),
        to_canonical_string(&Value::string("true"))
    );
    assert_ne!(
        to_canonical_string(&Value::Bool(false)),
        to_canonical_string(&Value::Int(0))
    );

    // Null is distinct from false.
    assert_eq!(to_canonical_string(&Value::Null), "null");
    assert!(Value::Null.is_null());
}

#[test]
fn duplicate_key_handling_is_defined_not_silent() {
    // A duplicate key is an error, not a silent last-wins: the canonical form
    // of an object has exactly one value per key.
    let error = parse(r#"{"a":1,"a":2}"#).expect_err("a duplicate key must be rejected");
    assert_eq!(error.kind(), ParseErrorKind::DuplicateKey);
    assert!(error.offset() > 0);

    // The same key in two different objects is fine.
    let ok = parse(r#"{"a":{"b":1},"c":{"b":2}}"#).expect("valid");
    assert_eq!(ok.get("a").and_then(|v| v.get("b")), Some(&Value::Int(1)));
    assert_eq!(ok.get("c").and_then(|v| v.get("b")), Some(&Value::Int(2)));

    // Building an object in code can detect a duplicate rather than lose one.
    let mut object = nova_canonical::Object::new();
    assert!(object.insert("k", Value::Int(1)).is_none());
    assert_eq!(
        object.insert_unique("k", Value::Int(2)),
        Some(Value::Int(1)),
        "insert_unique must report the previous value"
    );
}

#[test]
fn parse_of_canonical_form_is_semantically_equal() {
    let original = obj(vec![
        ("schema", Value::string("nova.request/1")),
        ("ok", Value::Bool(true)),
        ("count", Value::Int(7)),
        ("ratio", Value::Float(0.25)),
        ("items", Value::Array(vec![Value::Int(1), Value::Int(2)])),
        ("nested", obj(vec![("b", Value::Int(2)), ("a", Value::Int(1))])),
    ]);
    let canonical = to_canonical_string(&original);
    let reparsed = parse(&canonical).expect("the canonical form must parse");
    assert_eq!(reparsed, original, "the canonical form must round-trip");
    assert_eq!(to_canonical_string(&reparsed), canonical);
}

#[test]
fn canonicalizing_twice_is_byte_identical() {
    let value = obj(vec![
        ("b", Value::Int(1)),
        ("a", Value::Array(vec![Value::Float(1.5), Value::string("x")])),
        ("c", Value::Null),
    ]);
    let once = to_canonical_string(&value);
    let twice = to_canonical_string(&parse(&once).expect("valid"));
    assert_eq!(once, twice);

    // Canonicalising a parsed document repeatedly is stable at every step.
    let mut current = once.clone();
    for _ in 0..8 {
        let next = to_canonical_string(&parse(&current).expect("valid"));
        assert_eq!(next, current);
        current = next;
    }
}

#[test]
fn line_endings_are_lf_only_and_there_is_no_bom() {
    let value = obj(vec![
        ("text", Value::string("line one\nline two\r\nline three")),
        ("n", Value::Int(1)),
    ]);

    let canonical = to_canonical_string(&value);
    assert!(!canonical.contains('\r'), "the canonical form must not contain CR");
    assert!(!canonical.starts_with('\u{feff}'), "there must be no BOM");
    assert!(canonical.is_char_boundary(canonical.len()));
    assert!(!canonical.ends_with('\n'), "the canonical form carries no trailing newline");

    // The bytes contain no CR byte at all.
    assert!(!canonical.as_bytes().contains(&0x0d));

    // The indented rendering also uses LF only.
    let pretty = to_string_with(&value, Format::PRETTY);
    assert!(!pretty.contains('\r'));
    assert!(!pretty.starts_with('\u{feff}'));
    assert!(pretty.contains('\n'), "the indented rendering breaks lines");
}

#[test]
fn no_timestamps_or_non_deterministic_fields() {
    // The canonical form is a pure function of the value: rendering the same
    // value repeatedly yields the same bytes, and rendering values that differ
    // only in member order yields the same bytes too.
    let value = obj(vec![
        ("schema", Value::string("nova.capabilities/1")),
        ("generated_at_ms", Value::Int(0)),
    ]);
    let first = to_canonical_string(&value);
    for _ in 0..32 {
        assert_eq!(to_canonical_string(&value), first);
    }

    // The crate's own source must not reach for a clock, a random source or
    // the environment. The check is on the sources themselves, so it holds
    // whatever the tests do. Comment lines are stripped first: the prose
    // asserts the absence of these facilities, and mentioning them in a
    // comment must not be mistaken for using them.
    let sources = [
        include_str!("../src/lib.rs"),
        include_str!("../src/value.rs"),
        include_str!("../src/parse.rs"),
        include_str!("../src/write.rs"),
    ];
    for source in sources {
        let code: String = source
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        for forbidden in [
            "SystemTime",
            "Instant",
            "thread_rng",
            "getrandom",
            "rand::",
            "std::env",
            "random",
        ] {
            assert!(
                !code.contains(forbidden),
                "the canonical form must not depend on `{}`",
                forbidden
            );
        }
    }
}

#[test]
fn malformed_input_does_not_panic() {
    // A spread of malformed inputs; each must be an error, never a panic.
    let malformed = [
        "",
        "{",
        "}",
        "[",
        "]",
        "{\"a\"}",
        "{\"a\":}",
        "{:1}",
        "[1,]",
        "[,1]",
        "{\"a\":1,}",
        "tru",
        "nul",
        "fals",
        "01",
        "-",
        "-.",
        "1.",
        ".5",
        "1e",
        "1e+",
        "\"unterminated",
        "\"bad \\q escape\"",
        "\"\\u12\"",
        "\"\\uZZZZ\"",
        "{\"a\":1} trailing",
        "[1] [2]",
        "\u{feff}{\"a\":1}",
        "{\"a\":1,\"a\":2}",
        "\"\\ud800\"",
        "\"\\udc00\"",
        "\"\\ud800\\u0041\"",
        "nan",
        "Infinity",
        "+1",
        "'single'",
        "{'a':1}",
        "{\"a\":1}/*comment*/",
    ];
    for input in malformed {
        let result = std::panic::catch_unwind(|| parse(input));
        assert!(
            result.is_ok(),
            "parsing `{}` must not panic",
            input.escape_debug()
        );
        assert!(
            result.unwrap().is_err(),
            "parsing `{}` must fail",
            input.escape_debug()
        );
    }
}

#[test]
fn the_parser_enforces_its_declared_limits() {
    // A deeply nested input is refused rather than exhausting the stack.
    let deep = format!("{}1{}", "[".repeat(500), "]".repeat(500));
    let error = parse(&deep).expect_err("deep nesting must be refused");
    assert_eq!(error.kind(), ParseErrorKind::DepthLimitExceeded);

    // Within the limit, it parses.
    let shallow = format!("{}1{}", "[".repeat(10), "]".repeat(10));
    assert!(parse(&shallow).is_ok());

    // An oversized input is refused before it is parsed.
    let limits = ParseLimits {
        max_depth: 8,
        max_bytes: 4,
    };
    let error = parse_with_limits("{\"a\":1}", limits).expect_err("size must be enforced");
    assert_eq!(error.kind(), ParseErrorKind::InputTooLarge);

    // The default limits are the published ones.
    let defaults = ParseLimits::default();
    assert_eq!(defaults.max_bytes, 16 * 1024 * 1024);
    assert_eq!(defaults.max_depth, 64);
}

#[test]
fn unicode_and_escapes_round_trip() {
    for source in [
        r#""hello""#,
        r#""\u0041""#,
        r#""\u00e9""#,
        r#""\ud83d\ude00""#,
        r#""tab\there""#,
        r#""\/\b\f\n\r\t\\\"""#,
    ] {
        let value = parse(source).expect("valid JSON");
        let rendered = to_canonical_string(&value);
        let reparsed = parse(&rendered).expect("the canonical form must parse");
        assert_eq!(reparsed, value, "`{}` must round-trip", source);
    }

    // A surrogate pair denotes one character.
    let emoji = parse(r#""\ud83d\ude00""#).expect("valid");
    assert_eq!(emoji, Value::string("\u{1f600}"));
}
