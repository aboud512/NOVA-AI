//! Conformance test for the diagnostic registry.
//!
//! The document `AGENT_ERROR_CODES.md` is the authority. This test parses it
//! and checks that the Rust registry agrees with it **exactly**, in both
//! directions:
//!
//! * every code the document publishes has an entry, with the same name, the
//!   same severity and the same stage;
//! * every entry in Rust is published by the document — there are no invented
//!   codes;
//! * the number of entries equals the number of documented codes;
//! * every family `NOVA0xxx` … `NOVA8xxx` is covered;
//! * the reserved internal range `NOVA<x>990` – `NOVA<x>999` is never
//!   exposed to a client.
//!
//! If the registry changes, this test fails. That is the point.

use nova_errors::{lookup, lookup_by_name, Severity, Stage, ENTRIES};

/// The registry document, read at compile time so the test cannot pass
/// against a stale copy.
const REGISTRY_DOCUMENT: &str = include_str!("../../../AGENT_ERROR_CODES.md");

/// One row of a registry table in the document.
struct DocumentEntry {
    code: String,
    name: String,
    severity: String,
}

/// Parses every registry table row in the document.
///
/// The document's tables have the shape
/// `| \`NOVA0101\` | \`malformed_document\` | error | Meaning | Remedy |`.
fn parse_document_entries(document: &str) -> Vec<DocumentEntry> {
    let mut entries = Vec::new();
    for line in document.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("| `NOVA") {
            continue;
        }
        let cells: Vec<&str> = trimmed
            .trim_start_matches('|')
            .trim_end_matches('|')
            .split('|')
            .map(str::trim)
            .collect();
        if cells.len() < 3 {
            continue;
        }
        let code = cells[0].trim_matches('`');
        let name = cells[1].trim_matches('`');
        let severity = cells[2];
        // The family table (§1.1) has a different shape and is excluded by
        // requiring the third cell to be a severity token.
        if !matches!(severity, "error" | "warning" | "note") {
            continue;
        }
        if !code.starts_with("NOVA") || name.is_empty() {
            continue;
        }
        entries.push(DocumentEntry {
            code: code.to_owned(),
            name: name.to_owned(),
            severity: severity.to_owned(),
        });
    }
    entries
}

/// Parses the §1.1 code-space table into family -> area.
fn parse_document_families(document: &str) -> Vec<(char, String)> {
    let mut families = Vec::new();
    for line in document.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("| `NOVA") {
            continue;
        }
        let cells: Vec<&str> = trimmed
            .trim_start_matches('|')
            .trim_end_matches('|')
            .split('|')
            .map(str::trim)
            .collect();
        if cells.len() != 3 {
            continue;
        }
        let family = cells[0].trim_matches('`');
        // The family rows are `NOVA0xxx`; the code rows are `NOVA0101`.
        if !family.ends_with("xxx") {
            continue;
        }
        let digit = family
            .chars()
            .nth(4)
            .expect("a family row has a family digit");
        families.push((digit, cells[1].to_owned()));
    }
    families
}

#[test]
fn every_documented_code_has_an_entry() {
    let documented = parse_document_entries(REGISTRY_DOCUMENT);
    assert!(
        !documented.is_empty(),
        "the document must publish at least one code"
    );

    for entry in &documented {
        let found = lookup(&entry.code).unwrap_or_else(|| {
            panic!(
                "documented code {} ({}) is missing from the Rust registry",
                entry.code, entry.name
            )
        });
        assert_eq!(
            found.name, entry.name,
            "code {} has the wrong name",
            entry.code
        );
    }
}

#[test]
fn no_entry_exists_that_the_document_does_not_publish() {
    let documented = parse_document_entries(REGISTRY_DOCUMENT);
    for entry in ENTRIES {
        assert!(
            documented
                .iter()
                .any(|d| d.code == entry.code && d.name == entry.name),
            "the Rust registry publishes {} ({}) but the document does not",
            entry.code,
            entry.name
        );
    }
}

#[test]
fn every_severity_matches() {
    let documented = parse_document_entries(REGISTRY_DOCUMENT);
    for entry in &documented {
        let found = lookup(&entry.code).expect("documented code is registered");
        let expected = Severity::parse(&entry.severity)
            .unwrap_or_else(|| panic!("unknown severity token `{}`", entry.severity));
        assert_eq!(
            found.severity, expected,
            "code {} has the wrong severity",
            entry.code
        );
    }
}

#[test]
fn every_stage_matches() {
    // The stage is derived from the family, so the check is: the stage of
    // every entry equals the stage derived from that entry's own family, and
    // every family in the document's §1.1 table is covered by an entry.
    for entry in ENTRIES {
        let digit = entry
            .code
            .chars()
            .nth(4)
            .expect("every code has a family digit");
        let expected = Stage::for_family(digit, entry.name)
            .unwrap_or_else(|| panic!("code {} has an unknown family", entry.code));
        assert_eq!(
            entry.stage, expected,
            "code {} has the wrong stage",
            entry.code
        );
    }

    // Every family the document declares is actually covered.
    let families = parse_document_families(REGISTRY_DOCUMENT);
    assert_eq!(families.len(), 9, "the document declares nine families");
    for (digit, area) in families {
        assert!(
            ENTRIES.iter().any(|e| e.code.chars().nth(4) == Some(digit)),
            "family NOVA{}xxx ({}) has no entries",
            digit,
            area
        );
    }
}

#[test]
fn lookup_by_code_works() {
    let entry = lookup("NOVA3002").expect("NOVA3002 is published");
    assert_eq!(entry.name, "capability_not_granted");
    assert_eq!(entry.severity, Severity::Error);
    assert_eq!(entry.stage, Stage::Capability);

    // A code that is not published is not found.
    assert!(lookup("NOVA9999").is_none());
    assert!(lookup("NOVA0100").is_none());
    assert!(lookup("not-a-code").is_none());
    assert!(lookup("").is_none());
}

#[test]
fn lookup_by_name_works() {
    let entry = lookup_by_name("missing_field").expect("the name is published");
    assert_eq!(entry.code, "NOVA1006");
    assert_eq!(entry.severity, Severity::Error);
    assert_eq!(entry.stage, Stage::Schema);

    assert!(lookup_by_name("no_such_code").is_none());
}

#[test]
fn duplicate_codes_are_rejected() {
    // No two entries share a code, and no two share a name: the document
    // publishes each exactly once.
    let mut codes: Vec<&str> = ENTRIES.iter().map(|e| e.code).collect();
    codes.sort_unstable();
    let before = codes.len();
    codes.dedup();
    assert_eq!(before, codes.len(), "the registry contains a duplicate code");

    let mut names: Vec<&str> = ENTRIES.iter().map(|e| e.name).collect();
    names.sort_unstable();
    let before = names.len();
    names.dedup();
    assert_eq!(before, names.len(), "the registry contains a duplicate name");

    // The document does not publish a duplicate either.
    let documented = parse_document_entries(REGISTRY_DOCUMENT);
    let mut doc_codes: Vec<&str> = documented.iter().map(|e| e.code.as_str()).collect();
    doc_codes.sort_unstable();
    let before = doc_codes.len();
    doc_codes.dedup();
    assert_eq!(before, doc_codes.len(), "the document publishes a duplicate code");
}

#[test]
fn the_entry_count_equals_the_documented_count() {
    let documented = parse_document_entries(REGISTRY_DOCUMENT);
    assert_eq!(
        ENTRIES.len(),
        documented.len(),
        "the Rust registry has {} entries but the document publishes {} codes",
        ENTRIES.len(),
        documented.len()
    );
    assert_eq!(ENTRIES.len(), 105, "the registry publishes 105 codes");
}

#[test]
fn every_family_is_covered() {
    for digit in ['0', '1', '2', '3', '4', '5', '6', '7', '8'] {
        let count = ENTRIES
            .iter()
            .filter(|e| e.code.chars().nth(4) == Some(digit))
            .count();
        assert!(count > 0, "family NOVA{}xxx has no entries", digit);
    }
}

#[test]
fn the_reserved_internal_range_is_not_exposed() {
    // AGENT_ERROR_CODES.md §1.2: each family reserves NOVA<x>990-999 for
    // internal diagnostics that must never be exposed to a client.
    for entry in ENTRIES {
        let serial: u16 = entry
            .code
            .get(5..)
            .and_then(|s| s.parse().ok())
            .expect("a code ends in three digits");
        assert!(
            serial < 990,
            "code {} is in the reserved internal range",
            entry.code
        );
    }

    // A reserved code is not in the registry, and looking it up finds
    // nothing — it is never surfaced to a client.
    for digit in '0'..='8' {
        for serial in 990..=999 {
            let code = format!("NOVA{}{:03}", digit, serial);
            assert!(
                lookup(&code).is_none(),
                "the reserved internal code {} must not be exposed",
                code
            );
        }
    }

    // `nova-types` marks the same range on the code type.
    use nova_types::CodeFamily;
    let reserved = nova_types::ErrorCode::new(CodeFamily::Runtime, 999).expect("a valid code");
    assert!(reserved.is_internal_reserved());
    let published = nova_types::ErrorCode::new(CodeFamily::Runtime, 9).expect("a valid code");
    assert!(!published.is_internal_reserved());
}

#[test]
fn the_document_publishes_no_reserved_code_either() {
    let documented = parse_document_entries(REGISTRY_DOCUMENT);
    for entry in &documented {
        let serial: u16 = entry
            .code
            .get(5..)
            .and_then(|s| s.parse().ok())
            .expect("a code ends in three digits");
        assert!(
            serial < 990,
            "the document publishes {} in the reserved internal range",
            entry.code
        );
    }
}

#[test]
fn severities_cover_both_published_levels() {
    // The document publishes `error` and `warning`; `note` is defined by
    // §1.5 but no published code carries it.
    let errors = ENTRIES.iter().filter(|e| e.severity == Severity::Error).count();
    let warnings = ENTRIES
        .iter()
        .filter(|e| e.severity == Severity::Warning)
        .count();
    assert_eq!(errors, 96, "the document publishes 96 error codes");
    assert_eq!(warnings, 9, "the document publishes 9 warning codes");
    assert_eq!(
        ENTRIES.iter().filter(|e| e.severity == Severity::Note).count(),
        0,
        "no published code has the note severity"
    );
}
