//! Conformance tests for the shared Phase 1 vocabulary.
//!
//! These tests pin the *literal* names the specifications publish. If a name
//! drifts, a client that compares it byte for byte breaks, so the constants
//! are asserted literally rather than against each other.

use nova_types::{
    CodeFamily, Dimension, Effect, Element, ErrorCode, Rank, ScalarType, SchemaId, Severity, Shape,
    ShapeSymbol, Tier, EFFECTS, SCHEMA_IDS, TIERS, TYPE_SYSTEM_VERSION,
    TYPE_SYSTEM_VERSION_GRAD_RESERVED,
};

#[test]
fn schema_ids_match_the_published_literals() {
    // The exact strings the specifications publish (T-13 in STATE.md §5).
    assert_eq!(SCHEMA_IDS[0], "nova.capabilities/1");
    assert_eq!(SCHEMA_IDS[1], "nova.request/1");
    assert_eq!(SCHEMA_IDS[2], "nova.request.result/1");
    assert_eq!(SCHEMA_IDS[3], "nova.error/1");
    assert_eq!(SCHEMA_IDS[4], "nova.events/1");
    assert_eq!(SCHEMA_IDS[5], "nova.session/1");
    assert_eq!(SCHEMA_IDS[6], "nova.ir/1");
    assert_eq!(SCHEMA_IDS[7], "nova.fmt/1");

    // Eight ids, no strays (T-13).
    assert_eq!(SCHEMA_IDS.len(), 8);
    let mut unique = SCHEMA_IDS.to_vec();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), 8, "schema ids must be distinct");

    // The enum and the constant array agree, in the same order.
    for (id, literal) in SchemaId::ALL.iter().zip(SCHEMA_IDS.iter()) {
        assert_eq!(id.as_str(), *literal);
    }
    assert_eq!(SchemaId::ALL.len(), SCHEMA_IDS.len());
}

#[test]
fn effects_match_the_published_literals() {
    // The effect set of SECURITY_MODEL.md §4.1.
    assert_eq!(EFFECTS[0], "pure");
    assert_eq!(EFFECTS[1], "mem");
    assert_eq!(EFFECTS[2], "io");
    assert_eq!(EFFECTS[3], "fs");
    assert_eq!(EFFECTS[4], "net");
    assert_eq!(EFFECTS[5], "unsafe");

    assert_eq!(EFFECTS.len(), 6);

    for (effect, literal) in Effect::ALL.iter().zip(EFFECTS.iter()) {
        assert_eq!(effect.as_str(), *literal);
    }
    assert_eq!(Effect::ALL.len(), EFFECTS.len());

    // `pure` is the absence of side effects and is never granted; the other
    // five each require an explicit grant.
    assert!(!Effect::Pure.requires_grant());
    for effect in Effect::ALL.iter().filter(|e| **e != Effect::Pure) {
        assert!(effect.requires_grant(), "{} must require a grant", effect);
    }
}

#[test]
fn error_code_families_match_the_published_literals() {
    // The nine families of AGENT_ERROR_CODES.md §1.1, in code-space order.
    let expected = [
        (CodeFamily::Lexical, 0u8, "lexical"),
        (CodeFamily::Names, 1, "names"),
        (CodeFamily::Types, 2, "types"),
        (CodeFamily::Capabilities, 3, "capabilities"),
        (CodeFamily::Resources, 4, "resources"),
        (CodeFamily::Ir, 5, "ir"),
        (CodeFamily::Backend, 6, "backend"),
        (CodeFamily::Runtime, 7, "runtime"),
        (CodeFamily::Engines, 8, "engines"),
    ];
    assert_eq!(CodeFamily::ALL.len(), expected.len());
    for (family, digit, name) in expected {
        assert_eq!(family.digit(), digit);
        assert_eq!(family.as_str(), name);
    }

    // A code renders as NOVA<family><serial>, three digits wide.
    let code = ErrorCode::new(CodeFamily::Capabilities, 2).expect("valid code");
    assert_eq!(code.as_str(), "NOVA3002");
    assert_eq!(code.family(), CodeFamily::Capabilities);
    assert_eq!(code.serial(), 2);

    // The serial range 990-999 is reserved for internal diagnostics that must
    // never be exposed to a client (AGENT_ERROR_CODES.md §1.2).
    let internal = ErrorCode::new(CodeFamily::Runtime, 999).expect("valid code");
    assert!(internal.is_internal_reserved());
    assert!(!code.is_internal_reserved());

    // A serial outside the published three-digit space is not a code.
    assert!(ErrorCode::new(CodeFamily::Runtime, 0).is_none());
    assert!(ErrorCode::new(CodeFamily::Runtime, 1000).is_none());

    // The three severities of AGENT_ERROR_CODES.md §1.5.
    assert_eq!(Severity::ALL.len(), 3);
    assert_eq!(Severity::Error.as_str(), "error");
    assert_eq!(Severity::Warning.as_str(), "warning");
    assert_eq!(Severity::Note.as_str(), "note");
}

#[test]
fn tier_metadata_orders_scalar_before_sse2_before_avx2() {
    // The semantic order of ADR-0027: Scalar -> SSE2 -> AVX2 -> AVX-512 -> NEON.
    assert_eq!(TIERS[0], "scalar");
    assert_eq!(TIERS[1], "sse2");
    assert_eq!(TIERS[2], "avx2");
    assert_eq!(TIERS[3], "avx512f");
    assert_eq!(TIERS[4], "neon");
    assert_eq!(TIERS.len(), 5);

    for (tier, literal) in nova_types::Tier::ALL.iter().zip(TIERS.iter()) {
        assert_eq!(tier.as_str(), *literal);
    }

    // Scalar precedes SSE2 precedes AVX2, both by rank and by comparison.
    assert!(Tier::Scalar.rank() < Tier::Sse2.rank());
    assert!(Tier::Sse2.rank() < Tier::Avx2.rank());
    assert!(Tier::Scalar < Tier::Sse2);
    assert!(Tier::Sse2 < Tier::Avx2);
    assert!(Tier::Avx2 < Tier::Avx512f);
    assert!(Tier::Avx512f < Tier::Neon);

    // The full order is total and matches the declaration order.
    assert_eq!(
        nova_types::Tier::ALL.to_vec(),
        vec![
            Tier::Scalar,
            Tier::Sse2,
            Tier::Avx2,
            Tier::Avx512f,
            Tier::Neon,
        ]
    );

    // Only Scalar is available everywhere; AVX-512 and NEON are future targets.
    assert!(Tier::Scalar.is_always_available());
    assert!(!Tier::Sse2.is_always_available());
    assert!(Tier::Avx512f.is_future_target());
    assert!(Tier::Neon.is_future_target());
    assert!(!Tier::Avx2.is_future_target());
}

#[test]
fn grad_is_not_a_constructor_of_type_system_1_0() {
    // The type system in force is 1.0 (ADR-0021, ratified 2026-11-13).
    assert_eq!(TYPE_SYSTEM_VERSION, "1.0");
    assert_eq!(TYPE_SYSTEM_VERSION_GRAD_RESERVED, "1.1");

    // `Grad<T, D>` is reserved for 1.1 and is not part of 1.0. The lattice
    // this crate exposes must therefore contain no Grad constructor, and no
    // `grad` spelling in any published name.
    let published: Vec<&str> = ScalarType::ALL
        .iter()
        .map(|t| t.as_str())
        .chain(Element::ALL.iter().map(|t| t.as_str()))
        .chain(ShapeSymbol::ALL.iter().map(|s| s.as_str()))
        .collect();
    for name in published {
        assert!(
            !name.to_ascii_lowercase().contains("grad"),
            "`{}` must not name a Grad constructor in type system 1.0",
            name
        );
    }

    // The lattice vocabulary is the one the discovery document publishes:
    // eleven scalars, seven storage elements, five shape symbols.
    assert_eq!(ScalarType::ALL.len(), 11);
    assert_eq!(Element::ALL.len(), 7);
    assert_eq!(ShapeSymbol::ALL.len(), 5);

    // `f16` and `bf16` are storage-only, never scalars: they are absent from
    // the scalar set and present in the storage-element set.
    assert_eq!(Element::F16.as_str(), "f16");
    assert_eq!(Element::Bf16.as_str(), "bf16");
    for scalar in ScalarType::ALL {
        assert!(
            !matches!(scalar.as_str(), "f16" | "bf16"),
            "{} must not be a scalar type: it is storage-only",
            scalar.as_str()
        );
    }

    // A shape carries dimensions and reports its rank.
    let shape = Shape::new(vec![
        Dimension::Symbolic(ShapeSymbol::Batch),
        Dimension::Concrete(8),
    ]);
    assert_eq!(shape.rank(), Rank::new(2));
    assert_eq!(shape.dimensions().len(), 2);
    assert_eq!(shape.dimensions()[0].as_str(), "batch");
    assert_eq!(shape.dimensions()[1].as_str(), "8");

    // Element is a distinct vocabulary from ScalarType: f16/bf16 are storage.
    assert_eq!(Element::F32.as_str(), "f32");
}
