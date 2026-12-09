//! The pipeline stage that produced a diagnostic.
//!
//! `AGENT_ERROR_CODES.md` §1.6 says: *"Stage names the pipeline stage that
//! produced the code, so a client can react at the right level."* The
//! registry's own tables do not carry a stage column; the stage is carried by
//! the **family**, because §1.1 assigns one *area* to each family and each
//! area is produced at one stage.
//!
//! The derivation is therefore fixed by the document and is reproduced in
//! `tests/registry_coverage.rs`, which parses §1.1 and checks the mapping:
//!
//! | Family | §1.1 area | Stage |
//! |---|---|---|
//! | `NOVA0xxx` | Lexical / syntactic / deserialisation | [`Stage::Lex`] |
//! | `NOVA1xxx` | Names, identifiers, catalogue, versioning | [`Stage::Schema`] |
//! | `NOVA2xxx` | Types, schemas, shapes | [`Stage::Schema`] |
//! | `NOVA3xxx` | Effects, capabilities, permissions | [`Stage::Capability`] |
//! | `NOVA4xxx` | Ownership, memory, budgets, pressure | [`Stage::Resource`] |
//! | `NOVA5xxx` | IR structure, regions, lowering, canonical form | [`Stage::Ir`] |
//! | `NOVA6xxx` | Backend, kernel selection, code generation | [`Stage::Backend`] |
//! | `NOVA7xxx` | Runtime, scheduling, execution, cancellation | [`Stage::Runtime`] |
//! | `NOVA8xxx` | Engines and file formats | [`Stage::Format`] or [`Stage::Engine`] |
//!
//! The `NOVA8xxx` family covers both the **file formats** and the **engine
//! layers** (§1.1: "Tensor / inference / training / dataset / format layers"),
//! so it is split by the code's own subject: a code about a container, an
//! artefact or a dataset is [`Stage::Format`], and a code about a kernel, a
//! numerical deviation or reproducibility is [`Stage::Engine`]. The split is
//! derived from each code's published name and is asserted by the same test.
//!
//! A stage may only change in a major schema version, because clients may
//! branch on it (`AGENT_ERROR_CODES.md` §3).

use std::fmt;

/// The pipeline stage that produced a diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    /// Lexical, syntactic and deserialisation problems — the request decoder.
    Lex,
    /// Names, identifiers, catalogue, versioning, types, schemas and shapes.
    Schema,
    /// Effects, capabilities and permissions.
    Capability,
    /// Ownership, memory, budgets and pressure.
    Resource,
    /// IR structure, regions, lowering and canonical form.
    Ir,
    /// Backend, kernel selection and code generation.
    Backend,
    /// Runtime, scheduling, execution and cancellation.
    Runtime,
    /// File formats and artefacts.
    Format,
    /// Engine layers — kernels, numerics, quantisation, reproducibility.
    Engine,
}

impl Stage {
    /// Every stage.
    pub const ALL: [Stage; 9] = [
        Stage::Lex,
        Stage::Schema,
        Stage::Capability,
        Stage::Resource,
        Stage::Ir,
        Stage::Backend,
        Stage::Runtime,
        Stage::Format,
        Stage::Engine,
    ];

    /// The stage's name as it appears in a diagnostic's `stage` field.
    pub const fn as_str(self) -> &'static str {
        match self {
            Stage::Lex => "lex",
            Stage::Schema => "schema",
            Stage::Capability => "capability",
            Stage::Resource => "resource",
            Stage::Ir => "ir",
            Stage::Backend => "backend",
            Stage::Runtime => "runtime",
            Stage::Format => "format",
            Stage::Engine => "engine",
        }
    }

    /// The stage of a code, derived from its family.
    ///
    /// `NOVA8xxx` is split by subject, as described in the module
    /// documentation. Every other family has exactly one stage.
    pub fn for_family(family: char, name: &str) -> Option<Stage> {
        match family {
            '0' => Some(Stage::Lex),
            '1' | '2' => Some(Stage::Schema),
            '3' => Some(Stage::Capability),
            '4' => Some(Stage::Resource),
            '5' => Some(Stage::Ir),
            '6' => Some(Stage::Backend),
            '7' => Some(Stage::Runtime),
            '8' => Some(if is_file_layer(name) {
                Stage::Format
            } else {
                Stage::Engine
            }),
            _ => None,
        }
    }
}

/// Whether a `NOVA8xxx` code concerns the file/artefact layer rather than
/// the engine layer.
///
/// The split follows the published names: the container and artefact codes
/// (`format_*`, `artefact_*`, `tokenizer_invalid`, `dataset_invalid`,
/// `checkpoint_invalid`) are about files; the remainder are about computation.
pub fn is_file_layer(name: &str) -> bool {
    name.starts_with("format_")
        || name.starts_with("artefact_")
        || matches!(
            name,
            "tokenizer_invalid" | "dataset_invalid" | "checkpoint_invalid"
        )
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
