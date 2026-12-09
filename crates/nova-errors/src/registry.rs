//! The registry table and its lookups.
//!
//! [`ENTRIES`] is a transcription of the registry tables in
//! `AGENT_ERROR_CODES.md` §2.1 – §2.9. It is written out explicitly, one
//! entry per code, so that a reader can compare it against the document
//! without running anything.
//!
//! The table is verified mechanically by `tests/registry_coverage.rs`, which
//! parses the document and checks that the two agree exactly: every
//! documented code is here, every entry here is documented, and every
//! severity and stage matches.

use crate::severity::Severity;
use crate::stage::Stage;

/// One published diagnostic code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErrorEntry {
    /// The code exactly as it appears on the wire, e.g. `NOVA3002`.
    pub code: &'static str,
    /// The code's published name, e.g. `capability_not_granted`.
    pub name: &'static str,
    /// The published severity.
    pub severity: Severity,
    /// The pipeline stage that produced the code.
    pub stage: Stage,
}

/// Every published diagnostic code, in the order the document lists them.
pub const ENTRIES: &[ErrorEntry] = &[
    ErrorEntry {
        code: "NOVA0101",
        name: "malformed_document",
        severity: Severity::Error,
        stage: Stage::Lex,
    },
    ErrorEntry {
        code: "NOVA0102",
        name: "unexpected_token",
        severity: Severity::Error,
        stage: Stage::Lex,
    },
    ErrorEntry {
        code: "NOVA0103",
        name: "unterminated_string",
        severity: Severity::Error,
        stage: Stage::Lex,
    },
    ErrorEntry {
        code: "NOVA0104",
        name: "invalid_number",
        severity: Severity::Error,
        stage: Stage::Lex,
    },
    ErrorEntry {
        code: "NOVA0105",
        name: "invalid_escape",
        severity: Severity::Error,
        stage: Stage::Lex,
    },
    ErrorEntry {
        code: "NOVA0106",
        name: "duplicate_key",
        severity: Severity::Error,
        stage: Stage::Lex,
    },
    ErrorEntry {
        code: "NOVA0107",
        name: "trailing_content",
        severity: Severity::Error,
        stage: Stage::Lex,
    },
    ErrorEntry {
        code: "NOVA0108",
        name: "depth_limit_exceeded",
        severity: Severity::Error,
        stage: Stage::Lex,
    },
    ErrorEntry {
        code: "NOVA0109",
        name: "size_limit_exceeded",
        severity: Severity::Error,
        stage: Stage::Lex,
    },
    ErrorEntry {
        code: "NOVA1001",
        name: "unknown_operation",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA1002",
        name: "unknown_field",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA1003",
        name: "unknown_enum_value",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA1004",
        name: "operation_not_available",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA1005",
        name: "operation_deprecated",
        severity: Severity::Warning,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA1006",
        name: "missing_field",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA1007",
        name: "invalid_identifier",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA1010",
        name: "schema_version_unsupported",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA1011",
        name: "reader_version_unsupported",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA1012",
        name: "minor_version_required",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA1013",
        name: "catalogue_stale",
        severity: Severity::Warning,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA2001",
        name: "type_mismatch",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA2002",
        name: "value_out_of_range",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA2003",
        name: "enum_violation",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA2004",
        name: "shape_rank_mismatch",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA2005",
        name: "shape_dimension_mismatch",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA2006",
        name: "element_type_mismatch",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA2007",
        name: "broadcast_incompatible",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA2008",
        name: "symbol_unresolved",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA2009",
        name: "symbol_unknown",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA2101",
        name: "implicit_conversion_forbidden",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA2104",
        name: "operand_type_mismatch",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA2107",
        name: "shape_incompatible",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA2029",
        name: "type_not_declared",
        severity: Severity::Error,
        stage: Stage::Schema,
    },
    ErrorEntry {
        code: "NOVA3001",
        name: "manifest_exceeds_grants",
        severity: Severity::Error,
        stage: Stage::Capability,
    },
    ErrorEntry {
        code: "NOVA3002",
        name: "capability_not_granted",
        severity: Severity::Error,
        stage: Stage::Capability,
    },
    ErrorEntry {
        code: "NOVA3003",
        name: "effect_not_declared",
        severity: Severity::Error,
        stage: Stage::Capability,
    },
    ErrorEntry {
        code: "NOVA3004",
        name: "unsafe_not_permitted",
        severity: Severity::Error,
        stage: Stage::Capability,
    },
    ErrorEntry {
        code: "NOVA3005",
        name: "network_not_permitted",
        severity: Severity::Error,
        stage: Stage::Capability,
    },
    ErrorEntry {
        code: "NOVA3006",
        name: "filesystem_scope_violation",
        severity: Severity::Error,
        stage: Stage::Capability,
    },
    ErrorEntry {
        code: "NOVA3007",
        name: "grant_revoked",
        severity: Severity::Error,
        stage: Stage::Capability,
    },
    ErrorEntry {
        code: "NOVA4001",
        name: "memory_budget_exceeded",
        severity: Severity::Error,
        stage: Stage::Resource,
    },
    ErrorEntry {
        code: "NOVA4002",
        name: "reservation_failed",
        severity: Severity::Error,
        stage: Stage::Resource,
    },
    ErrorEntry {
        code: "NOVA4003",
        name: "allocation_failed",
        severity: Severity::Error,
        stage: Stage::Resource,
    },
    ErrorEntry {
        code: "NOVA4014",
        name: "memory_pressure",
        severity: Severity::Warning,
        stage: Stage::Resource,
    },
    ErrorEntry {
        code: "NOVA4015",
        name: "degradation_applied",
        severity: Severity::Warning,
        stage: Stage::Resource,
    },
    ErrorEntry {
        code: "NOVA4021",
        name: "budget_charge_exceeded",
        severity: Severity::Error,
        stage: Stage::Resource,
    },
    ErrorEntry {
        code: "NOVA4022",
        name: "thread_limit_exceeded",
        severity: Severity::Error,
        stage: Stage::Resource,
    },
    ErrorEntry {
        code: "NOVA4023",
        name: "wall_clock_exceeded",
        severity: Severity::Error,
        stage: Stage::Resource,
    },
    ErrorEntry {
        code: "NOVA4024",
        name: "resource_leak_detected",
        severity: Severity::Error,
        stage: Stage::Resource,
    },
    ErrorEntry {
        code: "NOVA5001",
        name: "invalid_region_kind",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5002",
        name: "region_not_permitted",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5010",
        name: "op_unknown",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5011",
        name: "op_not_permitted",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5012",
        name: "unbounded_loop",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5013",
        name: "nesting_too_deep",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5014",
        name: "bound_exceeds_limit",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5015",
        name: "effect_requirement_unmet",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5016",
        name: "dataflow_cycle",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5017",
        name: "missing_seed",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5018",
        name: "provenance_missing",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5021",
        name: "shape_not_statically_resolvable",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5022",
        name: "canonical_form_violation",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5023",
        name: "schema_version_mismatch",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5024",
        name: "unresolved_extern",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA5025",
        name: "duplicate_identifier",
        severity: Severity::Error,
        stage: Stage::Ir,
    },
    ErrorEntry {
        code: "NOVA6001",
        name: "no_kernel_available",
        severity: Severity::Error,
        stage: Stage::Backend,
    },
    ErrorEntry {
        code: "NOVA6002",
        name: "pattern_not_allowlisted",
        severity: Severity::Error,
        stage: Stage::Backend,
    },
    ErrorEntry {
        code: "NOVA6003",
        name: "codegen_failed",
        severity: Severity::Error,
        stage: Stage::Backend,
    },
    ErrorEntry {
        code: "NOVA6004",
        name: "tier_not_available",
        severity: Severity::Error,
        stage: Stage::Backend,
    },
    ErrorEntry {
        code: "NOVA6005",
        name: "abi_mismatch",
        severity: Severity::Error,
        stage: Stage::Backend,
    },
    ErrorEntry {
        code: "NOVA6006",
        name: "link_failed",
        severity: Severity::Error,
        stage: Stage::Backend,
    },
    ErrorEntry {
        code: "NOVA6007",
        name: "autotune_unstable",
        severity: Severity::Warning,
        stage: Stage::Backend,
    },
    ErrorEntry {
        code: "NOVA7001",
        name: "runtime_unavailable",
        severity: Severity::Error,
        stage: Stage::Runtime,
    },
    ErrorEntry {
        code: "NOVA7002",
        name: "session_closed",
        severity: Severity::Error,
        stage: Stage::Runtime,
    },
    ErrorEntry {
        code: "NOVA7003",
        name: "execution_failed",
        severity: Severity::Error,
        stage: Stage::Runtime,
    },
    ErrorEntry {
        code: "NOVA7004",
        name: "deadline_exceeded",
        severity: Severity::Error,
        stage: Stage::Runtime,
    },
    ErrorEntry {
        code: "NOVA7005",
        name: "resource_not_found",
        severity: Severity::Error,
        stage: Stage::Runtime,
    },
    ErrorEntry {
        code: "NOVA7006",
        name: "dependency_unavailable",
        severity: Severity::Error,
        stage: Stage::Runtime,
    },
    ErrorEntry {
        code: "NOVA7007",
        name: "thread_pool_exhausted",
        severity: Severity::Warning,
        stage: Stage::Runtime,
    },
    ErrorEntry {
        code: "NOVA7008",
        name: "event_buffer_overflow",
        severity: Severity::Warning,
        stage: Stage::Runtime,
    },
    ErrorEntry {
        code: "NOVA7009",
        name: "cancelled",
        severity: Severity::Error,
        stage: Stage::Runtime,
    },
    ErrorEntry {
        code: "NOVA7010",
        name: "fatal_fault",
        severity: Severity::Error,
        stage: Stage::Runtime,
    },
    ErrorEntry {
        code: "NOVA7011",
        name: "numeric_trap",
        severity: Severity::Error,
        stage: Stage::Runtime,
    },
    ErrorEntry {
        code: "NOVA7012",
        name: "reducibility_violation",
        severity: Severity::Error,
        stage: Stage::Runtime,
    },
    ErrorEntry {
        code: "NOVA8001",
        name: "format_bad_magic",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8002",
        name: "format_unsupported_version",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8003",
        name: "format_truncated",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8004",
        name: "format_checksum_mismatch",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8005",
        name: "format_bounds_violation",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8006",
        name: "format_size_overflow",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8007",
        name: "format_unknown_architecture",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8008",
        name: "format_unknown_quantisation",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8009",
        name: "format_missing_section",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8010",
        name: "format_alignment_invalid",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8012",
        name: "artefact_hash_mismatch",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8013",
        name: "artefact_version_mismatch",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8014",
        name: "artefact_too_large",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8015",
        name: "tokenizer_invalid",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8016",
        name: "dataset_invalid",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8017",
        name: "checkpoint_invalid",
        severity: Severity::Error,
        stage: Stage::Format,
    },
    ErrorEntry {
        code: "NOVA8021",
        name: "kernel_not_found",
        severity: Severity::Error,
        stage: Stage::Engine,
    },
    ErrorEntry {
        code: "NOVA8022",
        name: "numerical_tolerance_exceeded",
        severity: Severity::Warning,
        stage: Stage::Engine,
    },
    ErrorEntry {
        code: "NOVA8023",
        name: "quantisation_accuracy_degraded",
        severity: Severity::Warning,
        stage: Stage::Engine,
    },
    ErrorEntry {
        code: "NOVA8024",
        name: "differential_mismatch",
        severity: Severity::Error,
        stage: Stage::Engine,
    },
    ErrorEntry {
        code: "NOVA8025",
        name: "reproducibility_violation",
        severity: Severity::Error,
        stage: Stage::Engine,
    },
];

/// Every published code.
pub fn entries() -> &'static [ErrorEntry] {
    ENTRIES
}

/// The entry for a code, e.g. `NOVA3002`.
///
/// Returns `None` for an unknown code, for a code in the reserved internal
/// range, and for a malformed code.
pub fn lookup(code: &str) -> Option<&'static ErrorEntry> {
    ENTRIES.iter().find(|entry| entry.code == code)
}

/// The entry for a published name, e.g. `capability_not_granted`.
///
/// Returns `None` for an unknown name.
pub fn lookup_by_name(name: &str) -> Option<&'static ErrorEntry> {
    ENTRIES.iter().find(|entry| entry.name == name)
}

/// How many entries carry a given code.
///
/// A published code has exactly one entry; the count form exists so a caller
/// can check that without exposing the table's internal layout.
pub fn count_by_code(code: &str) -> usize {
    ENTRIES.iter().filter(|entry| entry.code == code).count()
}

/// How many entries carry a given published name.
pub fn count_by_name(name: &str) -> usize {
    ENTRIES.iter().filter(|entry| entry.name == name).count()
}
