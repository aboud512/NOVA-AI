//! The `nova.capabilities/1` document.
//!
//! The document is assembled from the catalogues in this crate and rendered
//! as a canonical JSON value through `nova-canonical`. It is the
//! **discovery contract**: an agent may use an operation, a type or a
//! constraint only if it appears here (`AGENT_CAPABILITY_DISCOVERY_SPEC.md`
//! §2).
//!
//! # The ten sections
//!
//! | Section | Source |
//! |---|---|
//! | `schema` | [`SchemaId::Capabilities`] |
//! | `generated_at_ms` | a monotonic offset, never a wall clock |
//! | `versions` | the versions a client compares against |
//! | `hardware` | [`HardwareProfile`], detected on this machine |
//! | `operations` | [`operations::OPERATIONS`] |
//! | `types` | [`types`], from `nova-types` |
//! | `constraints` | [`constraints`] |
//! | `formats` | [`formats::FORMATS`] |
//! | `quantization_schemes` | [`quantisation::SCHEMES`] |
//! | `benchmarks` | [`benchmarks::GROUPS`] |
//!
//! # Determinism
//!
//! The document contains **no wall-clock time and no random value**. Two
//! builds of the same document produce byte-identical canonical bytes, which
//! is what makes a capability document cacheable and comparable. The
//! `generated_at_ms` field carries a monotonic offset — zero by default, and
//! settable explicitly by a caller that wants the elapsed time since
//! process start.

use nova_canonical::{to_canonical_string, Value};

use crate::benchmarks;
use crate::constraints;
use crate::formats;
use crate::hardware::HardwareProfile;
use crate::operations;
use crate::quantisation;
use crate::types;

/// The version of the capability document itself.
pub const CAPABILITIES_VERSION: &str = "1.0";

/// The version of the request schema the document describes.
pub const REQUEST_SCHEMA_VERSION: &str = "1.0";

/// The version of the IR schema the document describes.
pub const IR_SCHEMA_VERSION: &str = "1.0";

/// The version of the effect set the document describes.
pub const EFFECT_SET_VERSION: &str = "1.0";

/// The version of the resource descriptor format the document describes.
pub const RESOURCE_DESCRIPTOR_VERSION: &str = "1.0";

/// The version of the toolchain the document describes.
pub const TOOLCHAIN_VERSION: &str = "0.1.0";

/// The identifier of the catalogue the document carries.
pub const CATALOGUE_ID: &str = "2026-11-13";

/// The capability document of one machine.
#[derive(Debug, Clone, PartialEq)]
pub struct CapabilityDocument {
    /// The monotonic offset the document was generated at.
    pub generated_at_ms: i64,
    /// The detected hardware of the machine.
    pub hardware: HardwareProfile,
}

impl CapabilityDocument {
    /// Detects the hardware of this machine and builds the document.
    pub fn detect() -> CapabilityDocument {
        CapabilityDocument {
            generated_at_ms: 0,
            hardware: HardwareProfile::detect(),
        }
    }

    /// Builds the document for an already-detected hardware profile.
    pub fn for_hardware(hardware: HardwareProfile) -> CapabilityDocument {
        CapabilityDocument {
            generated_at_ms: 0,
            hardware,
        }
    }

    /// Sets the monotonic offset the document was generated at.
    ///
    /// The value is an offset since process start, never a wall-clock time.
    pub fn with_generated_at_ms(mut self, milliseconds: i64) -> CapabilityDocument {
        self.generated_at_ms = milliseconds;
        self
    }

    /// Renders the document as a canonical JSON value.
    pub fn to_value(&self) -> Value {
        Value::object([
            (
                "schema".to_owned(),
                Value::string(crate::CAPABILITIES_SCHEMA_ID),
            ),
            (
                "generated_at_ms".to_owned(),
                Value::Int(self.generated_at_ms),
            ),
            ("versions".to_owned(), versions_section()),
            ("hardware".to_owned(), hardware_section(&self.hardware)),
            ("operations".to_owned(), operations_section()),
            ("types".to_owned(), types_section()),
            ("constraints".to_owned(), constraints_section(&self.hardware)),
            ("formats".to_owned(), formats_section()),
            (
                "quantization_schemes".to_owned(),
                quantisation_section(),
            ),
            ("benchmarks".to_owned(), benchmarks_section()),
        ])
    }

    /// Renders the document as canonical JSON text.
    pub fn to_canonical_string(&self) -> String {
        to_canonical_string(&self.to_value())
    }
}

/// The `versions` section.
pub fn versions_section() -> Value {
    Value::object([
        (
            "capabilities".to_owned(),
            Value::string(CAPABILITIES_VERSION),
        ),
        (
            "request_schema".to_owned(),
            Value::string(REQUEST_SCHEMA_VERSION),
        ),
        ("ir_schema".to_owned(), Value::string(IR_SCHEMA_VERSION)),
        (
            "type_system".to_owned(),
            Value::string(nova_types::TYPE_SYSTEM_VERSION),
        ),
        (
            "effect_set".to_owned(),
            Value::string(EFFECT_SET_VERSION),
        ),
        (
            "resource_descriptor".to_owned(),
            Value::string(RESOURCE_DESCRIPTOR_VERSION),
        ),
        ("toolchain".to_owned(), Value::string(TOOLCHAIN_VERSION)),
        ("catalogue".to_owned(), Value::string(CATALOGUE_ID)),
    ])
}

/// The `hardware` section, rendered from a detected profile.
pub fn hardware_section(hardware: &HardwareProfile) -> Value {
    let cpu = Value::object([
        ("vendor".to_owned(), Value::string(&hardware.cpu.vendor)),
        ("model".to_owned(), Value::string(&hardware.cpu.model)),
        (
            "cores_physical".to_owned(),
            Value::Int(hardware.cpu.cores_physical as i64),
        ),
        (
            "threads_logical".to_owned(),
            Value::Int(hardware.cpu.threads_logical as i64),
        ),
    ]);

    let features = Value::object([
        ("sse2".to_owned(), Value::Bool(hardware.features.sse2)),
        ("sse41".to_owned(), Value::Bool(hardware.features.sse41)),
        ("avx".to_owned(), Value::Bool(hardware.features.avx)),
        ("avx2".to_owned(), Value::Bool(hardware.features.avx2)),
        ("fma".to_owned(), Value::Bool(hardware.features.fma)),
        ("f16c".to_owned(), Value::Bool(hardware.features.f16c)),
        (
            "avx512f".to_owned(),
            Value::Bool(hardware.features.avx512f),
        ),
    ]);

    let cache = Value::object([
        (
            "l1d_bytes".to_owned(),
            optional_int(hardware.cache.l1d_bytes),
        ),
        ("l2_bytes".to_owned(), optional_int(hardware.cache.l2_bytes)),
        ("l3_bytes".to_owned(), optional_int(hardware.cache.l3_bytes)),
    ]);

    let os = Value::object([
        ("kernel".to_owned(), Value::string(&hardware.os.kernel)),
        ("arch".to_owned(), Value::string(&hardware.os.arch)),
    ]);

    Value::object([
        (
            "profile_id".to_owned(),
            Value::string(&hardware.profile_id),
        ),
        ("arch".to_owned(), Value::string(&hardware.arch)),
        ("cpu".to_owned(), cpu),
        ("features".to_owned(), features),
        (
            "tiers".to_owned(),
            Value::Array(
                hardware
                    .tiers
                    .iter()
                    .map(|tier| Value::string(*tier))
                    .collect(),
            ),
        ),
        ("max_tier".to_owned(), Value::string(hardware.max_tier)),
        (
            "ram_total_bytes".to_owned(),
            optional_int(hardware.ram_total_bytes),
        ),
        (
            "ram_available_bytes".to_owned(),
            optional_int(hardware.ram_available_bytes),
        ),
        ("cache".to_owned(), cache),
        ("os".to_owned(), os),
    ])
}

/// The `operations` section.
pub fn operations_section() -> Value {
    Value::Array(
        operations::OPERATIONS
            .iter()
            .map(operation_value)
            .collect(),
    )
}

/// Renders one operation.
fn operation_value(operation: &operations::Operation) -> Value {
    let signature = Value::object([
        ("inputs".to_owned(), parameters(operation.inputs)),
        ("outputs".to_owned(), parameters(operation.outputs)),
    ]);

    let requires_hardware = Value::object([(
        "min_tier".to_owned(),
        Value::string(operation.min_tier.as_str()),
    )]);

    let resources = Value::object([
        (
            "mem_bytes_hint".to_owned(),
            Value::Int(operation.mem_bytes_hint as i64),
        ),
        (
            "scratch_bytes_hint".to_owned(),
            Value::Int(operation.scratch_bytes_hint as i64),
        ),
    ]);

    Value::object([
        ("id".to_owned(), Value::string(operation.id)),
        ("title".to_owned(), Value::string(operation.title)),
        ("tier".to_owned(), Value::string(operation.tier.as_str())),
        ("since".to_owned(), Value::string(operation.since)),
        ("deprecated".to_owned(), Value::Bool(operation.deprecated)),
        ("summary".to_owned(), Value::string(operation.summary)),
        ("signature".to_owned(), signature),
        (
            "effects".to_owned(),
            Value::Array(
                operation
                    .effects
                    .iter()
                    .map(|effect| Value::string(effect.as_str()))
                    .collect(),
            ),
        ),
        ("requires_hardware".to_owned(), requires_hardware),
        ("resources".to_owned(), resources),
        (
            "errors".to_owned(),
            Value::Array(
                operation
                    .errors
                    .iter()
                    .map(|code| Value::string(*code))
                    .collect(),
            ),
        ),
        ("notes".to_owned(), Value::string(operation.notes)),
    ])
}

/// Renders a parameter list.
fn parameters(parameters: &[(&'static str, &'static str)]) -> Value {
    Value::Array(
        parameters
            .iter()
            .map(|(name, kind)| {
                Value::object([
                    ("name".to_owned(), Value::string(*name)),
                    ("type".to_owned(), Value::string(*kind)),
                ])
            })
            .collect(),
    )
}

/// The `types` section.
pub fn types_section() -> Value {
    let composites = Value::Array(
        types::COMPOSITES
            .iter()
            .map(|composite| {
                Value::object([
                    ("name".to_owned(), Value::string(composite.name)),
                    (
                        "params".to_owned(),
                        Value::Array(
                            composite
                                .params
                                .iter()
                                .map(|param| Value::string(*param))
                                .collect(),
                        ),
                    ),
                ])
            })
            .collect(),
    );

    let conversions = Value::Array(
        types::CONVERSIONS
            .iter()
            .map(|conversion| {
                let mut entries = vec![
                    ("from".to_owned(), Value::string(conversion.from)),
                    ("to".to_owned(), Value::string(conversion.to)),
                    (
                        "explicit".to_owned(),
                        Value::Bool(conversion.explicit),
                    ),
                ];
                if let Some(op) = conversion.op {
                    entries.push(("op".to_owned(), Value::string(op)));
                }
                Value::object(entries)
            })
            .collect(),
    );

    Value::object([
        (
            "scalars".to_owned(),
            Value::Array(types::scalars().into_iter().map(Value::string).collect()),
        ),
        (
            "storage_elements".to_owned(),
            Value::Array(
                types::storage_elements()
                    .into_iter()
                    .map(Value::string)
                    .collect(),
            ),
        ),
        ("composites".to_owned(), composites),
        (
            "resources".to_owned(),
            Value::Array(
                types::RESOURCE_TYPES
                    .iter()
                    .map(|name| Value::string(*name))
                    .collect(),
            ),
        ),
        (
            "constructors".to_owned(),
            Value::Array(
                types::CONSTRUCTORS
                    .iter()
                    .map(|name| Value::string(*name))
                    .collect(),
            ),
        ),
        ("conversions".to_owned(), conversions),
        (
            "broadcast_rules".to_owned(),
            Value::string(types::BROADCAST_RULES),
        ),
        (
            "shape_symbols".to_owned(),
            Value::Array(types::shape_symbols().into_iter().map(Value::string).collect()),
        ),
    ])
}

/// The `constraints` section.
///
/// The thread ceiling is the only machine-dependent constraint: it is the
/// published ceiling, bounded by the machine's own logical thread count.
pub fn constraints_section(hardware: &HardwareProfile) -> Value {
    Value::object([
        (
            "max_control_bound".to_owned(),
            Value::Int(constraints::MAX_CONTROL_BOUND as i64),
        ),
        (
            "max_region_nesting".to_owned(),
            Value::Int(constraints::MAX_REGION_NESTING as i64),
        ),
        (
            "max_graph_nodes".to_owned(),
            Value::Int(constraints::MAX_GRAPH_NODES as i64),
        ),
        (
            "max_request_bytes".to_owned(),
            Value::Int(constraints::MAX_REQUEST_BYTES as i64),
        ),
        (
            "max_events_buffered".to_owned(),
            Value::Int(constraints::MAX_EVENTS_BUFFERED as i64),
        ),
        (
            "default_threads".to_owned(),
            Value::Int(constraints::DEFAULT_THREADS as i64),
        ),
        (
            "max_threads".to_owned(),
            Value::Int(
                constraints::max_threads(hardware.cpu.threads_logical) as i64,
            ),
        ),
        ("min_tier".to_owned(), Value::string(constraints::MIN_TIER)),
        (
            "data_source_max_prefetch".to_owned(),
            Value::Int(constraints::DATA_SOURCE_MAX_PREFETCH as i64),
        ),
        ("notes".to_owned(), Value::string(constraints::NOTES)),
    ])
}

/// The `formats` section.
pub fn formats_section() -> Value {
    Value::Array(
        formats::FORMATS
            .iter()
            .map(|format| {
                Value::object([
                    ("kind".to_owned(), Value::string(format.kind)),
                    (
                        "extension".to_owned(),
                        Value::string(format.extension),
                    ),
                    ("magic".to_owned(), Value::string(format.magic_escaped())),
                    ("version".to_owned(), Value::string(format.version)),
                    ("readable".to_owned(), Value::Bool(format.readable)),
                    ("writable".to_owned(), Value::Bool(format.writable)),
                ])
            })
            .collect(),
    )
}

/// The `quantization_schemes` section.
pub fn quantisation_section() -> Value {
    Value::Array(
        quantisation::SCHEMES
            .iter()
            .map(|scheme| {
                Value::object([
                    ("id".to_owned(), Value::string(scheme.id)),
                    ("bits".to_owned(), Value::Int(scheme.bits as i64)),
                    (
                        "group".to_owned(),
                        match scheme.group {
                            Some(group) => Value::Int(group as i64),
                            None => Value::Null,
                        },
                    ),
                    (
                        "zero_point".to_owned(),
                        Value::Bool(scheme.zero_point),
                    ),
                ])
            })
            .collect(),
    )
}

/// The `benchmarks` section.
pub fn benchmarks_section() -> Value {
    Value::Array(
        benchmarks::GROUPS
            .iter()
            .map(|group| {
                Value::object([
                    ("group".to_owned(), Value::string(group.group)),
                    (
                        "id_prefix".to_owned(),
                        Value::string(group.id_prefix),
                    ),
                    ("measures".to_owned(), Value::string(group.measures)),
                    (
                        "metrics".to_owned(),
                        Value::Array(
                            group
                                .metrics
                                .iter()
                                .map(|metric| Value::string(*metric))
                                .collect(),
                        ),
                    ),
                    (
                        "target_profiles".to_owned(),
                        Value::Array(
                            group
                                .target_profiles
                                .iter()
                                .map(|profile| Value::string(*profile))
                                .collect(),
                        ),
                    ),
                    (
                        "published_ids".to_owned(),
                        Value::Array(
                            group
                                .published_ids
                                .iter()
                                .map(|id| Value::string(*id))
                                .collect(),
                        ),
                    ),
                ])
            })
            .collect(),
    )
}

/// Renders an optional integer, or `null` when the fact is absent.
fn optional_int(value: Option<u64>) -> Value {
    match value {
        Some(value) => Value::Int(value as i64),
        None => Value::Null,
    }
}
