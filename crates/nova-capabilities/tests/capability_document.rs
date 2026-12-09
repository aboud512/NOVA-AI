//! Conformance tests for the `nova.capabilities/1` document.
//!
//! The obligations come from `AGENT_CAPABILITY_DISCOVERY_SPEC.md`: the
//! document has ten sections, the catalogue is authoritative, every error
//! code is registered, every effect is published, `.nir` is never writable,
//! and the document carries no wall-clock time and no random value.

use nova_canonical::{parse, to_canonical_string, Value};
use nova_capabilities::document::CapabilityDocument;
use nova_capabilities::hardware::PROFILE_HP_SKY;
use nova_capabilities::operations::OperationTier;
use nova_capabilities::{benchmarks, constraints, formats, operations, quantisation, types};

/// The discovery specification, read at run time so the tests cannot drift
/// away from the document they enforce.
const DISCOVERY_SPEC: &str = include_str!("../../../AGENT_CAPABILITY_DISCOVERY_SPEC.md");

/// The benchmark plan, read at run time.
const BENCHMARK_PLAN: &str = include_str!("../../../BENCHMARK_PLAN.md");

/// The error-code registry, read at run time.
const ERROR_CODES: &str = include_str!("../../../AGENT_ERROR_CODES.md");

/// The document under test, built once.
fn document() -> CapabilityDocument {
    CapabilityDocument::detect()
}

/// The document's canonical text.
fn canonical() -> String {
    document().to_canonical_string()
}

/// The document's value.
fn value() -> Value {
    document().to_value()
}

#[test]
fn the_document_parses_as_a_canonical_value() {
    let text = canonical();
    let parsed = parse(&text).expect("the document must parse as canonical JSON");
    // A canonical document round-trips: writing the parsed value produces
    // exactly the same bytes.
    assert_eq!(to_canonical_string(&parsed), text);
}

#[test]
fn the_schema_identifier_is_exact() {
    assert_eq!(
        value().get("schema").and_then(Value::as_str),
        Some("nova.capabilities/1")
    );
}

#[test]
fn all_ten_sections_are_present() {
    let document = value();
    for section in [
        "schema",
        "generated_at_ms",
        "versions",
        "hardware",
        "operations",
        "types",
        "constraints",
        "formats",
        "quantization_schemes",
        "benchmarks",
    ] {
        assert!(
            document.get(section).is_some(),
            "the section `{section}` is missing from the document"
        );
    }
    // Exactly ten: no hidden sections.
    assert_eq!(document.as_object_keys().len(), 10);
}

#[test]
fn the_versions_section_carries_every_version() {
    let document = value();
    let versions = document.get("versions").expect("the versions section");
    for key in [
        "capabilities",
        "request_schema",
        "ir_schema",
        "type_system",
        "effect_set",
        "resource_descriptor",
        "toolchain",
        "catalogue",
    ] {
        assert!(versions.get(key).is_some(), "the version `{key}` is missing");
    }
    // The type-system version comes from the shared vocabulary.
    assert_eq!(
        versions.get("type_system").and_then(Value::as_str),
        Some(nova_types::TYPE_SYSTEM_VERSION)
    );
}

#[test]
fn the_ir_container_is_never_writable() {
    let document = value();
    let formats = document.get("formats").expect("the formats section");
    let entries = formats.as_array();
    let nir = entries
        .iter()
        .find(|entry| entry.get("extension").and_then(Value::as_str) == Some(".nir"))
        .expect("the .nir format must be published");
    assert_eq!(nir.get("writable"), Some(&Value::Bool(false)));
    assert_eq!(nir.get("readable"), Some(&Value::Bool(true)));
    // No published format is writable other than the four artefact kinds.
    let writable: Vec<&str> = entries
        .iter()
        .filter(|entry| entry.get("writable") == Some(&Value::Bool(true)))
        .filter_map(|entry| entry.get("extension").and_then(Value::as_str))
        .collect();
    assert_eq!(writable, [".nvm", ".nvt", ".nvd", ".nvc"]);
}

#[test]
fn the_quantisation_schemes_are_exactly_the_three_published_ones() {
    let document = value();
    let schemes = document
        .get("quantization_schemes")
        .expect("the quantisation section")
        .as_array();
    assert_eq!(schemes.len(), 3);
    let ids: Vec<&str> = schemes
        .iter()
        .filter_map(|scheme| scheme.get("id").and_then(Value::as_str))
        .collect();
    assert_eq!(ids, ["int8_sym", "int4_sym_g128", "int4_affine_g64"]);
    // The published values.
    assert_eq!(schemes[0].get("bits"), Some(&Value::Int(8)));
    assert_eq!(schemes[0].get("group"), Some(&Value::Null));
    assert_eq!(schemes[0].get("zero_point"), Some(&Value::Bool(false)));
    assert_eq!(schemes[1].get("bits"), Some(&Value::Int(4)));
    assert_eq!(schemes[1].get("group"), Some(&Value::Int(128)));
    assert_eq!(schemes[2].get("group"), Some(&Value::Int(64)));
    assert_eq!(schemes[2].get("zero_point"), Some(&Value::Bool(true)));
}

#[test]
fn the_hardware_profile_matches_detection_on_this_machine() {
    let hardware = document().hardware;
    // The features are what `std::arch` reports on this machine.
    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(hardware.features.sse2, std::arch::is_x86_feature_detected!("sse2"));
        assert_eq!(
            hardware.features.sse41,
            std::arch::is_x86_feature_detected!("sse4.1")
        );
        assert_eq!(hardware.features.avx, std::arch::is_x86_feature_detected!("avx"));
        assert_eq!(hardware.features.avx2, std::arch::is_x86_feature_detected!("avx2"));
        assert_eq!(hardware.features.fma, std::arch::is_x86_feature_detected!("fma"));
        assert_eq!(hardware.features.f16c, std::arch::is_x86_feature_detected!("f16c"));
        assert_eq!(
            hardware.features.avx512f,
            std::arch::is_x86_feature_detected!("avx512f")
        );
    }
    // The vendor and the core count come from /proc/cpuinfo.
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").expect("/proc/cpuinfo");
    assert!(cpuinfo.contains(&hardware.cpu.vendor));
    assert_eq!(hardware.cpu.threads_logical as usize, cpuinfo.lines().filter(|line| line.starts_with("processor")).count());
    assert!(hardware.cpu.cores_physical > 0);
    assert!(!hardware.cpu.model.is_empty());
}

#[test]
fn the_tiers_are_in_ascending_order() {
    let hardware = document().hardware;
    // Scalar is always present; SSE2 is the x86-64 baseline; AVX2 appears
    // only when detected.
    let mut expected = vec!["scalar"];
    if hardware.features.sse2 {
        expected.push("sse2");
    }
    if hardware.features.avx2 {
        expected.push("avx2");
    }
    if hardware.features.avx512f {
        expected.push("avx512f");
    }
    assert_eq!(hardware.tiers, expected);
    assert_eq!(hardware.max_tier, *hardware.tiers.last().unwrap());
    // The order is the semantic order of the tier vocabulary.
    let positions: Vec<usize> = hardware
        .tiers
        .iter()
        .map(|tier| nova_types::Tier::ALL.iter().position(|known| known.as_str() == *tier).unwrap())
        .collect();
    let mut sorted = positions.clone();
    sorted.sort_unstable();
    assert_eq!(positions, sorted, "the tiers are not in ascending order");
}

#[test]
fn the_max_tier_is_the_fastest_detected_tier() {
    let hardware = document().hardware;
    if hardware.features.avx512f {
        assert_eq!(hardware.max_tier, "avx512f");
    } else if hardware.features.avx2 {
        assert_eq!(hardware.max_tier, "avx2");
    } else if hardware.features.sse2 {
        assert_eq!(hardware.max_tier, "sse2");
    } else {
        assert_eq!(hardware.max_tier, "scalar");
    }
}

#[test]
fn the_avx512_field_exists_and_matches_detection() {
    let document = value();
    let features = document
        .get("hardware")
        .and_then(|hardware| hardware.get("features"))
        .expect("the features block");
    let avx512f = features.get("avx512f").expect("the avx512f field");
    #[cfg(target_arch = "x86_64")]
    let detected = std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    let detected = false;
    assert_eq!(avx512f, &Value::Bool(detected));
}

#[test]
fn the_profile_identifier_is_honest() {
    let hardware = document().hardware;
    // The profile is HP-SKY only if the machine's own published
    // characteristics match it; otherwise it is UNKNOWN.
    let vendor = hardware.cpu.vendor.as_str();
    let model = hardware.cpu.model.as_str();
    let matches = vendor == "GenuineIntel"
        && model.contains("i5-7200U")
        && hardware.features.avx2
        && hardware.features.fma
        && !hardware.features.avx512f
        && hardware
            .ram_total_bytes
            .map(|bytes| {
                let sixteen = 16 * 1024 * 1024 * 1024u64;
                let tolerance = 4 * 1024 * 1024 * 1024u64;
                (sixteen.saturating_sub(tolerance)..=sixteen + tolerance).contains(&bytes)
            })
            .unwrap_or(false);
    if matches {
        assert_eq!(hardware.profile_id, PROFILE_HP_SKY);
    } else {
        assert_eq!(hardware.profile_id, "UNKNOWN");
    }
}

#[test]
fn the_high_tier_operations_exist() {
    let ids = operations::ids();
    for id in [
        "describe_model",
        "build_graph",
        "configure_inference",
        "configure_training",
        "run_benchmark",
        "inspect",
        "inference.prefill",
        "inference.decode_step",
        "training.step",
        "training.checkpoint",
        "data.stream",
    ] {
        assert!(ids.contains(&id), "the operation `{id}` is not published");
    }
}

#[test]
fn the_low_tier_operations_exist() {
    let ids = operations::ids();
    for id in [
        "const.scalar",
        "const.shape",
        "shape.reshape",
        "shape.slice",
        "shape.transpose",
        "arith.add",
        "arith.sub",
        "arith.mul",
        "arith.div",
        "reduce.sum",
        "reduce.mean",
        "reduce.max",
        "reduce.min",
        "norm.rms",
        "norm.layer",
        "act.relu",
        "act.gelu",
        "act.silu",
        "act.swiglu",
        "act.sigmoid",
        "act.tanh",
        "act.softmax",
        "matmul.gemm",
        "matmul.gemv",
        "matmul.bmm",
        "attn.scaled_dot_product",
        "attn.causal_mask",
        "rope.apply",
        "embed.lookup",
        "cast.to_f32",
        "cast.to_i32",
        "cast.to_storage",
        "quant.quantize",
        "quant.dequantize",
        "mem.alloc",
        "mem.free",
        "mem.copy",
        "rand.uniform",
        "rand.normal",
    ] {
        assert!(ids.contains(&id), "the operation `{id}` is not published");
    }
}

#[test]
fn every_operation_id_is_unique() {
    let mut ids = operations::ids();
    let count = ids.len();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), count, "an operation id is published twice");
}

#[test]
fn no_prohibited_operation_is_published() {
    // The IR container is read-only for agents: there is no operation that
    // authors, emits or writes a `.nir` module.
    for operation in operations::OPERATIONS {
        assert!(
            !operation.id.contains("author")
                && !operation.id.contains("emit_nir")
                && !operation.id.contains("write_nir"),
            "the operation `{}` publishes IR authoring",
            operation.id
        );
    }
    // Every operation is in the catalogue: nothing is hidden from it.
    let published = operations::ids();
    let document = value();
    let in_document = document
        .get("operations")
        .expect("the operations section")
        .as_array()
        .iter()
        .filter_map(|entry| entry.get("id").and_then(Value::as_str))
        .collect::<Vec<&str>>();
    assert_eq!(in_document, published);
}

#[test]
fn every_effect_is_in_the_published_effect_set() {
    for operation in operations::OPERATIONS {
        for effect in operation.effects {
            assert!(
                nova_types::EFFECTS.contains(&effect.as_str()),
                "the operation `{}` declares the unpublished effect `{}`",
                operation.id,
                effect.as_str()
            );
        }
    }
}

#[test]
fn every_error_code_is_registered() {
    for operation in operations::OPERATIONS {
        for code in operation.errors {
            assert!(
                nova_errors::lookup(code).is_some(),
                "the operation `{}` declares the unregistered code `{code}`",
                operation.id
            );
            // The code is registered in the published registry document too.
            assert!(
                ERROR_CODES.contains(code),
                "the code `{code}` does not appear in AGENT_ERROR_CODES.md"
            );
        }
    }
}

#[test]
fn every_min_tier_is_recognised() {
    for operation in operations::OPERATIONS {
        assert!(
            nova_types::Tier::parse(operation.min_tier.as_str()).is_some(),
            "the operation `{}` declares the unknown tier `{}`",
            operation.id,
            operation.min_tier.as_str()
        );
    }
}

#[test]
fn the_format_magic_bytes_are_exact() {
    for format in formats::FORMATS {
        let bytes = format.magic_bytes();
        assert_eq!(bytes.len(), 4, "the magic of `{}` is not four bytes", format.kind);
        assert_eq!(&bytes[..3], format.magic.as_bytes());
        assert_eq!(bytes[3], 0x01, "the version discriminator of `{}`", format.kind);
        // The escaped form is what the specification publishes.
        assert_eq!(format.magic_escaped(), format!("{}\\x01", format.magic));
    }
    // The five published formats.
    assert_eq!(formats::FORMATS.len(), 5);
    let extensions: Vec<&str> = formats::FORMATS.iter().map(|f| f.extension).collect();
    assert_eq!(extensions, [".nvm", ".nvt", ".nvd", ".nvc", ".nir"]);
}

#[test]
fn the_format_magic_bytes_match_the_published_specification() {
    // The specification publishes the magic of every format as a JSON string
    // literal, in which the backslash of the escape sequence is itself
    // escaped — `"NVM\\x01"`. The canonical writer escapes a backslash the
    // same way, so the document's bytes carry that identical text, and the
    // decoded value carries one backslash.
    let document = canonical();
    for format in formats::FORMATS {
        let json_source = format!("{}\\\\x01", format.magic);
        assert!(
            DISCOVERY_SPEC.contains(&json_source),
            "the magic `{json_source}` does not appear in the discovery specification"
        );
        assert!(
            document.contains(&json_source),
            "the magic `{json_source}` does not appear in the canonical document"
        );
        assert_eq!(format.magic_escaped(), format!("{}\\x01", format.magic));
    }
}

#[test]
fn the_constraints_match_the_exported_constants() {
    // The local binding is named `published_doc` and not `document`, so that
    // the `document()` helper stays reachable below.
    let published_doc = value();
    let published = published_doc
        .get("constraints")
        .expect("the constraints section");
    assert_eq!(
        published.get("max_control_bound"),
        Some(&Value::Int(constraints::MAX_CONTROL_BOUND as i64))
    );
    assert_eq!(
        published.get("max_region_nesting"),
        Some(&Value::Int(constraints::MAX_REGION_NESTING as i64))
    );
    assert_eq!(
        published.get("max_graph_nodes"),
        Some(&Value::Int(constraints::MAX_GRAPH_NODES as i64))
    );
    assert_eq!(
        published.get("max_request_bytes"),
        Some(&Value::Int(constraints::MAX_REQUEST_BYTES as i64))
    );
    assert_eq!(
        published.get("max_events_buffered"),
        Some(&Value::Int(constraints::MAX_EVENTS_BUFFERED as i64))
    );
    assert_eq!(
        published.get("default_threads"),
        Some(&Value::Int(constraints::DEFAULT_THREADS as i64))
    );
    assert_eq!(published.get("min_tier").and_then(Value::as_str), Some(constraints::MIN_TIER));
    assert_eq!(
        published.get("data_source_max_prefetch"),
        Some(&Value::Int(constraints::DATA_SOURCE_MAX_PREFETCH as i64))
    );
    assert_eq!(published.get("notes").and_then(Value::as_str), Some(constraints::NOTES));
    // The thread ceiling never exceeds the published ceiling, and never
    // exceeds the machine's own thread count.
    let effective = published
        .get("max_threads")
        .and_then(Value::as_int)
        .expect("the max_threads field") as u32;
    assert!(effective <= constraints::MAX_THREADS);
    assert!(effective <= document().hardware.cpu.threads_logical);
    assert_eq!(
        effective,
        constraints::max_threads(document().hardware.cpu.threads_logical)
    );
}

#[test]
fn the_constraints_match_the_published_specification() {
    // Every published value appears in the discovery specification, so the
    // document cannot drift from the contract it enforces.
    for value in [
        constraints::MAX_CONTROL_BOUND.to_string(),
        constraints::MAX_REGION_NESTING.to_string(),
        constraints::MAX_GRAPH_NODES.to_string(),
        constraints::MAX_REQUEST_BYTES.to_string(),
        constraints::MAX_EVENTS_BUFFERED.to_string(),
        constraints::DEFAULT_THREADS.to_string(),
        constraints::MAX_THREADS.to_string(),
        constraints::DATA_SOURCE_MAX_PREFETCH.to_string(),
    ] {
        assert!(
            DISCOVERY_SPEC.contains(&value),
            "the constraint `{value}` does not appear in the discovery specification"
        );
    }
    assert!(DISCOVERY_SPEC.contains(constraints::MIN_TIER));
    assert!(DISCOVERY_SPEC.contains(constraints::NOTES));
}

#[test]
fn the_types_section_matches_the_lattice() {
    let document = value();
    let published = document.get("types").expect("the types section");
    let scalars: Vec<&str> = published
        .get("scalars")
        .expect("the scalars")
        .as_array()
        .iter()
        .filter_map(|entry| entry.as_str())
        .collect();
    assert_eq!(scalars, types::scalars());
    // Every scalar is a known scalar type of the lattice.
    for scalar in &scalars {
        assert!(
            nova_types::ScalarType::ALL
                .iter()
                .any(|known| known.as_str() == *scalar),
            "the scalar `{scalar}` is not in the lattice"
        );
    }
    let storage: Vec<&str> = published
        .get("storage_elements")
        .expect("the storage elements")
        .as_array()
        .iter()
        .filter_map(|entry| entry.as_str())
        .collect();
    assert_eq!(storage, types::storage_elements());
    let symbols: Vec<&str> = published
        .get("shape_symbols")
        .expect("the shape symbols")
        .as_array()
        .iter()
        .filter_map(|entry| entry.as_str())
        .collect();
    assert_eq!(symbols, types::shape_symbols());
    // The reserved `Grad` constructor is not in the catalogue.
    let constructors: Vec<&str> = published
        .get("constructors")
        .expect("the constructors")
        .as_array()
        .iter()
        .filter_map(|entry| entry.as_str())
        .collect();
    assert_eq!(constructors, ["Option", "Result"]);
    assert!(!constructors.contains(&"Grad"));
}

#[test]
fn every_conversion_is_between_published_types() {
    for conversion in types::CONVERSIONS {
        let from = nova_types::ScalarType::ALL
            .iter()
            .find(|scalar| scalar.as_str() == conversion.from);
        let to = nova_types::ScalarType::ALL
            .iter()
            .find(|scalar| scalar.as_str() == conversion.to);
        assert!(from.is_some(), "`{}` is not a scalar type", conversion.from);
        assert!(to.is_some(), "`{}` is not a scalar type", conversion.to);
        // An explicit conversion names the operation that performs it.
        if let Some(op) = conversion.op {
            assert!(
                operations::lookup(op).is_some(),
                "the conversion names the unpublished operation `{op}`"
            );
        }
    }
}

#[test]
fn the_document_is_byte_reproducible() {
    // The canonical writer is a pure function of its value: the same
    // profile always produces the same bytes.
    let profile = document().hardware;
    let first = CapabilityDocument::for_hardware(profile.clone()).to_canonical_string();
    let second = CapabilityDocument::for_hardware(profile.clone()).to_canonical_string();
    assert_eq!(first, second, "two builds of the document differ");
}

#[test]
fn two_detections_agree_except_the_advisory_available_memory() {
    // `ram_available_bytes` is *the currently available amount at discovery
    // time* and is advisory by definition (AGENT_CAPABILITY_DISCOVERY_SPEC
    // §3.2), so it is the one figure that moves between two detections.
    // Every other detected field is stable.
    let first = document();
    let second = document();
    assert_eq!(first.generated_at_ms, second.generated_at_ms);
    assert_eq!(first.hardware.arch, second.hardware.arch);
    assert_eq!(first.hardware.cpu, second.hardware.cpu);
    assert_eq!(first.hardware.features, second.hardware.features);
    assert_eq!(first.hardware.tiers, second.hardware.tiers);
    assert_eq!(first.hardware.max_tier, second.hardware.max_tier);
    assert_eq!(first.hardware.cache, second.hardware.cache);
    assert_eq!(first.hardware.os, second.hardware.os);
    assert_eq!(first.hardware.profile_id, second.hardware.profile_id);
    assert_eq!(
        first.hardware.ram_total_bytes, second.hardware.ram_total_bytes
    );
}

#[test]
fn the_document_carries_no_wall_clock_time() {
    // The default offset is zero: a monotonic offset, never a wall clock.
    assert_eq!(value().get("generated_at_ms"), Some(&Value::Int(0)));
    // The document contains no date-shaped string and no time-of-day.
    let text = canonical();
    assert!(!text.contains("20:"));
    assert!(!text.contains("T00:"));
    assert!(!text.contains("1970"));
}

#[test]
fn the_benchmark_catalogue_only_names_published_identifiers() {
    for group in benchmarks::GROUPS {
        for id in group.published_ids {
            assert!(
                BENCHMARK_PLAN.contains(id),
                "the benchmark identifier `{id}` does not appear in BENCHMARK_PLAN.md"
            );
            // Every identifier carries its group's namespace.
            assert!(
                id.starts_with(group.id_prefix),
                "the identifier `{id}` does not carry the namespace `{}`",
                group.id_prefix
            );
        }
        // The namespace itself is published.
        assert!(
            BENCHMARK_PLAN.contains(group.id_prefix),
            "the namespace `{}` does not appear in BENCHMARK_PLAN.md",
            group.id_prefix
        );
    }
}

#[test]
fn the_benchmark_catalogue_covers_the_published_groups() {
    let groups: Vec<&str> = benchmarks::GROUPS
        .iter()
        .map(|group| group.group)
        .collect();
    assert_eq!(
        groups,
        [
            "compiler",
            "runtime",
            "memory",
            "tensor",
            "inference",
            "training",
            "format"
        ]
    );
    // Every group appears in the plan.
    for group in &groups {
        assert!(
            BENCHMARK_PLAN.contains(group),
            "the group `{group}` does not appear in BENCHMARK_PLAN.md"
        );
    }
}

#[test]
fn the_operations_carry_tiers_effects_and_errors() {
    let document = value();
    let published = document
        .get("operations")
        .expect("the operations section")
        .as_array();
    assert_eq!(published.len(), operations::OPERATIONS.len());
    for entry in published {
        for field in [
            "id",
            "title",
            "tier",
            "since",
            "deprecated",
            "summary",
            "signature",
            "effects",
            "requires_hardware",
            "resources",
            "errors",
            "notes",
        ] {
            assert!(
                entry.get(field).is_some(),
                "the operation `{}` is missing the field `{field}`",
                entry.get("id").and_then(Value::as_str).unwrap_or("?")
            );
        }
        let tier = entry.get("tier").and_then(Value::as_str).unwrap();
        assert!(tier == "high" || tier == "low");
    }
}

#[test]
fn the_tier_split_is_the_documented_one() {
    // `build_graph` and the tensor operations are low tier; the convenience
    // operations are high tier (ADR-0022).
    assert_eq!(
        operations::lookup("build_graph").unwrap().tier,
        OperationTier::Low
    );
    assert_eq!(
        operations::lookup("describe_model").unwrap().tier,
        OperationTier::High
    );
    assert_eq!(
        operations::lookup("configure_inference").unwrap().tier,
        OperationTier::High
    );
    assert_eq!(
        operations::lookup("inspect").unwrap().tier,
        OperationTier::High
    );
}

#[test]
fn the_crate_depends_on_nothing_external() {
    // The workspace publishes no external dependency at all; the manifest of
    // this crate names only the workspace's own crates.
    let manifest = include_str!("../Cargo.toml");
    assert!(!manifest.contains("libc"));
    // The forbidden names are assembled from halves, so that this file does
    // not itself contain them literally and the repository-wide scan for
    // them stays free of false positives.
    let forbidden = [
        ["llama", "_cpp"].concat(),
        ["tor", "ch"].concat(),
        ["tensor", "flow"].concat(),
        ["ll", "vm"].concat(),
        ["ink", "well"].concat(),
    ];
    for name in forbidden {
        assert!(
            !manifest.contains(&name),
            "the manifest names the forbidden dependency `{name}`"
        );
    }
    // Every dependency is a path dependency inside the workspace.
    for line in manifest.lines() {
        let line = line.trim();
        if !line.starts_with("nova-") {
            continue;
        }
        assert!(
            line.contains("path = \"../"),
            "the dependency `{line}` is not a workspace path dependency"
        );
    }
}

#[test]
fn the_quantisation_schemes_match_the_degradation_ladder() {
    // The three schemes are the ones the memory engine's degradation ladder
    // names (MEMORY_ENGINE_SPEC.md §5.2, step D4).
    assert_eq!(quantisation::SCHEMES.len(), 3);
    assert!(quantisation::by_id("int8_sym").is_some());
    assert!(quantisation::by_id("int4_sym_g128").is_some());
    assert!(quantisation::by_id("int4_affine_g64").is_some());
    assert!(quantisation::by_id("int2_sym").is_none());
}
