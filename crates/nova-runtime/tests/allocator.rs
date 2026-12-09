//! The allocator family, the ABI contract and the runtime core
//! (Phase 4, unit P4-W1).

use nova_budget::{BudgetLevel, BudgetPath, ResourceEnvelope};
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::ModuleBuilder;
use nova_runtime::allocator::{Allocator, AllocatorKind};
use nova_runtime::{
    AbiHandle, AbiVersion, Descriptor, DescriptorError, HandleTable, Runtime, ABI_MAJOR, ABI_MINOR,
    ABI_NAME,
};
use nova_session::{GrantManifest, Grants};
use nova_types::Effect;

const MIB: u64 = 1024 * 1024;

fn envelope(limits: &[(BudgetLevel, u64)]) -> ResourceEnvelope {
    let mut envelope = ResourceEnvelope::new();
    for (level, bytes) in limits {
        envelope = envelope.with_limit(*level, *bytes);
    }
    envelope
}

fn session_path() -> BudgetPath {
    BudgetPath::of([BudgetLevel::Process, BudgetLevel::Session])
}

fn allocator() -> Allocator {
    Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]))
}

fn sample_module(effects: &[Effect]) -> nova_ir::Module {
    let mut builder = ModuleBuilder::new()
        .with_name("runtime-sample")
        .with_producer("nova-runtime-tests");
    let tensor = builder.push_type(IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(2), Dimension::Concrete(2)],
    ));
    builder.push_const(tensor, vec![0u8; 16]);
    let mut region = ModuleBuilder::region(nova_ir::regions::RegionKind::TensorGraph, None);
    region.ops = vec![nova_ir::module::OpInstance {
        op_id: "const.tensor".to_owned(),
        operands: vec![],
        results: vec![tensor],
    }];
    let function = nova_ir::module::Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![tensor],
        effects: effects.iter().copied().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    builder
        .with_effects(effects.iter().copied())
        .with_budget(MIB)
        .build()
}

#[test]
fn every_allocator_family_charges_the_ledger_before_it_hands_out_bytes() {
    for kind in AllocatorKind::ALL {
        let mut allocator = allocator();
        let handle = allocator
            .alloc(kind, 512, 64, &session_path())
            .unwrap_or_else(|error| panic!("{kind:?} must serve a request that fits: {error}"));

        // The accountant carries the charge, at every level of the path.
        assert_eq!(
            allocator.ledger().reserved_at(BudgetLevel::Session),
            handle.granted_bytes(),
            "{kind:?} must be charged to the ledger"
        );
        assert_eq!(allocator.metrics().allocations(), 1);
        assert_eq!(allocator.metrics().bytes_for(kind), handle.granted_bytes());
        assert_eq!(allocator.outstanding_reservations(), 1);
    }
}

#[test]
fn a_refusal_leaves_every_family_untouched() {
    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 1024)]));
    for kind in AllocatorKind::ALL {
        let refusal = allocator
            .alloc(kind, 4096, 64, &session_path())
            .err()
            .unwrap_or_else(|| panic!("{kind:?} must refuse a request that cannot fit"));
        assert_ne!(refusal.code, "NOVA4002");
        assert_eq!(allocator.metrics().allocations(), 0);
        assert_eq!(allocator.metrics().bytes_allocated(), 0);
        assert_eq!(allocator.outstanding_reservations(), 0);
        assert_eq!(allocator.ledger().reserved_at(BudgetLevel::Session), 0);
    }
}

#[test]
fn the_pool_recycles_without_zeroing_and_its_classes_are_bounded() {
    let mut allocator = allocator();
    let mut first = allocator
        .alloc(AllocatorKind::Pool, 64, 64, &session_path())
        .expect("the request fits");
    assert_eq!(first.granted_bytes(), 64);
    assert_eq!(allocator.pool().outstanding(), 1);

    // Fill the buffer the pool handed out, then return it to the pool.
    allocator.pool_mut().outstanding_buffers_mut()[0].bytes[0] = 0xAB;
    allocator.release(&mut first);
    assert_eq!(allocator.pool().free_buffers(), 1);

    // The next request of the same class gets the recycled buffer **as it
    // is** — the pool does not zero what it hands back.
    let _second = allocator
        .alloc(AllocatorKind::Pool, 64, 64, &session_path())
        .expect("the request fits");
    assert_eq!(
        allocator.pool().outstanding_buffers()[0].bytes[0],
        0xAB,
        "the pool must not zero a recycled buffer"
    );
}

#[test]
fn the_aligned_path_rounds_up_and_charges_the_rounding() {
    let mut allocator = allocator();
    let handle = allocator
        .alloc(AllocatorKind::Aligned, 100, 64, &session_path())
        .expect("the request fits");
    assert_eq!(handle.granted_bytes(), 128, "100 bytes round up to 128");
    assert_eq!(
        allocator.ledger().reserved_at(BudgetLevel::Session),
        128,
        "the rounding is charged to the budget"
    );
}

#[test]
fn a_request_no_pool_class_serves_falls_through_to_the_metered_fallback() {
    let mut allocator = allocator();
    let handle = allocator
        .alloc(AllocatorKind::Pool, 8192, 64, &session_path())
        .expect("the request fits the budget");
    assert_eq!(
        handle.kind(),
        AllocatorKind::Fallback,
        "the fallback path serves what the pool cannot"
    );
    assert_eq!(allocator.metrics().bytes_for(AllocatorKind::Fallback), 8192);
}

#[test]
fn the_scratch_block_is_released_at_region_exit() {
    let mut allocator = allocator();
    let path = BudgetPath::of([
        BudgetLevel::Process,
        BudgetLevel::Session,
        BudgetLevel::Operation,
    ]);
    let mut handle = allocator
        .alloc(AllocatorKind::Scratch, 4096, 64, &path)
        .expect("the region fits");
    assert_eq!(handle.granted_bytes(), 4096);
    assert_eq!(
        allocator.ledger().reserved_at(BudgetLevel::Session),
        4096,
        "the scratch block is charged"
    );
    let released = allocator.release(&mut handle);
    assert_eq!(released, 4096);
    assert_eq!(allocator.ledger().reserved_at(BudgetLevel::Session), 0);
}

#[test]
fn the_metrics_report_the_runtime_bookkeeping_and_take_no_measurement() {
    let mut allocator = allocator();
    let mut first = allocator
        .alloc(AllocatorKind::Arena, 1024, 64, &session_path())
        .expect("the request fits");
    let mut second = allocator
        .alloc(AllocatorKind::Pool, 256, 64, &session_path())
        .expect("the request fits");

    assert_eq!(allocator.metrics().allocations(), 2);
    assert_eq!(allocator.metrics().bytes_allocated(), 1280);
    assert_eq!(allocator.metrics().outstanding_bytes(), 1280);
    assert_eq!(allocator.metrics().peak_outstanding_bytes(), 1280);
    assert_eq!(allocator.metrics().bytes_for(AllocatorKind::Arena), 1024);
    assert_eq!(allocator.metrics().bytes_for(AllocatorKind::Pool), 256);

    allocator.release(&mut first);
    allocator.release(&mut second);
    assert_eq!(allocator.metrics().bytes_released(), 1280);
    assert_eq!(allocator.metrics().outstanding_bytes(), 0);
}

#[test]
fn the_abi_version_line_and_its_refusal() {
    assert_eq!(ABI_NAME, "NOVA ABI v0");
    assert_eq!(ABI_MAJOR, 0);
    assert_eq!(ABI_MINOR, 0);
    assert!(AbiVersion::check(AbiVersion { major: 0, minor: 0 }).is_ok());
    assert!(AbiVersion::check(AbiVersion { major: 0, minor: 7 }).is_ok(), "a newer minor is tolerated");
    let refusal = AbiVersion::check(AbiVersion { major: 1, minor: 0 }).err().expect("a major mismatch is refused");
    assert_eq!(refusal.code, "NOVA6005");
}

#[test]
fn the_handle_encoding_round_trips_and_detects_a_stale_handle() {
    let handle = AbiHandle::new(7, 3);
    assert_eq!(AbiHandle::decode(handle.encode()), handle);
    assert!(AbiHandle::NULL.is_null());
    assert!(!handle.is_null());

    let mut table = HandleTable::new();
    let issued = table.issue();
    assert!(table.is_live(issued));
    assert!(table.release(issued));
    assert!(!table.is_live(issued), "a released handle is no longer live");
    let reused = table.issue();
    assert_eq!(reused.index, issued.index);
    assert_ne!(reused.generation, issued.generation, "the generation moves on reuse");
    assert!(!table.is_live(issued), "the stale handle is detected");
}

#[test]
fn the_descriptor_invariants_are_checked() {
    let handle = AbiHandle::new(1, 1);
    assert!(Descriptor::new(64, 64, handle).is_ok());
    assert_eq!(
        Descriptor::new(64, 64, AbiHandle::NULL).err(),
        Some(DescriptorError::NullHandle),
    );
    assert!(matches!(
        Descriptor::new(64, 0, handle).err(),
        Some(DescriptorError::InvalidAlignment(0)),
    ));
    assert!(matches!(
        Descriptor::new(64, 48, handle).err(),
        Some(DescriptorError::InvalidAlignment(48)),
    ));
    assert!(matches!(
        Descriptor::new(u64::MAX, 64, handle).err(),
        Some(DescriptorError::SizeOutOfBounds(_)),
    ));
    assert!(matches!(
        Descriptor::new(65, 64, handle).err(),
        Some(DescriptorError::SizeNotAligned(65)),
    ));
}

#[test]
fn the_runtime_core_loads_a_validated_module_and_checks_its_capabilities() {
    let module = sample_module(&[Effect::Pure]);
    let runtime = Runtime::load_and_validate(module, &envelope(&[(BudgetLevel::Session, MIB)]))
        .expect("a valid module loads");
    assert_eq!(runtime.module().functions.len(), 1);

    let mut grants = Grants::empty();
    grants
        .install(&GrantManifest::with_effects([Effect::Pure]))
        .expect("the manifest installs");
    assert!(runtime.check_capabilities(&grants).is_ok());

    // A module that declares an effect the session does not grant is
    // refused before execution starts.
    let module = sample_module(&[Effect::Pure, Effect::Mem]);
    let runtime = Runtime::load_and_validate(module, &envelope(&[(BudgetLevel::Session, MIB)]))
        .expect("the module itself is valid");
    let refusal = runtime
        .check_capabilities(&grants)
        .err()
        .expect("the `mem` effect is not granted");
    assert_eq!(refusal.code, "NOVA3002");
}

#[test]
fn the_runtime_core_refuses_a_module_that_does_not_validate() {
    let mut module = sample_module(&[Effect::Pure]);
    // Break the module: the op's result type is absent from the table.
    module.functions[0].regions[0].ops[0].results = vec![99];
    let outcome = Runtime::load_and_validate(module, &envelope(&[(BudgetLevel::Session, MIB)]));
    assert!(outcome.is_err(), "an invalid module is refused");
}

/// Removes the comments from a source file, so that a scan looks at the
/// code and not at the prose that names what is absent.
fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    let mut in_line = false;
    let mut in_block = false;
    while let Some(character) = chars.next() {
        if in_line {
            if character == '\n' {
                in_line = false;
                out.push('\n');
            }
            continue;
        }
        if in_block {
            if character == '*' && chars.peek() == Some(&'/') {
                chars.next();
                in_block = false;
            }
            continue;
        }
        if character == '/' && chars.peek() == Some(&'/') {
            chars.next();
            in_line = true;
            continue;
        }
        if character == '/' && chars.peek() == Some(&'*') {
            chars.next();
            in_block = true;
            continue;
        }
        out.push(character);
    }
    out
}

#[test]
fn the_crate_carries_no_unsafe_no_libc_and_no_binary_abi_surface() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut checked = 0usize;
    for entry in std::fs::read_dir(root.join("src")).expect("the sources are readable") {
        let path = entry.expect("the directory entry is readable").path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("rs") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("the source is readable");
        checked += 1;
        // The **code** is scanned, not the prose: a comment may name
        // `libc` or `extern "C"` to say that they are not used.
        let code = strip_comments(&text);
        for forbidden in ["unsafe {", "libc", "extern \"C\"", "repr(C)"] {
            assert!(
                !code.contains(forbidden),
                "{} must not contain `{forbidden}`",
                path.display()
            );
        }
    }
    assert!(checked >= 8, "every source file is checked");

    // The manifest names path dependencies only.
    let manifest = std::fs::read_to_string(root.join("Cargo.toml")).expect("the manifest is readable");
    assert!(!manifest.contains("libc"));
    assert!(!manifest.contains("[dependencies."));
    assert!(manifest.contains("nova-budget = { path = \"../nova-budget\" }"));
}

#[test]
fn the_crate_takes_no_measurement() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for entry in std::fs::read_dir(root.join("src")).expect("the sources are readable") {
        let path = entry.expect("the directory entry is readable").path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("rs") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("the source is readable");
        let code = strip_comments(&text);
        for forbidden in ["Instant", "SystemTime", "elapsed(", "nanos"] {
            assert!(
                !code.contains(forbidden),
                "{} must not take a measurement (`{forbidden}`)",
                path.display()
            );
        }
    }
}
