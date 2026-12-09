//! F-3 — F16-resident weight representation: conformance and regression tests.
//!
//! The suite covers the twelve areas the F-3 order names:
//!
//! 1. creating F16-resident weights,
//! 2. creating F32-resident weights,
//! 3. a mixed-dtype model,
//! 4. tensor ownership,
//! 5. tensor lifetime,
//! 6. buffer reuse,
//! 7. the absence of a full F32 copy,
//! 8. architecture id 2 compatibility,
//! 9. architecture id 3 representation,
//! 10. invalid-tensor handling,
//! 11. error propagation,
//! 12. regression of the existing F32 path.
//!
//! The accounting tests use the **real** Qwen2.5-1.5B element counts
//! (as recorded in the F-1 golden baseline) but never allocate a weight:
//! `plan_resident_bytes` accounts metadata only.

use nova_tensor::dtype::{DataType, F16};
use nova_tensor::resident::{
    plan_resident_bytes, ResidentError, ResidentLayout, ResidentPlanEntry, ResidentTensor,
    ResidentWeights, StoragePlan, WeightOwner, WeightRole,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// A deterministic binary16 payload of `count` elements.
fn f16_payload(count: usize) -> Vec<u16> {
    (0..count).map(|i| 0x3c00u16 ^ (i as u16 & 0x03ff)).collect()
}

/// A deterministic binary32 payload of `count` elements.
fn f32_payload(count: usize) -> Vec<f32> {
    (0..count).map(|i| i as f32 * 0.5).collect()
}

fn f16_tensor(name: &str, role: WeightRole, owner: WeightOwner, shape: Vec<usize>) -> ResidentTensor {
    let elements: usize = shape.iter().product();
    ResidentTensor::new_f16(
        name,
        role,
        owner,
        ResidentLayout::PreTransposed,
        shape,
        f16_payload(elements),
    )
    .expect("the F16 tensor is well-formed")
}

fn f32_tensor(name: &str, role: WeightRole, owner: WeightOwner, shape: Vec<usize>) -> ResidentTensor {
    let elements: usize = shape.iter().product();
    ResidentTensor::new_f32(
        name,
        role,
        owner,
        ResidentLayout::RowMajor,
        shape,
        f32_payload(elements),
    )
    .expect("the F32 tensor is well-formed")
}

// ---------------------------------------------------------------------------
// 1 — F16 resident weights
// ---------------------------------------------------------------------------

#[test]
fn f16_resident_weights_are_created_without_any_f32_conversion() {
    let tensor = f16_tensor(
        "layers.0.attn.q.weight",
        WeightRole::GemmOperand,
        WeightOwner::Container,
        vec![8, 4],
    );
    assert_eq!(tensor.dtype(), DataType::F16);
    assert!(tensor.is_f16());
    assert!(!tensor.is_f32());
    assert_eq!(tensor.element_count(), 32);
    assert_eq!(tensor.resident_bytes(), 64, "F16 resident bytes = 2 per element");
    assert_eq!(tensor.as_f16().expect("f16 payload").len(), 32);
    assert!(
        tensor.as_f32().is_none(),
        "an F16-resident weight holds no F32 copy"
    );
    assert_eq!(tensor.role(), WeightRole::GemmOperand);
    assert_eq!(tensor.owner(), WeightOwner::Container);
    assert_eq!(tensor.layout(), ResidentLayout::PreTransposed);
    assert_eq!(tensor.shape(), &[8, 4]);
}

// ---------------------------------------------------------------------------
// 2 — F32 resident weights
// ---------------------------------------------------------------------------

#[test]
fn f32_resident_weights_keep_the_current_representation() {
    let tensor = f32_tensor(
        "layers.0.attn.q.bias",
        WeightRole::Small,
        WeightOwner::Container,
        vec![8],
    );
    assert_eq!(tensor.dtype(), DataType::F32);
    assert!(tensor.is_f32());
    assert_eq!(tensor.element_count(), 8);
    assert_eq!(tensor.resident_bytes(), 32, "F32 resident bytes = 4 per element");
    assert_eq!(tensor.as_f32().expect("f32 payload").len(), 8);
    assert!(tensor.as_f16().is_none());
}

// ---------------------------------------------------------------------------
// 3 — mixed dtype model
// ---------------------------------------------------------------------------

#[test]
fn a_mixed_dtype_model_holds_both_families_side_by_side() {
    let mut weights = ResidentWeights::new(3, StoragePlan::MixedF16);
    weights
        .insert(f16_tensor(
            "layers.0.attn.q.weight",
            WeightRole::GemmOperand,
            WeightOwner::Container,
            vec![4, 4],
        ))
        .expect("the big family is F16 under the mixed plan");
    weights
        .insert(f16_tensor(
            "embed.weight",
            WeightRole::Embed,
            WeightOwner::Container,
            vec![10, 4],
        ))
        .expect("the embedding is F16 under the mixed plan");
    weights
        .insert(f16_tensor(
            "embed_t",
            WeightRole::EmbedT,
            WeightOwner::Derived,
            vec![4, 10],
        ))
        .expect("the derived transpose is F16 under the mixed plan");
    weights
        .insert(f32_tensor(
            "layers.0.attn.q.bias",
            WeightRole::Small,
            WeightOwner::Container,
            vec![4],
        ))
        .expect("the small tensors stay F32 under the mixed plan");
    weights
        .insert(f32_tensor(
            "final_norm.weight",
            WeightRole::Small,
            WeightOwner::Container,
            vec![4],
        ))
        .expect("the final norm stays F32 under the mixed plan");

    assert_eq!(weights.len(), 5);
    assert_eq!(weights.architecture_id(), 3);
    assert_eq!(weights.plan(), StoragePlan::MixedF16);

    // F16 families: q (16 elements) + embed (40) + embed_t (40) = 96 elements → 192 B.
    assert_eq!(weights.f16_bytes(), 192);
    assert_eq!(weights.f32_bytes(), 32, "two small tensors of 4 elements each");
    assert_eq!(weights.total_resident_bytes(), 224);

    let accounting = weights.accounting();
    assert_eq!(accounting.f16_tensors, 3);
    assert_eq!(accounting.f32_tensors, 2);
    assert_eq!(accounting.total_bytes, 224);

    // Each tensor carries exactly one payload — the dtype is never ambiguous.
    for tensor in weights.iter() {
        match tensor.dtype() {
            DataType::F16 => {
                assert!(tensor.as_f16().is_some());
                assert!(tensor.as_f32().is_none());
            }
            DataType::F32 => {
                assert!(tensor.as_f32().is_some());
                assert!(tensor.as_f16().is_none());
            }
            other => panic!("unexpected resident dtype {other:?}"),
        }
    }

    // The R-1 layout is recorded, not re-derived: `embed_t` is the derived
    // `[hidden, vocab]` transpose beside the row-major `embed`.
    assert_eq!(
        weights.get("embed_t").expect("embed_t is resident").layout(),
        ResidentLayout::PreTransposed
    );
    assert_eq!(
        weights.get("embed_t").expect("embed_t is resident").owner(),
        WeightOwner::Derived
    );
}

// ---------------------------------------------------------------------------
// 4 — ownership
// ---------------------------------------------------------------------------

#[test]
fn tensor_ownership_is_single_and_explicit() {
    let mut weights = ResidentWeights::new(3, StoragePlan::MixedF16);
    weights
        .insert(f16_tensor(
            "layers.0.attn.q.weight",
            WeightRole::GemmOperand,
            WeightOwner::Container,
            vec![4, 4],
        ))
        .expect("first insert");

    // A second tensor with the same name would alias the same resident bytes.
    let duplicate = f16_tensor(
        "layers.0.attn.q.weight",
        WeightRole::GemmOperand,
        WeightOwner::Container,
        vec![4, 4],
    );
    let error = weights.insert(duplicate).expect_err("a duplicate name is refused");
    assert_eq!(error, ResidentError::DuplicateName("layers.0.attn.q.weight".into()));
    assert!(error.to_string().contains("layers.0.attn.q.weight"));
    assert_eq!(weights.len(), 1, "the refused insert changed nothing");
    assert_eq!(weights.total_resident_bytes(), 32);

    // Ownership is structural: the container owns the payload outright, and
    // the type is `Send + Sync` (no `Rc`, no interior mutability).
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ResidentWeights>();
    assert_send_sync::<ResidentTensor>();
}

#[test]
fn one_embedding_row_is_decoded_without_copying_the_full_tensor() {
    let mut data = Vec::with_capacity(12);
    data.extend((0..8).map(|index| 0x3c00u16 + index));
    let tensor = ResidentTensor::new_f16(
        "embed.weight",
        WeightRole::Embed,
        WeightOwner::Container,
        ResidentLayout::RowMajor,
        vec![2, 4],
        data,
    )
    .expect("the F16 tensor is well-formed");

    let mut row = [0.0f32; 4];
    tensor
        .decode_row_into_f32(1, 4, &mut row)
        .expect("the second embedding row exists");
    let expected: Vec<f32> = (4..8)
        .map(|offset| F16((0x3c00u16 + offset).to_le_bytes()).to_f32())
        .collect();
    assert_eq!(row.as_slice(), expected.as_slice());
    assert_eq!(
        tensor
            .decode_row_into_f32(2, 4, &mut row)
            .expect_err("a row outside the tensor is refused"),
        ResidentError::DecodeRowOutOfRange {
            name: "embed.weight".into(),
            row: 2,
            rows: 2,
        }
    );
    assert!(
        tensor.decode_row_into_f32(0, 3, &mut row).is_err(),
        "a destination with the wrong width is refused"
    );
    let mut narrow_row = [0.0f32; 3];
    assert_eq!(
        tensor
            .decode_row_into_f32(0, 3, &mut narrow_row)
            .expect_err("a width different from the resident row width is refused"),
        ResidentError::DecodeRowWidth {
            name: "embed.weight".into(),
            expected: 4,
            actual: 3,
        }
    );

    let mut weights = ResidentWeights::new(3, StoragePlan::MixedF16);
    weights.insert(tensor).expect("insert");
    let mut named_row = [0.0f32; 4];
    weights
        .decode_named_row_into_f32("embed.weight", 1, 4, &mut named_row)
        .expect("the named embedding row exists");
    assert_eq!(named_row.as_slice(), expected.as_slice());
    assert_eq!(
        weights
            .decode_named_row_into_f32("missing.weight", 0, 4, &mut named_row)
            .expect_err("an absent tensor is refused"),
        ResidentError::MissingTensor("missing.weight".into())
    );
}

#[test]
fn allocated_accounting_reports_retained_capacity_separately_from_logical_bytes() {
    let mut data = Vec::with_capacity(40);
    data.extend((0..32).map(|index| 0x3c00u16 ^ index));
    let tensor = ResidentTensor::new_f16(
        "layers.0.attn.q.weight",
        WeightRole::GemmOperand,
        WeightOwner::Container,
        ResidentLayout::PreTransposed,
        vec![8, 4],
        data,
    )
    .expect("the F16 tensor is well-formed");
    assert_eq!(tensor.resident_bytes(), 64);
    assert_eq!(tensor.allocated_bytes(), 80);

    let mut weights = ResidentWeights::new(3, StoragePlan::MixedF16);
    weights.insert(tensor).expect("insert");
    let accounting = weights.allocated_accounting();
    assert_eq!(accounting.f16_bytes, 80);
    assert_eq!(accounting.f32_bytes, 0);
    assert_eq!(accounting.total_bytes, 80);
    assert_eq!(accounting.f16_tensors, 1);
    assert_eq!(accounting.f32_tensors, 0);
    assert_eq!(weights.total_allocated_bytes(), 80);
    assert_eq!(weights.total_resident_bytes(), 64);
}

// ---------------------------------------------------------------------------
// 5 — lifetime
// ---------------------------------------------------------------------------

#[test]
fn tensor_lifetime_is_structural_and_moves_without_copying() {
    let mut weights = ResidentWeights::new(3, StoragePlan::MixedF16);
    weights
        .insert(f16_tensor(
            "layers.0.attn.k.weight",
            WeightRole::GemmOperand,
            WeightOwner::Container,
            vec![4, 4],
        ))
        .expect("insert");

    let resident_pointer = weights
        .get("layers.0.attn.k.weight")
        .expect("resident")
        .as_f16()
        .expect("f16 payload")
        .as_ptr();
    let resident_bytes = weights.total_resident_bytes();

    // Ownership transfer: the payload leaves the container without a copy.
    let moved = weights
        .remove("layers.0.attn.k.weight")
        .expect("the tensor is resident");
    let moved_pointer = moved.as_f16().expect("f16 payload").as_ptr();
    assert_eq!(
        resident_pointer, moved_pointer,
        "the payload moved; it was not copied"
    );
    assert_eq!(weights.len(), 0);
    assert_eq!(weights.total_resident_bytes(), 0);
    assert_eq!(moved.resident_bytes(), resident_bytes);

    // The moved-out tensor outlives the container it came from.
    drop(weights);
    assert_eq!(moved.element_count(), 16);
    assert_eq!(moved.dtype(), DataType::F16);
}

// ---------------------------------------------------------------------------
// 6 — buffer reuse
// ---------------------------------------------------------------------------

#[test]
fn a_caller_buffer_can_be_reused_for_repeated_decodes() {
    let mut weights = ResidentWeights::new(3, StoragePlan::MixedF16);
    weights
        .insert(f16_tensor(
            "layers.0.attn.v.weight",
            WeightRole::GemmOperand,
            WeightOwner::Container,
            vec![8, 8],
        ))
        .expect("insert");

    let resident_pointer = weights
        .get("layers.0.attn.v.weight")
        .expect("resident")
        .as_f16()
        .expect("f16 payload")
        .as_ptr();

    let mut scratch = vec![0.0f32; 64];
    let scratch_pointer = scratch.as_ptr();
    for _ in 0..1_000 {
        weights
            .get("layers.0.attn.v.weight")
            .expect("resident")
            .decode_into_f32(&mut scratch)
            .expect("the scratch matches the element count");
    }
    assert_eq!(scratch.as_ptr(), scratch_pointer, "the scratch was reused");
    assert_eq!(
        weights
            .get("layers.0.attn.v.weight")
            .expect("resident")
            .as_f16()
            .expect("f16 payload")
            .as_ptr(),
        resident_pointer,
        "the resident payload was not replaced by the decode"
    );
    assert_eq!(
        weights.total_resident_bytes(),
        128,
        "a decode adds no resident bytes"
    );
}

// ---------------------------------------------------------------------------
// 7 — no full F32 copy
// ---------------------------------------------------------------------------

#[test]
fn no_full_f32_copy_of_the_model_is_created() {
    let mut weights = ResidentWeights::new(3, StoragePlan::MixedF16);
    for layer in 0..2 {
        for family in ["q", "k", "v", "o"] {
            weights
                .insert(f16_tensor(
                    &format!("layers.{layer}.attn.{family}.weight"),
                    WeightRole::GemmOperand,
                    WeightOwner::Container,
                    vec![8, 8],
                ))
                .expect("insert");
        }
    }
    let f16_bytes = weights.f16_bytes();
    let f32_bytes = weights.f32_bytes();
    let total = weights.total_resident_bytes();
    assert_eq!(f16_bytes, 8 * 64 * 2);
    assert_eq!(f32_bytes, 0, "no weight was materialised in F32");
    assert_eq!(total, f16_bytes);
    assert_eq!(weights.duplicate_resident_bytes(), 0);
    assert_eq!(weights.temporary_bytes(), 0);

    // Decoding a big family into a scratch does not change the residency.
    let mut scratch = vec![0.0f32; 64];
    weights
        .get("layers.0.attn.q.weight")
        .expect("resident")
        .decode_into_f32(&mut scratch)
        .expect("decode");
    assert_eq!(weights.f16_bytes(), f16_bytes);
    assert_eq!(weights.f32_bytes(), f32_bytes);
    assert_eq!(weights.total_resident_bytes(), total);
    assert_eq!(weights.accounting().f32_tensors, 0);
}

// ---------------------------------------------------------------------------
// 8 — architecture id 2 compatibility
// ---------------------------------------------------------------------------

#[test]
fn architecture_id_2_keeps_its_f32_behaviour() {
    // ADR-0032 §3.5: the implementation is dtype-driven — an F32 payload
    // stores F32, so the id-2 fixtures keep behaving exactly as today.
    assert_eq!(StoragePlan::for_payload(DataType::F32), Some(StoragePlan::AllF32));
    assert_eq!(
        StoragePlan::AllF32.resident_dtype(WeightRole::GemmOperand),
        DataType::F32
    );
    assert_eq!(
        StoragePlan::AllF32.resident_dtype(WeightRole::Small),
        DataType::F32
    );

    let mut weights = ResidentWeights::new(2, StoragePlan::AllF32);
    weights
        .insert(f32_tensor(
            "layers.0.attn.q.weight",
            WeightRole::GemmOperand,
            WeightOwner::Container,
            vec![4, 4],
        ))
        .expect("the F32 path is unchanged");
    weights
        .insert(f32_tensor(
            "layers.0.attn.q.bias",
            WeightRole::Small,
            WeightOwner::Container,
            vec![4],
        ))
        .expect("the F32 path is unchanged");
    assert_eq!(weights.f32_bytes(), 16 * 4 + 4 * 4);
    assert_eq!(weights.f16_bytes(), 0);
    assert_eq!(weights.total_resident_bytes(), 80);

    // A big family may not silently sit in F16 under the all-F32 plan: the
    // container refuses it instead of accepting an ambiguous representation.
    let error = weights
        .insert(f16_tensor(
            "layers.1.attn.q.weight",
            WeightRole::GemmOperand,
            WeightOwner::Container,
            vec![4, 4],
        ))
        .expect_err("the all-F32 plan refuses an F16 big family");
    match error {
        ResidentError::DtypeMismatch {
            name,
            expected,
            actual,
        } => {
            assert_eq!(name, "layers.1.attn.q.weight");
            assert_eq!(expected, DataType::F32);
            assert_eq!(actual, DataType::F16);
        }
        other => panic!("unexpected error {other:?}"),
    }
    assert_eq!(weights.len(), 2, "the refused insert changed nothing");
}

// ---------------------------------------------------------------------------
// 9 — architecture id 3 representation
// ---------------------------------------------------------------------------

#[test]
fn architecture_id_3_representation_follows_adr_0032() {
    assert_eq!(
        StoragePlan::for_payload(DataType::F16),
        Some(StoragePlan::MixedF16)
    );
    assert_eq!(
        StoragePlan::MixedF16.resident_dtype(WeightRole::GemmOperand),
        DataType::F16
    );
    assert_eq!(
        StoragePlan::MixedF16.resident_dtype(WeightRole::Embed),
        DataType::F16
    );
    assert_eq!(
        StoragePlan::MixedF16.resident_dtype(WeightRole::EmbedT),
        DataType::F16
    );
    assert_eq!(
        StoragePlan::MixedF16.resident_dtype(WeightRole::Small),
        DataType::F32,
        "the small tensors stay F32-resident"
    );
    assert!(WeightRole::GemmOperand.is_f16_resident());
    assert!(WeightRole::Embed.is_f16_resident());
    assert!(WeightRole::EmbedT.is_f16_resident());
    assert!(!WeightRole::Small.is_f16_resident());

    // The role classifier follows the container naming (ADR-0032 §3.1).
    assert_eq!(
        WeightRole::from_tensor_name("layers.0.attn.q.weight"),
        Some(WeightRole::GemmOperand)
    );
    assert_eq!(
        WeightRole::from_tensor_name("layers.27.ffn.down.weight"),
        Some(WeightRole::GemmOperand)
    );
    assert_eq!(
        WeightRole::from_tensor_name("layers.3.attn.k.bias"),
        Some(WeightRole::Small)
    );
    assert_eq!(
        WeightRole::from_tensor_name("layers.3.norm.ffn.weight"),
        Some(WeightRole::Small)
    );
    assert_eq!(
        WeightRole::from_tensor_name("embed.weight"),
        Some(WeightRole::Embed)
    );
    assert_eq!(
        WeightRole::from_tensor_name("embed_t"),
        Some(WeightRole::EmbedT)
    );
    assert_eq!(
        WeightRole::from_tensor_name("final_norm.weight"),
        Some(WeightRole::Small)
    );
    assert_eq!(WeightRole::from_tensor_name("lm_head.weight"), None);
    assert_eq!(WeightRole::from_tensor_name("layers.x.attn.q.weight"), None);
    assert_eq!(WeightRole::from_tensor_name("layers.0.attn.unknown.weight"), None);

    // The small tensors stay F32 even when their container payload is F16:
    // they are decoded once, at construction, through the F-2 primitive.
    let small = ResidentTensor::new_f16_as_f32(
        "layers.0.norm.attn.weight",
        WeightRole::Small,
        WeightOwner::Container,
        ResidentLayout::RowMajor,
        vec![4],
        vec![0x3c00, 0x4000, 0x4200, 0x4400],
    )
    .expect("the small tensor is well-formed");
    assert_eq!(small.dtype(), DataType::F32);
    let values = small.as_f32().expect("f32 payload");
    assert_eq!(values[0].to_bits(), 1.0f32.to_bits());
    assert_eq!(values[1].to_bits(), 2.0f32.to_bits());
    assert_eq!(values[2].to_bits(), 3.0f32.to_bits());
    assert_eq!(values[3].to_bits(), 4.0f32.to_bits());
}

// ---------------------------------------------------------------------------
// 10 — invalid tensor handling
// ---------------------------------------------------------------------------

#[test]
fn invalid_tensors_are_rejected() {
    // Empty shape.
    let error = ResidentTensor::new_f16(
        "bad",
        WeightRole::GemmOperand,
        WeightOwner::Container,
        ResidentLayout::RowMajor,
        Vec::new(),
        Vec::new(),
    )
    .expect_err("an empty shape is refused");
    assert_eq!(error, ResidentError::EmptyShape("bad".into()));

    // Zero-sized dimension.
    let error = ResidentTensor::new_f16(
        "bad",
        WeightRole::GemmOperand,
        WeightOwner::Container,
        ResidentLayout::RowMajor,
        vec![4, 0],
        Vec::new(),
    )
    .expect_err("a zero dimension is refused");
    assert_eq!(error, ResidentError::ZeroDimension("bad".into()));

    // Shape volume overflow.
    let error = ResidentTensor::new_f16(
        "bad",
        WeightRole::GemmOperand,
        WeightOwner::Container,
        ResidentLayout::RowMajor,
        vec![usize::MAX, usize::MAX],
        Vec::new(),
    )
    .expect_err("an overflowing shape is refused");
    assert_eq!(error, ResidentError::ShapeOverflow("bad".into()));

    // Payload length differs from the shape volume.
    let error = ResidentTensor::new_f16(
        "bad",
        WeightRole::GemmOperand,
        WeightOwner::Container,
        ResidentLayout::RowMajor,
        vec![4, 4],
        vec![0x3c00; 15],
    )
    .expect_err("a payload of the wrong length is refused");
    assert_eq!(
        error,
        ResidentError::ElementCountMismatch {
            name: "bad".into(),
            expected: 16,
            actual: 15,
        }
    );

    // The same checks apply to the F32 constructor.
    let error = ResidentTensor::new_f32(
        "bad",
        WeightRole::Small,
        WeightOwner::Container,
        ResidentLayout::RowMajor,
        vec![4],
        vec![0.0; 3],
    )
    .expect_err("a payload of the wrong length is refused");
    assert_eq!(
        error,
        ResidentError::ElementCountMismatch {
            name: "bad".into(),
            expected: 4,
            actual: 3,
        }
    );

    // A decode into a wrongly sized destination is refused.
    let tensor = f16_tensor(
        "layers.0.attn.q.weight",
        WeightRole::GemmOperand,
        WeightOwner::Container,
        vec![4, 4],
    );
    let mut too_small = vec![0.0f32; 15];
    let error = tensor
        .decode_into_f32(&mut too_small)
        .expect_err("a short destination is refused");
    assert_eq!(
        error,
        ResidentError::DecodeBufferLength {
            name: "layers.0.attn.q.weight".into(),
            expected: 16,
            actual: 15,
        }
    );

    // Decoding an F32-resident weight is refused (it is already F32).
    let small = f32_tensor(
        "final_norm.weight",
        WeightRole::Small,
        WeightOwner::Container,
        vec![4],
    );
    let mut dst = vec![0.0f32; 4];
    let error = small
        .decode_into_f32(&mut dst)
        .expect_err("an F32-resident weight is not decoded");
    assert_eq!(
        error,
        ResidentError::NotF16Resident {
            name: "final_norm.weight".into(),
            dtype: DataType::F32,
        }
    );
}

// ---------------------------------------------------------------------------
// 11 — error propagation
// ---------------------------------------------------------------------------

#[test]
fn errors_propagate_with_the_tensor_name() {
    let error = ResidentError::ElementCountMismatch {
        name: "layers.4.ffn.up.weight".into(),
        expected: 10,
        actual: 3,
    };
    let text = error.to_string();
    assert!(text.contains("layers.4.ffn.up.weight"), "{text}");
    assert!(text.contains("10"), "{text}");
    assert!(text.contains('3'), "{text}");
    assert!(
        std::error::Error::source(&error).is_none(),
        "the error carries no inner cause"
    );

    // A rejected insert is transactional: the container keeps its state.
    let mut weights = ResidentWeights::new(3, StoragePlan::MixedF16);
    weights
        .insert(f16_tensor(
            "layers.0.attn.o.weight",
            WeightRole::GemmOperand,
            WeightOwner::Container,
            vec![2, 2],
        ))
        .expect("insert");
    let before = weights.accounting();
    // A small tensor may not sit in F16 under the mixed plan (ADR-0032 §3.1
    // keeps the smalls F32-resident).
    let error = weights
        .insert(f16_tensor(
            "layers.0.attn.o.bias",
            WeightRole::Small,
            WeightOwner::Container,
            vec![2],
        ))
        .expect_err("a small tensor may not be F16 under the mixed plan");
    assert!(matches!(error, ResidentError::DtypeMismatch { .. }));
    assert_eq!(weights.accounting(), before);
    assert_eq!(weights.len(), 1);
}

// ---------------------------------------------------------------------------
// 12 — regression: the existing F32 path is untouched
// ---------------------------------------------------------------------------

#[test]
fn the_representation_decodes_exactly_like_the_f2_path() {
    // Every one of the 65,536 binary16 patterns, decoded through the
    // representation, is bit-identical to `F16::to_f32`.
    let mut payload = Vec::with_capacity(1 << 16);
    for bits in 0u16..=0xffff {
        payload.push(bits);
    }
    let tensor = ResidentTensor::new_f16(
        "all_patterns",
        WeightRole::GemmOperand,
        WeightOwner::Container,
        ResidentLayout::RowMajor,
        vec![1 << 16],
        payload,
    )
    .expect("the exhaustive payload is well-formed");
    let mut decoded = vec![0.0f32; 1 << 16];
    tensor
        .decode_into_f32(&mut decoded)
        .expect("the destination matches the element count");
    for (bits, value) in decoded.iter().enumerate() {
        let expected = F16((bits as u16).to_le_bytes()).to_f32();
        assert_eq!(
            value.to_bits(),
            expected.to_bits(),
            "pattern {bits:#06x} decodes differently"
        );
    }
}

#[test]
fn the_f32_constructor_is_bit_exact_against_the_f16_constructor() {
    let payload: Vec<u16> = (0..64).map(|i| 0x3c00u16 ^ (i as u16 & 0x3ff)).collect();
    let as_f16 = ResidentTensor::new_f16(
        "same",
        WeightRole::GemmOperand,
        WeightOwner::Container,
        ResidentLayout::RowMajor,
        vec![64],
        payload.clone(),
    )
    .expect("f16 tensor");
    let as_f32 = ResidentTensor::new_f16_as_f32(
        "same",
        WeightRole::Small,
        WeightOwner::Container,
        ResidentLayout::RowMajor,
        vec![64],
        payload,
    )
    .expect("f32 tensor");
    let mut decoded = vec![0.0f32; 64];
    as_f16
        .decode_into_f32(&mut decoded)
        .expect("decode into the scratch");
    let values = as_f32.as_f32().expect("f32 payload");
    for (index, value) in values.iter().enumerate() {
        assert_eq!(
            value.to_bits(),
            decoded[index].to_bits(),
            "element {index} differs between the two constructions"
        );
    }
}

// ---------------------------------------------------------------------------
// Accounting — ADR-0032 §3.6 target, from the real element counts
// ---------------------------------------------------------------------------

/// The real Qwen2.5-1.5B (architecture id 3) element counts, as recorded in
/// the F-1 golden baseline §5.
const Q_ELEMENTS: usize = 66_060_288;
const K_ELEMENTS: usize = 11_010_048;
const V_ELEMENTS: usize = 11_010_048;
const O_ELEMENTS: usize = 66_060_288;
const GATE_ELEMENTS: usize = 385_351_680;
const UP_ELEMENTS: usize = 385_351_680;
const DOWN_ELEMENTS: usize = 385_351_680;
const EMBED_ELEMENTS: usize = 233_373_696;
const BIAS_ELEMENTS: usize = 57_344;
const NORM_ELEMENTS: usize = 86_016;
const FINAL_NORM_ELEMENTS: usize = 1_536;

/// The id-3 plan entries — the big families plus the R-1 derived `embed_t`
/// plus the small tensors.
fn id3_plan_entries() -> Vec<ResidentPlanEntry> {
    let mut entries = Vec::new();
    entries.push(ResidentPlanEntry::new(
        "embed.weight",
        WeightRole::Embed,
        vec![151_936, 1536],
    ));
    entries.push(ResidentPlanEntry::new(
        "embed_t",
        WeightRole::EmbedT,
        vec![1536, 151_936],
    ));
    for (name, elements) in [
        ("layers.*.attn.q.weight", Q_ELEMENTS),
        ("layers.*.attn.k.weight", K_ELEMENTS),
        ("layers.*.attn.v.weight", V_ELEMENTS),
        ("layers.*.attn.o.weight", O_ELEMENTS),
        ("layers.*.ffn.gate.weight", GATE_ELEMENTS),
        ("layers.*.ffn.up.weight", UP_ELEMENTS),
        ("layers.*.ffn.down.weight", DOWN_ELEMENTS),
    ] {
        entries.push(ResidentPlanEntry::new(
            name,
            WeightRole::GemmOperand,
            vec![elements],
        ));
    }
    entries.push(ResidentPlanEntry::new(
        "layers.*.attn.{q,k,v}.bias",
        WeightRole::Small,
        vec![BIAS_ELEMENTS],
    ));
    entries.push(ResidentPlanEntry::new(
        "layers.*.norm.{attn,ffn}.weight",
        WeightRole::Small,
        vec![NORM_ELEMENTS],
    ));
    entries.push(ResidentPlanEntry::new(
        "final_norm.weight",
        WeightRole::Small,
        vec![FINAL_NORM_ELEMENTS],
    ));
    entries
}

#[test]
fn the_mixed_resident_accounting_hits_the_adr_0032_target() {
    // The recorded element counts agree with the recorded id-3 geometry.
    assert_eq!(EMBED_ELEMENTS, 151_936 * 1536);
    assert_eq!(Q_ELEMENTS, 28 * 1536 * 1536);
    assert_eq!(K_ELEMENTS, 28 * 256 * 1536);
    assert_eq!(V_ELEMENTS, 28 * 256 * 1536);
    assert_eq!(O_ELEMENTS, 28 * 1536 * 1536);
    assert_eq!(GATE_ELEMENTS, 28 * 8960 * 1536);
    assert_eq!(UP_ELEMENTS, 28 * 8960 * 1536);
    assert_eq!(DOWN_ELEMENTS, 28 * 1536 * 8960);
    assert_eq!(BIAS_ELEMENTS, 28 * (1536 + 256 + 256));
    assert_eq!(NORM_ELEMENTS, 56 * 1536);
    assert_eq!(FINAL_NORM_ELEMENTS, 1536);

    let accounting = plan_resident_bytes(StoragePlan::MixedF16, &id3_plan_entries())
        .expect("the plan accounts without overflow");

    // Big-7 in F16: 1,310,195,712 elements × 2 B = 2,620,391,424 B.
    assert_eq!(accounting.f16_bytes, 3_553_886_208);
    // `embed` + `embed_t` in F16: 466,747,392 elements × 2 B = 933,494,784 B.
    // (included in the F16 total above)
    // Smalls stay F32: 144,896 elements × 4 B = 579,584 B.
    assert_eq!(accounting.f32_bytes, 579_584);
    assert_eq!(
        accounting.total_bytes, 3_554_465_792,
        "ADR-0032 §3.6 resident weight target"
    );
    assert_eq!(accounting.f16_tensors, 9);
    assert_eq!(accounting.f32_tensors, 3);
}

#[test]
fn the_all_f32_accounting_reproduces_the_f1_golden_baseline() {
    let accounting = plan_resident_bytes(StoragePlan::AllF32, &id3_plan_entries())
        .expect("the plan accounts without overflow");
    assert_eq!(accounting.f16_bytes, 0);
    assert_eq!(accounting.f32_bytes, 7_108_352_000);
    assert_eq!(
        accounting.total_bytes, 7_108_352_000,
        "the F-1 golden baseline resident weight bytes"
    );
}

#[test]
fn the_mixed_plan_saves_exactly_half_of_the_weight_bytes() {
    let all_f32 = plan_resident_bytes(StoragePlan::AllF32, &id3_plan_entries()).expect("all f32");
    let mixed = plan_resident_bytes(StoragePlan::MixedF16, &id3_plan_entries()).expect("mixed");
    assert_eq!(
        all_f32.total_bytes - mixed.total_bytes,
        3_553_886_208,
        "the saving is the F16 half of everything but the smalls"
    );
    assert_eq!(
        mixed.saved_bytes_against_all_f32(all_f32.total_bytes / 4),
        3_553_886_208
    );
}
