//! Tests for the Nova Tensor foundation (P5-W1).
//!
//! Covers: create from Vec / slice, shape, strides, dtype, len / numel,
//! is_empty, reshape (zero-copy), transpose, index bounds checking, and
//! determinism. No SIMD, no AVX2, no SSE, no GPU.
#![forbid(unsafe_code)]


use crate::dtype::{Bf16, DataType, F16, TensorElement};
use crate::layout::Layout;
use crate::shape::Shape;
use crate::tensor::{Tensor, TensorError};

#[test]
fn create_from_vec_shape_and_dtype() {
    let t = Tensor::create(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(t.shape().dims(), &[6]);
    assert_eq!(t.rank(), 1);
    assert_eq!(t.dtype(), DataType::F32);
    assert_eq!(t.len(), 6);
    assert_eq!(t.numel(), 6);
    assert!(!t.is_empty());
    assert_eq!(t.as_buffer(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn create_from_slice() {
    let data: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
    let t = Tensor::from_slice(&data, vec![2, 2]).unwrap();
    assert_eq!(t.shape().dims(), &[2, 2]);
    assert_eq!(t.numel(), 4);
    assert_eq!(t.as_buffer(), &[1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn create_from_slice_mismatch_is_rejected() {
    let data: [f32; 3] = [1.0, 2.0, 3.0];
    let err = Tensor::from_slice(&data, vec![2, 2]).unwrap_err();
    assert_eq!(
        err,
        TensorError::ShapeMismatch { expected: 4, got: 3 }
    );
}

#[test]
fn dtypes_are_reported_correctly() {
    let t_f32 = Tensor::create(vec![1.0f32]);
    assert_eq!(t_f32.dtype(), DataType::F32);

    let t_f64 = Tensor::create(vec![1.0f64]);
    assert_eq!(t_f64.dtype(), DataType::F64);

    let t_i32 = Tensor::create(vec![1i32]);
    assert_eq!(t_i32.dtype(), DataType::I32);

    let t_i8 = Tensor::create(vec![1i8]);
    assert_eq!(t_i8.dtype(), DataType::I8);

    let t_u8 = Tensor::create(vec![1u8]);
    assert_eq!(t_u8.dtype(), DataType::U8);

    let t_f16 = Tensor::create(vec![F16([0, 0])]);
    assert_eq!(t_f16.dtype(), DataType::F16);

    let t_bf16 = Tensor::create(vec![Bf16([0, 0])]);
    assert_eq!(t_bf16.dtype(), DataType::Bf16);
}

#[test]
fn element_size_matches_dtype() {
    assert_eq!(DataType::F32.size_of(), 4);
    assert_eq!(DataType::F64.size_of(), 8);
    assert_eq!(DataType::I32.size_of(), 4);
    assert_eq!(DataType::I8.size_of(), 1);
    assert_eq!(DataType::U8.size_of(), 1);
    assert_eq!(DataType::F16.size_of(), 2);
    assert_eq!(DataType::Bf16.size_of(), 2);
}

#[test]
fn len_and_numel_and_is_empty() {
    let t = Tensor::create(vec![0i32; 0]);
    assert!(t.is_empty());
    assert_eq!(t.len(), 0);
    assert_eq!(t.numel(), 0);

    let t = Tensor::create(vec![1i32, 2, 3]);
    assert!(!t.is_empty());
    assert_eq!(t.len(), 3);
    assert_eq!(t.numel(), 3);
}

#[test]
fn strides_for_contiguous_layout() {
    let t = Tensor::from_slice(&[1.0f32; 6], vec![2, 3]).unwrap();
    assert_eq!(t.strides(), &[3, 1]);
}

#[test]
fn reshape_changes_shape_without_copying_data() {
    let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let buffer_before = data.as_ptr();
    let mut t = Tensor::create(data);
    assert_eq!(t.shape().dims(), &[6]);

    t.reshape(vec![2, 3]).unwrap();
    assert_eq!(t.shape().dims(), &[2, 3]);
    assert_eq!(t.numel(), 6);
    // Same buffer: no copy happened (Vec<T> not reallocated).
    assert_eq!(t.as_buffer().as_ptr(), buffer_before);
    assert_eq!(t.strides(), &[3, 1]);
}

#[test]
fn reshape_mismatched_numel_is_rejected() {
    let mut t = Tensor::create(vec![1.0f32, 2.0, 3.0]);
    let err = t.reshape(vec![2, 2]).unwrap_err();
    assert_eq!(
        err,
        TensorError::ShapeMismatch { expected: 3, got: 4 }
    );
}

#[test]
fn transpose_reverses_axes() {
    let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    let tr = t.transpose().unwrap();
    assert_eq!(tr.shape().dims(), &[3, 2]);
    assert_eq!(tr.strides(), &[1, 3]);
    // Element at [0][1] in original is at [1][0] in transpose.
    assert_eq!(*t.index(&[0, 1]).unwrap(), 2.0);
    assert_eq!(*tr.index(&[1, 0]).unwrap(), 2.0);
}

#[test]
fn index_bounds_checked() {
    let t = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    assert_eq!(*t.index(&[0, 0]).unwrap(), 1.0);
    assert_eq!(*t.index(&[1, 1]).unwrap(), 4.0);

    let err = t.index(&[2, 0]).unwrap_err();
    assert_eq!(
        err,
        TensorError::IndexOutOfBounds {
            dim: 0,
            index: 2,
            size: 2
        }
    );

    let err = t.index(&[0, 5]).unwrap_err();
    assert_eq!(
        err,
        TensorError::IndexOutOfBounds {
            dim: 1,
            index: 5,
            size: 2
        }
    );
}

#[test]
fn wrong_rank_is_rejected() {
    let t = Tensor::create(vec![1.0f32, 2.0, 3.0]);
    let err = t.index(&[0, 0]).unwrap_err();
    assert_eq!(
        err,
        TensorError::RankMismatch { expected: 1, got: 2 }
    );
}

#[test]
fn view_is_zero_copy() {
    let t = Tensor::create(vec![1.0f32, 2.0, 3.0, 4.0]);
    let ptr = t.as_buffer().as_ptr();
    let view = t.view();
    assert_eq!(view.data.as_ptr(), ptr);
    assert_eq!(view.shape.dims(), &[4]);
}

#[test]
fn view_mut_is_zero_copy() {
    let mut t = Tensor::create(vec![1.0f32, 2.0, 3.0, 4.0]);
    let ptr = t.as_buffer().as_ptr() as *const f32;
    {
        let view = t.view_mut();
        assert_eq!(view.data.as_ptr(), ptr);
        view.data[0] = 99.0;
    }
    assert_eq!(*t.index(&[0]).unwrap(), 99.0);
}

#[test]
fn determinism_same_input_same_bytes() {
    let a = Tensor::create(vec![1.0f32, 2.0, 3.0]);
    let b = Tensor::create(vec![1.0f32, 2.0, 3.0]);
    assert_eq!(a.as_buffer(), b.as_buffer());
    assert_eq!(a.shape(), b.shape());
    assert_eq!(a.strides(), b.strides());
}

#[test]
fn layout_contiguous_strides() {
    let shape = Shape::new(vec![2, 3, 4]);
    let layout = Layout::contiguous(&shape);
    assert_eq!(layout.strides, vec![12, 4, 1]);
    assert_eq!(layout.numel, 24);
}

#[test]
fn element_trait_all_types_implemented() {
    fn _assert_tensor_element<T: TensorElement>() {}
    _assert_tensor_element::<f32>();
    _assert_tensor_element::<f64>();
    _assert_tensor_element::<i8>();
    _assert_tensor_element::<u8>();
    _assert_tensor_element::<i32>();
    _assert_tensor_element::<F16>();
    _assert_tensor_element::<Bf16>();
}
