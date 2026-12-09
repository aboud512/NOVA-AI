//! Tensor descriptor: an owned, shaped, strided view over elements.

#![forbid(unsafe_code)]

use crate::dtype::{DataType, TensorElement};
use crate::layout::Layout;
use crate::shape::Shape;

/// Errors produced by the tensor API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    /// The requested shape's element count does not match the buffer.
    ShapeMismatch { expected: usize, got: usize },
    /// The index has the wrong rank.
    RankMismatch { expected: usize, got: usize },
    /// An index is out of bounds for a dimension.
    IndexOutOfBounds { dim: usize, index: usize, size: usize },
    /// Arithmetic overflow in layout computation.
    Overflow,
}

impl std::fmt::Display for TensorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TensorError::ShapeMismatch { expected, got } => write!(
                f,
                "shape mismatch: expected {expected} elements, got {got}"
            ),
            TensorError::RankMismatch { expected, got } => {
                write!(f, "rank mismatch: expected {expected}, got {got}")
            }
            TensorError::IndexOutOfBounds { dim, index, size } => write!(
                f,
                "index {index} out of bounds for dimension {dim} of size {size}"
            ),
            TensorError::Overflow => write!(f, "layout arithmetic overflow"),
        }
    }
}

impl std::error::Error for TensorError {}

/// An owned tensor: a buffer plus a shape, strides and offset.
///
/// `Tensor<T>` owns its element buffer (`Vec<T>`). A `view` / `view_mut`
/// borrows the buffer without copying it. The layout is row-major contiguous
/// by default; `reshape` reinterprets the same buffer (no copy) when the
/// element count is unchanged.
#[derive(Debug, Clone)]
pub struct Tensor<T: TensorElement> {
    data: Vec<T>,
    shape: Shape,
    strides: Vec<usize>,
    offset: usize,
}

impl<T: TensorElement> Tensor<T> {
    /// Creates a rank-1 tensor from a vector.
    pub fn create(data: Vec<T>) -> Self {
        let len = data.len();
        let strides = if len == 0 { vec![0] } else { vec![1] };
        Tensor {
            data,
            shape: Shape::new(vec![len]),
            strides,
            offset: 0,
        }
    }

    /// Creates a tensor from a slice and an explicit shape.
    ///
    /// Returns an error if `shape.numel() != slice.len()`.
    pub fn from_slice(slice: &[T], shape: Vec<usize>) -> Result<Self, TensorError> {
        let shape = Shape::new(shape);
        let numel = shape.numel();
        if slice.len() != numel {
            return Err(TensorError::ShapeMismatch {
                expected: numel,
                got: slice.len(),
            });
        }
        let layout = Layout::contiguous(&shape);
        Ok(Tensor {
            data: slice.to_vec(),
            shape,
            strides: layout.strides,
            offset: 0,
        })
    }

    /// The tensor's shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The tensor's rank (number of dimensions).
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// The tensor's strides (in elements).
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// The tensor's element data type.
    pub fn dtype(&self) -> DataType {
        T::DATA_TYPE
    }

    /// The total number of elements.
    pub fn len(&self) -> usize {
        self.shape.numel()
    }

    /// Alias for `len`.
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Whether the tensor has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The logical element at `index` (row-major), with bounds checking.
    pub fn index(&self, index: &[usize]) -> Result<&T, TensorError> {
        if index.len() != self.shape.rank() {
            return Err(TensorError::RankMismatch {
                expected: self.shape.rank(),
                got: index.len(),
            });
        }
        let mut pos = self.offset;
        for (i, &d) in index.iter().enumerate() {
            if d >= self.shape.dims()[i] {
                return Err(TensorError::IndexOutOfBounds {
                    dim: i,
                    index: d,
                    size: self.shape.dims()[i],
                });
            }
            pos = pos.checked_add(d.saturating_mul(self.strides[i])).ok_or(TensorError::Overflow)?;
        }
        if pos >= self.data.len() {
            return Err(TensorError::IndexOutOfBounds {
                dim: self.shape.rank(),
                index: pos,
                size: self.data.len(),
            });
        }
        Ok(&self.data[pos])
    }

    /// Reinterprets the same buffer with a new shape (no copy).
    ///
    /// Refused when the new element count differs from the current one.
    pub fn reshape(&mut self, new_shape: Vec<usize>) -> Result<(), TensorError> {
        let new_shape = Shape::new(new_shape);
        let new_numel = new_shape.numel();
        if new_numel != self.len() {
            return Err(TensorError::ShapeMismatch {
                expected: self.len(),
                got: new_numel,
            });
        }
        self.strides = Layout::contiguous(&new_shape).strides;
        self.shape = new_shape;
        Ok(())
    }

    /// A read-only view over the same buffer (zero-copy).
    pub fn view(&self) -> TensorView<'_, T> {
        TensorView {
            data: &self.data,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            offset: self.offset,
        }
    }

    /// A mutable view over the same buffer (zero-copy).
    pub fn view_mut(&mut self) -> TensorViewMut<'_, T> {
        TensorViewMut {
            data: &mut self.data,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            offset: self.offset,
        }
    }

    /// Reverses the order of all axes (full transpose).
    pub fn transpose(&self) -> Result<Self, TensorError> {
        if self.shape.is_scalar() {
            return Ok(self.clone());
        }
        let mut dims: Vec<usize> = self.shape.dims().to_vec();
        dims.reverse();
        let mut strides: Vec<usize> = self.strides.clone();
        strides.reverse();
        Ok(Tensor {
            data: self.data.clone(),
            shape: Shape::new(dims),
            strides,
            offset: self.offset,
        })
    }

    /// The backing buffer, in storage order (for testing).
    pub fn as_buffer(&self) -> &[T] {
        &self.data
    }
}

/// A read-only, zero-copy view of a tensor's buffer.
#[derive(Debug, Clone)]
pub struct TensorView<'a, T: TensorElement> {
    /// Reserved for the zero-copy view API; never read today — kept so the
    /// public view contract is stable.
    #[allow(dead_code)]
    pub(crate) data: &'a [T],
    #[allow(dead_code)]
    pub(crate) shape: Shape,
    #[allow(dead_code)]
    pub(crate) strides: Vec<usize>,
    #[allow(dead_code)]
    pub(crate) offset: usize,
}

/// A mutable, zero-copy view of a tensor's buffer.
#[derive(Debug)]
pub struct TensorViewMut<'a, T: TensorElement> {
    /// Reserved for the zero-copy view API; never read today — kept so the
    /// public view contract is stable.
    #[allow(dead_code)]
    pub(crate) data: &'a mut [T],
    #[allow(dead_code)]
    pub(crate) shape: Shape,
    #[allow(dead_code)]
    pub(crate) strides: Vec<usize>,
    #[allow(dead_code)]
    pub(crate) offset: usize,
}
