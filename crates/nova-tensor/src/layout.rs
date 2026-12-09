//! Memory layouts for tensors: strides computation for row-major contiguous storage.

#![forbid(unsafe_code)]

use crate::shape::Shape;

/// A memory layout: the stride (in elements) for each dimension.
///
/// Row-major contiguous layout: the last dimension has stride 1, and each
/// preceding dimension's stride is the product of all following extents.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Layout {
    /// Stride in elements for each dimension, in the same order as the shape.
    pub strides: Vec<usize>,
    /// Total number of elements the layout spans.
    pub numel: usize,
}

impl Layout {
    /// Builds a row-major contiguous layout for `shape`.
    ///
    /// For an empty (scalar) shape the strides vector is empty and `numel` is 1.
    pub fn contiguous(shape: &Shape) -> Self {
        let dims = shape.dims();
        let mut strides = vec![0usize; dims.len()];
        let mut stride = 1usize;
        for i in (0..dims.len()).rev() {
            strides[i] = stride;
            stride = stride.saturating_mul(dims[i]);
        }
        Layout {
            strides,
            numel: shape.numel(),
        }
    }

    /// The byte stride for dimension `i` given an element size in bytes.
    pub fn byte_stride(&self, dim: usize, elem_bytes: usize) -> Option<usize> {
        self.strides.get(dim).map(|s| s * elem_bytes)
    }
}

impl Default for Layout {
    fn default() -> Self {
        Layout::contiguous(&Shape::scalar())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_strides_row_major() {
        let shape = Shape::new(vec![2, 3, 4]);
        let layout = Layout::contiguous(&shape);
        assert_eq!(layout.strides, vec![12, 4, 1]);
        assert_eq!(layout.numel, 24);
    }

    #[test]
    fn scalar_layout() {
        let shape = Shape::scalar();
        let layout = Layout::contiguous(&shape);
        assert_eq!(layout.strides, Vec::<usize>::new());
        assert_eq!(layout.numel, 1);
    }

    #[test]
    fn single_dimension_has_stride_one() {
        let shape = Shape::new(vec![7]);
        let layout = Layout::contiguous(&shape);
        assert_eq!(layout.strides, vec![1]);
        assert_eq!(layout.numel, 7);
    }
}
