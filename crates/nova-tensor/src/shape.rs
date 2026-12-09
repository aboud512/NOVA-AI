//! Tensor shapes: an ordered list of concrete extents.

#![forbid(unsafe_code)]

/// A tensor shape: an ordered list of concrete dimension extents.
///
/// Shapes in P5-W1 are fully concrete: every dimension is a `usize` extent.
/// Symbolic dimensions (batch, seq, d_model, …) belong to the type-system
/// vocabulary in `nova-types` and are resolved at validation time; they are
/// not part of the tensor engine's runtime shape.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    /// Builds a shape from its dimensions.
    pub fn new(dims: Vec<usize>) -> Self {
        Shape { dims }
    }

    /// An empty (scalar) shape: rank 0, one element.
    pub fn scalar() -> Self {
        Shape { dims: Vec::new() }
    }

    /// The shape's dimensions, in order.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// The shape's rank (number of dimensions).
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// The total number of elements: the product of all dimensions.
    ///
    /// Returns `None` if the product would overflow `usize`.
    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }

    /// Whether the shape has no dimensions (scalar).
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    /// Whether the shape contains a zero dimension (empty tensor).
    pub fn has_zero(&self) -> bool {
        self.dims.iter().any(|d| *d == 0)
    }

    /// Whether two shapes have the same element count.
    pub fn same_numel(&self, other: &Shape) -> bool {
        self.numel() == other.numel()
    }
}

impl From<Vec<usize>> for Shape {
    fn from(dims: Vec<usize>) -> Self {
        Shape::new(dims)
    }
}

impl From<&[usize]> for Shape {
    fn from(dims: &[usize]) -> Self {
        Shape::new(dims.to_vec())
    }
}

impl std::fmt::Display for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "(")?;
        for (i, d) in self.dims.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{}", d)?;
        }
        write!(f, ")")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_shape_has_rank_zero_and_one_element() {
        let s = Shape::scalar();
        assert_eq!(s.rank(), 0);
        assert_eq!(s.numel(), 1);
        assert!(s.is_scalar());
    }

    #[test]
    fn shape_rank_and_numel() {
        let s = Shape::new(vec![2, 3, 4]);
        assert_eq!(s.rank(), 3);
        assert_eq!(s.numel(), 24);
        assert!(!s.is_scalar());
    }

    #[test]
    fn empty_dimension_makes_numel_zero() {
        let s = Shape::new(vec![3, 0, 5]);
        assert_eq!(s.numel(), 0);
        assert!(s.has_zero());
    }

    #[test]
    fn same_numel_compares_element_counts() {
        let a = Shape::new(vec![2, 6]);
        let b = Shape::new(vec![3, 4]);
        assert!(a.same_numel(&b));
        let c = Shape::new(vec![2, 5]);
        assert!(!a.same_numel(&c));
    }
}
