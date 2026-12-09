//! C-1 — Error types for NOVA-DART prototype.
//!
//! All errors are values, not panics. No `unsafe`.

/// Errors from NOVA-DART operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DartError {
    /// One of the buffers is shorter than the requested dimensions require.
    BufferTooSmall,
    /// The requested dimensions overflow `usize` when turned into element
    /// counts — the call is refused before any index is computed.
    DimensionOverflow,
    /// A scale is not finite and strictly positive.
    BadScale,
    /// An F16 residual bit pattern is not a valid finite value when finite
    /// values are required.
    InvalidResidualValue,
    /// Tile metadata is inconsistent (bad ranges, wrong size, bad checksum).
    InvalidTileMetadata,
    /// A tile's checksum does not match its payload.
    ChecksumMismatch,
    /// The accuracy budget cannot be met even with all tiles selected.
    BudgetUnmet,
    /// The memory budget cannot accommodate the requested tiles.
    MemoryBudgetExceeded,
    /// An underlying filesystem or stream operation failed.
    IoError,
}

impl std::fmt::Display for DartError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DartError::BufferTooSmall => {
                write!(f, "nova-dart: buffer too small for the requested dimensions")
            }
            DartError::DimensionOverflow => {
                write!(f, "nova-dart: the requested dimensions overflow usize")
            }
            DartError::BadScale => {
                write!(f, "nova-dart: scale must be finite and strictly positive")
            }
            DartError::InvalidResidualValue => {
                write!(f, "nova-dart: invalid residual value (not finite)")
            }
            DartError::InvalidTileMetadata => {
                write!(f, "nova-dart: invalid tile metadata")
            }
            DartError::ChecksumMismatch => {
                write!(f, "nova-dart: tile checksum mismatch")
            }
            DartError::BudgetUnmet => {
                write!(f, "nova-dart: accuracy budget cannot be met")
            }
            DartError::MemoryBudgetExceeded => {
                write!(f, "nova-dart: memory budget exceeded")
            }
            DartError::IoError => {
                write!(f, "nova-dart: filesystem operation failed")
            }
        }
    }
}

impl std::error::Error for DartError {}
