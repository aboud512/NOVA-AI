//! The `.nir` container: read, write, check (`spec/ir/nir-format.md`).
//!
//! This module is the public facade P-W3 wires up: [`write`] validates a
//! module and builds the container; [`read`] parses a container and
//! returns the semantically identical module; [`check`] runs the verifier
//! and returns only the outcome.
//!
//! The bytes produced are **not** persisted; nothing here touches the
//! filesystem, a device, a clock or a random source.

pub use crate::nir_read::{read, NIR_FORMAT_MAJOR, NIR_FORMAT_MINOR};
pub use crate::nir_write::write;

/// Checks a container's structural integrity without producing a module.
///
/// Returns `Ok(())` when every header, section-table entry, payload and
/// checksum passes every check; otherwise the full diagnostic set.
pub fn check(bytes: &[u8]) -> Result<(), Vec<nova_errors::Diagnostic>> {
    crate::nir_read::read(bytes).map(|_| ())
}
