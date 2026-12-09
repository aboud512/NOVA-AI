//! The NOVA ABI v0 — **semantic contract only**.
//!
//! # What this module is
//!
//! The NOVA ABI v0 is the binary contract between compiled NOVA code and
//! the runtime (`RUNTIME_SPEC.md` §3). Its **binary** surface — System V
//! register classes, `extern "C"`, pointer-passed descriptors — cannot
//! exist under this project's rules: no `libc`, no `unsafe`
//! (ADR-0010 §2.2). This module therefore delivers the **semantic
//! contract**, which is what the runtime itself depends on:
//!
//! * the **version line** — "NOVA ABI v0", major 0, minor 0 — and the
//!   refusal that follows a mismatch (`NOVA6005`);
//! * the **handle encoding** — a handle is an index plus a generation,
//!   packed into one 64-bit word, so a stale handle is detectable;
//! * the **descriptor invariants** — a descriptor's size and alignment
//!   are checked before it is trusted.
//!
//! The binary surface belongs to the **native path** (ADR-0016) and needs
//! an ADR under ADR-0010 §2.2. That deferral is recorded as
//! `STATE.md` `O-phase4-01` and is a project-lead decision, not a
//! convenience of this implementation.

#![forbid(unsafe_code)]

use nova_errors::Diagnostic;

/// The ABI's name, exactly as `RUNTIME_SPEC.md` §3.1 names it.
pub const ABI_NAME: &str = "NOVA ABI v0";

/// The ABI's major version. A runtime refuses an artefact built against a
/// different major version.
pub const ABI_MAJOR: u16 = 0;

/// The ABI's minor version. A newer minor may be read when the mandatory
/// surface is unchanged (`RUNTIME_SPEC.md` §3.1).
pub const ABI_MINOR: u16 = 0;

/// The registered code of a version refusal (`NOVA6005` `abi_mismatch`).
pub const ABI_MISMATCH: &str = "NOVA6005";

/// The version of the ABI this runtime implements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AbiVersion {
    /// The major version.
    pub major: u16,
    /// The minor version.
    pub minor: u16,
}

impl AbiVersion {
    /// The version this runtime implements.
    pub const IMPLEMENTED: AbiVersion = AbiVersion {
        major: ABI_MAJOR,
        minor: ABI_MINOR,
    };

    /// Checks an artefact's required version against the implemented one.
    ///
    /// A **different major** version is refused with `NOVA6005`. A newer
    /// **minor** is tolerated when the mandatory surface is unchanged,
    /// which is the reader's rule, not this module's.
    pub fn check(required: AbiVersion) -> Result<(), Diagnostic> {
        if required.major == ABI_MAJOR {
            return Ok(());
        }
        Err(Diagnostic::new(
            ABI_MISMATCH,
            format!(
                "the artefact requires {ABI_NAME} v{}.{}, but this runtime implements v{ABI_MAJOR}.{ABI_MINOR}",
                required.major, required.minor
            ),
        )
        .with_path("abi.version".to_owned())
        .with_hint("Rebuild the artefact against the ABI this runtime implements.".to_owned()))
    }
}

/// A handle to a runtime object: an index plus a generation.
///
/// The generation increments every time the slot is reused, so a handle
/// to a freed object is detectable rather than silently valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AbiHandle {
    /// The slot index.
    pub index: u32,
    /// The slot's generation.
    pub generation: u32,
}

impl AbiHandle {
    /// A handle that names nothing — the ABI's null handle.
    pub const NULL: AbiHandle = AbiHandle {
        index: u32::MAX,
        generation: 0,
    };

    /// Builds a handle.
    pub const fn new(index: u32, generation: u32) -> AbiHandle {
        AbiHandle { index, generation }
    }

    /// Whether the handle names nothing.
    pub const fn is_null(&self) -> bool {
        self.index == u32::MAX && self.generation == 0
    }

    /// The handle's packed encoding: the index in the low half, the
    /// generation in the high half.
    pub const fn encode(&self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    /// Unpacks an encoded handle.
    pub const fn decode(word: u64) -> AbiHandle {
        AbiHandle {
            index: word as u32,
            generation: (word >> 32) as u32,
        }
    }
}

/// The invariants a descriptor must satisfy before it is trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Descriptor {
    /// The size of the described object, in bytes.
    pub bytes: u64,
    /// The alignment the object requires, in bytes.
    pub alignment: u64,
    /// The handle of the described object.
    pub handle: AbiHandle,
}

/// The largest descriptor the ABI admits.
pub const MAX_DESCRIPTOR_BYTES: u64 = 1 << 40;

/// The alignment the ABI guarantees.
pub const GUARANTEED_ALIGNMENT: u64 = 64;

/// Why a descriptor was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DescriptorError {
    /// The descriptor names nothing.
    NullHandle,
    /// The alignment is not a non-zero power of two.
    InvalidAlignment(u64),
    /// The size exceeds the ABI's bound.
    SizeOutOfBounds(u64),
    /// The size does not fit the alignment.
    SizeNotAligned(u64),
}

impl DescriptorError {
    /// The message the refusal carries.
    pub fn message(&self) -> String {
        match self {
            DescriptorError::NullHandle => "the descriptor's handle is null".to_owned(),
            DescriptorError::InvalidAlignment(alignment) => {
                format!("the alignment {alignment} is not a non-zero power of two")
            }
            DescriptorError::SizeOutOfBounds(bytes) => {
                format!("the descriptor's size {bytes} exceeds the ABI's bound of {MAX_DESCRIPTOR_BYTES}")
            }
            DescriptorError::SizeNotAligned(bytes) => {
                format!("the descriptor's size {bytes} is not a multiple of its alignment")
            }
        }
    }
}

impl Descriptor {
    /// Checks the invariants and builds the descriptor.
    pub fn new(bytes: u64, alignment: u64, handle: AbiHandle) -> Result<Descriptor, DescriptorError> {
        if handle.is_null() {
            return Err(DescriptorError::NullHandle);
        }
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(DescriptorError::InvalidAlignment(alignment));
        }
        if bytes > MAX_DESCRIPTOR_BYTES {
            return Err(DescriptorError::SizeOutOfBounds(bytes));
        }
        if bytes % alignment != 0 {
            return Err(DescriptorError::SizeNotAligned(bytes));
        }
        Ok(Descriptor {
            bytes,
            alignment,
            handle,
        })
    }
}

/// A table of generational handles.
///
/// The table owns the slots; a handle names a slot and the generation it
/// had when it was issued. Releasing a slot bumps its generation, so the
/// next handle for that slot differs from every earlier one, and a stale
/// handle is rejected instead of aliasing a live object.
#[derive(Debug, Default)]
pub struct HandleTable {
    slots: Vec<u32>,
    free: Vec<u32>,
}

impl HandleTable {
    /// An empty table.
    pub fn new() -> HandleTable {
        HandleTable::default()
    }

    /// Issues a handle for a new slot.
    pub fn issue(&mut self) -> AbiHandle {
        if let Some(index) = self.free.pop() {
            let generation = self.slots[index as usize];
            self.slots[index as usize] = generation.wrapping_add(1);
            return AbiHandle::new(index, generation);
        }
        let index = self.slots.len() as u32;
        self.slots.push(1);
        AbiHandle::new(index, 1)
    }

    /// Releases a slot.
    ///
    /// Returns `false` when the handle names nothing or a slot that has
    /// already been released.
    pub fn release(&mut self, handle: AbiHandle) -> bool {
        if handle.is_null() || handle.index as usize >= self.slots.len() {
            return false;
        }
        if self.slots[handle.index as usize] != handle.generation {
            return false;
        }
        self.slots[handle.index as usize] = self.slots[handle.index as usize].wrapping_add(1);
        self.free.push(handle.index);
        true
    }

    /// Whether a handle still names a live slot.
    pub fn is_live(&self, handle: AbiHandle) -> bool {
        !handle.is_null()
            && (handle.index as usize) < self.slots.len()
            && self.slots[handle.index as usize] == handle.generation
    }

    /// The number of live slots.
    pub fn live(&self) -> usize {
        self.slots.len() - self.free.len()
    }
}
