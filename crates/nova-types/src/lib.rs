//! Shared Phase 1 vocabulary for NOVA AI.
//!
//! This crate holds the **names** that the public interface, the request
//! contract, the discovery document and the diagnostic registry all agree on.
//! It is deliberately the smallest crate in the workspace: it contains
//! vocabulary and the metadata needed to order it, and nothing else.
//!
//! # What belongs here
//!
//! * the schema identifiers of the published documents (`nova.request/1` and
//!   its siblings);
//! * the effect set (`pure`, `mem`, `io`, `fs`, `net`, `unsafe`);
//! * the execution tiers and their semantic order (ADR-0027);
//! * the error-code families (`NOVA0xxx` … `NOVA8xxx`);
//! * the shape and element vocabulary that the request schema and the
//!   capability catalogue both name.
//!
//! # What does not belong here
//!
//! * **No validation logic.** This crate names what exists; deciding whether a
//!   document is acceptable is the validator's job (`nova-validate`, W6).
//! * **No IR logic.** The NOVA IR is Phase 2 (ADR-0013). Nothing here models a
//!   region, an operation or a module, and nothing here may be used to
//!   construct one.
//! * **No error registry.** The full registry — every code with its name,
//!   severity and stage — belongs to `nova-errors` (W3). This crate carries
//!   only the *families* and the *shape* of a code, so that a diagnostic can
//!   be typed before the registry exists.
//!
//! # Dependencies
//!
//! None. The crate uses the Rust standard library only: no external crate, and
//! no `libc` (ADR-0010 §2.2). The hardware profile is read by
//! `nova-capabilities` through `std::arch` and `/proc`, not from here.

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

mod code;
mod effect;
mod lattice;
mod schema;
mod tier;

pub use code::{CodeFamily, ErrorCode, Severity};
pub use effect::{Effect, EFFECTS};
pub use lattice::{
    Dimension, Element, Rank, ScalarType, Shape, ShapeSymbol, TYPE_SYSTEM_VERSION,
    TYPE_SYSTEM_VERSION_GRAD_RESERVED,
};
pub use schema::{SchemaId, SCHEMA_IDS};
pub use tier::{Tier, TIERS};
