//! The `nova.request/1` deserialiser and canonical writer.
//!
//! This crate implements the request contract of `STRUCTURED_REQUEST_SCHEMA.md`:
//! it turns the bytes of a `nova.request/1` document into a typed
//! [`Request`], and turns a typed [`Request`] back into its one canonical
//! encoding.
//!
//! # The two directions
//!
//! | Direction | Function | Output |
//! |---|---|---|
//! | deserialise | [`parse_bytes`], [`parse_str`] | a [`Request`], or the diagnostics that rejected it |
//! | canonicalise | [`to_bytes`], [`to_string`] | the canonical bytes of the request |
//!
//! # Every rejection carries a registered code
//!
//! A rejection is a [`Diagnostic`], and a diagnostic's code always names a
//! code published in `AGENT_ERROR_CODES.md`. The severity and the stage come
//! from the registry, so they cannot drift from the published values.
//!
//! # What this crate is not
//!
//! This is the **request contract**, not the validator and not the IR:
//!
//! * It checks the **envelope shape** — required fields, field types,
//!   published enumeration values. It does not check the payload against its
//!   intent's schema, does not compare effects against a session's grants,
//!   does not resolve the resource envelope, and does not build IR. Those
//!   are the later stages of the pipeline in `STRUCTURED_REQUEST_SCHEMA.md`
//!   §5, and the validator's work (`nova-validate`, W6).
//! * A client may never author IR; all IR enters through validation
//!   (ADR-0013). Nothing here produces or accepts IR.
//!
//! # Dependencies
//!
//! None beyond the standard library and the workspace's own crates. No
//! external crate, and no `libc` (ADR-0010 §2.2).

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

mod model;
mod parse;
mod validate_shape;
mod write;

pub use model::{Client, HardwareRequirement, Intent, Request, Requires, Resources, SCHEMA_ID};
pub use parse::{parse_bytes, parse_str, parse_str_with_limits, ParseOutcome, MAX_REQUEST_BYTES};
pub use validate_shape::{validate_envelope, ENVELOPE_FIELDS};
pub use write::{to_bytes, to_string, to_value};
