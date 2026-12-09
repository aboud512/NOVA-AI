//! The canonical JSON representation of NOVA AI's documents.
//!
//! This crate provides **one** canonical serialisation for the documents the
//! public interface exchanges: the discovery document, the Structured Request,
//! the result and error documents, the event stream and the session document.
//! It is the JSON projection of principle R1 (ADR-0024).
//!
//! # What "canonical" means here
//!
//! For each artefact class there is exactly one canonical serialisation, and
//! it has three properties (ADR-0024 §2.1):
//!
//! * **Total** — every value of the artefact class has a canonical form.
//!   Nothing falls back to a best-effort path.
//! * **Deterministic** — the same logical content always produces
//!   byte-identical output. No timestamps, no addresses, no hash-order
//!   iteration, no locale-dependent formatting, and no floating-point
//!   formatting that varies with the platform.
//! * **Lossless** — parsing the canonical form yields a logically identical
//!   value, and re-canonicalising it yields the identical bytes.
//!
//! # The rules
//!
//! | Aspect | Rule |
//! |---|---|
//! | Object key order | Ascending byte order of the UTF-8 encoding of the keys. Never insertion order, never hash order. |
//! | Arrays | Order preserved exactly. |
//! | Strings | One fixed escaping policy (see [`write`]). |
//! | Integers | Decimal digits, no sign on zero, no exponent. |
//! | Floats | The shortest form that parses back to the same value, always distinguishable from an integer. |
//! | Whitespace | None in the canonical form. An indented rendering is available explicitly and is *not* the canonical form. |
//! | Line endings | LF only. No byte-order mark. |
//! | Duplicate keys | An error at parse time, never a silent last-wins. |
//!
//! # Determinism
//!
//! Nothing in this crate reads a clock, a random source, an environment
//! variable or a pointer address. The canonical form of a value is a pure
//! function of that value.
//!
//! # Dependencies
//!
//! None. The Rust standard library only: no external crate, and no `libc`
//! (ADR-0010 §2.2).

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

mod parse;
mod value;
mod write;

pub use parse::{parse, parse_with_limits, ParseError, ParseErrorKind, ParseLimits};
pub use value::{Object, Value};
pub use write::{to_canonical_bytes, to_canonical_string, to_string_with, Format};
