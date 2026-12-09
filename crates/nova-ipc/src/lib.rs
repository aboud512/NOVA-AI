//! The optional stdio JSON-RPC extension of the NOVA Agent Interface (W8).
//!
//! `NOVA_AGENT_INTERFACE_SPEC.md` §2.2 defines the framing: one
//! LF-terminated JSON document per line, request and response, with the
//! schemas of the in-process core unchanged. The transport is an
//! **optional extension** (`ADR-0015`, partially approved: the in-process
//! core is normative, the transport is not); it carries no authority over
//! the semantics and may not be used to bypass validation, capability
//! enforcement or admission.
//!
//! # Shape of this crate
//!
//! * [`frame`] — the frame codec: length-bounded NDJSON, the connection
//!   id rules (non-empty, connection-scoped, strictly increasing for
//!   numeric ids, never duplicated), and the `FrameId` type;
//! * [`methods`] — the nine published methods and the dispatcher against
//!   an [`nova_agent_interface::LocalNovaAgentInterface`]; the IPC layer
//!   is a pure transcoder: it mints wire ids, maps them to the
//!   interface's opaque handles, and moves documents;
//! * [`stdio`] — the duplex server over arbitrary `Read`/`Write`, with an
//!   in-memory pipe for tests; no process is spawned and no socket is
//!   opened here.
//!
//! # Determinism
//!
//! Same connection history, same bytes in, same bytes out. There is no
//! clock, no random source and no environment read anywhere in this
//! crate; errors are ordered, ids are sequential, and every registered
//! code is one of `AGENT_ERROR_CODES.md`'s.
//!
//! # No daemon
//!
//! This crate ships the framing and the dispatcher. It spawns no daemon,
//! opens no socket, reads no pipe and writes no file. Wiring it to a real
//! stdio process is a decision for the host, not for this crate.

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod frame;
pub mod methods;
pub mod stdio;

pub use frame::{ConnectionState, FrameId, RequestFrame, PARSE_LIMITS};
pub use nova_capabilities::constraints::MAX_REQUEST_BYTES;
pub use methods::{Connection, CONNECTION_MARKER, METHODS, Method};
pub use stdio::{JsonRpcServer, MemoryPipe, StdIo};
