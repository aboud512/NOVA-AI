//! Admission: what a session accepts and what it refuses.
//!
//! A request is admitted only when **every** condition holds
//! (`AGENT_SESSION_MODEL.md` §4, §5 and `NOVA_AGENT_INTERFACE_SPEC.md` §3):
//!
//! 1. the session accepts submissions at all — it is `ready` or `busy`, and
//!    not `draining` or `closed`;
//! 2. the requested effects are a **subset** of the granted set;
//! 3. the requested intent is one the session allows;
//! 4. every path the request will open lies under an allowed root;
//! 5. the declared resources fit the session envelope, and the session has
//!    the capacity left to grant them.
//!
//! # The order matters
//!
//! A refusal happens **before** any budget charge, before validation and
//! before lowering, so a rejected request costs the session nothing and
//! needs no rollback (`AGENT_SESSION_MODEL.md` §4, and stage 4 of the
//! pipeline in `STRUCTURED_REQUEST_SCHEMA.md` §5). The checks are therefore
//! ordered from the cheapest and most specific to the most expensive: the
//! session's state, then the capability manifest, then the paths, then the
//! envelope, and only then the reservation.
//!
//! # Every refusal carries a registered code
//!
//! | Condition | Code |
//! |---|---|
//! | the session is closed or draining | `NOVA7002` |
//! | an effect is not granted | `NOVA3002` (`NOVA3004` for `unsafe`, `NOVA3005` for `net`) |
//! | the intent is not allowed | `NOVA3001` |
//! | a path is outside the allowed roots | `NOVA3006` |
//! | the declared memory exceeds the envelope | `NOVA4001` |
//! | the declared threads exceed the allowance | `NOVA4022` |
//! | the declared wall-clock exceeds the budget | `NOVA4023` |
//! | the declared temporary files exceed the quota | `NOVA4021` |

use std::fmt;

use nova_request::Intent;
use nova_types::Effect;

/// The registered code for a closed or draining session.
pub const SESSION_CLOSED: &str = "NOVA7002";

/// The registered code for an effect the session does not hold.
pub const CAPABILITY_NOT_GRANTED: &str = "NOVA3002";

/// The registered code for the `unsafe` effect when it is not available.
pub const UNSAFE_NOT_PERMITTED: &str = "NOVA3004";

/// The registered code for the `net` effect when it is not available.
pub const NETWORK_NOT_PERMITTED: &str = "NOVA3005";

/// The registered code for a path outside the session's allowed roots.
pub const FILESYSTEM_SCOPE_VIOLATION: &str = "NOVA3006";

/// The registered code for a manifest that exceeds the session's grants.
pub const MANIFEST_EXCEEDS_GRANTS: &str = "NOVA3001";

/// The registered code for a declared memory that exceeds the envelope.
pub const MEMORY_BUDGET_EXCEEDED: &str = "NOVA4001";

/// The registered code for a declared thread count above the allowance.
pub const THREAD_LIMIT_EXCEEDED: &str = "NOVA4022";

/// The registered code for a declared wall-clock above the budget.
pub const WALL_CLOCK_EXCEEDED: &str = "NOVA4023";

/// The registered code for a charge above a declared budget.
pub const BUDGET_CHARGE_EXCEEDED: &str = "NOVA4021";

/// What a session is asked to admit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionRequest {
    /// The request's identifier.
    pub request_id: String,
    /// The effects the request needs.
    pub effects: Vec<Effect>,
    /// The paths the request will open.
    pub paths: Vec<String>,
    /// The intent the request declares.
    pub intent: Option<Intent>,
    /// The memory the request declares it needs, in bytes.
    pub mem_bytes: u64,
    /// The threads the request declares it needs.
    pub threads: u32,
    /// The wall-clock time the request declares it needs, in milliseconds.
    pub wall_ms: u64,
    /// The temporary files the request declares it will create, in bytes.
    pub temp_file_bytes: u64,
}

impl AdmissionRequest {
    /// A request that asks for nothing.
    pub fn new(request_id: impl Into<String>) -> AdmissionRequest {
        AdmissionRequest {
            request_id: request_id.into(),
            effects: Vec::new(),
            paths: Vec::new(),
            intent: None,
            mem_bytes: 0,
            threads: 0,
            wall_ms: 0,
            temp_file_bytes: 0,
        }
    }

    /// Declares the effects the request needs.
    pub fn requiring(mut self, effects: impl IntoIterator<Item = Effect>) -> AdmissionRequest {
        self.effects = effects.into_iter().collect();
        self
    }

    /// Declares a path the request will open.
    pub fn opening(mut self, path: impl Into<String>) -> AdmissionRequest {
        self.paths.push(path.into());
        self
    }

    /// Declares the intent.
    pub fn with_intent(mut self, intent: Intent) -> AdmissionRequest {
        self.intent = Some(intent);
        self
    }

    /// Declares the memory the request needs.
    pub fn with_memory(mut self, bytes: u64) -> AdmissionRequest {
        self.mem_bytes = bytes;
        self
    }

    /// Declares the threads the request needs.
    pub fn with_threads(mut self, threads: u32) -> AdmissionRequest {
        self.threads = threads;
        self
    }

    /// Declares the wall-clock the request needs.
    pub fn with_wall_clock(mut self, milliseconds: u64) -> AdmissionRequest {
        self.wall_ms = milliseconds;
        self
    }

    /// Declares the temporary files the request will create.
    pub fn with_temporary_files(mut self, bytes: u64) -> AdmissionRequest {
        self.temp_file_bytes = bytes;
        self
    }
}

/// A refusal to admit a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionRejection {
    /// The registered code.
    pub code: &'static str,
    /// A human-readable description of the refusal.
    pub message: String,
    /// The effect that was not granted, when the refusal is about one.
    pub missing_effect: Option<Effect>,
}

impl AdmissionRejection {
    /// Builds a refusal.
    pub fn new(code: &'static str, message: impl Into<String>) -> AdmissionRejection {
        AdmissionRejection {
            code,
            message: message.into(),
            missing_effect: None,
        }
    }

    /// Builds a refusal naming the effect that was not granted.
    pub fn missing_effect(
        code: &'static str,
        effect: Effect,
        message: impl Into<String>,
    ) -> AdmissionRejection {
        AdmissionRejection {
            code,
            message: message.into(),
            missing_effect: Some(effect),
        }
    }

    /// The registry entry this refusal names.
    pub fn entry(&self) -> Option<&'static nova_errors::ErrorEntry> {
        nova_errors::lookup(self.code)
    }
}

impl fmt::Display for AdmissionRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for AdmissionRejection {}
