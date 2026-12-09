//! The structured diagnostic — the `nova.error/1` payload.
//!
//! A diagnostic is what a rejection *is*. Its shape is fixed by
//! `NOVA_AGENT_INTERFACE_SPEC.md` §4.2 and `STRUCTURED_REQUEST_SCHEMA.md`
//! §6:
//!
//! ```text
//! { "code": "NOVA3002", "severity": "error", "stage": "capability",
//!   "message": "...", "path": "requires.effects[1]", "hint": "...",
//!   "context": { ... } }
//! ```
//!
//! # The rules a diagnostic obeys
//!
//! * **`code` is the contract.** The message is human-facing and may be
//!   reworded at any time; the code may not change meaning
//!   (`AGENT_ERROR_CODES.md` §1.2). Every code a diagnostic carries is looked
//!   up in the registry, so a diagnostic can never name a code that does not
//!   exist.
//! * **`severity` and `stage` come from the registry**, not from the call
//!   site, so they cannot drift from the published values.
//! * **`path` locates the fault** in the request, and `hint` is a
//!   machine-usable suggestion. The hint is advisory and never a substitute
//!   for the code.

use std::collections::BTreeMap;

use nova_canonical::Value;

use crate::registry::{lookup, ErrorEntry};
use crate::severity::Severity;
use crate::stage::Stage;

/// A structured diagnostic.
#[derive(Debug, Clone, PartialEq)]
pub struct Diagnostic {
    /// The registered code, e.g. `NOVA3002`.
    pub code: String,
    /// The code's published severity.
    pub severity: Severity,
    /// The pipeline stage that produced the diagnostic.
    pub stage: Stage,
    /// A human-readable description of the fault.
    pub message: String,
    /// A JSON-pointer-like locator into the request, e.g. `resources.mem_bytes`.
    pub path: Option<String>,
    /// A machine-usable suggestion for correcting the fault.
    pub hint: Option<String>,
    /// Extra structured facts about the fault.
    pub context: BTreeMap<String, Value>,
}

impl Diagnostic {
    /// Builds a diagnostic for a registered code.
    ///
    /// The severity and the stage are taken from the registry, so they always
    /// agree with the published values.
    ///
    /// # Panics
    ///
    /// Panics if `code` is not a registered code. That is a programming
    /// error, not a client error: a caller must not invent a code. Every
    /// rejection path in this workspace names a code from
    /// `AGENT_ERROR_CODES.md`.
    pub fn new(code: &str, message: impl Into<String>) -> Diagnostic {
        let entry: &ErrorEntry = lookup(code).unwrap_or_else(|| {
            panic!(
                "diagnostic code `{}` is not in the registry; a code must be published \
                 in AGENT_ERROR_CODES.md",
                code
            )
        });
        Diagnostic {
            code: entry.code.to_owned(),
            severity: entry.severity,
            stage: entry.stage,
            message: message.into(),
            path: None,
            hint: None,
            context: BTreeMap::new(),
        }
    }

    /// Sets the locator of the fault.
    pub fn with_path(mut self, path: impl Into<String>) -> Diagnostic {
        self.path = Some(path.into());
        self
    }

    /// Sets the machine-usable suggestion.
    pub fn with_hint(mut self, hint: impl Into<String>) -> Diagnostic {
        self.hint = Some(hint.into());
        self
    }

    /// Adds a structured fact about the fault.
    pub fn with_context(mut self, key: impl Into<String>, value: Value) -> Diagnostic {
        self.context.insert(key.into(), value);
        self
    }

    /// The registry entry this diagnostic names.
    pub fn entry(&self) -> Option<&'static ErrorEntry> {
        lookup(&self.code)
    }
}

impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)?;
        if let Some(path) = &self.path {
            write!(f, " (at {})", path)?;
        }
        Ok(())
    }
}

impl std::error::Error for Diagnostic {}
