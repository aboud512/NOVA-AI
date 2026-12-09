//! The severity a diagnostic carries.
//!
//! `AGENT_ERROR_CODES.md` §1.5 fixes three severities:
//!
//! | Severity | Meaning |
//! |---|---|
//! | `error` | the request failed |
//! | `warning` | the request succeeded with a degradation or caveat |
//! | `note` | informational |
//!
//! A severity may only change in a major schema version, because clients may
//! branch on it (`AGENT_ERROR_CODES.md` §3).

use std::fmt;

/// The severity a diagnostic carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Severity {
    /// The request failed.
    Error,
    /// The request succeeded with a degradation or caveat.
    Warning,
    /// Informational; the request succeeded.
    Note,
}

impl Severity {
    /// Every severity, from most to least severe.
    pub const ALL: [Severity; 3] = [Severity::Error, Severity::Warning, Severity::Note];

    /// The severity's name as it appears in the registry and on the wire.
    pub const fn as_str(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Note => "note",
        }
    }

    /// Whether this severity means the request did not succeed.
    ///
    /// A `warning` and a `note` are both non-fatal: the request succeeded with
    /// a caveat, or with information attached.
    pub const fn is_failure(self) -> bool {
        matches!(self, Severity::Error)
    }

    /// Parses the severity token used in `AGENT_ERROR_CODES.md`.
    ///
    /// Returns `None` for anything the document does not publish, so a
    /// malformed registry cannot be silently accepted.
    pub fn parse(token: &str) -> Option<Severity> {
        match token {
            "error" => Some(Severity::Error),
            "warning" => Some(Severity::Warning),
            "note" => Some(Severity::Note),
            _ => None,
        }
    }
}

impl fmt::Display for Severity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
