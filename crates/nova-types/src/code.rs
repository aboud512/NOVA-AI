//! The shape of a diagnostic code, without the registry behind it.
//!
//! The diagnostic registry itself — every code with its name, severity and
//! stage — is `AGENT_ERROR_CODES.md`, and the Rust crate that transcribes it
//! is `nova-errors` (W3). This module carries only what the rest of the
//! workspace needs *before* that registry exists:
//!
//! * the **families** and what each family means;
//! * the **shape** of a code — a family and a three-digit serial;
//! * the **severity** a diagnostic carries.
//!
//! The serial range `990`–`999` within each family is reserved for internal
//! diagnostics that must never be exposed to a client
//! (`AGENT_ERROR_CODES.md` §1.2). [`ErrorCode::is_internal_reserved`] marks it,
//! so a client-facing emitter can refuse to surface one by mistake.

/// A family of diagnostic codes: the leading digit of a code.
///
/// The families and their meanings are fixed by `AGENT_ERROR_CODES.md` §1.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CodeFamily {
    /// `NOVA0xxx` — lexical, syntactic and deserialisation problems.
    Lexical,
    /// `NOVA1xxx` — names, identifiers, catalogue and versioning.
    Names,
    /// `NOVA2xxx` — types, schemas and shapes.
    Types,
    /// `NOVA3xxx` — effects, capabilities and permissions.
    Capabilities,
    /// `NOVA4xxx` — ownership, memory and budgets.
    Resources,
    /// `NOVA5xxx` — IR structure, regions, lowering and canonical form.
    Ir,
    /// `NOVA6xxx` — backend, kernel selection and code generation.
    Backend,
    /// `NOVA7xxx` — runtime, scheduling, execution and cancellation.
    Runtime,
    /// `NOVA8xxx` — engines and file formats.
    Engines,
}

impl CodeFamily {
    /// Every family, in code-space order.
    pub const ALL: [CodeFamily; 9] = [
        CodeFamily::Lexical,
        CodeFamily::Names,
        CodeFamily::Types,
        CodeFamily::Capabilities,
        CodeFamily::Resources,
        CodeFamily::Ir,
        CodeFamily::Backend,
        CodeFamily::Runtime,
        CodeFamily::Engines,
    ];

    /// The leading digit of the family.
    pub const fn digit(self) -> u8 {
        match self {
            CodeFamily::Lexical => 0,
            CodeFamily::Names => 1,
            CodeFamily::Types => 2,
            CodeFamily::Capabilities => 3,
            CodeFamily::Resources => 4,
            CodeFamily::Ir => 5,
            CodeFamily::Backend => 6,
            CodeFamily::Runtime => 7,
            CodeFamily::Engines => 8,
        }
    }

    /// The family's name as used in prose about the code space.
    pub const fn as_str(self) -> &'static str {
        match self {
            CodeFamily::Lexical => "lexical",
            CodeFamily::Names => "names",
            CodeFamily::Types => "types",
            CodeFamily::Capabilities => "capabilities",
            CodeFamily::Resources => "resources",
            CodeFamily::Ir => "ir",
            CodeFamily::Backend => "backend",
            CodeFamily::Runtime => "runtime",
            CodeFamily::Engines => "engines",
        }
    }
}

/// A diagnostic code: a family and a three-digit serial.
///
/// A code is stable for the lifetime of the major schema version. Changing
/// the *meaning* of a code requires a new code; changing a code's stage
/// requires a major schema version (`AGENT_ERROR_CODES.md` §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ErrorCode {
    family: CodeFamily,
    serial: u16,
}

impl ErrorCode {
    /// The first serial reserved for internal diagnostics in each family.
    ///
    /// Codes from this serial upwards are for NOVA's own internal faults and
    /// must never be surfaced to a client (`AGENT_ERROR_CODES.md` §1.2).
    pub const INTERNAL_RESERVED_FROM: u16 = 990;

    /// Builds a code from a family and a serial.
    ///
    /// Returns `None` when the serial is outside the published range: a
    /// serial below 1 has no published meaning, and a serial above 999 does
    /// not fit the three-digit space.
    pub const fn new(family: CodeFamily, serial: u16) -> Option<Self> {
        if serial < 1 || serial > 999 {
            return None;
        }
        Some(ErrorCode { family, serial })
    }

    /// The code's family.
    pub const fn family(self) -> CodeFamily {
        self.family
    }

    /// The code's three-digit serial.
    pub const fn serial(self) -> u16 {
        self.serial
    }

    /// Whether the serial falls in the range reserved for internal use.
    pub const fn is_internal_reserved(self) -> bool {
        self.serial >= ErrorCode::INTERNAL_RESERVED_FROM
    }

    /// The code exactly as it appears on the wire, e.g. `NOVA3002`.
    pub fn as_str(self) -> String {
        format!("NOVA{}{:03}", self.family.digit(), self.serial)
    }
}

impl std::fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NOVA{}{:03}", self.family.digit(), self.serial)
    }
}

/// The severity a diagnostic carries.
///
/// `AGENT_ERROR_CODES.md` §1.5 fixes the three levels. A severity may only
/// change in a major schema version, because clients may branch on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Severity {
    /// The request failed.
    Error,
    /// The request succeeded with a degradation or a caveat.
    Warning,
    /// Informational; the request succeeded.
    Note,
}

impl Severity {
    /// Every severity, from most to least severe.
    pub const ALL: [Severity; 3] = [Severity::Error, Severity::Warning, Severity::Note];

    /// The severity's name as it appears in a diagnostic's `severity` field.
    pub const fn as_str(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Note => "note",
        }
    }
}

impl std::fmt::Display for Severity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}
