//! The effect set: what a request or an operation may do to the world.
//!
//! The effect set is fixed by `SECURITY_MODEL.md` §4.1 and `NOVA_IR_SPEC.md`
//! §7.1: `pure`, `mem`, `io`, `fs`, `net`, `unsafe`. It is the unit of
//! capability granting, and it is the vocabulary the capability validator
//! compares a request against a session's grants.
//!
//! Two properties are load-bearing and are stated here rather than left to
//! the validator:
//!
//! * **`pure` is the absence of the others.** It is never *granted*; it is the
//!   default. The other five each require an explicit grant.
//! * **There is no implication between effects.** `fs` does not imply `net`,
//!   and `mem` does not imply `unsafe`. A request that needs two effects needs
//!   both granted.
//!
//! This module names the effects. It does not decide whether a request's
//! effect set is admissible — that is `nova-validate`'s work (W6).

/// An effect: something an operation performs that is observable outside the
/// computation itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Effect {
    /// No observable side effect; deterministic given the same inputs and
    /// configuration. The default, and never granted.
    Pure,
    /// Allocation and release of memory under a budget, or mapping a buffer.
    Mem,
    /// Reading or writing byte streams that are not the filesystem.
    Io,
    /// Accessing the filesystem.
    Fs,
    /// Communicating over a network.
    Net,
    /// Breaking the normal memory-safety and shape-safety guarantees.
    Unsafe,
}

impl Effect {
    /// Every effect, in the order the security model lists them.
    pub const ALL: [Effect; 6] = [
        Effect::Pure,
        Effect::Mem,
        Effect::Io,
        Effect::Fs,
        Effect::Net,
        Effect::Unsafe,
    ];

    /// The effect's name exactly as it appears in a request's
    /// `requires.effects` list and in a session's grant set.
    pub const fn as_str(self) -> &'static str {
        match self {
            Effect::Pure => "pure",
            Effect::Mem => "mem",
            Effect::Io => "io",
            Effect::Fs => "fs",
            Effect::Net => "net",
            Effect::Unsafe => "unsafe",
        }
    }

    /// Whether this effect must be explicitly granted to a session.
    ///
    /// `pure` is the absence of side effects and is never granted; it is
    /// always available. Every other effect requires an explicit grant
    /// (`SECURITY_MODEL.md` §4.1).
    pub const fn requires_grant(self) -> bool {
        !matches!(self, Effect::Pure)
    }

    /// Parses an effect name.
    ///
    /// Returns `None` for a name the effect set does not publish, so an
    /// unknown effect is never silently accepted.
    pub fn parse(name: &str) -> Option<Effect> {
        match name {
            "pure" => Some(Effect::Pure),
            "mem" => Some(Effect::Mem),
            "io" => Some(Effect::Io),
            "fs" => Some(Effect::Fs),
            "net" => Some(Effect::Net),
            "unsafe" => Some(Effect::Unsafe),
            _ => None,
        }
    }
}

impl std::fmt::Display for Effect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Every effect, as the literal wire strings.
///
/// The order matches [`Effect::ALL`].
pub const EFFECTS: [&str; 6] = ["pure", "mem", "io", "fs", "net", "unsafe"];
