//! The capability grants of a session.
//!
//! The effect set is `pure mem io fs net unsafe`. `pure` denotes the absence
//! of side effects and **needs no grant**; the other five each require an
//! explicit grant (`AGENT_SESSION_MODEL.md` §4).
//!
//! # Who may do what
//!
//! | Action | Who | Effect on the session |
//! |---|---|---|
//! | issue a grant | the Agent Host (outside NOVA) | the manifest is installed |
//! | narrow a grant | the owning client | the granted set shrinks |
//! | revoke a grant | the owning client | the granted set shrinks, immediately for admission |
//! | widen a grant | **nobody but the Agent Host** | refused with `NOVA3001` |
//!
//! A client **cannot promote itself to issuer** (ADR-0026). The first
//! manifest installed on a session is the issuance; every later manifest must
//! be a **subset** of what is already granted.
//!
//! # Before a manifest is installed
//!
//! A session that holds no manifest holds **only `pure`**. That is the
//! default, not an accident: nothing beyond `pure` may be used until a grant
//! says so.

use std::collections::BTreeSet;
use std::fmt;

use nova_request::Intent;
use nova_types::Effect;

/// The registered code for a manifest that exceeds the session's grants.
pub const MANIFEST_EXCEEDS_GRANTS: &str = "NOVA3001";

/// A capability manifest, as the Agent Host issues it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GrantManifest {
    /// The effects the session is granted.
    pub effects: BTreeSet<Effect>,
    /// The artefact roots the session may open.
    pub paths: Vec<String>,
    /// The intents the session may submit, or `None` for every intent.
    pub intents: Option<BTreeSet<Intent>>,
}

impl GrantManifest {
    /// A manifest granting exactly the given effects.
    pub fn with_effects(effects: impl IntoIterator<Item = Effect>) -> GrantManifest {
        GrantManifest {
            effects: effects.into_iter().collect(),
            paths: Vec::new(),
            intents: None,
        }
    }

    /// Adds an allowed root.
    pub fn allowing_path(mut self, root: impl Into<String>) -> GrantManifest {
        self.paths.push(root.into());
        self
    }

    /// Restricts the manifest to a set of intents.
    pub fn allowing_intents(
        mut self,
        intents: impl IntoIterator<Item = Intent>,
    ) -> GrantManifest {
        self.intents = Some(intents.into_iter().collect());
        self
    }
}

/// A refusal to change the grants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrantError {
    /// The registered code.
    pub code: &'static str,
    /// A human-readable description.
    pub message: String,
}

impl fmt::Display for GrantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for GrantError {}

/// The capability manifest attached to a session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grants {
    installed: bool,
    effects: BTreeSet<Effect>,
    paths: Vec<String>,
    intents: Option<BTreeSet<Intent>>,
}

impl Default for Grants {
    fn default() -> Grants {
        Grants::empty()
    }
}

impl Grants {
    /// The state of a session that holds no manifest: `pure` only.
    pub fn empty() -> Grants {
        Grants {
            installed: false,
            effects: BTreeSet::new(),
            paths: Vec::new(),
            intents: None,
        }
    }

    /// Whether a manifest has been installed.
    pub fn is_installed(&self) -> bool {
        self.installed
    }

    /// The granted effects, excluding `pure`.
    pub fn effects(&self) -> &BTreeSet<Effect> {
        &self.effects
    }

    /// The allowed artefact roots.
    pub fn paths(&self) -> &[String] {
        &self.paths
    }

    /// The allowed intents, or `None` when every intent is allowed.
    pub fn intents(&self) -> Option<&BTreeSet<Intent>> {
        self.intents.as_ref()
    }

    /// Whether the session may perform an effect.
    ///
    /// `pure` needs no grant and is always permitted.
    pub fn allows(&self, effect: Effect) -> bool {
        effect == Effect::Pure || self.effects.contains(&effect)
    }

    /// The effects of a requested set that the session does **not** hold.
    pub fn missing(&self, requested: &[Effect]) -> Vec<Effect> {
        requested
            .iter()
            .copied()
            .filter(|effect| !self.allows(*effect))
            .collect()
    }

    /// Whether the session may open a path.
    ///
    /// A path is permitted when it lies under one of the allowed roots. The
    /// comparison is **component-wise**: `/data/models` does not admit
    /// `/data/models-archive`, because the next character after the root is
    /// not a separator.
    pub fn permits_path(&self, path: &str) -> bool {
        self.paths
            .iter()
            .any(|root| path_is_within(path, root))
    }

    /// Whether the session may submit an intent.
    pub fn permits_intent(&self, intent: Intent) -> bool {
        match &self.intents {
            None => true,
            Some(intents) => intents.contains(&intent),
        }
    }

    /// Installs a manifest.
    ///
    /// The **first** manifest is the issuance and is taken as it comes. Every
    /// later manifest must be a subset of what is already granted: a client
    /// may narrow, never widen.
    pub fn install(&mut self, manifest: &GrantManifest) -> Result<(), GrantError> {
        if !self.installed {
            self.installed = true;
            self.effects = manifest.effects.clone();
            self.paths = manifest.paths.clone();
            self.intents = manifest.intents.clone();
            return Ok(());
        }

        // A later manifest may only narrow.
        let widened: Vec<&str> = manifest
            .effects
            .iter()
            .filter(|effect| !self.effects.contains(effect))
            .map(|effect| effect.as_str())
            .collect();
        if !widened.is_empty() {
            return Err(GrantError {
                code: MANIFEST_EXCEEDS_GRANTS,
                message: format!(
                    "the manifest grants the effects {widened:?}, which the session does not hold; \
                     a grant may be narrowed or revoked by the client, never widened"
                ),
            });
        }

        for root in &manifest.paths {
            if !self.paths.iter().any(|allowed| path_is_within(root, allowed)) {
                return Err(GrantError {
                    code: MANIFEST_EXCEEDS_GRANTS,
                    message: format!(
                        "the manifest allows the root `{root}`, which the session does not hold"
                    ),
                });
            }
        }

        if let Some(intents) = &manifest.intents {
            if let Some(allowed) = &self.intents {
                let extra: Vec<&str> = intents
                    .iter()
                    .filter(|intent| !allowed.contains(intent))
                    .map(|intent| intent.as_str())
                    .collect();
                if !extra.is_empty() {
                    return Err(GrantError {
                        code: MANIFEST_EXCEEDS_GRANTS,
                        message: format!(
                            "the manifest allows the intents {extra:?}, which the session does not hold"
                        ),
                    });
                }
            }
        }

        // The manifest is a subset: adopt it.
        self.effects = manifest.effects.clone();
        self.paths = manifest.paths.clone();
        if manifest.intents.is_some() {
            self.intents = manifest.intents.clone();
        }
        Ok(())
    }

    /// Narrows the granted effects to the given set.
    ///
    /// The result is the **intersection**: narrowing can only remove. The
    /// effect set is never widened by this call.
    pub fn narrow(&mut self, effects: &BTreeSet<Effect>) {
        self.effects = self.effects.intersection(effects).copied().collect();
    }

    /// Revokes effects.
    ///
    /// Revocation is immediate for admission. Effects already performed are
    /// not rolled back: NOVA has no transactional model for `fs` or `net`
    /// (`AGENT_SESSION_MODEL.md` §4).
    pub fn revoke(&mut self, effects: &BTreeSet<Effect>) {
        for effect in effects {
            self.effects.remove(effect);
        }
    }

    /// Narrows the allowed roots to the given set.
    pub fn narrow_paths(&mut self, paths: &[String]) {
        self.paths = self
            .paths
            .iter()
            .filter(|root| paths.iter().any(|kept| path_is_within(root, kept)))
            .cloned()
            .collect();
    }
}

/// Whether a path lies under a root.
///
/// The comparison is component-wise: the path must be the root itself, or
/// continue with a separator.
pub fn path_is_within(path: &str, root: &str) -> bool {
    let root = root.trim_end_matches('/');
    if root.is_empty() {
        return true;
    }
    if path == root {
        return true;
    }
    path.starts_with(root) && path.as_bytes().get(root.len()) == Some(&b'/')
}
