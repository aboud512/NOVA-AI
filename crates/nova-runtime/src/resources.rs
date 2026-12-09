//! The runtime's resources (`RUNTIME_SPEC.md` §4.4).
//!
//! An `orchestration` region sequences **stages**, and every stage
//! declares the resources it acquires — model weights, a tokenizer, a
//! dataset — and must release them **before the next stage begins**. A
//! resource that is still held at a stage boundary is a leak: it is
//! **detected and reported** (`NOVA4024`), never silently carried over.
//!
//! # What may be acquired
//!
//! The artefacts a stage may acquire are the module's **externs** — the
//! external references the module declares. The registry resolves
//! nothing that was not declared: a stage that acquires a kind the
//! module does not declare is refused with `NOVA5024`
//! (`unresolved_extern`).
//!
//! # The resolution rule
//!
//! The IR's `resource.*` operations name a *kind*, not an artefact: the
//! catalogue's `resource.acquire_model` takes no operand. The registry
//! therefore resolves a kind to the first declared artefact of that kind
//! that is not yet held, and a release resolves to the artefact the
//! current stage acquired. Both rules are deterministic and total.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use nova_errors::Diagnostic;
use nova_ir::module::ExternKind;

/// The registered code of a resource that could not be acquired
/// (`NOVA5024` `unresolved_extern`).
pub const UNRESOLVED_EXTERN: &str = "NOVA5024";

/// The registered code of a resource that was not released
/// (`NOVA4024` `resource_leak_detected`).
pub const RESOURCE_LEAK: &str = "NOVA4024";

/// What kind of artefact a handle names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResourceKind {
    /// Model weights.
    Model,
    /// A tokenizer.
    Tokenizer,
    /// A dataset.
    Dataset,
}

impl ResourceKind {
    /// Every kind, in the catalogue's order.
    pub const ALL: [ResourceKind; 3] = [
        ResourceKind::Model,
        ResourceKind::Tokenizer,
        ResourceKind::Dataset,
    ];

    /// The kind's name, as the artefact kinds are named.
    pub const fn as_str(self) -> &'static str {
        match self {
            ResourceKind::Model => "model",
            ResourceKind::Tokenizer => "tokenizer",
            ResourceKind::Dataset => "dataset",
        }
    }

    /// The runtime kind of an external artefact, when the artefact is
    /// one a stage may acquire.
    pub const fn of_extern(kind: ExternKind) -> Option<ResourceKind> {
        match kind {
            ExternKind::Model => Some(ResourceKind::Model),
            ExternKind::Tokenizer => Some(ResourceKind::Tokenizer),
            ExternKind::Dataset => Some(ResourceKind::Dataset),
            ExternKind::Optimizer => None,
        }
    }
}

/// What a `resource.*` operation does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceAction {
    /// Acquire an artefact of the kind.
    Acquire(ResourceKind),
    /// Release the artefact of the kind.
    Release(ResourceKind),
}

impl ResourceAction {
    /// The action an operation id performs.
    ///
    /// The catalogue's `resource.*` operations are the only ones the
    /// runner treats as resource operations; every other id is
    /// dispatched elsewhere.
    pub fn of_op(op_id: &str) -> Option<ResourceAction> {
        let (acquires, kind) = match op_id {
            "resource.acquire_model" => (true, ResourceKind::Model),
            "resource.acquire_tokenizer" => (true, ResourceKind::Tokenizer),
            "resource.acquire_dataset" => (true, ResourceKind::Dataset),
            "resource.release_model" => (false, ResourceKind::Model),
            "resource.release_tokenizer" => (false, ResourceKind::Tokenizer),
            "resource.release_dataset" => (false, ResourceKind::Dataset),
            _ => return None,
        };
        Some(if acquires {
            ResourceAction::Acquire(kind)
        } else {
            ResourceAction::Release(kind)
        })
    }
}

/// One acquired resource.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceHandle {
    /// The kind of resource.
    pub kind: ResourceKind,
    /// The artefact's identifier — the extern's `artefact_id`.
    pub id: String,
    /// The stage that acquired it.
    pub stage: String,
}

/// The artefacts the module declares, and the ones the runtime holds.
///
/// The registry holds two things: the **declared** artefacts (seeded
/// from the module's externs) and the **held** ones (acquired by a
/// stage and not yet released).
#[derive(Debug, Default)]
pub struct ResourceRegistry {
    declared: BTreeMap<ResourceKind, Vec<String>>,
    held: BTreeMap<String, ResourceHandle>,
}

impl ResourceRegistry {
    /// An empty registry.
    pub fn new() -> ResourceRegistry {
        ResourceRegistry::default()
    }

    /// Declares an artefact the module references.
    ///
    /// A declaration is repeated harmlessly: the same artefact is
    /// declared once.
    pub fn declare(&mut self, kind: ResourceKind, id: &str) {
        let declared = self.declared.entry(kind).or_default();
        if !declared.iter().any(|known| known == id) {
            declared.push(id.to_owned());
        }
    }

    /// The number of resources currently held.
    pub fn held(&self) -> usize {
        self.held.len()
    }

    /// The resources currently held, in identifier order.
    pub fn handles(&self) -> Vec<&ResourceHandle> {
        self.held.values().collect()
    }

    /// The identifiers of the declared artefacts of a kind.
    pub fn declared_of(&self, kind: ResourceKind) -> &[String] {
        self.declared
            .get(&kind)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Acquires an artefact of the kind for a stage.
    ///
    /// The registry resolves the kind to the first declared artefact of
    /// that kind that is not yet held. A kind the module does not
    /// declare — or one whose artefacts are all held — is refused with
    /// `NOVA5024`: the registry resolves nothing that was not declared.
    pub fn acquire(
        &mut self,
        kind: ResourceKind,
        stage: &str,
    ) -> Result<ResourceHandle, Diagnostic> {
        let candidate = self
            .declared
            .get(&kind)
            .and_then(|declared| {
                declared
                    .iter()
                    .find(|id| !self.held.contains_key(*id))
                    .cloned()
            });
        let Some(id) = candidate else {
            let declared = self.declared_of(kind);
            return Err(Diagnostic::new(
                UNRESOLVED_EXTERN,
                format!(
                    "the stage `{stage}` acquires a {} artefact, but the module declares {} and none of them is available",
                    kind.as_str(),
                    declared.len()
                ),
            )
            .with_path(format!("{stage}.resource.{}", kind.as_str()))
            .with_hint(
                "Declare the artefact as an extern of the module, or release the one already held."
                    .to_owned(),
            ));
        };
        let handle = ResourceHandle {
            kind,
            id: id.clone(),
            stage: stage.to_owned(),
        };
        self.held.insert(id, handle.clone());
        Ok(handle)
    }

    /// Releases the artefact of the kind the stage acquired.
    ///
    /// Releasing an artefact the stage never acquired is a bookkeeping
    /// fault (`NOVA4024`): it is reported, never ignored.
    pub fn release(&mut self, kind: ResourceKind, stage: &str) -> Result<ResourceHandle, Diagnostic> {
        let candidate = self
            .held
            .values()
            .filter(|handle| handle.kind == kind && handle.stage == stage)
            .map(|handle| handle.id.clone())
            .next();
        let Some(id) = candidate else {
            return Err(Diagnostic::new(
                RESOURCE_LEAK,
                format!(
                    "the stage `{stage}` releases a {} artefact it never acquired",
                    kind.as_str()
                ),
            )
            .with_path(format!("{stage}.resource.{}", kind.as_str()))
            .with_hint("Acquire the artefact before releasing it.".to_owned()));
        };
        let handle = self.held.remove(&id).expect("the identifier was just found");
        Ok(handle)
    }

    /// The resources a stage acquired and has not released.
    pub fn unreleased_of_stage(&self, stage: &str) -> Vec<&ResourceHandle> {
        self.held
            .values()
            .filter(|handle| handle.stage == stage)
            .collect()
    }

    /// Checks a stage boundary: every resource the stage acquired must
    /// have been released before the next stage begins.
    pub fn check_stage_boundary(&self, stage: &str) -> Result<(), Diagnostic> {
        let leaked = self.unreleased_of_stage(stage);
        if leaked.is_empty() {
            return Ok(());
        }
        let names: Vec<&str> = leaked.iter().map(|handle| handle.id.as_str()).collect();
        Err(Diagnostic::new(
            RESOURCE_LEAK,
            format!(
                "the stage `{stage}` ended holding {} resource(s): {}",
                names.len(),
                names.join(", ")
            ),
        )
        .with_path(stage.to_owned())
        .with_hint("Release every acquired resource before the stage ends.".to_owned()))
    }
}
