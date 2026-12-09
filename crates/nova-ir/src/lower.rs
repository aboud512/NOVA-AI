//! Builder helpers for the IR module.
//!
//! These are convenience constructors only — the model is public data,
//! and anyone may write a `Module` by hand. What they encode is nothing:
//! every rule the module must satisfy is enforced by [`crate::validate`],
//! never by the builder.
//!
//! No lowering exists here (the IR builder is a later unit). The helpers
//! exist so that tests and tooling can state a canonical module without
//! repeating the whole `Vec<…>` boilerplate every time.

use std::collections::BTreeSet;

use nova_types::{Effect, Tier};

use crate::module::{
    Capabilities, ConstantDecl, DebugInfo, ExternKind, ExternRef, Function, Lifetime, Module,
    ModuleMeta, Ownership, Region, ResourceDecl, SchemaVersions, CAPABILITIES_SCHEMA_ID,
};
use crate::module::BudgetCharge;
use crate::regions::RegionKind;
use crate::types::IrType;
use crate::value::ResourceKind;

/// A small builder to state a module without filling every field by hand.
#[derive(Debug)]
///
/// Nothing it does is magic; everything it builds must still pass
/// [`crate::validate::validate`].
#[derive(Default)]
pub struct ModuleBuilder {
    meta: ModuleMeta,
    types: Vec<IrType>,
    consts: Vec<ConstantDecl>,
    functions: Vec<Function>,
    resources: Vec<ResourceDecl>,
    externs: Vec<ExternRef>,
    capabilities: Option<Capabilities>,
    debug: Option<DebugInfo>,
}

impl ModuleBuilder {
    /// An empty builder with the published defaults.
    pub fn new() -> ModuleBuilder {
        ModuleBuilder::default()
    }

    /// Sets the module name.
    pub fn with_name(mut self, name: impl Into<String>) -> ModuleBuilder {
        self.meta.name = name.into();
        self
    }

    /// Sets the producer string.
    pub fn with_producer(mut self, producer: impl Into<String>) -> ModuleBuilder {
        self.meta.producer = producer.into();
        self
    }

    /// Sets the toolchain version.
    pub fn with_toolchain(mut self, version: impl Into<String>) -> ModuleBuilder {
        self.meta.toolchain_version = version.into();
        self
    }

    /// Sets the originating request id.
    pub fn with_request_id(mut self, request_id: impl Into<String>) -> ModuleBuilder {
        self.meta.request_id = Some(request_id.into());
        self
    }

    /// Pushes a type onto the table and returns its id.
    pub fn push_type(&mut self, ty: IrType) -> u32 {
        self.types.push(ty);
        (self.types.len() - 1) as u32
    }

    /// Pushes a constant onto the table and returns its id.
    pub fn push_const(&mut self, type_id: u32, bytes: Vec<u8>) -> u32 {
        let const_id = self.consts.len() as u32;
        self.consts.push(ConstantDecl {
            const_id,
            type_id,
            bytes,
        });
        const_id
    }

    /// Pushes a function onto the table and returns its id.
    pub fn push_function(&mut self, function: Function) -> u32 {
        let func_id = self.functions.len() as u32;
        self.functions.push(Function {
            func_id,
            ..function
        });
        func_id
    }

    /// Pushes a resource onto the table and returns nothing.
    pub fn push_resource(&mut self, resource: ResourceDecl) -> &mut Self {
        self.resources.push(resource);
        self
    }

    /// A resource named `id` of the given kind, with the given footprint.
    pub fn resource(id: impl Into<String>, kind: ResourceKind, mem_bytes: u64) -> ResourceDecl {
        ResourceDecl {
            id: id.into(),
            kind,
            ownership: Ownership::Owned,
            lifetime: Lifetime::Module,
            mem_bytes,
            seed: None,
            hardware: None,
            reuse: false,
        }
    }

    /// Marks the resource as a seed resource carrying `seed`.
    pub fn seed(mut resource: ResourceDecl, seed: u64) -> ResourceDecl {
        resource.kind = ResourceKind::Seed;
        resource.seed = Some(seed);
        resource.mem_bytes = 0;
        resource
    }

    /// Marks the resource as supporting a tier.
    pub fn supports(mut resource: ResourceDecl, tier: Tier) -> ResourceDecl {
        resource.hardware = Some(tier);
        resource
    }

    /// A borrowed resource.
    pub fn borrowed(mut resource: ResourceDecl) -> ResourceDecl {
        resource.ownership = Ownership::Borrowed;
        resource
    }

    /// Marks the resource as reusable.
    pub fn reusable(mut resource: ResourceDecl) -> ResourceDecl {
        resource.reuse = true;
        resource
    }

    /// Pushes an external artefact reference.
    pub fn push_extern(&mut self, extern_ref: ExternRef) -> &mut Self {
        self.externs.push(extern_ref);
        self
    }

    /// An external artefact reference to a model by id.
    pub fn artefact(
        artefact_id: impl Into<String>,
        kind: ExternKind,
        hash: impl Into<String>,
        version: impl Into<String>,
        size_bytes: u64,
    ) -> ExternRef {
        ExternRef {
            artefact_id: artefact_id.into(),
            kind,
            hash_alg: "sha256".to_owned(),
            hash: hash.into(),
            version: version.into(),
            size_bytes,
            uri_hint: None,
        }
    }

    /// Sets the capability manifest explicitly.
    pub fn with_capabilities(mut self, capabilities: Capabilities) -> ModuleBuilder {
        self.capabilities = Some(capabilities);
        self
    }

    /// Sets the module's total budget.
    pub fn with_budget(mut self, budget_mem_bytes: u64) -> ModuleBuilder {
        match &mut self.capabilities {
            Some(capabilities) => capabilities.budget_mem_bytes = budget_mem_bytes,
            None => {
                self.capabilities = Some(Capabilities {
                    effects: BTreeSet::new(),
                    hardware_min_tier: Tier::Scalar,
                    budget_mem_bytes,
                    binds_to: CAPABILITIES_SCHEMA_ID.to_owned(),
                })
            }
        }
        self
    }

    /// Sets the hardware minimum tier.
    pub fn with_hardware(mut self, min_tier: Tier) -> ModuleBuilder {
        match &mut self.capabilities {
            Some(capabilities) => capabilities.hardware_min_tier = min_tier,
            None => {
                self.capabilities = Some(Capabilities {
                    effects: BTreeSet::new(),
                    hardware_min_tier: min_tier,
                    budget_mem_bytes: 0,
                    binds_to: CAPABILITIES_SCHEMA_ID.to_owned(),
                })
            }
        }
        self
    }

    /// Sets the module-level effect manifest.
    pub fn with_effects(mut self, effects: impl IntoIterator<Item = Effect>) -> ModuleBuilder {
        let effects: BTreeSet<Effect> = effects.into_iter().collect();
        let budget_mem_bytes = self
            .capabilities
            .as_ref()
            .map(|capabilities| capabilities.budget_mem_bytes)
            .unwrap_or(0);
        self.capabilities = Some(Capabilities {
            effects,
            hardware_min_tier: Tier::Scalar,
            budget_mem_bytes,
            binds_to: CAPABILITIES_SCHEMA_ID.to_owned(),
        });
        self
    }

    /// Attaches debug info.
    pub fn with_debug(mut self, notes: impl IntoIterator<Item = impl Into<String>>) -> ModuleBuilder {
        self.debug = Some(DebugInfo {
            notes: notes.into_iter().map(Into::into).collect(),
            provenance: Vec::new(),
        });
        self
    }

    /// Builds the module.
    pub fn build(self) -> Module {
        Module {
            meta: self.meta,
            schema_versions: SchemaVersions::published(),
            types: self.types,
            consts: self.consts,
            functions: self.functions,
            resources: self.resources,
            externs: self.externs,
            capabilities: self.capabilities.unwrap_or(Capabilities {
                effects: BTreeSet::new(),
                hardware_min_tier: Tier::Scalar,
                budget_mem_bytes: 0,
                binds_to: CAPABILITIES_SCHEMA_ID.to_owned(),
            }),
            debug: self.debug,
        }
    }

    /// Builds a region of the given kind.
    pub fn region(kind: RegionKind, bound: Option<u64>) -> Region {
        Region {
            kind,
            bound,
            budget: BudgetCharge {
            mem_bytes: Some(1 << 20),
            ops: Some(0),
            threads: Some(0),
            wall_ms: Some(0),
        },
            ops: Vec::new(),
            regions: Vec::new(),
            contents: None,
        }
    }
}
