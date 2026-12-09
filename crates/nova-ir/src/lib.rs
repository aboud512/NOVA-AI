//! The NOVA IR core (Phase 2, units P-W1 through P-W3).
//!
//! This crate establishes the **type lattice**, the **value model** and
//! the **region registry** of the NOVA IR — the central internal
//! representation of ADR-0013 — the **operation catalogue** at the
//! metadata level, the **module model** and its **static validator**,
//! and the **`.nir` container** reader, writer and checker. It is the
//! foundation every later unit builds on; it builds on nothing but the
//! published vocabulary of Phase 1.
//!
//! # The modules
//!
//! * [`types`] — the type lattice (`NOVA_IR_SPEC.md` §4): scalar types,
//!   storage element types, composites (`tensor<T, D>`), the rules of
//!   implicit conversion and the storage-only rule for `f16`/`bf16`.
//!   Type system **1.0**; `Grad<T, D>` is not here, by design (ADR-0021).
//! * [`value`] — the value model: typed descriptors of scalars, tensors
//!   and resources. No fingerprint, no address, no buffer, no allocation.
//! * [`regions`] — the **six** published region kinds
//!   (`NOVA_IR_SPEC.md` §5) and their declarative rights and constraints.
//! * [`ops`] — the operation catalogue (`NOVA_IR_SPEC.md` §6): ids
//!   exactly as published, families, operand/result kinds, effects, and
//!   the quantisation affinity. **Metadata only — no semantics.**
//! * [`module`] — the IR module model: META, SCHEMA_VERSIONS, TYPES,
//!   CONSTS, FUNCS, RESOURCES, EXTERNS, CAPABILITIES, DEBUG (optional).
//! * [`lower`] — builder helpers; no lowering logic.
//! * [`validate`] — the static validator; every rejection a registered
//!   code.
//! * [`nir`] — the `.nir` container facade: read, write, check
//!   (`spec/ir/nir-format.md`); [`crc32c`] supplies the digest.
//!
//! # What this crate is not
//!
//! * no engine, no interpreter, no backend;
//! * no IR is built from a request and lowered to IR (Phase 3);
//! * no `.nir` file is created, no file IO is performed;
//! * no memory is mapped, no value is materialised, no benchmark is run;
//! * no external crate, and no `libc` (ADR-0010 §2.2), no `unsafe`.

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod crc32c;
pub mod lower;
pub mod module;
pub mod nir;
pub mod nir_read;
pub mod nir_write;
pub mod builder;
pub mod builder_inference;
pub mod builder_benchmark;
pub mod builder_describe;
pub mod builder_inspect;
pub mod builder_training;
pub mod kernel_select;
pub mod legalise;
pub mod optimize;
pub mod ops;
pub mod regions;
pub mod types;
pub mod value;
pub mod validate;

pub use builder::build_graph;
pub use builder_inference::build_configure_inference;
pub use builder_benchmark::build_run_benchmark;
pub use builder_describe::build_describe_model;
pub use builder_inspect::build_inspect;
pub use builder_training::build_configure_training;
pub use ops::{lookup, OpDescriptor, OpFamily, OpKind, QuantAffinity, OPERATIONS};
pub use regions::{RegionKind, RegionSpec, MAX_REGION_NESTING, REGION_NAMES, REGION_SPECS};
pub use lower::ModuleBuilder;
pub use validate::{validate, VALIDATOR_CODES};
pub use module::{
    BudgetCharge, ConstantDecl, DebugInfo, ExternKind, ExternRef, Function, Lifetime, Module,
    ModuleMeta, OpInstance, OpProvenance, Ownership, Region, ResourceDecl, SchemaVersions,
    CAPABILITIES_SCHEMA_ID, IR_SCHEMA_ID,
};
pub use types::{
    can_implicitly_widen, is_implicitly_convertible, requires_explicit_cast, Scalar,
    TYPE_SYSTEM_VERSION, TYPE_SYSTEM_VERSION_GRAD_RESERVED,
};
pub use value::{IrScalar, ResourceKind, ResourceMeta, TensorMeta, Value};

pub use crc32c::{RAW_CRC_INIT, crc32c_combine, crc32c_finish, crc32c_step};
