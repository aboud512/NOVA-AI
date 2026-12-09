//! The semantic reference interpreter.
//!
//! Executes an IR module — one that already [`validate`]\s clean — through
//! its entry function, deterministically, over a small set of in-memory
//! values. **There are no engines, no kernels, no heap, no files and no
//! external artefacts here.**
//!
//! # The execution model
//!
//! * One value arena, appended to in execution order. An operand of an op
//!   is resolved oldest-first (FIFO): the oldest produced value of the
//!   operand's type id that has not been consumed by an earlier operand
//!   slot of the same op (a value may serve several slots when no other
//!   of its type exists). This ordering *is* the dependency order of a
//!   straight-line tensor graph; the module model carries no SSA wiring — see
//!   [Why resolution works this way](#why-resolution-works-this-way).
//! * Executing a region executes its own ops, then its nested regions in
//!   order; a bounded `control_region`/`train_loop` executes its body
//!   `bound` times.
//! * Every op carries one unit of charge against the op budget of every
//!   enclosing bounded region; exhaustion is `NOVA4021`.
//! * Every produced value is checked against the producing op's declared
//!   result types. A mismatch is a registered code, never a wrap or a
//!   clamp (integer lanes compute in `i64` and range-check on store).
//! * Tensor magnitudes are bounded to [`MAX_TENSOR_ELEMENTS`] elements;
//!   buffers to [`MAX_BUFFER_BYTES`] bytes.
//!
//! # Why resolution works this way
//!
//! The module model deliberately carries no attribute blocks and no SSA
//! value identity (`nova-ir` `OpInstance`: `operands` and `results` are
//! *type ids*). The wiring below is therefore the only interpretation
//! the model admits, and it is deterministic: values flow in program
//! order, each op takes the oldest produced value of the operand's type
//! that it has not already consumed within itself (FIFO — matching the
//! `const.*` wiring, where constants are consumed in declaration order).
//! A value of a type no
//! op produced — in particular a value that would only exist in a later
//! or an unrelated region — cannot be resolved, which is how invalid
//! cross-region data flow is detected (`NOVA7003`, documented
//! `AGENT_ERROR_CODES.md` as "the code used when no more specific code
//! applies").
//!
//! # Scope cuts (deliberate; see the crate-level docs and `STATE.md`)
//!
//! * No f16/bf16/f64 tensor storage — `NOVA2006`.
//! * Integer tensor lanes compute in `i64` and are range-checked to `i32`
//!   on store; values above 2²⁴ are not exactly representable in `f32`
//!   storage, and `f32` rounding applies at every lane.
//! * `reduce.*` reduces over *all* elements (no `reduce_order` attribute
//!   or axis exists in the model).
//! * `shape.slice` is the leading box of the declared result shape from
//!   the origin — the model carries no offsets; `shape.transpose` reverses
//!   all axes; `shape.concat` infers the axis from the two inputs.
//! * `cmp.*` produce `0.0`/`1.0` in `f32` (the lattice has no `bool`
//!   element type).
//! * Float lanes trap on non-finite results (`NOVA7011`).
//! * The entry function's parameters are bound to zero-valued values of
//!   their declared types — there is no input channel.

use std::collections::BTreeMap;

use nova_errors::Diagnostic;
use nova_ir::module::{Module, OpInstance, Region};
use nova_ir::regions::RegionKind;
use nova_ir::types::{Dimension, Element, IrType, Scalar};
use nova_ir::validate::validate;
use nova_canonical::{to_canonical_bytes, Object, Value as CanonValue};

use crate::ops;
use crate::trace::{Trace, TraceEvent};

/// Options for one execution of an entry function.
///
/// The default runs the semantics exactly as P-W4 does — no option flips
/// any semantic check, error code or produced value. The only switch is
/// how much the trace shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExecutionOptions {
    /// Attach the module's provenance records to `Operation` trace
    /// events. The provenance records come from the module's `debug`
    /// section (`DEBUG`), are matched by `(func_id, op_index)` to the
    /// entry function's operations, and are taken verbatim — never
    /// invented, never validated. Execution results are identical with
    /// this option off (provenance never enters a semantic path).
    pub trace_with_provenance: bool,
}

impl ExecutionOptions {
    /// Plain execution (provenance detached) — the default.
    pub const PLAIN: ExecutionOptions = ExecutionOptions { trace_with_provenance: false };

    /// Execution with provenance attached to `Operation` trace events.
    pub const WITH_PROVENANCE: ExecutionOptions = ExecutionOptions { trace_with_provenance: true };
}

/// Whether the process opted into provenance trace via the environment.
///
/// The option API is the canonical switch; the environment variable is a
/// convenience for a debugger (`NOVA_VM_TRACE_PROVENANCE=1`). Neither
/// affects execution semantics. Read once per execution, never cached in
/// the report.
fn provenance_opt_in_from_env() -> bool {
    nova_core::env::var("NOVA_VM_TRACE_PROVENANCE").as_deref() == Some("1")
}

/// The maximum number of elements a tensor may hold in this interpreter.
pub const MAX_TENSOR_ELEMENTS: u64 = 256;
/// The maximum number of bytes a buffer may hold in this interpreter.
pub const MAX_BUFFER_BYTES: u64 = 4096;

fn diag(code: &str, path: impl Into<String>, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(code, message).with_path(path.into())
}

/// A typed scalar value.
#[derive(Debug, Clone, PartialEq)]
pub enum ScalarValue {
    /// `bool` — 1 byte.
    Bool(bool),
    /// Signed 64-bit integer lane.
    Int(i64),
    /// Unsigned 64-bit integer lane.
    UInt(u64),
    /// IEEE-754 binary64 lane.
    Float(f64),
}

impl ScalarValue {
    /// The zero value of a scalar type.
    pub fn zero(scalar: &Scalar) -> ScalarValue {
        match scalar {
            Scalar::Bool => ScalarValue::Bool(false),
            Scalar::F32 | Scalar::F64 => ScalarValue::Float(0.0),
            Scalar::U8 | Scalar::U16 | Scalar::U32 | Scalar::U64 => ScalarValue::UInt(0),
            _ => ScalarValue::Int(0),
        }
    }

    /// Renders the scalar for the canonical report.
    pub fn as_canon(&self) -> CanonValue {
        match self {
            ScalarValue::Bool(b) => CanonValue::Bool(*b),
            ScalarValue::Int(v) => CanonValue::Int(*v),
            ScalarValue::UInt(v) => CanonValue::Int(i64::try_from(*v).unwrap_or(i64::MAX)),
            ScalarValue::Float(v) => CanonValue::Float(*v),
        }
    }

    /// The scalar type this value belongs to.
    pub fn scalar_type(&self) -> Scalar {
        match self {
            ScalarValue::Bool(_) => Scalar::Bool,
            ScalarValue::Int(_) => Scalar::I64,
            ScalarValue::UInt(_) => Scalar::U64,
            ScalarValue::Float(_) => Scalar::F64,
        }
    }
}

/// A dense tensor, the only tensor representation of this interpreter.
///
/// `data` is row-major and at most [`MAX_TENSOR_ELEMENTS`] elements.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    /// The storage element type.
    pub element: Element,
    /// The static shape, innermost dimension last.
    pub dims: Vec<u64>,
    /// Row-major elements; integer lanes hold exact `f32` values.
    pub data: Vec<f32>,
}

impl Tensor {
    /// The element count, checked.
    pub fn checked_count(dims: &[u64]) -> Result<u64, Diagnostic> {
        let mut count: u64 = 1;
        for &dimension in dims {
            count = count
                .checked_mul(dimension)
                .ok_or_else(|| diag("NOVA2002", "shape", "the element count overflows a u64"))?;
            if count > MAX_TENSOR_ELEMENTS {
                return Err(diag(
                    "NOVA2002",
                    "shape",
                    format!("the reference interpreter bounds tensors to {MAX_TENSOR_ELEMENTS} elements"),
                ));
            }
        }
        Ok(count)
    }

    /// A zero-filled tensor of `element` with static `dims`.
    pub fn zeros(element: Element, dims: Vec<u64>) -> Result<Tensor, Diagnostic> {
        let count = Tensor::checked_count(&dims)? as usize;
        Ok(Tensor { element, dims, data: vec![0.0; count] })
    }

    /// The product of the dimensions (the element count).
    pub fn len(&self) -> u64 {
        self.dims.iter().fold(1u64, |acc, &d| acc.saturating_mul(d))
    }
}

/// A flat byte buffer with an identity in this execution only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Buffer {
    /// The execution-local buffer id.
    pub id: u64,
    /// The buffer's bytes; at most [`MAX_BUFFER_BYTES`].
    pub bytes: Vec<u8>,
}

/// A runtime value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// A typed scalar.
    Scalar(ScalarValue),
    /// A dense tensor.
    Tensor(Tensor),
    /// A flat buffer.
    Buffer(Buffer),
    /// A shape descriptor (`const.shape`) — never an operand of a
    /// supported op; present so the pool stays uniform.
    Shape(Vec<u64>),
}

impl Value {
    /// The kind name for diagnostics and the canonical report.
    pub fn kind(&self) -> &'static str {
        match self {
            Value::Scalar(_) => "scalar",
            Value::Tensor(_) => "tensor",
            Value::Buffer(_) => "buffer",
            Value::Shape(_) => "shape",
        }
    }
}

/// A produced value, tagged with the type id it was declared to have.
/// A produced value, tagged with the type id it was declared to have,
/// and how many times it has been consumed.
#[derive(Debug, Clone)]
pub struct ArenaEntry {
    /// The declared type id of the producing op.
    pub type_id: u32,
    /// The value itself.
    pub value: Value,
    /// How many times this value has been consumed by an op.
    pub uses: u64,
}

impl ArenaEntry {
    /// A fresh entry.
    pub fn new(type_id: u32, value: Value) -> ArenaEntry {
        ArenaEntry { type_id, value, uses: 0 }
    }
}

/// The interpreter's mutable state for one execution.
#[derive(Debug)]
pub(crate) struct State<'m> {
    /// The module being executed (validated before execution).
    pub module: &'m Module,
    /// The definition index of each `(region path, op position)` pair,
    /// computed once per execution when provenance is requested.
    pub definition_indices: Vec<(String, u64, u32)>,
    /// The append-only produced-value arena, in execution order.
    pub arena: Vec<ArenaEntry>,
    /// The execution trace.
    pub trace: Trace,
    /// The number of operations executed.
    pub ops_executed: u64,
    /// The number of regions executed (markers included).
    pub regions_executed: u64,
    /// For each loop frame, the remaining op budget.
    pub budget_frames: Vec<Option<u64>>,
    /// The running allocation total, in bytes.
    pub alloc_bytes: u64,
    /// The number of values produced (arena entries pushed).
    pub allocation_count: u64,
    /// The next buffer id.
    pub buffer_counter: u64,
    /// The seeded random stream (splitmix64), initialised on first draw.
    pub rng: Option<u64>,
    /// A cached second normal sample from Box–Muller.
    pub rng_spare: Option<f32>,
    /// Constants already consumed by `const.*` ops (matched by type id).
    pub used_consts: Vec<bool>,
    /// Whether `Operation` trace events carry provenance records.
    pub provenance_attached: bool,
    /// The entry function's func id (for provenance matching).
    pub entry_func_id: u32,
}

impl<'m> State<'m> {
    fn new(module: &'m Module) -> State<'m> {
        State {
            module,
            definition_indices: Vec::new(),
            arena: Vec::new(),
            trace: Trace::new(),
            ops_executed: 0,
            regions_executed: 0,
            budget_frames: Vec::new(),
            alloc_bytes: 0,
            allocation_count: 0,
            buffer_counter: 0,
            rng: None,
            rng_spare: None,
            used_consts: vec![false; module.consts.len()],
            provenance_attached: false,
            entry_func_id: 0,
        }
    }

    /// Charges one operation to every enclosing bounded frame.
    fn charge_op(&mut self, path: &str, op_id: &str) -> Result<(), Vec<Diagnostic>> {
        for frame in &mut self.budget_frames {
            if let Some(remaining) = frame {
                if *remaining == 0 {
                    return Err(vec![diag(
                        "NOVA4021",
                        format!("{path}.{op_id}"),
                        format!("the op `{op_id}` exceeds the declared op budget of the enclosing bounded region"),
                    )]);
                }
                *remaining -= 1;
            }
        }
        Ok(())
    }
}

/// The outcome of an executed module.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionReport {
    /// The number of trace events (each op, region marker, iteration and
    /// safepoint is one step).
    pub steps: u64,
    /// The number of regions executed (safepoints and data sources
    /// included, as markers).
    pub regions_executed: u64,
    /// The number of operations executed.
    pub ops_executed: u64,
    /// The number of values produced over the whole execution (every
    /// entry pushed onto the arena: parameters and op results).
    pub allocation_count: u64,
    /// The running allocation total, in bytes, of the `mem.alloc` charges.
    pub alloc_bytes: u64,
    /// The errors; always empty for a successful execution.
    pub errors: Vec<Diagnostic>,
    /// The result values, keyed `result_0`, `result_1`, … in the order of
    /// the entry function's result type list.
    pub results: BTreeMap<String, Value>,
    /// The execution trace.
    pub trace: Trace,
}

impl ExecutionReport {
    /// Renders the report as canonical bytes (nova-canonical, `nova.*/1`
    /// rules); the same module always yields the same bytes.
    pub fn to_canonical_bytes(&self) -> Vec<u8> {
        let mut root = Object::new();
        root.insert("errors", CanonValue::Array(self.errors.iter().map(|e| CanonValue::Str(e.code.clone())).collect()));
        root.insert("ops_executed", CanonValue::Int(i64::try_from(self.ops_executed).unwrap_or(i64::MAX)));
        root.insert("allocation_count", CanonValue::Int(i64::try_from(self.allocation_count).unwrap_or(i64::MAX)));
        root.insert("alloc_bytes", CanonValue::Int(i64::try_from(self.alloc_bytes).unwrap_or(i64::MAX)));
        root.insert("regions_executed", CanonValue::Int(i64::try_from(self.regions_executed).unwrap_or(i64::MAX)));
        root.insert("steps", CanonValue::Int(i64::try_from(self.steps).unwrap_or(i64::MAX)));
        let mut results = Object::new();
        for (name, value) in &self.results {
            results.insert(name, canon_value(value));
        }
        root.insert("results", CanonValue::Object(results));
        let trace: Vec<CanonValue> = self
            .trace
            .events()
            .iter()
            .map(|event| {
                let mut object = Object::new();
                object.insert("event", CanonValue::Str(event.kind().to_owned()));
                object.insert("path", CanonValue::Str(event.path().to_owned()));
                match event {
                    TraceEvent::Operation { op_id, index, provenance, .. } => {
                        object.insert("op_id", CanonValue::Str(op_id.clone()));
                        object.insert("index", CanonValue::Int(i64::try_from(*index).unwrap_or(i64::MAX)));
                        if !provenance.is_empty() {
                            let records: Vec<CanonValue> = provenance
                                .iter()
                                .map(|record| {
                                    let mut entry = Object::new();
                                    entry.insert("func_id", CanonValue::Int(i64::from(record.func_id)));
                                    entry.insert("op_index", CanonValue::Int(i64::from(record.op_index)));
                                    entry.insert("request_id", CanonValue::Str(record.request_id.clone()));
                                    entry.insert("request_path", CanonValue::Str(record.request_path.clone()));
                                    entry.insert("intent", CanonValue::Str(record.intent.clone()));
                                    CanonValue::Object(entry)
                                })
                                .collect();
                            object.insert("provenance", CanonValue::Array(records));
                        }
                    }
                    TraceEvent::Iteration { iteration, .. }
                    | TraceEvent::Safepoint { iteration, .. } => {
                        object.insert(
                            "iteration",
                            CanonValue::Int(i64::try_from(*iteration).unwrap_or(i64::MAX)),
                        );
                    }
                    TraceEvent::RegionEntered { kind, .. } | TraceEvent::RegionExited { kind, .. } => {
                        object.insert("kind", CanonValue::Str(kind.clone()));
                    }
                }
                CanonValue::Object(object)
            })
            .collect();
        root.insert("trace", CanonValue::Array(trace));
        to_canonical_bytes(&CanonValue::Object(root))
    }
}

fn canon_value(value: &Value) -> CanonValue {
    let mut object = Object::new();
    match value {
        Value::Scalar(scalar) => {
            object.insert("kind", CanonValue::Str("scalar".to_owned()));
            object.insert("value", scalar.as_canon());
        }
        Value::Tensor(tensor) => {
            object.insert("kind", CanonValue::Str("tensor".to_owned()));
            object.insert("element", CanonValue::Str(tensor.element.as_str().to_owned()));
            object.insert(
                "dims",
                CanonValue::Array(tensor.dims.iter().map(|&d| CanonValue::Int(i64::try_from(d).unwrap_or(i64::MAX))).collect()),
            );
            object.insert(
                "data",
                CanonValue::Array(tensor.data.iter().map(|&v| CanonValue::Float(f64::from(v))).collect()),
            );
        }
        Value::Buffer(buffer) => {
            object.insert("kind", CanonValue::Str("buffer".to_owned()));
            object.insert("id", CanonValue::Int(i64::try_from(buffer.id).unwrap_or(i64::MAX)));
            object.insert("len", CanonValue::Int(i64::try_from(buffer.bytes.len()).unwrap_or(i64::MAX)));
        }
        Value::Shape(dims) => {
            object.insert("kind", CanonValue::Str("shape".to_owned()));
            object.insert(
                "dims",
                CanonValue::Array(dims.iter().map(|&d| CanonValue::Int(i64::try_from(d).unwrap_or(i64::MAX))).collect()),
            );
        }
    }
    CanonValue::Object(object)
}

/// Resolves the entry function's result slots against the arena, taking
/// the **newest** unassigned values — the last producers of each result
/// type are the results (the mirror of operand FIFO resolution).
fn resolve_results_arena(
    arena: &[ArenaEntry],
    type_id: u32,
    assigned: &mut Vec<usize>,
) -> Option<Value> {
    for index in (0..arena.len()).rev() {
        if arena[index].type_id == type_id && !assigned.contains(&index) {
            assigned.push(index);
            return Some(arena[index].value.clone());
        }
    }
    for index in (0..arena.len()).rev() {
        if arena[index].type_id == type_id {
            return Some(arena[index].value.clone());
        }
    }
    None
}

/// Executes the module's entry function, or fails with registered codes.
/// The default [`ExecutionOptions`] apply (no provenance attached).
///
/// The module is validated first; a module that fails validation is
/// refused with the validator's diagnostic set before any op runs.
pub fn execute_entry(module: &Module) -> Result<ExecutionReport, Vec<Diagnostic>> {
    execute_entry_with_options(module, ExecutionOptions::PLAIN)
}

/// Executes the module's entry function with explicit options.
///
/// With `options.trace_with_provenance` set (or the
/// `NOVA_VM_TRACE_PROVENANCE=1` environment variable present), each
/// `Operation` trace event carries the provenance records of the module's
/// `DEBUG` section whose `(func_id, op_index)` matches the operation —
/// attached verbatim, never validated, never semantically meaningful.
/// The execution's results are byte-identical either way.
pub fn execute_entry_with_options(
    module: &Module,
    options: ExecutionOptions,
) -> Result<ExecutionReport, Vec<Diagnostic>> {
    validate(module)?;

    let entry = module
        .functions
        .iter()
        .find(|function| function.name == "entry")
        .ok_or_else(|| {
            vec![diag(
                "NOVA1006",
                "functions",
                "the module carries no entry function (the validator guarantees one; this is an internal fault)",
            )]
        })?;

    let mut state = State::new(module);
    state.provenance_attached = options.trace_with_provenance || provenance_opt_in_from_env();
    state.entry_func_id = entry.func_id;
    if state.provenance_attached {
        state.definition_indices = definition_indices(module, entry.func_id);
    }

    // Bind the parameters to zero-valued values of their declared types.
    for &param in &entry.params {
        let Some(ty) = module.types.get(param as usize) else {
            return Err(vec![diag("NOVA2029", "params", format!("type id {param} is referenced by a parameter but absent from the type table"))]);
        };
        let value = zero_value(module, ty)?;
        state.arena.push(ArenaEntry::new(param, value));
        state.allocation_count += 1;
    }

    for (index, region) in entry.regions.iter().enumerate() {
        exec_region(&mut state, region, &index.to_string(), u64::MAX)?;
    }

    // The results of the entry function: the most recent unconsumed arena
    // values of the declared result types.
    let mut results = BTreeMap::new();
    let mut assigned = Vec::new();
    for (position, &result_type) in entry.results.iter().enumerate() {
        let value = resolve_results_arena(&state.arena, result_type, &mut assigned).ok_or_else(|| {
            vec![diag(
                "NOVA7003",
                "results",
                format!("no produced value of type id {result_type} exists for result {position}"),
            )]
        })?;
        results.insert(format!("result_{position}"), value);
    }

    let steps = state.trace.len() as u64;
    Ok(ExecutionReport {
        steps,
        regions_executed: state.regions_executed,
        ops_executed: state.ops_executed,
        allocation_count: state.allocation_count,
        alloc_bytes: state.alloc_bytes,
        errors: Vec::new(),
        results,
        trace: state.trace,
    })
}

/// A zero-valued value of `ty`, or a diagnostic explaining why the
/// reference cannot bind one.
fn zero_value(module: &Module, ty: &IrType) -> Result<Value, Vec<Diagnostic>> {
    match ty {
        IrType::Scalar(scalar) => Ok(Value::Scalar(ScalarValue::zero(scalar))),
        IrType::Tensor { element, shape } => {
            let dims = concrete_dims(module, shape, "params")?;
            Tensor::zeros(*element, dims).map(Value::Tensor).map_err(|d| vec![d])
        }
        IrType::Buffer { element } => {
            let _ = element;
            Ok(Value::Buffer(Buffer { id: u64::MAX, bytes: Vec::new() }))
        }
        other => Err(vec![diag(
            "NOVA7005",
            "params",
            format!(
                "the reference interpreter has no input channel; a parameter of type `{}` cannot be bound",
                ir_type_name(other)
            ),
        )]),
    }
}

fn ir_type_name(ty: &IrType) -> &'static str {
    match ty {
        IrType::Scalar(_) => "scalar",
        IrType::Tensor { .. } => "tensor",
        IrType::Buffer { .. } => "buffer",
        IrType::Str => "str",
        IrType::Model => "model",
        IrType::Tokenizer => "tokenizer",
        IrType::Dataset => "dataset",
        IrType::Fn { .. } => "fn",
        IrType::Option(_) => "option",
        IrType::Result { .. } => "result",
    }
}

/// The concrete dimensions of a static shape; rejects dynamic and
/// symbolic shapes (`NOVA5021`).
pub(crate) fn concrete_dims(
    module: &Module,
    shape: &nova_ir::types::TensorShape,
    path: &str,
) -> Result<Vec<u64>, Vec<Diagnostic>> {
    let _ = module;
    match shape.rank {
        None => {
            return Err(vec![diag("NOVA5021", path, "the shape is dynamic rank; the reference cannot resolve it")])
        }
        Some(_) => {}
    }
    let mut dims = Vec::with_capacity(shape.dims.len());
    for dim in &shape.dims {
        match dim {
            Dimension::Concrete(n) => dims.push(*n),
            Dimension::Symbolic(_) => {
                return Err(vec![diag(
                    "NOVA5021",
                    path,
                    "a symbolic dimension is not resolvable at execution time",
                )])
            }
        }
    }
    Ok(dims)
}

/// Resolves an operand against the arena.
///
/// The matching entry with the fewest uses wins; ties go to the oldest
/// (lowest index). Constants are consumed in declaration order, an op's
/// sibling slots naturally take distinct values when they exist (the
/// first pick increments the winner's use count, pushing the next slot to
/// the next candidate), and a consumed value remains reusable — reuse is
/// unlimited; the rule only prefers the least-used candidate.
pub(crate) fn resolve_arena(arena: &mut [ArenaEntry], type_id: u32) -> Option<Value> {
    let mut best: Option<usize> = None;
    for index in 0..arena.len() {
        if arena[index].type_id != type_id {
            continue;
        }
        match best {
            None => best = Some(index),
            Some(current) => {
                if arena[index].uses < arena[current].uses
                    || (arena[index].uses == arena[current].uses && index < current)
                {
                    best = Some(index);
                }
            }
        }
    }
    best.map(|index| {
        arena[index].uses += 1;
        arena[index].value.clone()
    })
}

/// The definition indices of every op of the entry function, in
/// pre-order traversal (each region's own ops first, in list order, then
/// its nested regions in order). Counted per definition, never per loop
/// iteration. `(region path, op position within that region, op_index)`.
fn definition_indices(module: &Module, func_id: u32) -> Vec<(String, u64, u32)> {
    fn walk(region: &Region, path: String, out: &mut Vec<(String, u64, u32)>, counter: &mut u32) {
        for (index, _) in region.ops.iter().enumerate() {
            out.push((path.clone(), index as u64, *counter));
            *counter += 1;
        }
        for (index, child) in region.regions.iter().enumerate() {
            walk(child, format!("{path}.{index}"), out, counter);
        }
    }
    let mut out = Vec::new();
    let mut counter = 0u32;
    if let Some(entry) = module.functions.iter().find(|function| function.func_id == func_id) {
        for (index, region) in entry.regions.iter().enumerate() {
            walk(region, index.to_string(), &mut out, &mut counter);
        }
    }
    out
}

fn exec_region(
    state: &mut State<'_>,
    region: &Region,
    path: &str,
    iteration: u64,   // u64::MAX = not inside a loop
) -> Result<(), Vec<Diagnostic>> {
    state.regions_executed += 1;
    state
        .trace
        .push(TraceEvent::RegionEntered { path: path.to_owned(), kind: region.kind.as_str().to_owned() });

    match region.kind {
        RegionKind::Safepoint => {
            // A safepoint is a no-op marker; the trace event is its effect.
            state.trace.push(TraceEvent::Safepoint { path: path.to_owned(), iteration });
        }
        RegionKind::DataSource => {
            // A data source is a specification; it is skipped entirely.
            // Nothing is read from any file.
            let _ = region.contents.as_ref();
        }
        RegionKind::ControlRegion | RegionKind::TrainLoop => {
            // Own ops execute once, before the loop body.
            exec_ops(state, region, path)?;
            let bound = region.bound.ok_or_else(|| {
                vec![diag(
                    "NOVA5012",
                    format!("region {path}"),
                    "a bounded region carries no static bound (the validator rejects this; internal fault)",
                )]
            })?;
            state.budget_frames.push(region.budget.ops);
            for iteration in 0..bound {
                state.trace.push(TraceEvent::Iteration { path: path.to_owned(), iteration });
                for (child_index, child) in region.regions.iter().enumerate() {
                    exec_region(state, child, &format!("{path}.{child_index}"), iteration)?;
                }
            }
            state.budget_frames.pop();
        }
        RegionKind::Orchestration => {
            // Stages run in order; `resource.*` ops fail with a registered
            // code because the reference never loads artefacts.
            exec_ops(state, region, path)?;
            for (child_index, child) in region.regions.iter().enumerate() {
                exec_region(state, child, &format!("{path}.{child_index}"), iteration)?;
            }
        }
        RegionKind::TensorGraph => {
            exec_ops(state, region, path)?;
            for (child_index, child) in region.regions.iter().enumerate() {
                exec_region(state, child, &format!("{path}.{child_index}"), iteration)?;
            }
        }
    }

    state
        .trace
        .push(TraceEvent::RegionExited { path: path.to_owned(), kind: region.kind.as_str().to_owned() });
    Ok(())
}


fn exec_ops(state: &mut State<'_>, region: &Region, path: &str) -> Result<(), Vec<Diagnostic>> {
    for (index, op) in region.ops.iter().enumerate() {
        state.ops_executed += 1;
        state.charge_op(path, &op.op_id)?;
        let results = ops::eval_op(state, op, path)?;
        check_results(state, op, &results)?;
        for (&result_type, value) in op.results.iter().zip(results) {
            state.arena.push(ArenaEntry::new(result_type, value));
            state.allocation_count += 1;
        }
        let provenance = if state.provenance_attached {
            let definition_index = state
                .definition_indices
                .iter()
                .find(|(region_path, op_index, _)| {
                    region_path == path && *op_index == index as u64
                })
                .map(|entry| entry.2);
            match (definition_index, &state.module.debug) {
                (Some(op_index), Some(debug)) => debug
                    .provenance
                    .iter()
                    .filter(|record| {
                        record.func_id == state.entry_func_id && record.op_index == op_index
                    })
                    .cloned()
                    .collect(),
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };
        state.trace.push(TraceEvent::Operation {
            path: path.to_owned(),
            op_id: op.op_id.clone(),
            index: index as u64,
            provenance,
        });
    }
    Ok(())
}

/// Checks produced values against the op's declared result types.
fn check_results(
    state: &State<'_>,
    op: &OpInstance,
    results: &[Value],
) -> Result<(), Vec<Diagnostic>> {
    if op.results.len() != results.len() {
        return Err(vec![diag(
            "NOVA2104",
            format!("op[{}]", op.op_id),
            format!("`{}` produced {} value(s) but declares {} result type(s)", op.op_id, results.len(), op.results.len()),
        )]);
    }
    for (value, &result_type) in results.iter().zip(op.results.iter()) {
        let Some(declared) = state.module.types.get(result_type as usize) else {
            return Err(vec![diag(
                "NOVA2029",
                format!("op[{}]", op.op_id),
                format!("result type id {result_type} is absent from the type table"),
            )]);
        };
        check_result_value(value, declared, &op.op_id, result_type)?;
    }
    Ok(())
}

fn check_result_value(
    value: &Value,
    declared: &IrType,
    op_id: &str,
    result_type: u32,
) -> Result<(), Vec<Diagnostic>> {
    let path = format!("op[{op_id}].result");
    match (declared, value) {
        (IrType::Scalar(scalar), Value::Scalar(produced)) => {
            if produced.scalar_type() != *scalar {
                // Narrowing is never implicit; a mismatch between the
                // produced lane and the declared scalar is explicit here.
                return Err(vec![diag(
                    "NOVA2006",
                    path,
                    format!("the produced scalar does not match the declared scalar of result type {result_type}"),
                )]);
            }
            Ok(())
        }
        (
            IrType::Tensor { element, shape },
            Value::Tensor(tensor),
        ) => {
            if tensor.element != *element {
                return Err(vec![diag(
                    "NOVA2006",
                    path,
                    format!("the produced tensor's element type does not match result type {result_type}"),
                )]);
            }
            match shape.rank {
                Some(_) => {
                    let mut expected = Vec::with_capacity(shape.dims.len());
                    for dim in &shape.dims {
                        match dim {
                            Dimension::Concrete(n) => expected.push(*n),
                            Dimension::Symbolic(_) => {
                                return Err(vec![diag(
                                    "NOVA5021",
                                    path,
                                    "a symbolic dimension cannot be checked against the produced tensor",
                                )])
                            }
                        }
                    }
                    if expected != tensor.dims {
                        return Err(vec![diag(
                            "NOVA2005",
                            path,
                            format!(
                                "the produced tensor's shape does not match result type {result_type} (expected {expected:?}, produced {:?})",
                                tensor.dims
                            ),
                        )]);
                    }
                    Ok(())
                }
                None => {
                    return Err(vec![diag(
                        "NOVA5021",
                        path,
                        "a dynamic-rank declared result cannot be checked",
                    )])
                }
            }
        }
        (IrType::Buffer { .. }, Value::Buffer(_)) => Ok(()),
        // `const.shape` declares its result as the unpublished kind; the
        // produced shape value cannot be checked against any type.
        (_, Value::Shape(_)) if op_id == "const.shape" => Ok(()),
        (IrType::Model | IrType::Tokenizer | IrType::Dataset | IrType::Fn { .. } | IrType::Option(_) | IrType::Result { .. } | IrType::Str, _) => {
            Err(vec![diag(
                "NOVA2104",
                path,
                format!("a value of kind `{}` was produced for a non-scalar, non-tensor result", value.kind()),
            )])
        }
        _ => Err(vec![diag(
            "NOVA2104",
            path,
            format!("the produced value of kind `{}` does not match result type {result_type}", value.kind()),
        )]),
    }
}
