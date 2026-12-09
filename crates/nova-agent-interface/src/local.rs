//! The in-process implementation of the interface.
//!
//! The public surface is a single struct, [`LocalNovaAgentInterface`],
//! which owns everything: the cached discovery document, the session and
//! request tables, and the executor slot. There is **no global state** —
//! handles and counters are per instance, requests never leak from one
//! instance into another, and two instances of the interface do not
//! interfere.
//!
//! # Threading
//!
//! The state is guarded by one `Mutex`. Poisoning is recovered explicitly
//! (a panicking executor does not poison the interface); there is no
//! `unwrap`, and no code panics by construction.
//!
//! # The executor slot
//!
//! The in-process Phase 1 executor is **synchronous** and runs on the
//! caller's stack inside [`result`](LocalNovaAgentInterface::result). When
//! no executor is installed, `submit` and `status` still work; `result`
//! fails with the registered `NOVA7003`. The production stub executor is W8
//! scope — this crate ships no execution engine.
//!
//! # Determinism
//!
//! Handles are issued from per-instance counters, starting at one; the
//! discovery document is built once at construction, with
//! `generated_at_ms = 0` — the document is byte-reproducible across two
//! calls on one instance, and the hardware section is whatever this
//! machine detected.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use nova_capabilities::CapabilityDocument;
use nova_canonical::Value;
use nova_request::{to_value, Intent, Request};
use nova_session::{
    AdmissionRequest, CancellationScope, GrantManifest, Session, SessionId, SessionState,
};

use crate::documents::{EventStream, IrInspection, SessionDocument, SessionReport};
use crate::executor::Executor;
use crate::handle::{RequestHandle, SessionHandle};
use crate::interface::{
    descriptors, InterfaceFailure, NovaAgentInterface, OperationDescriptor, OperationFilter,
    Result, StructuredRequest,
};
use crate::result::{kind_for_intent, Artifact, ResultDocument, fnv1a_64};
use crate::status::RequestStatus;

/// The schema identifier of the IR inspection document.
pub const IR_SCHEMA_ID: &str = "nova.ir/1";

/// One open session of this instance.
#[derive(Debug)]
struct LocalSession {
    /// The interface id of the session, rendered into the `SessionId`.
    id: String,
    session: Session,
    closed: bool,
}

/// The pre-execution state of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestKind {
    /// Admitted, validated and waiting for its executor.
    Waiting,
    /// The executor is on the call stack.
    Executing,
    /// The executor returned `ok: true`.
    Completed,
    /// The executor returned `ok: false`.
    Failed,
    /// The request was cancelled before execution (explicitly or at
    /// teardown).
    Cancelled,
}

/// One submitted request of this instance.
#[derive(Debug)]
struct LocalRequest {
    request_id: String,
    intent: Intent,
    request: Request,
    session: SessionHandle,
    plan: nova_validate::IrPlan,
    /// The canonical value of the document that passed validation — the
    /// same bytes the validator inspected. Executors receive it as the
    /// one and only request artifact they are entitled to consume.
    document: Value,
    state: RequestKind,
    result: Option<ResultDocument>,
}

/// The state the mutex protects.
struct LocalState {
    sessions: HashMap<u64, LocalSession>,
    requests: HashMap<u64, LocalRequest>,
    next_session_id: u64,
    next_request_id: u64,
}

impl Default for LocalState {
    fn default() -> LocalState {
        LocalState {
            sessions: HashMap::new(),
            requests: HashMap::new(),
            next_session_id: 1,
            next_request_id: 1,
        }
    }
}

/// The in-process implementation of the public agent interface.
pub struct LocalNovaAgentInterface {
    /// The cached `nova.capabilities/1` document.
    capabilities: CapabilityDocument,
    state: Mutex<LocalState>,
    executor: Mutex<Option<Arc<dyn Executor>>>,
}

impl std::fmt::Debug for LocalNovaAgentInterface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalNovaAgentInterface").finish_non_exhaustive()
    }
}

impl LocalNovaAgentInterface {
    /// A fresh interface with no executor installed.
    pub fn new() -> LocalNovaAgentInterface {
        LocalNovaAgentInterface {
            capabilities: CapabilityDocument::detect(),
            state: Mutex::new(LocalState::default()),
            executor: Mutex::new(None),
        }
    }

    /// Installs (or replaces) the executor used by
    /// [`result`](LocalNovaAgentInterface::result).
    pub fn set_executor(&self, executor: impl Executor + 'static) {
        let mut slot = self.executor_lock();
        *slot = Some(Arc::new(executor));
    }

    fn state_lock(&self) -> MutexGuard<'_, LocalState> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn executor_lock(&self) -> MutexGuard<'_, Option<Arc<dyn Executor>>> {
        self.executor.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn executor(&self) -> Option<Arc<dyn Executor>> {
        self.executor_lock().as_ref().map(Arc::clone)
    }

    /// Locates a session, or fails with `NOVA7005`.
    fn find_session<'a>(
        &self,
        state: &'a LocalState,
        handle: &SessionHandle,
    ) -> Result<&'a LocalSession> {
        state.sessions.get(&handle.id).ok_or_else(|| {
            InterfaceFailure::one(
                "NOVA7005",
                format!("the session handle `{handle}` does not name a session of this interface"),
            )
        })
    }

    /// Locates a request, or fails with `NOVA7005`.
    fn find_request<'a>(
        &self,
        state: &'a LocalState,
        handle: &RequestHandle,
    ) -> Result<&'a LocalRequest> {
        state.requests.get(&handle.id).ok_or_else(|| {
            InterfaceFailure::one(
                "NOVA7005",
                format!("the request handle `{handle}` does not name a request of this interface"),
            )
        })
    }
}

impl Default for LocalNovaAgentInterface {
    fn default() -> LocalNovaAgentInterface {
        LocalNovaAgentInterface::new()
    }
}

impl NovaAgentInterface for LocalNovaAgentInterface {
    fn capabilities(&self) -> CapabilityDocument {
        self.capabilities.clone()
    }

    fn operations(&self, filter: OperationFilter) -> Vec<OperationDescriptor> {
        descriptors(&filter)
    }

    fn open_session(
        &self,
        grants: crate::interface::CapabilityGrants,
    ) -> Result<SessionHandle> {
        let mut state = self.state_lock();
        let handle_id = state.next_session_id;
        state.next_session_id += 1;
        let session_id = format!("session-{handle_id}");

        let mut manifest = GrantManifest::with_effects(grants.effects);
        manifest.paths = grants.paths;
        manifest.intents = grants.intents.map(|intents| intents.into_iter().collect());

        let mut session = Session::new(SessionId::new(session_id.clone()));
        session.install_grants(&manifest).map_err(|error| {
            InterfaceFailure::one(error.code, error.message)
        })?;
        session.declare_envelope(grants.envelope).map_err(|error| {
            InterfaceFailure::one(error.code, error.message)
        })?;

        state.sessions.insert(
            handle_id,
            LocalSession {
                id: session_id,
                session,
                closed: false,
            },
        );
        Ok(SessionHandle::new(handle_id))
    }

    fn session_info(&self, session: &SessionHandle) -> Result<SessionDocument> {
        let state = self.state_lock();
        let local = self.find_session(&state, session)?;
        Ok(SessionDocument::from_session(&local.session, &local.id))
    }

    fn close_session(&self, session: &SessionHandle) -> Result<SessionReport> {
        let mut state = self.state_lock();
        let local = state
            .sessions
            .get_mut(&session.id)
            .ok_or_else(|| {
                InterfaceFailure::one(
                    "NOVA7005",
                    format!("the session handle `{session}` does not name a session of this interface"),
                )
            })?;

        if local.closed || local.session.state() == SessionState::Closed {
            return Err(InterfaceFailure::one(
                "NOVA7002",
                "the session is closed and cannot be closed again",
            ));
        }

        let accounting = local.session.teardown().map_err(|error| {
            InterfaceFailure::one(error.code, error.message)
        })?;
        let session_id = local.id.clone();
        local.closed = true;
        let session_handle = session;
        for local_request in state.requests.values_mut() {
            if local_request.session == *session_handle && local_request.state == RequestKind::Waiting {
                local_request.state = RequestKind::Cancelled;
            }
        }

        Ok(SessionReport {
            session_id,
            accounting,
        })
    }

    fn submit(
        &self,
        session_handle: &SessionHandle,
        request: StructuredRequest,
    ) -> Result<RequestHandle> {
        // Resolve the executor before taking the state lock? No: resolve it
        // later, outside the lock, where it is used.
        let mut state = self.state_lock();
        let handle_id = state.next_request_id;
        state.next_request_id += 1;
        let request_handle = RequestHandle::new(handle_id);

        let local = state.sessions.get_mut(&session_handle.id).ok_or_else(|| {
            InterfaceFailure::one(
                "NOVA7005",
                format!(
                    "the session handle `{session_handle}` does not name a session of this interface"
                ),
            )
        })?;
        if local.closed || local.session.state() == SessionState::Closed {
            return Err(InterfaceFailure::one(
                "NOVA7002",
                "the session is closed and accepts no new submissions",
            ));
        }

        // The admission is the session's own refusal point: grants, paths,
        // envelope — before any budget charge and before validation
        // (`AGENT_SESSION_MODEL.md` §4, §5).
        let mut admission = AdmissionRequest::new(&request.request_id)
            .requiring(request.requires.effects.iter().copied())
            .with_intent(request.intent)
            .with_memory(request.resources.mem_bytes)
            .with_threads(request.resources.threads)
            .with_wall_clock(request.resources.wall_ms);
        if let Some(checkpoint_path) = request
            .payload
            .get("training")
            .and_then(|training| training.get("checkpoint"))
            .and_then(|checkpoint| checkpoint.get("path"))
            .and_then(Value::as_str)
        {
            admission = admission.opening(checkpoint_path);
        }

        if let Err(rejection) = local.session.admit(&admission) {
            return Err(InterfaceFailure {
                diagnostics: vec![nova_errors::Diagnostic::new(
                    rejection.code,
                    rejection.message,
                )
                .with_path("requires")],
            });
        }

        // Validation runs the full eight-stage pipeline against the
        // session's grants and envelope. A document that passed admission
        // can still fail stages 1–8; the admission is rolled back so a
        // refused request never reserves anything.
        let document = to_value(&request);
        let document_for_executor = document.clone();
        let Some(envelope) = local.session.envelope().copied() else {
            return Err(InterfaceFailure::one(
                "NOVA7002",
                "the session declares no envelope and accepts no submissions",
            ));
        };
        let validation = nova_validate::validate(&document, local.session.grants(), &envelope);
        let plan = match validation {
            Ok(plan) => plan,
            Err(failure) => {
                let _ = local
                    .session
                    .cancel(CancellationScope::Request(request.request_id.clone()));
                return Err(InterfaceFailure {
                    diagnostics: failure.errors,
                });
            }
        };

        state.requests.insert(
            handle_id,
            LocalRequest {
                request_id: request.request_id.clone(),
                intent: request.intent,
                request,
                session: *session_handle,
                plan,
                document: document_for_executor,
                state: RequestKind::Waiting,
                result: None,
            },
        );
        Ok(request_handle)
    }

    fn status(&self, request: &RequestHandle) -> Result<RequestStatus> {
        let state = self.state_lock();
        let local = self.find_request(&state, request)?;
        Ok(match local.state {
            RequestKind::Waiting => RequestStatus::Accepted,
            RequestKind::Executing => RequestStatus::Executing,
            RequestKind::Completed => RequestStatus::Completed,
            RequestKind::Failed => RequestStatus::Failed,
            RequestKind::Cancelled => RequestStatus::Cancelled,
        })
    }

    fn result(&self, request: &RequestHandle) -> Result<ResultDocument> {
        // Resolve everything needed for the executor call, then drop the
        // state lock for the duration of the call.
        let (session_handle, request_id, intent, plan, document) = {
            let state = self.state_lock();
            let local = self.find_request(&state, request)?;
            match local.state {
                RequestKind::Waiting | RequestKind::Executing => {
                    (local.session, local.request_id.clone(), local.intent, local.plan.clone(), local.document.clone())
                }
                RequestKind::Completed | RequestKind::Failed => {
                    // Return the cached document.
                    return match local.result.clone() {
                        Some(document) => Ok(document),
                        None => Err(InterfaceFailure::one(
                            "NOVA7003",
                            "the request reached a terminal outcome with no result cached",
                        )),
                    };
                }
                RequestKind::Cancelled => {
                    return Err(InterfaceFailure::one(
                        "NOVA7009",
                        "the request was cancelled before it produced a result",
                    ));
                }
            }
        };

        // The executor slot is resolved outside the state lock, and the
        // executor is called without holding any lock of this instance,
        // so an executor may re-enter the interface.
        let executor = self.executor().ok_or_else(|| {
            InterfaceFailure::one(
                "NOVA7003",
                "no executor is configured for this instance; install one with `set_executor` or execute externally",
            )
        })?;

        {
            let mut state = self.state_lock();
            if let Some(local) = state.requests.get_mut(&request.id) {
                if local.state == RequestKind::Waiting {
                    local.state = RequestKind::Executing;
                }
            }
        }

        let mut document = executor.execute(&plan, &document);
        // The executor fills in the outcome; the envelope identity is the
        // interface's to assert.
        document.request_id = request_id.clone();
        document.kind = kind_for_intent(intent).to_owned();

        // Fold in the artifact this crate curates itself: the validated
        // plan, with its FNV-1a-64 digest of the canonical plan bytes.
        let plan_bytes = plan.to_canonical_bytes();
        let plan_hash = fnv1a_64(&plan_bytes);
        document.artifacts.push(Artifact {
            id: "plan".to_owned(),
            kind: "ir_plan".to_owned(),
            value: Value::object([
                ("request_id".to_owned(), Value::string(plan.request_id.clone())),
                ("intent".to_owned(), Value::string(plan.intent.clone())),
                (
                    "ops".to_owned(),
                    Value::Array(
                        plan.ops
                            .iter()
                            .map(|op| Value::string(op.op_id.clone()))
                            .collect(),
                    ),
                ),
                (
                    "region_kinds".to_owned(),
                    Value::Array(
                        plan.region_kinds
                            .iter()
                            .map(|kind| Value::string(kind.as_str()))
                            .collect(),
                    ),
                ),
                ("plan_hash".to_owned(), Value::Int(plan_hash as i64)),
            ]),
        });

        let mut state = self.state_lock();
        let state = &mut *state;
        let local = state.requests.get_mut(&request.id).ok_or_else(|| {
            InterfaceFailure::one(
                "NOVA7005",
                "the request was closed while its result was being produced",
            )
        })?;
        let session = state.sessions.get_mut(&session_handle.id).ok_or_else(|| {
            InterfaceFailure::one(
                "NOVA7005",
                "the session was closed while its result was being produced",
            )
        })?;
        if document.ok {
            let _ = session.session.complete(&request_id);
            local.state = RequestKind::Completed;
        } else {
            let _ = session.session.fail(&request_id, "NOVA7003");
            local.state = RequestKind::Failed;
        }
        local.result = Some(document.clone());
        Ok(document)
    }

    fn cancel(&self, request: &RequestHandle) -> Result<()> {
        let mut state = self.state_lock();
        let local = state.requests.get_mut(&request.id).ok_or_else(|| {
            InterfaceFailure::one(
                "NOVA7005",
                format!("the request handle `{request}` does not name a request of this interface"),
            )
        })?;

        match local.state {
            RequestKind::Waiting => {
                let request_id = local.request_id.clone();
                let session_handle = local.session;
                local.state = RequestKind::Cancelled;
                let session = state.sessions.get_mut(&session_handle.id).ok_or_else(|| {
                    InterfaceFailure::one(
                        "NOVA7005",
                        "the session was closed while cancelling its request",
                    )
                })?;
                let _ = session
                    .session
                    .cancel(CancellationScope::Request(request_id));
                Ok(())
            }
            // Executing is entered only while `result()` runs on the call
            // stack, so a concurrent cancel cannot observe it; the
            // post-terminal states are irrevocable by design.
            RequestKind::Executing
            | RequestKind::Completed
            | RequestKind::Failed
            | RequestKind::Cancelled => Ok(()),
        }
    }

    fn events(&self, request: &RequestHandle) -> Result<EventStream> {
        let state = self.state_lock();
        let local = self.find_request(&state, request)?;
        let session = state.sessions.get(&local.session.id).ok_or_else(|| {
            InterfaceFailure::one(
                "NOVA7005",
                "the session of the request is gone",
            )
        })?;
        let events = session
            .session
            .stream()
            .request_events(&local.request_id)
            .into_iter()
            .cloned()
            .collect();
        Ok(EventStream {
            request_id: local.request_id.clone(),
            events,
        })
    }

    fn inspect_ir(&self, request: &RequestHandle) -> Result<IrInspection> {
        let state = self.state_lock();
        let local = self.find_request(&state, request)?;
        let request = &local.request;
        let plan = &local.plan;

        // Extern identifiers, from the declared `requires.externs`.
        let mut externs: Vec<Value> = request
            .requires
            .externs
            .iter()
            .map(|id| Value::object([("id".to_owned(), Value::string(id.clone()))]))
            .collect();

        // When the architecture declares weights, that artefact's identity
        // is part of the request, and the inspection carries it.
        if let Some(weights) = request
            .payload
            .get("architecture")
            .and_then(|architecture| architecture.get("weights"))
        {
            let mut entry = Value::object([
                (
                    "id".to_owned(),
                    Value::string(
                        weights
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or_default(),
                    ),
                ),
                (
                    "version".to_owned(),
                    Value::string(
                        weights
                            .get("version")
                            .and_then(Value::as_str)
                            .unwrap_or_default(),
                    ),
                ),
                (
                    "hash_alg".to_owned(),
                    Value::string(
                        weights
                            .get("hash_alg")
                            .and_then(Value::as_str)
                            .unwrap_or_default(),
                    ),
                ),
                (
                    "hash".to_owned(),
                    Value::string(
                        weights
                            .get("hash")
                            .and_then(Value::as_str)
                            .unwrap_or_default(),
                    ),
                ),
            ]);
            if let Value::Object(ref mut object) = entry {
                object.insert(
                    "role".to_owned(),
                    Value::string("weights".to_owned()),
                );
            }
            externs.push(entry);
        }

        let regions: Vec<Value> = plan
            .region_kinds
            .iter()
            .map(|kind| {
                Value::object([
                    ("kind".to_owned(), Value::string(kind.as_str())),
                    (
                        "stages".to_owned(),
                        Value::Array(
                            plan.ops
                                .iter()
                                .zip(plan.provenance.iter().map(|record| &record.request_path))
                                .map(|(op, path)| {
                                    Value::object([
                                        ("op".to_owned(), Value::string(op.op_id.clone())),
                                        (
                                            "request_path".to_owned(),
                                            Value::string(path.clone()),
                                        ),
                                    ])
                                })
                                .collect(),
                        ),
                    ),
                ])
            })
            .collect();

        let min_tier = request
            .requires
            .hardware
            .as_ref()
            .map(|hardware| hardware.min_tier.as_str())
            .unwrap_or("scalar");

        let value = Value::object([
            ("schema".to_owned(), Value::string(IR_SCHEMA_ID)),
            (
                "request_id".to_owned(),
                Value::string(plan.request_id.clone()),
            ),
            (
                "ir_schema_version".to_owned(),
                Value::string("1.0".to_owned()),
            ),
            ("regions".to_owned(), Value::Array(regions)),
            (
                "capabilities".to_owned(),
                Value::object([
                    (
                        "effects".to_owned(),
                        Value::Array(
                            plan.required_effects
                                .iter()
                                .map(|effect| Value::string(effect.clone()))
                                .collect(),
                        ),
                    ),
                    (
                        "hardware".to_owned(),
                        Value::object([(
                            "min_tier".to_owned(),
                            Value::string(min_tier),
                        )]),
                    ),
                ]),
            ),
            // Nothing is reserved at this layer; the runtime owns resources.
            ("resources".to_owned(), Value::Array(Vec::new())),
            ("externs".to_owned(), Value::Array(externs)),
        ]);

        Ok(IrInspection { value })
    }

    fn inspect_capabilities(&self) -> CapabilityDocument {
        self.capabilities.clone()
    }
}
