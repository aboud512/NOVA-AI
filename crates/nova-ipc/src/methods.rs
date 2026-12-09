//! The method table and the dispatcher.
//!
//! The methods of `NOVA_AGENT_INTERFACE_SPEC.md` §2.2, all of them
//! executables in-process against `nova-agent-interface`. The IPC layer is
//! a **pure transcoder**: it converts frames to typed calls and back,
//! mints the wire ids of the handles it hands out, and owns no behaviour
//! of its own. All documents travel unchanged.
//!
//! # Wire identity
//!
//! The interface's handles are not serialisable, and must never be
//! fabricated. The IPC layer therefore keeps a per-connection map from a
//! wire id it mints (`session-N`, `request-N`) to the interface's opaque
//! handle; a wire id is only meaningful on its own connection. An
//! unrecognised wire id is refused with `NOVA7005`, exactly as an unknown
//! in-process handle is.
//!
//! # Method params and results
//!
//! | Method | params | result |
//! |---|---|---|
//! | `nova.discover` | `null` or `{}` | `nova.capabilities/1` |
//! | `nova.session.open` | `{ effects, envelope, paths?, intents? }` | `nova.session/1` |
//! | `nova.session.close` | `{ handle }` | `nova.session/1` (+ report) |
//! | `nova.submit` | `{ session, request }` | `{ handle, status }` |
//! | `nova.status` | `{ handle }` | `{ handle, status }` |
//! | `nova.result` | `{ handle }` | `nova.request.result/1` |
//! | `nova.cancel` | `{ handle }` | `{ handle, cancelled }` |
//! | `nova.events.subscribe` | `{ handle }` | `nova.events/1` (snapshot) |
//! | `nova.ir.inspect` | `{ handle }` | `nova.ir/1` |
//!
//! Unknown keys in params are rejected with `NOVA1002`; missing required
//! fields with `NOVA1006`; unknown effect or intent names with `NOVA1003`;
//! negative numbers with `NOVA2002`. A frame-level failure with no
//! request to name carries the fixed marker `nova-ipc` in the error
//! document's `request_id`; it is never a request identifier.

use std::collections::HashMap;

use nova_agent_interface::{
    CapabilityGrants, InterfaceFailure, LocalNovaAgentInterface, NovaAgentInterface,
    RequestHandle, SessionHandle,
};
use nova_canonical::Value;
use nova_errors::Diagnostic;
use nova_canonical::to_canonical_string;
use nova_request::Intent;
use nova_types::Effect;

use crate::frame::{ConnectionState, err_response, ok_response, RequestFrame};

/// The published method names, in the order the spec lists them.
pub const METHODS: [&str; 9] = [
    "nova.discover",
    "nova.session.open",
    "nova.session.close",
    "nova.submit",
    "nova.status",
    "nova.result",
    "nova.cancel",
    "nova.events.subscribe",
    "nova.ir.inspect",
];

/// The marker used as `request_id` for frame-level errors.
pub const CONNECTION_MARKER: &str = "nova-ipc";

/// One method of the wire protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Method {
    /// `nova.discover`
    Discover,
    /// `nova.session.open`
    SessionOpen,
    /// `nova.session.close`
    SessionClose,
    /// `nova.submit`
    Submit,
    /// `nova.status`
    Status,
    /// `nova.result`
    Result,
    /// `nova.cancel`
    Cancel,
    /// `nova.events.subscribe`
    EventsSubscribe,
    /// `nova.ir.inspect`
    IrInspect,
}

impl Method {
    /// Parses a method name; unknown names are not a method.
    pub fn parse(name: &str) -> Option<Method> {
        match name {
            "nova.discover" => Some(Method::Discover),
            "nova.session.open" => Some(Method::SessionOpen),
            "nova.session.close" => Some(Method::SessionClose),
            "nova.submit" => Some(Method::Submit),
            "nova.status" => Some(Method::Status),
            "nova.result" => Some(Method::Result),
            "nova.cancel" => Some(Method::Cancel),
            "nova.events.subscribe" => Some(Method::EventsSubscribe),
            "nova.ir.inspect" => Some(Method::IrInspect),
            _ => None,
        }
    }
}

/// The per-connection transcoding state: the frame state, and the
/// wire-id → handle maps.
#[derive(Debug)]
pub struct Connection {
    frame: ConnectionState,
    sessions: HashMap<String, SessionHandle>,
    requests: HashMap<String, RequestHandle>,
    next_session: u64,
    next_request: u64,
}

impl Default for Connection {
    fn default() -> Connection {
        Connection::new()
    }
}

impl Connection {
    /// A fresh connection state.
    pub fn new() -> Connection {
        Connection {
            frame: ConnectionState::new(),
            sessions: HashMap::new(),
            requests: HashMap::new(),
            next_session: 1,
            next_request: 1,
        }
    }

    fn mint_session(&mut self) -> String {
        let id = self.next_session;
        self.next_session += 1;
        format!("session-{id}")
    }

    fn mint_request(&mut self) -> String {
        let id = self.next_request;
        self.next_request += 1;
        format!("request-{id}")
    }

    /// Admits the frame's id against the connection's history.
    pub fn admit(&mut self, frame: &RequestFrame) -> Result<(), Diagnostic> {
        self.frame.admit(&frame.id)
    }

    /// Dispatches the frame and renders the response.
    pub fn dispatch(
        &mut self,
        interface: &LocalNovaAgentInterface,
        frame: RequestFrame,
    ) -> Value {
        let Some(method) = Method::parse(&frame.method) else {
            return err_response(
                Some(&frame.id),
                InterfaceFailure::one(
                    "NOVA1001",
                    format!(
                        "`{}` is not a published method; the published methods are {}",
                        frame.method,
                        METHODS.join(", ")
                    ),
                )
                .error_document(CONNECTION_MARKER),
            );
        };

        match method {
            Method::Discover => self.discover(interface, frame),
            Method::SessionOpen => self.session_open(interface, frame),
            Method::SessionClose => self.session_close(interface, frame),
            Method::Submit => self.submit(interface, frame),
            Method::Status => self.status(interface, frame),
            Method::Result => self.result(interface, frame),
            Method::Cancel => self.cancel(interface, frame),
            Method::EventsSubscribe => self.events_subscribe(interface, frame),
            Method::IrInspect => self.ir_inspect(interface, frame),
        }
    }

    // ------------------------------------------------------------- helpers

    fn success(&self, frame: &RequestFrame, result: Value) -> Value {
        ok_response(&frame.id, result)
    }

    fn failure(&self, frame: &RequestFrame, failure: InterfaceFailure) -> Value {
        self.failure_marked(frame, failure, CONNECTION_MARKER.to_owned())
    }

    fn failure_marked(
        &self,
        frame: &RequestFrame,
        failure: InterfaceFailure,
        marker: String,
    ) -> Value {
        err_response(Some(&frame.id), failure.error_document(&marker))
    }

    /// The params must be an object; unknown keys are rejected.
    fn params_object<'a>(
        &self,
        frame: &'a RequestFrame,
        allowed: &[&str],
    ) -> Result<&'a nova_canonical::Object, InterfaceFailure> {
        let params = match &frame.params {
            Value::Object(object) => object,
            Value::Null => {
                return Err(InterfaceFailure::one(
                    "NOVA1006",
                    format!("`{}` requires params", frame.method),
                ))
            }
            _ => {
                return Err(InterfaceFailure::one(
                    "NOVA2001",
                    format!("the params of `{}` must be an object", frame.method),
                ))
            }
        };
        for key in params.keys() {
            if !allowed.contains(&key.as_str()) {
                return Err(InterfaceFailure::one(
                    "NOVA1002",
                    format!("`{key}` is not a field of the params of `{}`", frame.method),
                ));
            }
        }
        Ok(params)
    }

    /// A non-negative integer field of an object.
    fn int_field(
        &self,
        object: &nova_canonical::Object,
        key: &str,
        max: i64,
    ) -> Result<u64, InterfaceFailure> {
        match object.get(key) {
            Some(Value::Int(value)) if *value >= 0 && *value <= max => Ok(*value as u64),
            Some(Value::Int(value)) => Err(InterfaceFailure::one(
                "NOVA2002",
                format!("the `{key}` field is out of range, got {value}"),
            )),
            Some(_) => Err(InterfaceFailure::one(
                "NOVA2001",
                format!("the `{key}` field must be an integer"),
            )),
            None => Err(InterfaceFailure::one(
                "NOVA1006",
                format!("the `{key}` field is required"),
            )),
        }
    }

    /// An optional non-negative integer field of an object.
    fn optional_int_field(
        &self,
        object: &nova_canonical::Object,
        key: &str,
        max: i64,
    ) -> Result<Option<u64>, InterfaceFailure> {
        match object.get(key) {
            None => Ok(None),
            Some(_) => self.int_field(object, key, max).map(Some),
        }
    }

    /// Resolves a wire session id to its handle.
    fn session_handle(&self, params: &nova_canonical::Object) -> Result<SessionHandle, InterfaceFailure> {
        let wire = match params.get("handle") {
            Some(Value::Str(wire)) if !wire.is_empty() => wire.clone(),
            Some(Value::Str(_)) => {
                return Err(InterfaceFailure::one(
                    "NOVA1007",
                    "the `handle` must not be empty",
                ))
            }
            Some(_) => {
                return Err(InterfaceFailure::one(
                    "NOVA2001",
                    "the `handle` field must be a string",
                ))
            }
            None => {
                return Err(InterfaceFailure::one(
                    "NOVA1006",
                    "the `handle` field is required",
                ))
            }
        };
        self.sessions.get(&wire).copied().ok_or_else(|| {
            InterfaceFailure::one(
                "NOVA7005",
                format!("`{wire}` does not name a session of this connection"),
            )
        })
    }

    /// Resolves a wire request id to its handle.
    fn request_handle(
        &self,
        params: &nova_canonical::Object,
    ) -> Result<RequestHandle, InterfaceFailure> {
        let wire = match params.get("handle") {
            Some(Value::Str(wire)) if !wire.is_empty() => wire.clone(),
            Some(Value::Str(_)) => {
                return Err(InterfaceFailure::one(
                    "NOVA1007",
                    "the `handle` must not be empty",
                ))
            }
            Some(_) => {
                return Err(InterfaceFailure::one(
                    "NOVA2001",
                    "the `handle` field must be a string",
                ))
            }
            None => {
                return Err(InterfaceFailure::one(
                    "NOVA1006",
                    "the `handle` field is required",
                ))
            }
        };
        self.requests.get(&wire).copied().ok_or_else(|| {
            InterfaceFailure::one(
                "NOVA7005",
                format!("`{wire}` does not name a request of this connection"),
            )
        })
    }

    // ------------------------------------------------------------ methods

    fn discover(&self, interface: &LocalNovaAgentInterface, frame: RequestFrame) -> Value {
        if !matches!(frame.params, Value::Null | Value::Object(_)) {
            return self.failure(
                &frame,
                InterfaceFailure::one("NOVA2001", "the params of `nova.discover` must be null or an object"),
            );
        }
        if let Value::Object(object) = &frame.params {
            for key in object.keys() {
                return self.failure(
                    &frame,
                    InterfaceFailure::one(
                        "NOVA1002",
                        format!("`{key}` is not a field of the params of `nova.discover`"),
                    ),
                );
            }
        }
        self.success(&frame, interface.capabilities().to_value())
    }

    fn session_open(&mut self, interface: &LocalNovaAgentInterface, frame: RequestFrame) -> Value {
        let params = match self.params_object(&frame, &["effects", "paths", "intents", "envelope"]) {
            Ok(params) => params,
            Err(failure) => {
                let marker = extract_request_id(&frame);
                return self.failure_marked(&frame, failure, marker);
            }
        };

        // Effects: required; non-empty array of published names.
        let effects: Vec<Effect> = match params.get("effects") {
            Some(Value::Array(entries)) => {
                let mut effects = Vec::with_capacity(entries.len());
                for entry in entries {
                    match entry {
                        Value::Str(name) => match Effect::parse(name) {
                            Some(effect) => effects.push(effect),
                            None => {
                                return self.failure_marked(
                                    &frame,
                                    InterfaceFailure::one(
                                        "NOVA1003",
                                        format!("`{name}` is not a published effect"),
                                    ),
                                    extract_request_id(&frame),
                                )
                            }
                        },
                        _ => {
                            return self.failure_marked(
                                &frame,
                                InterfaceFailure::one(
                                    "NOVA2001",
                                    "each entry of `effects` must be a string",
                                ),
                                extract_request_id(&frame),
                            )
                        }
                    }
                }
                effects
            }
            Some(_) => {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one("NOVA2001", "the `effects` field must be an array"),
                    extract_request_id(&frame),
                )
            }
            None => {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one(
                        "NOVA1006",
                        "the `effects` field is required",
                    ),
                    extract_request_id(&frame),
                )
            }
        };

        // Paths: optional; each a non-empty string.
        let mut paths = Vec::new();
        match params.get("paths") {
            None => {}
            Some(Value::Array(entries)) => {
                for (index, entry) in entries.iter().enumerate() {
                    match entry {
                        Value::Str(path) if !path.is_empty() => paths.push(path.clone()),
                        _ => {
                            return self.failure_marked(
                                &frame,
                                InterfaceFailure::one(
                                    "NOVA1007",
                                    format!("each entry of `paths` must be a non-empty string (index {index})"),
                                ),
                                extract_request_id(&frame),
                            );
                        }
                    }
                }
            }
            Some(_) => {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one("NOVA2001", "the `paths` field must be an array"),
                    extract_request_id(&frame),
                )
            }
        }

        // Intents: optional; each a published intent name.
        let intents = match params.get("intents") {
            None => None,
            Some(Value::Array(entries)) => {
                let mut intents = Vec::with_capacity(entries.len());
                for entry in entries {
                    match entry.as_str().and_then(Intent::parse) {
                        Some(intent) => intents.push(intent),
                        None => {
                            return self.failure_marked(
                                &frame,
                                InterfaceFailure::one(
                                    "NOVA1003",
                                    format!("`{}` is not a published intent", entry.as_str().unwrap_or_default()),
                                ),
                                extract_request_id(&frame),
                            )
                        }
                    }
                }
                Some(intents)
            }
            Some(_) => {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one("NOVA2001", "the `intents` field must be an array"),
                    extract_request_id(&frame),
                )
            }
        };

        // Envelope: required; integers.
        let envelope_object = match params.get("envelope") {
            Some(Value::Object(object)) => object,
            Some(_) => {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one("NOVA2001", "the `envelope` field must be an object"),
                    extract_request_id(&frame),
                )
            }
            None => {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one("NOVA1006", "the `envelope` field is required"),
                    extract_request_id(&frame),
                )
            }
        };
        for key in envelope_object.keys() {
            if !matches!(
                key.as_str(),
                "mem_bytes" | "threads" | "wall_ms" | "temp_file_bytes"
            ) {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one(
                        "NOVA1002",
                        format!("`{key}` is not a field of `envelope`"),
                    ),
                    extract_request_id(&frame),
                );
            }
        }
        let mem_bytes = match self.int_field(envelope_object, "mem_bytes", i64::MAX) {
            Ok(value) => value,
            Err(failure) => {
                return self.failure_marked(&frame, failure, extract_request_id(&frame))
            }
        };
        let threads = match self.int_field(envelope_object, "threads", u32::MAX as i64) {
            Ok(value) => value as u32,
            Err(failure) => {
                return self.failure_marked(&frame, failure, extract_request_id(&frame))
            }
        };
        let wall_ms = match self.int_field(envelope_object, "wall_ms", i64::MAX) {
            Ok(value) => value,
            Err(failure) => {
                return self.failure_marked(&frame, failure, extract_request_id(&frame))
            }
        };
        let temp_file_bytes =
            match self.optional_int_field(envelope_object, "temp_file_bytes", i64::MAX) {
                Ok(value) => value.unwrap_or(0),
                Err(failure) => {
                    return self.failure_marked(&frame, failure, extract_request_id(&frame))
                }
            };

        let grants = CapabilityGrants {
            effects,
            paths,
            intents,
            envelope: nova_session::ResourceEnvelope::new()
                .with_memory(mem_bytes)
                .with_threads(threads)
                .with_wall_clock(wall_ms)
                .with_temporary_files(temp_file_bytes),
        };

        match interface.open_session(grants) {
            Ok(handle) => {
                let wire = self.mint_session_and_map(handle);
                let document = match interface.session_info(&handle) {
                    Ok(document) => document.to_value(),
                    Err(failure) => {
                        self.sessions.remove(&wire);
                        return self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned());
                    }
                };
                self.success(&frame, document)
            }
            Err(failure) => self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        }
    }

    fn session_close(
        &mut self,
        interface: &LocalNovaAgentInterface,
        frame: RequestFrame,
    ) -> Value {
        let params = match self.params_object(&frame, &["handle"]) {
            Ok(params) => params,
            Err(failure) => return self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        };
        let wire = match params.get("handle") {
            Some(Value::Str(wire)) if !wire.is_empty() => wire.clone(),
            _ => {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one("NOVA1007", "the `handle` must be a non-empty string"),
                    CONNECTION_MARKER.to_owned(),
                )
            }
        };
        let handle = match self.session_handle(params) {
            Ok(handle) => handle,
            Err(failure) => return self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        };
        match interface.close_session(&handle) {
            Ok(report) => {
                self.sessions.remove(&wire);
                self.success(&frame, report.to_value())
            }
            Err(failure) => self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        }
    }

    fn submit(&mut self, interface: &LocalNovaAgentInterface, frame: RequestFrame) -> Value {
        // The params are {"session": "session-1", "request": <nova.request/1>}.
        let marker = extract_request_id(&frame);
        let params = match self.params_object(&frame, &["session", "request"]) {
            Ok(params) => params,
            Err(failure) => return self.failure_marked(&frame, failure, marker),
        };
        let wire_session = match params.get("session") {
            Some(Value::Str(wire)) if !wire.is_empty() => wire.clone(),
            Some(_) => {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one("NOVA1007", "the `session` must be a non-empty string"),
                    marker,
                )
            }
            None => {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one(
                        "NOVA1006",
                        "`nova.submit` requires `params.session` naming the session of this connection",
                    ),
                    marker,
                )
            }
        };

        let document_value = match params.get("request") {
            Some(Value::Object(document)) => document.clone(),
            Some(_) => {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one("NOVA2001", "the `request` field must be an object"),
                    marker,
                )
            }
            None => {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one("NOVA1006", "the `request` field is required"),
                    marker,
                )
            }
        };
        let request_id = document_value
            .get("request_id")
            .and_then(Value::as_str)
            .unwrap_or(CONNECTION_MARKER)
            .to_owned();
        let document = to_canonical_string(&Value::Object(document_value));
        let request = match nova_request::parse_str(&document) {
            Ok(request) => request,
            Err(diagnostics) => {
                let failure = InterfaceFailure { diagnostics };
                return self.failure_marked(&frame, failure, request_id);
            }
        };

        let handle = match self.sessions.get(&wire_session).copied() {
            Some(handle) => handle,
            None => {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one(
                        "NOVA7005",
                        format!("`{wire_session}` does not name a session of this connection"),
                    ),
                    request_id,
                )
            }
        };

        match interface.submit(&handle, request) {
            Ok(request_handle) => {
                let wire = self.mint_request_and_map(request_handle);
                self.success(
                    &frame,
                    Value::object([
                        ("handle".to_owned(), Value::string(wire)),
                        ("status".to_owned(), Value::string("accepted".to_owned())),
                    ]),
                )
            }
            Err(failure) => self.failure_marked(&frame, failure, request_id),
        }
    }

    fn status(&self, interface: &LocalNovaAgentInterface, frame: RequestFrame) -> Value {
        let params = match self.params_object(&frame, &["handle"]) {
            Ok(params) => params,
            Err(failure) => return self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        };
        let handle = match self.request_handle(params) {
            Ok(handle) => handle,
            Err(failure) => return self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        };
        match interface.status(&handle) {
            Ok(status) => self.success(
                &frame,
                Value::object([
                    (
                        "handle".to_owned(),
                        Value::string(
                            params
                                .get("handle")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned(),
                        ),
                    ),
                    ("status".to_owned(), Value::string(status.as_str())),
                ]),
            ),
            Err(failure) => self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        }
    }

    fn result(&self, interface: &LocalNovaAgentInterface, frame: RequestFrame) -> Value {
        let params = match self.params_object(&frame, &["handle"]) {
            Ok(params) => params,
            Err(failure) => return self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        };
        let handle = match self.request_handle(params) {
            Ok(handle) => handle,
            Err(failure) => return self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        };
        match interface.result(&handle) {
            Ok(document) => self.success(&frame, document.to_value()),
            Err(failure) => self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        }
    }

    fn cancel(&self, interface: &LocalNovaAgentInterface, frame: RequestFrame) -> Value {
        let params = match self.params_object(&frame, &["handle"]) {
            Ok(params) => params,
            Err(failure) => return self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        };
        let wire = match params.get("handle") {
            Some(Value::Str(wire)) if !wire.is_empty() => wire.clone(),
            _ => {
                return self.failure_marked(
                    &frame,
                    InterfaceFailure::one("NOVA1007", "the `handle` must be a non-empty string"),
                    CONNECTION_MARKER.to_owned(),
                )
            }
        };
        let handle = match self.request_handle(params) {
            Ok(handle) => handle,
            Err(failure) => return self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        };
        match interface.cancel(&handle) {
            Ok(()) => self.success(
                &frame,
                Value::object([
                    ("handle".to_owned(), Value::string(wire)),
                    ("cancelled".to_owned(), Value::Bool(true)),
                ]),
            ),
            Err(failure) => self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        }
    }

    fn events_subscribe(
        &self,
        interface: &LocalNovaAgentInterface,
        frame: RequestFrame,
    ) -> Value {
        let params = match self.params_object(&frame, &["handle"]) {
            Ok(params) => params,
            Err(failure) => return self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        };
        let handle = match self.request_handle(params) {
            Ok(handle) => handle,
            Err(failure) => return self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        };
        match interface.events(&handle) {
            Ok(stream) => self.success(&frame, stream.to_value()),
            Err(failure) => self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        }
    }

    fn ir_inspect(&self, interface: &LocalNovaAgentInterface, frame: RequestFrame) -> Value {
        let params = match self.params_object(&frame, &["handle"]) {
            Ok(params) => params,
            Err(failure) => return self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        };
        let handle = match self.request_handle(params) {
            Ok(handle) => handle,
            Err(failure) => return self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        };
        match interface.inspect_ir(&handle) {
            Ok(inspection) => self.success(&frame, inspection.to_value()),
            Err(failure) => self.failure_marked(&frame, failure, CONNECTION_MARKER.to_owned()),
        }
    }

    fn mint_session_and_map(&mut self, handle: SessionHandle) -> String {
        let wire = self.mint_session();
        self.sessions.insert(wire.clone(), handle);
        wire
    }

    fn mint_request_and_map(&mut self, handle: RequestHandle) -> String {
        let wire = self.mint_request();
        self.requests.insert(wire.clone(), handle);
        wire
    }
}

/// Extracts the `request_id` of the params document, when present, for the
/// error document; falls back to the connection marker.
fn extract_request_id(frame: &RequestFrame) -> String {
    match frame.params.get("request_id").and_then(Value::as_str) {
        Some(request_id) => request_id.to_owned(),
        None => CONNECTION_MARKER.to_owned(),
    }
}
