//! Stage 3 — Schema (payload conformance).
//!
//! Each intent's payload is checked against the schema of
//! `STRUCTURED_REQUEST_SCHEMA.md` §4 (stage 3). No arithmetic on tensors is
//! performed, no artefact is resolved, and no RNG is seeded: this stage
//! decides only whether the document is one of the six conforming intent
//! bodies.
//!
//! The checks are in a fixed order per intent; documents therefore always
//! produce the same diagnostics in the same order. The graph skeleton is
//! parsed here (stage 6 reads the same structure for the lattice); an
//! operation name absent from the catalogue is rejected with `NOVA1001`.

use nova_canonical::{Object, Value};
use nova_capabilities::{GROUPS, SCHEMES};

/// Looks up a catalogue operation by id.
fn by_id(id: &str) -> Option<&'static nova_capabilities::Operation> {
    nova_capabilities::operations::lookup(id)
}
use nova_errors::Diagnostic;
use nova_request::{Intent, Request};

use crate::diagnostic::ValidationFailure;
use crate::stage::Stage;

/// Builds a diagnostic at this stage.
fn diag(code: &str, path: String, message: String, hint: impl Into<String>) -> Diagnostic {
    Diagnostic::new(code, message)
        .with_path(path)
        .with_hint(hint)
}

/// Rejects unknown fields of an object (R4, same minor version).
fn known_fields(
    object: &Object,
    allowed: &[&str],
    path: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            diagnostics.push(diag(
                "NOVA1002",
                format!("{path}.{key}"),
                format!("`{key}` is not a field of this object in `nova.request/1` 1.0"),
                "Remove the field, or upgrade the reader.",
            ));
        }
    }
}

/// Requires an integer field; on success returns the integer. The field
/// is required: absence is `NOVA1006`.
fn int_field(
    object: &Object,
    key: &str,
    path: &str,
    min: i64,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<i64> {
    int_field_with(object, key, path, min, true, diagnostics)
}

/// An optional integer field; absence is accepted, a present field is
/// checked.
fn optional_int(
    object: &Object,
    key: &str,
    path: &str,
    min: i64,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<i64> {
    int_field_with(object, key, path, min, false, diagnostics)
}

fn int_field_with(
    object: &Object,
    key: &str,
    path: &str,
    min: i64,
    required: bool,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<i64> {
    match object.get(key) {
        Some(Value::Int(value)) => {
            if *value < min {
                diagnostics.push(diag(
                    "NOVA2002",
                    format!("{path}.{key}"),
                    format!("the `{key}` must be at least {min}, got {value}"),
                    "Choose an in-range value.",
                ));
                None
            } else {
                Some(*value)
            }
        }
        Some(_) => {
            diagnostics.push(diag(
                "NOVA2001",
                format!("{path}.{key}"),
                format!("the `{key}` field must be an integer"),
                "Send the value as an integer.",
            ));
            None
        }
        None => {
            if required {
                diagnostics.push(diag(
                    "NOVA1006",
                    format!("{path}.{key}"),
                    format!("the `{key}` field is required"),
                    format!("Add `{key}`."),
                ));
            }
            None
        }
    }
}

/// Requires a non-negative float in `(low, high]`.
fn number_field(
    object: &Object,
    key: &str,
    path: &str,
    low: f64,
    low_inclusive: bool,
    high: f64,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<f64> {
    let number = match object.get(key) {
        Some(Value::Int(value)) => Some(*value as f64),
        Some(Value::Float(value)) => Some(*value),
        Some(_) => {
            diagnostics.push(diag(
                "NOVA2001",
                format!("{path}.{key}"),
                format!("the `{key}` field must be a number"),
                "Send the value as a number.",
            ));
            None
        }
        None => return None, // optional, absence is fine
    };

    if let Some(number) = number {
        let above_low = if low_inclusive {
            number >= low
        } else {
            number > low
        };
        if !above_low || number > high {
            diagnostics.push(diag(
                "NOVA2002",
                format!("{path}.{key}"),
                format!("the `{key}` must be in the permitted range, got {number}"),
                "Choose an in-range value.",
            ));
            return None;
        }
        Some(number)
    } else {
        None
    }
}

/// An optional non-empty string field; absence is accepted.
fn optional_string(
    object: &Object,
    key: &str,
    path: &str,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<String> {
    match object.get(key) {
        None => None,
        Some(_) => string_field(object, key, path, diagnostics),
    }
}

/// Requires a non-empty string field.
fn string_field(
    object: &Object,
    key: &str,
    path: &str,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<String> {
    match object.get(key) {
        Some(Value::Str(text)) => {
            if text.is_empty() {
                diagnostics.push(diag(
                    "NOVA1007",
                    format!("{path}.{key}"),
                    format!("the `{key}` must not be empty"),
                    "Use a non-empty string.",
                ));
                None
            } else {
                Some(text.clone())
            }
        }
        Some(_) => {
            diagnostics.push(diag(
                "NOVA2001",
                format!("{path}.{key}"),
                format!("the `{key}` field must be a string"),
                "Send the value as a string.",
            ));
            None
        }
        None => {
            diagnostics.push(diag(
                "NOVA1006",
                format!("{path}.{key}"),
                format!("the `{key}` field is required"),
                format!("Add `{key}`."),
            ));
            None
        }
    }
}

/// Requires a boolean field.
fn bool_field(
    object: &Object,
    key: &str,
    path: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    match object.get(key) {
        Some(Value::Bool(_)) | None => {}
        Some(_) => diagnostics.push(diag(
            "NOVA2001",
            format!("{path}.{key}"),
            format!("the `{key}` field must be a boolean"),
            "Send true or false.",
        )),
    }
}

/// Requires an object field.
fn object_field<'a>(
    object: &'a Object,
    key: &str,
    path: &str,
    required: bool,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<&'a Object> {
    match object.get(key) {
        Some(Value::Object(found)) => Some(found),
        Some(_) => {
            diagnostics.push(diag(
                "NOVA2001",
                format!("{path}.{key}"),
                format!("the `{key}` field must be an object"),
                "Send the object.",
            ));
            None
        }
        None => {
            if required {
                diagnostics.push(diag(
                    "NOVA1006",
                    format!("{path}.{key}"),
                    format!("the `{key}` field is required"),
                    format!("Add `{key}`."),
                ));
            }
            None
        }
    }
}

/// The architecture descriptor, shared by three intents.
fn check_architecture(
    payload: &Object,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let Some(architecture) = object_field(payload, "architecture", "payload", true, diagnostics)
    else {
        return;
    };
    let path = "payload.architecture";
    known_fields(
        architecture,
        &[
            "family",
            "params",
            "norm",
            "activation",
            "position",
            "quantization",
            "weights",
        ],
        path,
        diagnostics,
    );

    if let Some(family) = string_field(architecture, "family", path, diagnostics) {
        if family.trim().is_empty() {
            diagnostics.push(diag(
                "NOVA1007",
                format!("{path}.family"),
                "the `family` must not be blank".to_owned(),
                "Use a published architecture family.",
            ));
        }
    }

    if let Some(params) = object_field(architecture, "params", path, true, diagnostics) {
        let params_path = format!("{path}.params");
        known_fields(
            params,
            &[
                "vocab_size",
                "d_model",
                "n_layers",
                "n_heads",
                "n_kv_heads",
                "d_ff",
                "max_context",
                "tie_embeddings",
            ],
            &params_path,
            diagnostics,
        );
        for key in [
            "vocab_size",
            "d_model",
            "n_layers",
            "n_heads",
            "n_kv_heads",
            "d_ff",
            "max_context",
        ] {
            int_field(params, key, &params_path, 1, diagnostics);
        }
        match params.get("tie_embeddings") {
            Some(Value::Bool(_)) | None => {}
            Some(_) => diagnostics.push(diag(
                "NOVA2001",
                format!("{params_path}.tie_embeddings"),
                "the `tie_embeddings` field must be a boolean".to_owned(),
                "Send true or false.",
            )),
        }
    }

    for key in ["norm", "activation", "position"] {
        string_field(architecture, key, path, diagnostics);
    }

    if let Some(quantization) = object_field(architecture, "quantization", path, false, diagnostics)
    {
        let quantization_path = format!("{path}.quantization");
        known_fields(
            quantization,
            &["scheme", "bits", "group", "zero_point"],
            &quantization_path,
            diagnostics,
        );
        match quantization.get("scheme") {
            Some(Value::Str(scheme)) => match SCHEMES.iter().find(|entry| entry.id == scheme) {
                Some(published) => {
                    // The group, when declared, must agree with the scheme's
                    // published group.
                    match quantization.get("group") {
                        Some(Value::Int(group)) if *group < 0 => {
                            diagnostics.push(diag(
                                "NOVA2002",
                                format!("{quantization_path}.group"),
                                format!("the `group` must not be negative, got {group}"),
                                "Use the group the scheme publishes.",
                            ));
                        }
                        Some(Value::Int(group)) => {
                            match published.group {
                                Some(expected) if *group != i64::from(expected) => {
                                    diagnostics.push(diag(
                                        "NOVA2003",
                                        format!("{quantization_path}.group"),
                                        format!(
                                            "the scheme `{}` publishes group {expected}, got {group}",
                                            published.id
                                        ),
                                        "Use the group the scheme publishes, or drop the field.",
                                    ));
                                }
                                Some(_) | None => {}
                            }
                        }
                        Some(Value::Null) => {
                            if published.group.is_some() {
                                diagnostics.push(diag(
                                    "NOVA2003",
                                    format!("{quantization_path}.group"),
                                    format!(
                                        "the scheme `{}` publishes group {}, `null` is not valid",
                                        published.id,
                                        published.group.map(|group| group.to_string()).unwrap_or_default()
                                    ),
                                    "Use the group the scheme publishes, or drop the field.",
                                ));
                            }
                        }
                        Some(_) => diagnostics.push(diag(
                            "NOVA2001",
                            format!("{quantization_path}.group"),
                            "the `group` field must be an integer or null".to_owned(),
                            "Send the group as an integer, or null.",
                        )),
                        None => {}
                    }
                }
                None => diagnostics.push(diag(
                    "NOVA1003",
                    format!("{quantization_path}.scheme"),
                    format!(
                        "`{scheme}` is not a published quantisation scheme; the published set is int8_sym, int4_sym_g128, int4_affine_g64"
                    ),
                    "Use a published quantisation scheme.",
                )),
            },
            Some(_) => diagnostics.push(diag(
                "NOVA2001",
                format!("{quantization_path}.scheme"),
                "the `quantization.scheme` field must be a string".to_owned(),
                "Use a published quantisation scheme id.",
            )),
            None => diagnostics.push(diag(
                "NOVA1006",
                format!("{quantization_path}.scheme"),
                "the `quantization` object is missing the `scheme` field".to_owned(),
                "Add `scheme`.",
            )),
        }
        match quantization.get("bits") {
            Some(Value::Int(bits)) => {
                if *bits != 8 && *bits != 4 {
                    diagnostics.push(diag(
                        "NOVA2002",
                        format!("{quantization_path}.bits"),
                        format!("the quantisation bits must be 4 or 8, got {bits}"),
                        "Use 4 or 8; the published schemes are 8-bit and 4-bit.",
                    ));
                }
            }
            Some(_) => diagnostics.push(diag(
                "NOVA2001",
                format!("{quantization_path}.bits"),
                "the `bits` field must be an integer".to_owned(),
                "Send 4 or 8.",
            )),
            None => {}
        }
        bool_field(quantization, "zero_point", &quantization_path, diagnostics);
    }

    if let Some(weights) = object_field(architecture, "weights", path, false, diagnostics) {
        let weights_path = format!("{path}.weights");
        known_fields(
            weights,
            &["id", "version", "hash_alg", "hash"],
            &weights_path,
            diagnostics,
        );
        for key in ["id", "version", "hash_alg", "hash"] {
            string_field(weights, key, &weights_path, diagnostics);
        }
    }
}

/// The graph skeleton: structure and catalogue membership of the ops.
fn check_graph(payload: &Object, diagnostics: &mut Vec<Diagnostic>) {
    let Some(graph) = object_field(payload, "graph", "payload", true, diagnostics) else {
        return;
    };
    let path = "payload.graph";
    known_fields(graph, &["inputs", "nodes", "outputs"], path, diagnostics);

    let (_parsed, raw) = crate::graph::parse_graph(graph, path);
    for raw in raw {
        diagnostics.push(diag(raw.code, raw.path, raw.message, &raw.hint));
    }

    // Every node's op must be a published catalogue operation.
    if let Some(Value::Array(nodes)) = graph.get("nodes") {
        for (index, entry) in nodes.iter().enumerate() {
            if let Some(op) = entry.get("op").and_then(Value::as_str) {
                if by_id(op).is_none() {
                    diagnostics.push(diag(
                        "NOVA1001",
                        format!("{path}.nodes[{index}].op"),
                        format!("`{op}` is not in the capability catalogue"),
                        "Call discovery; use a published operation id.",
                    ));
                }
            }
        }
    }
}

/// `describe_model` — the architecture descriptor.
fn check_describe_model(payload: &Object, diagnostics: &mut Vec<Diagnostic>) {
    known_fields(payload, &["architecture"], "payload", diagnostics);
    check_architecture(payload, diagnostics);
}

/// `build_graph` — the tensor graph.
fn check_build_graph(payload: &Object, diagnostics: &mut Vec<Diagnostic>) {
    known_fields(payload, &["graph"], "payload", diagnostics);
    check_graph(payload, diagnostics);
}

/// The inference configuration.
fn check_inference(payload: &Object, diagnostics: &mut Vec<Diagnostic>) {
    known_fields(
        payload,
        &["architecture", "inference"],
        "payload",
        diagnostics,
    );
    check_architecture(payload, diagnostics);

    let Some(inference) = object_field(payload, "inference", "payload", true, diagnostics) else {
        return;
    };
    let path = "payload.inference";
    known_fields(
        inference,
        &["prompt", "sampling", "context", "kv_cache", "batching"],
        path,
        diagnostics,
    );

    if let Some(prompt) = object_field(inference, "prompt", path, true, diagnostics) {
        let prompt_path = format!("{path}.prompt");
        known_fields(prompt, &["kind", "value"], &prompt_path, diagnostics);
        string_field(prompt, "kind", &prompt_path, diagnostics);
        match prompt.get("value") {
            Some(Value::Str(_)) => {}
            Some(_) => diagnostics.push(diag(
                "NOVA2001",
                format!("{prompt_path}.value"),
                "the `prompt.value` field must be a string".to_owned(),
                "Send the prompt as a string.",
            )),
            None => diagnostics.push(diag(
                "NOVA1006",
                format!("{prompt_path}.value"),
                "the `prompt` object is missing the `value` field".to_owned(),
                "Add the prompt text.",
            )),
        }
    }

    if let Some(sampling) = object_field(inference, "sampling", path, false, diagnostics) {
        let sampling_path = format!("{path}.sampling");
        known_fields(
            sampling,
            &[
                "strategy",
                "temperature",
                "top_k",
                "top_p",
                "min_p",
                "repetition_penalty",
                "max_tokens",
            ],
            &sampling_path,
            diagnostics,
        );
        const STRATEGIES: [&str; 6] = [
            "greedy",
            "temperature",
            "top_k",
            "top_p",
            "min_p",
            "repetition_penalty",
        ];
        match sampling.get("strategy") {
            Some(Value::Str(strategy)) => {
                if !STRATEGIES.contains(&strategy.as_str()) {
                    diagnostics.push(diag(
                        "NOVA1003",
                        format!("{sampling_path}.strategy"),
                        format!(
                            "`{strategy}` is not a published sampling strategy; the published set is greedy, temperature, top_k, top_p, min_p, repetition_penalty"
                        ),
                        "Use a published sampling strategy.",
                    ));
                }
            }
            Some(_) => diagnostics.push(diag(
                "NOVA2001",
                format!("{sampling_path}.strategy"),
                "the `strategy` field must be a string".to_owned(),
                "Use a published sampling strategy.",
            )),
            None => {}
        }
        number_field(sampling, "temperature", &sampling_path, 0.0, true, 1.0e6, diagnostics);
        optional_int(sampling, "top_k", &sampling_path, 1, diagnostics);
        number_field(sampling, "top_p", &sampling_path, 0.0, false, 1.0, diagnostics);
        number_field(sampling, "min_p", &sampling_path, 0.0, false, 1.0, diagnostics);
        number_field(
            sampling,
            "repetition_penalty",
            &sampling_path,
            0.0,
            true,
            1.0e6,
            diagnostics,
        );
        optional_int(sampling, "max_tokens", &sampling_path, 1, diagnostics);
    }

    if let Some(context) = object_field(inference, "context", path, false, diagnostics) {
        let context_path = format!("{path}.context");
        known_fields(context, &["max_context", "policy"], &context_path, diagnostics);
        optional_int(context, "max_context", &context_path, 1, diagnostics);
        optional_string(context, "policy", &context_path, diagnostics);
    }

    if let Some(kv_cache) = object_field(inference, "kv_cache", path, false, diagnostics) {
        let kv_cache_path = format!("{path}.kv_cache");
        known_fields(
            kv_cache,
            &["page_tokens", "quantization", "prefix_sharing"],
            &kv_cache_path,
            diagnostics,
        );
        optional_int(kv_cache, "page_tokens", &kv_cache_path, 1, diagnostics);
        match kv_cache.get("quantization") {
            Some(Value::Str(scheme)) => {
                if !SCHEMES.iter().any(|entry| entry.id == scheme) {
                    diagnostics.push(diag(
                        "NOVA1003",
                        format!("{kv_cache_path}.quantization"),
                        format!(
                            "`{scheme}` is not a published quantisation scheme; the published set is int8_sym, int4_sym_g128, int4_affine_g64"
                        ),
                        "Use a published quantisation scheme.",
                    ));
                }
            }
            Some(_) => diagnostics.push(diag(
                "NOVA2001",
                format!("{kv_cache_path}.quantization"),
                "the `quantization` field must be a string".to_owned(),
                "Use a published quantisation scheme.",
            )),
            None => {}
        }
        bool_field(kv_cache, "prefix_sharing", &kv_cache_path, diagnostics);
    }

    if let Some(batching) = object_field(inference, "batching", path, false, diagnostics) {
        let batching_path = format!("{path}.batching");
        known_fields(batching, &["prefill_tokens"], &batching_path, diagnostics);
        optional_int(batching, "prefill_tokens", &batching_path, 1, diagnostics);
    }
}

/// The training configuration.
fn check_training(payload: &Object, diagnostics: &mut Vec<Diagnostic>) {
    check_architecture(payload, diagnostics);

    let Some(training) = object_field(payload, "training", "payload", true, diagnostics) else {
        return;
    };
    let path = "payload.training";
    known_fields(
        training,
        &["steps", "batch", "optimizer", "loss", "clip", "checkpoint"],
        path,
        diagnostics,
    );
    int_field(training, "steps", path, 1, diagnostics);

    // The exposed `fs` dependency of a checkpoint path is stage 4's work.
    if let Some(batch) = object_field(training, "batch", path, false, diagnostics) {
        let batch_path = format!("{path}.batch");
        known_fields(
            batch,
            &["strategy", "tokens", "accumulation", "micro_batch"],
            &batch_path,
            diagnostics,
        );
        string_field(batch, "strategy", &batch_path, diagnostics);
        int_field(batch, "tokens", &batch_path, 1, diagnostics);
        int_field(batch, "accumulation", &batch_path, 1, diagnostics);
        if batch.get("micro_batch").is_some() {
            optional_int(batch, "micro_batch", &batch_path, 1, diagnostics);
        }
    }

    if let Some(optimizer) = object_field(training, "optimizer", path, true, diagnostics) {
        let optimizer_path = format!("{path}.optimizer");
        known_fields(
            optimizer,
            &[
                "kind",
                "lr",
                "betas",
                "weight_decay",
                "warmup",
                "schedule",
            ],
            &optimizer_path,
            diagnostics,
        );
        string_field(optimizer, "kind", &optimizer_path, diagnostics);
        number_field(optimizer, "lr", &optimizer_path, 0.0, false, 1.0e3, diagnostics);
        match optimizer.get("betas") {
            Some(Value::Array(entries)) => {
                if entries.len() != 2 {
                    diagnostics.push(diag(
                        "NOVA2002",
                        format!("{optimizer_path}.betas"),
                        format!("the `betas` must hold exactly two values, got {}", entries.len()),
                        "Send two betas, one per momentum.",
                    ));
                }
                for (index, entry) in entries.iter().enumerate() {
                    let beta = match entry {
                        Value::Int(value) => Some(*value as f64),
                        Value::Float(value) => Some(*value),
                        _ => None,
                    };
                    match beta {
                        Some(beta) if (beta > 0.0) && (beta < 1.0) => {}
                        Some(beta_value) => {
                            diagnostics.push(diag(
                                "NOVA2002",
                                format!("{optimizer_path}.betas[{index}]"),
                                format!("a beta must be in (0, 1), got {beta_value}"),
                                "Send two betas in (0, 1).",
                            ));
                        }
                        None => diagnostics.push(diag(
                            "NOVA2001",
                            format!("{optimizer_path}.betas[{index}]"),
                            "a beta must be a number".to_owned(),
                            "Send two betas in (0, 1).",
                        )),
                    }
                }
            }
            Some(_) => diagnostics.push(diag(
                "NOVA2001",
                format!("{optimizer_path}.betas"),
                "the `betas` field must be an array of two numbers".to_owned(),
                "Send two betas, one per momentum.",
            )),
            None => {}
        }
        number_field(
            optimizer,
            "weight_decay",
            &optimizer_path,
            0.0,
            true,
            1.0e3,
            diagnostics,
        );
        optional_int(optimizer, "warmup", &optimizer_path, 0, diagnostics);
        optional_string(optimizer, "schedule", &optimizer_path, diagnostics);
    }

    if let Some(loss) = object_field(training, "loss", path, true, diagnostics) {
        let loss_path = format!("{path}.loss");
        known_fields(loss, &["kind"], &loss_path, diagnostics);
        string_field(loss, "kind", &loss_path, diagnostics);
    }

    if let Some(clip) = object_field(training, "clip", path, false, diagnostics) {
        let clip_path = format!("{path}.clip");
        known_fields(clip, &["kind", "max_norm"], &clip_path, diagnostics);
        optional_string(clip, "kind", &clip_path, diagnostics);
        number_field(clip, "max_norm", &clip_path, 0.0, false, 1.0e6, diagnostics);
    }

    if let Some(checkpoint) = object_field(training, "checkpoint", path, false, diagnostics) {
        let checkpoint_path = format!("{path}.checkpoint");
        known_fields(
            checkpoint,
            &["every_steps", "keep_last", "path"],
            &checkpoint_path,
            diagnostics,
        );
        optional_int(checkpoint, "every_steps", &checkpoint_path, 1, diagnostics);
        optional_int(checkpoint, "keep_last", &checkpoint_path, 1, diagnostics);
        string_field(checkpoint, "path", &checkpoint_path, diagnostics);
    }

}

/// The data source object shared by training configs.
fn check_data(object: &Object, path: &str, diagnostics: &mut Vec<Diagnostic>) {
    known_fields(
        object,
        &["dataset", "tokenizer", "streaming", "shuffle", "prefetch"],
        path,
        diagnostics,
    );
    for key in ["dataset", "tokenizer"] {
        if let Some(artefact) = object_field(object, key, path, true, diagnostics) {
            let artefact_path = format!("{path}.{key}");
            known_fields(
                artefact,
                &["id", "version", "hash_alg", "hash"],
                &artefact_path,
                diagnostics,
            );
            for key in ["id", "version", "hash_alg", "hash"] {
                string_field(artefact, key, &artefact_path, diagnostics);
            }
        }
    }
    bool_field(object, "streaming", path, diagnostics);
    if let Some(shuffle) = object_field(object, "shuffle", path, false, diagnostics) {
        let shuffle_path = format!("{path}.shuffle");
        known_fields(shuffle, &["buffer", "seed"], &shuffle_path, diagnostics);
        optional_int(shuffle, "buffer", &shuffle_path, 1, diagnostics);
        optional_int(shuffle, "seed", &shuffle_path, 0, diagnostics);
    }
    if let Some(prefetch) = optional_int(object, "prefetch", path, 1, diagnostics) {
        if prefetch > u64::from(nova_capabilities::constraints::DATA_SOURCE_MAX_PREFETCH) as i64 {
            diagnostics.push(diag(
                "NOVA2002",
                format!("{path}.prefetch"),
                format!(
                    "prefetch is {prefetch}, the published ceiling is {}",
                    nova_capabilities::constraints::DATA_SOURCE_MAX_PREFETCH
                ),
                "Reduce the prefetch depth to the published ceiling.",
            ));
        }
    }
}

/// The `data` object at the payload's level, if any.
fn check_data_value(payload: &Object, diagnostics: &mut Vec<Diagnostic>) {
    if let Some(Value::Object(data)) = payload.get("data") {
        check_data(data, "payload.data", diagnostics);
    } else {
        diagnostics.push(diag(
            "NOVA2001",
            "payload.data".to_owned(),
            "the `data` field must be an object".to_owned(),
            "Send the data source as an object.",
        ));
    }
}

/// `configure_training` entry point, including a top-level `data`.
fn check_configure_training(payload: &Object, diagnostics: &mut Vec<Diagnostic>) {
    known_fields(
        payload,
        &["architecture", "training", "data"],
        "payload",
        diagnostics,
    );
    check_training(payload, diagnostics);
    if payload.get("data").is_some() {
        check_data_value(payload, diagnostics);
    }
}

/// The published benchmark ids.
fn published_benchmark_ids() -> Vec<&'static str> {
    GROUPS
        .iter()
        .flat_map(|group| group.published_ids.iter().copied())
        .collect()
}

/// The union of the target profiles of the published groups.
fn published_profiles() -> Vec<&'static str> {
    let mut profiles: Vec<&'static str> = GROUPS
        .iter()
        .flat_map(|group| group.target_profiles.iter().copied())
        .collect();
    profiles.sort_unstable();
    profiles.dedup();
    profiles
}

/// `run_benchmark` — the benchmark catalogue is the authority.
fn check_run_benchmark(payload: &Object, diagnostics: &mut Vec<Diagnostic>) {
    known_fields(payload, &["benchmark"], "payload", diagnostics);
    let Some(benchmark) = object_field(payload, "benchmark", "payload", true, diagnostics) else {
        return;
    };
    let path = "payload.benchmark";
    known_fields(benchmark, &["id", "profile", "overrides"], path, diagnostics);

    match benchmark.get("id") {
        Some(Value::Str(id)) => {
            let published = published_benchmark_ids();
            if !published.contains(&id.as_str()) {
                diagnostics.push(diag(
                    "NOVA1001",
                    format!("{path}.id"),
                    format!(
                        "`{id}` is not a published benchmark id; the published ids are {}",
                        published.join(", ")
                    ),
                    "Use a published benchmark id; call discovery.",
                ));
            }
        }
        Some(_) => diagnostics.push(diag(
            "NOVA2001",
            format!("{path}.id"),
            "the `benchmark.id` field must be a string".to_owned(),
            "Use a published benchmark id.",
        )),
        None => diagnostics.push(diag(
            "NOVA1006",
            format!("{path}.id"),
            "the `benchmark` object is missing the `id` field".to_owned(),
            "Add `id`.",
        )),
    }

    match benchmark.get("profile") {
        Some(Value::Str(profile)) => {
            if !published_profiles().contains(&profile.as_str()) {
                diagnostics.push(diag(
                    "NOVA1003",
                    format!("{path}.profile"),
                    format!(
                        "`{profile}` is not a published benchmark profile; the published profiles are {}",
                        published_profiles().join(", ")
                    ),
                    "Use a published benchmark profile.",
                ));
            }
        }
        Some(_) => diagnostics.push(diag(
            "NOVA2001",
            format!("{path}.profile"),
            "the `benchmark.profile` field must be a string".to_owned(),
            "Use a published benchmark profile, or drop the field.",
        )),
        None => {}
    }

    match benchmark.get("overrides") {
        Some(Value::Object(overrides)) => {
            for (key, value) in overrides.iter() {
                let scalar_or_scalar_array = |value: &Value| match value {
                    Value::Null | Value::Bool(_) | Value::Int(_) | Value::Float(_) | Value::Str(_) => true,
                    Value::Array(entries) => entries.iter().all(|entry| {
                        matches!(
                            entry,
                            Value::Null
                                | Value::Bool(_)
                                | Value::Int(_)
                                | Value::Float(_)
                                | Value::Str(_)
                        )
                    }),
                    _ => false,
                };
                if !scalar_or_scalar_array(value) {
                    diagnostics.push(diag(
                        "NOVA2001",
                        format!("{path}.overrides.{key}"),
                        format!("the `overrides.{key}` must be a scalar or a flat array of scalars"),
                        "Send scalars or flat arrays of scalars.",
                    ));
                }
            }
        }
        Some(_) => diagnostics.push(diag(
            "NOVA2001",
            format!("{path}.overrides"),
            "the `overrides` field must be an object".to_owned(),
            "Send the overrides as an object.",
        )),
        None => {}
    }
}

/// `inspect` — the target is known and typed.
///
/// The schema publishes no closed set of target kinds, so no enumeration is
/// enforced beyond a non-empty string; an invented set would be a claim the
/// document does not make.
fn check_inspect(payload: &Object, diagnostics: &mut Vec<Diagnostic>) {
    known_fields(payload, &["target"], "payload", diagnostics);
    let Some(target) = object_field(payload, "target", "payload", true, diagnostics) else {
        return;
    };
    let path = "payload.target";
    known_fields(target, &["kind", "id", "version", "hash"], path, diagnostics);
    string_field(target, "kind", path, diagnostics);
    for key in ["id", "version", "hash"] {
        if target.get(key).is_some() {
            string_field(target, key, path, diagnostics);
        }
    }
}

/// Checks the payload against the intent it declares.
pub fn check(request: &Request) -> Result<(), ValidationFailure> {
    let mut diagnostics: Vec<Diagnostic> = Vec::new();

    let payload = match &request.payload {
        Value::Object(payload) => payload,
        // Stage 2 rejects a non-object payload; nothing to do here.
        _ => return Ok(()),
    };

    match request.intent {
        Intent::DescribeModel => check_describe_model(payload, &mut diagnostics),
        Intent::BuildGraph => check_build_graph(payload, &mut diagnostics),
        Intent::ConfigureInference => check_inference(payload, &mut diagnostics),
        Intent::ConfigureTraining => check_configure_training(payload, &mut diagnostics),
        Intent::RunBenchmark => check_run_benchmark(payload, &mut diagnostics),
        Intent::Inspect => check_inspect(payload, &mut diagnostics),
    }

    if diagnostics.is_empty() {
        Ok(())
    } else {
        Err(ValidationFailure::new(Stage::Schema, diagnostics))
    }
}

/// The catalogue operation a request intends to run, with the path of the
/// request field that produced it — in plan order.
pub(crate) fn intent_operation_paths(
    request: &Request,
) -> Vec<(&'static nova_capabilities::Operation, String)> {
    let intent_op = match request.intent {
        Intent::DescribeModel => by_id("describe_model"),
        Intent::BuildGraph => by_id("build_graph"),
        Intent::ConfigureInference => by_id("configure_inference"),
        Intent::ConfigureTraining => by_id("configure_training"),
        Intent::RunBenchmark => by_id("run_benchmark"),
        Intent::Inspect => by_id("inspect"),
    };

    let mut operations: Vec<(&'static nova_capabilities::Operation, String)> = Vec::new();
    if let Some(operation) = intent_op {
        operations.push((operation, "intent".to_owned()));
    }

    if request.intent == Intent::BuildGraph {
        if let Some(Value::Array(nodes)) = request
            .payload
            .get("graph")
            .and_then(|graph| graph.get("nodes"))
        {
            for (index, entry) in nodes.iter().enumerate() {
                if let Some(op) = entry.get("op").and_then(Value::as_str) {
                    if let Some(operation) = by_id(op) {
                        operations.push((operation, format!("payload.graph.nodes[{index}].op")));
                    }
                }
            }
        }
    }

    if request.intent == Intent::ConfigureTraining && request.payload.get("data").is_some() {
        if let Some(operation) = by_id("data.stream") {
            if !operations.iter().any(|(candidate, _)| candidate.id == operation.id) {
                operations.push((operation, "payload.data".to_owned()));
            }
        }
    }

    operations
}
