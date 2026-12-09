//! `nova-convert` — converts the NOVA-1 `model.safetensors` into a `.nvm` container.
//!
//! Usage:
//! ```text
//! nova-convert <source.safetensors> <config.json> <output.nvm>
//! ```
//!
//! What is checked, in order (nothing is written until every check passes):
//!
//! 1. The config facts must match the `ArchTemplate::QWEN25_1_5B` template exactly
//!    (model_type `qwen2`, 28 layers, hidden 1536, heads 12, kv-heads 2,
//!    head_dim 128 — derived, intermediate 8960, vocab 151936, tied embeddings,
//!    RMSNorm eps 1e-6, RoPE theta 1e6, silu/SwiGLU). A mismatch means the file
//!    is not the expected fine-tune and the conversion refuses.
//! 2. The source must carry **exactly** the 338 contract tensors (missing or
//!    unexpected — both refused), all `F16`, all shapes exactly as derived.
//! 3. Each tensor is copied **verbatim** (row-major, F16, no quantisation, no
//!    re-packing); original→`.nvm` name mapping goes into META.
//! 4. The written container is re-opened by the canonical in-tree reader
//!    (`ModelInventory::open`) — which verifies every section and every tensor
//!    payload CRC-32C against the written file.
//! 5. Every tensor payload is then byte-compared against the source file.
//!
//! The source file is opened read-only and never modified.

use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use nova_models::json_lite::{self, Json};
use nova_models::nvm::ModelInventory;
use nova_models::nvm_write::{write_nvm_streaming, row_major_strides, ArchTemplate, StreamedTensorEntry, tensor_dtype};
use nova_models::qwen2p5::expected_inventory;
use nova_models::safetensors::Safetensors;
use nova_models::FormatError;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: nova-convert <source.safetensors> <config.json> <output.nvm>");
        return ExitCode::from(2);
    }
    let (source, config_path, out) = (&args[1], &args[2], &args[3]);
    match run(source, config_path, out) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("nova-convert: {err}");
            ExitCode::FAILURE
        }
    }
}

/// Reader limits matching the loader's policy: `MODEL_FORMAT_SPEC.md` §3.2 sets no section-size limit; the container this tool produces carries a 2.88 GB `WEIGHTS` section, so the 1 GiB default cap (sized for the §4-small fixtures) is raised here, in the reader configuration only — the format itself is unchanged.
fn verification_reader_config() -> nova_models::nvm::ReaderConfig {
    nova_models::nvm::ReaderConfig {
        max_file_bytes: 8 * 1024 * 1024 * 1024,
        max_declared_section_bytes: 8 * 1024 * 1024 * 1024,
        max_section_count: 1024,
        max_tensor_count: 1_000_000,
        max_producer_toolchain_bytes: 4096,
    }
}

fn fail(message: &str) -> FormatError {
    FormatError {
        code: "NOVA8005",
        message: message.to_string(),
    }
}

fn fail_with(code: &'static str, message: String) -> FormatError {
    FormatError { code, message }
}

fn run(source: &str, config_path: &str, out: &str) -> Result<(), FormatError> {
    let template = ArchTemplate::QWEN25_1_5B;

    // ---- 1. config.json facts vs template. ----
    let config_bytes = fs::read(config_path)
        .map_err(|e| fail_with("NOVA8003", format!("config.json cannot be read ({config_path}): {e}")))?;
    let config_text = std::str::from_utf8(&config_bytes)
        .map_err(|_| fail_with("NOVA8005", "config.json is not valid UTF-8".to_string()))?;
    let config = json_lite::parse(config_text)
        .map_err(|e| fail_with("NOVA8005", format!("config.json is not valid JSON ({e})")))?;
    let u32_of = |key: &str| -> Result<u32, FormatError> {
        config
            .get(key)
            .and_then(Json::as_uint)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| fail(&format!("config.json is missing {key}")))
    };
    let hidden = u32_of("hidden_size")?;
    let intermediate = u32_of("intermediate_size")?;
    let layers = u32_of("num_hidden_layers")?;
    let heads = u32_of("num_attention_heads")?;
    let kv_heads = u32_of("num_key_value_heads")?;
    let vocab = u32_of("vocab_size")?;
    let model_type = config.get("model_type").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let activation = config.get("hidden_act").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let tied = config.get("tie_word_embeddings").and_then(|v| v.as_bool()).unwrap_or(false);
    let head_dim = hidden / heads;
    let rope_theta = config
        .get("rope_parameters")
        .and_then(|v| v.get("rope_theta"))
        .and_then(Json::as_float)
        .unwrap_or(0.0);
    let norm_eps = config.get("rms_norm_eps").and_then(Json::as_float).unwrap_or(f64::NAN);

    if model_type != "qwen2" || activation != "silu" || !tied {
        return Err(fail("config.json is not the expected Qwen2 fine-tune (model_type/hidden_act/tie_word_embeddings mismatch)"));
    }
    if layers != template.block_count
        || heads != template.head_count
        || kv_heads != template.kv_head_count
        || intermediate != template.ffn_width
        || vocab != template.vocab_size
        || head_dim != template.head_dim
    {
        return Err(fail("config.json geometry does not match the Qwen2.5-1.5B template (layers/heads/kv_heads/ffn/vocab/head_dim)"));
    }
    if (norm_eps - 1e-6).abs() > 1e-12 {
        return Err(fail("config.json rms_norm_eps is not 1e-6"));
    }
    if (rope_theta - 1_000_000.0).abs() > 1.0 {
        return Err(fail("config.json rope theta is not 1e6"));
    }

    // ---- 2. Source inventory vs contract. ----
    let safetensors = Safetensors::open(source)
        .map_err(|e| fail_with("NOVA8003", format!("the safetensors source cannot be opened: {e}")))?;
    let expected = expected_inventory(&template);
    // nvm index (in `expected` order) → source index.
    let mut claimed_source: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut source_of = Vec::with_capacity(expected.len());
    for tensor in expected.iter() {
        let found = safetensors
            .entries
            .iter()
            .enumerate()
            .find(|(_, entry)| entry.name == tensor.source_name)
            .map(|(i, _)| i)
            .ok_or_else(|| fail(&format!("contract tensor {} is missing from the source", tensor.source_name)))?;
        let entry = &safetensors.entries[found];
        if entry.dtype != tensor.source_dtype {
            return Err(fail(&format!(
                "contract tensor {} declares dtype {}; the fine-tune ships F16",
                tensor.source_name, entry.dtype
            )));
        }
        if entry.shape != tensor.shape {
            return Err(fail(&format!(
                "contract tensor {} has shape {:?}; the architecture requires {:?}",
                tensor.source_name, entry.shape, tensor.shape
            )));
        }
        source_of.push(found);
        claimed_source.insert(found);
    }
    // Any source tensor not claimed by the contract is unexpected.
    for (index, entry) in safetensors.entries.iter().enumerate() {
        if !claimed_source.contains(&index) {
            return Err(fail(&format!(
                "unexpected tensor {} in the source (not part of the NOVA-1 contract); refusing to convert",
                entry.name
            )));
        }
    }

    // ---- 3. META document (in-tree JSON writer; names are contract-safe). ----
    let mut tensor_name_map = Vec::with_capacity(expected.len());
    for tensor in &expected {
        tensor_name_map.push((tensor.source_name.clone(), Json::Str(tensor.nvm_name.clone())));
    }
    let parameter_count: u64 = expected.iter().map(|t| t.shape.iter().product::<u64>()).sum();
    let u = |value: u32| Json::Uint(value as u64);
    let i = |value: u64| Json::Uint(value);
    let meta = Json::Object(vec![
        ("tool".to_string(), Json::Str("nova-convert".to_string())),
        ("tool_version".to_string(), Json::Str(env!("CARGO_PKG_VERSION").to_string())),
        ("source_file".to_string(), Json::Str(std::path::Path::new(source).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| source.to_string()))),
        ("source_shape_verified".to_string(), Json::Bool(true)),
        ("model_type".to_string(), Json::Str(model_type.clone())),
        ("model_revision".to_string(), Json::Str("NOVA-1 fine-tune (local files under NOVA-1/)".to_string())),
        ("architecture_id".to_string(), u(3)),
        ("architecture_status".to_string(), Json::Str("provisional — id 3 (Qwen2.5 decoder-only), pending project-lead ratification".to_string())),
        ("hidden_size".to_string(), u(hidden)),
        ("num_hidden_layers".to_string(), u(layers)),
        ("num_attention_heads".to_string(), u(heads)),
        ("num_key_value_heads".to_string(), u(kv_heads)),
        ("head_dim".to_string(), u(head_dim)),
        ("intermediate_size".to_string(), u(intermediate)),
        ("vocab_size".to_string(), u(vocab)),
        ("rms_norm_eps".to_string(), Json::Float(1e-6)),
        ("rope_theta".to_string(), Json::Float(1_000_000.0)),
        ("hidden_act".to_string(), Json::Str(activation.clone())),
        ("tie_word_embeddings".to_string(), Json::Bool(true)),
        ("parameter_count".to_string(), i(parameter_count)),
        ("tensor_count".to_string(), u(expected.len() as u32)),
        ("storage".to_string(), Json::Str("F16 payloads preserved verbatim; row-major layout 0; no quantisation; no repacking".to_string())),
        ("tensor_name_map".to_string(), Json::Object(tensor_name_map)),
    ]);
    let meta_bytes = json_lite::to_string(&meta).into_bytes();

    // ---- 4. Stream-convert. ----
    let entries: Vec<StreamedTensorEntry> = expected
        .iter()
        .zip(source_of.iter())
        .map(|(tensor, &source_index)| {
            let source_entry = &safetensors.entries[source_index];
            StreamedTensorEntry {
                name: tensor.nvm_name.clone(),
                dtype: tensor_dtype::F16,
                shape: tensor.shape.clone(),
                layout: 0,
                strides: row_major_strides(&tensor.shape),
                quant_params: (1.0, 0.0, 0, 0),
                payload_len: source_entry.data_offsets.1 - source_entry.data_offsets.0,
            }
        })
        .collect();

    let started = Instant::now();
    write_nvm_streaming(
        out,
        &template,
        3,
        b"nova-convert (NOVA AI) 0.1.0",
        &meta_bytes,
        &entries,
        |index, _len| safetensors.read_tensor(source_of[index]),
    )?;
    let convert_elapsed = started.elapsed();

    // ---- 5. Re-open by the canonical reader (verifies every CRC). ----
    let bytes = fs::read(out)
        .map_err(|e| fail_with("NOVA8003", format!("the output cannot be re-opened: {e}")))?;
    let inventory = ModelInventory::from_bytes(&bytes, &verification_reader_config())
        .map_err(|e| fail_with(e.code, format!("the written container failed verification: {e}")))?;
    if inventory.architecture_id != 3 {
        return Err(fail("the written container does not carry architecture id 3"));
    }
    if inventory.tensors.len() != expected.len() {
        return Err(fail("the written container does not carry the 338 contract tensors"));
    }

    // ---- 6. Byte-compare every payload against the source. ----
    let mut compared: u64 = 0;
    for (tensor, &source_index) in expected.iter().zip(source_of.iter()) {
        let source_payload = safetensors.read_tensor(source_index)?;
        let info = inventory
            .tensors
            .iter()
            .find(|t| t.name == tensor.nvm_name)
            .expect("pinned");
        let start = info.offset as usize;
        let end = start + info.size as usize;
        let nvm_payload = &bytes[start..end];
        if nvm_payload != source_payload.as_slice() {
            return Err(fail(&format!(
                "tensor {} failed the source↔container byte comparison",
                tensor.nvm_name
            )));
        }
        compared += 1;
    }

    let out_len = bytes.len();
    println!("nova-convert — NOVA-1 (Qwen2.5-1.5B fine-tune) → .nvm");
    println!("  source:            {source} ({} bytes)", safetensors_file_size(source));
    println!("  output:            {out} ({out_len} bytes)");
    println!("  tensors:           {compared} verified byte-exact vs source");
    println!("  parameter count:   {parameter_count}");
    println!("  architecture id:   3 (provisional)");
    println!("  conversion time:   {convert_elapsed:.1?}");
    Ok(())
}

fn safetensors_file_size(source: &str) -> u64 {
    fs::metadata(source).map(|m| m.len()).unwrap_or(0)
}
