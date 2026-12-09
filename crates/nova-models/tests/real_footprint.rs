//! Diagnostic: F16 bytes that remain resident when only `.attn.` matrices are
//! swapped to DART. Skips cleanly without the local artefact.

use nova_models::{ModelInventory, NvmReaderConfig};

/// Resolve a local NOVA-1 asset without a machine-specific absolute path.
/// `NOVA_MODEL_DIR` overrides the default `<workspace>/NOVA-1` location.
fn nova_model_path(file: &str) -> std::path::PathBuf {
    let dir = std::env::var_os("NOVA_MODEL_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../NOVA-1")
        });
    dir.join(file)
}

#[test]
#[ignore = "diagnostic: requires the local 3 GB model.nvm artefact"]
fn real_model_resident_f16_by_family() {
    let path_buf = nova_model_path("model.nvm");
    let path = path_buf.as_path();
    if !path.exists() {
        eprintln!("model.nvm absent — footprint skipped");
        return;
    }
    let cfg = NvmReaderConfig {
        max_file_bytes: 8 * 1024 * 1024 * 1024,
        max_declared_section_bytes: 8 * 1024 * 1024 * 1024,
        max_section_count: 1024,
        max_tensor_count: 1_000_000,
        max_producer_toolchain_bytes: 4096,
    };
    let inv = ModelInventory::validate_streaming(path, &cfg).expect("streaming validation");
    let mut attn = 0u64;
    let mut ffn = 0u64;
    let mut embed = 0u64;
    let mut other = 0u64;
    for t in &inv.tensors {
        let n = t.size;
        if t.name == "embed.weight" {
            embed += n;
        } else if t.name.contains(".attn.") && t.name.ends_with(".weight") && !t.name.contains(".norm.") {
            attn += n;
        } else if t.name.contains(".ffn.") && t.name.ends_with(".weight") {
            ffn += n;
        } else {
            other += n;
        }
    }
    eprintln!("attn_weight_bytes={attn}");
    eprintln!("ffn_weight_bytes={ffn}");
    eprintln!("embed_weight_bytes={embed}");
    eprintln!("other_tensor_bytes={other}");
}
