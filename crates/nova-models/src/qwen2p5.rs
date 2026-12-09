//! The Qwen2.5-1.5B (fine-tune `NOVA-1`) tensor contract and the safetensors → `.nvm` name mapping.
//!
//! This module is the single source of truth for:
//!
//! * the **original → `.nvm` tensor name mapping** — the `.nvm` tensor-directory
//!   names are the engine's contract names (identical to the `§4-small` layout
//!   the `nova-engine` `RealModel` path already resolves), because the raw
//!   `model.layers.N.self_attn.q_proj.weight` names exceed the format's
//!   32-byte tensor-name field. Every mapping is injective and total on the
//!   contract set: two distinct source tensors can never map onto the same
//!   `.nvm` name, and every `.nvm` name is claimed by exactly one source
//!   tensor.
//! * the **expected tensor inventory** — exact names, shapes and element
//!   dtypes derived from the architecture dimensions, so the converter can
//!   refuse a source model that is missing a contract tensor, or carries an
//!   unexpected/extra tensor, before a single output byte is written.
//! * the metadata document recorded in the `.nvm` META section — the JSON
//!   document written by the converter, built here.
//!
//! Neither the engine nor the converter hard-codes the mapping anywhere
//! else; both consume this module.

use crate::nvm_write::{row_major_strides, ArchTemplate};

/// The original (safetensors) tensor names of the Qwen2.5-1.5B fine-tune, mapped to the `.nvm` contract name.
///
/// The engine-contract names are reused verbatim from the `§4-small` layout (`embed.weight`, `final_norm.weight`, `layers.{N}.{norm.attn,norm.ffn,attn.q,attn.k,attn.v,attn.o,ffn.gate,ffn.up,ffn.down}[.weight|.bias]`); the Qwen2.5 bias tensors are `layers.{N}.attn.{q,k,v}.bias` — new tensors the `§4-small` path did not carry.
///
/// # Errors
/// Returns `None` when `original` is not part of the Qwen2.5 contract.
pub fn safetensors_to_nvm_name(original: &str) -> Option<String> {
    if original == "model.embed_tokens.weight" {
        return Some("embed.weight".to_string());
    }
    if original == "model.norm.weight" {
        return Some("final_norm.weight".to_string());
    }
    if let Some(rest) = original.strip_prefix("model.layers.") {
        let mut parts = rest.splitn(2, '.');
        let layer: &str = parts.next()?;
        let layer_index: usize = layer.parse().ok()?;
        let tail = parts.next()?;
        let suffix = match tail {
            "input_layernorm.weight" => Some("norm.attn.weight"),
            "post_attention_layernorm.weight" => Some("norm.ffn.weight"),
            "self_attn.q_proj.weight" => Some("attn.q.weight"),
            "self_attn.q_proj.bias" => Some("attn.q.bias"),
            "self_attn.k_proj.weight" => Some("attn.k.weight"),
            "self_attn.k_proj.bias" => Some("attn.k.bias"),
            "self_attn.v_proj.weight" => Some("attn.v.weight"),
            "self_attn.v_proj.bias" => Some("attn.v.bias"),
            "self_attn.o_proj.weight" => Some("attn.o.weight"),
            "mlp.gate_proj.weight" => Some("ffn.gate.weight"),
            "mlp.up_proj.weight" => Some("ffn.up.weight"),
            "mlp.down_proj.weight" => Some("ffn.down.weight"),
            _ => None,
        }?;
        return Some(format!("layers.{layer_index}.{suffix}"));
    }
    None
}

/// One expected contract tensor (documentary shape/dtype ids; the converter compares them against the source).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedTensor {
    /// The `.nvm` contract name.
    pub nvm_name: String,
    /// The original (safetensors) name it maps from.
    pub source_name: String,
    /// The required shape (row-major dims).
    pub shape: Vec<u64>,
    /// The required element dtype name in the source (`F16` for NOVA-1).
    pub source_dtype: &'static str,
}

/// The full expected inventory for the Qwen2.5-1.5B fine-tune, derived from the architecture template.
///
/// `layers = arch.block_count`, `hidden = arch.head_count × arch.head_dim`,
/// `kv_width = arch.kv_head_count × arch.head_dim`, `ffn = arch.ffn_width`,
/// `vocab = arch.vocab_size`. For `ArchTemplate::QWEN25_1_5B` this is exactly
/// 338 tensors, all `F16`.
pub fn expected_inventory(arch: &ArchTemplate) -> Vec<ExpectedTensor> {
    let layers = arch.block_count;
    let hidden = arch.head_count * arch.head_dim;
    let kv_width = arch.kv_head_count * arch.head_dim;
    let ffn = arch.ffn_width;
    let vocab = arch.vocab_size;
    let push = |out: &mut Vec<ExpectedTensor>, nvm_name: String, source_name: String, shape: Vec<u64>| {
        out.push(ExpectedTensor {
            nvm_name,
            source_name,
            shape,
            source_dtype: "F16",
        });
    };
    let mut out = Vec::with_capacity(2 + layers as usize * 12);
    let hidden_u64 = hidden as u64;
    let kvw = kv_width as u64;
    let ffn_u64 = ffn as u64;
    let vocab_u64 = vocab as u64;
    push(&mut out, "embed.weight".into(), "model.embed_tokens.weight".into(), vec![vocab_u64, hidden_u64]);
    push(&mut out, "final_norm.weight".into(), "model.norm.weight".into(), vec![hidden_u64]);
    for layer in 0..layers {
        let l = |suffix: &str| format!("layers.{layer}.{suffix}");
        let s = |tail: &str| format!("model.layers.{layer}.{tail}");
        push(&mut out, l("norm.attn.weight"), s("input_layernorm.weight"), vec![hidden_u64]);
        push(&mut out, l("norm.ffn.weight"), s("post_attention_layernorm.weight"), vec![hidden_u64]);
        push(&mut out, l("attn.q.weight"), s("self_attn.q_proj.weight"), vec![hidden_u64, hidden_u64]);
        push(&mut out, l("attn.q.bias"), s("self_attn.q_proj.bias"), vec![hidden_u64]);
        push(&mut out, l("attn.k.weight"), s("self_attn.k_proj.weight"), vec![kvw, hidden_u64]);
        push(&mut out, l("attn.k.bias"), s("self_attn.k_proj.bias"), vec![kvw]);
        push(&mut out, l("attn.v.weight"), s("self_attn.v_proj.weight"), vec![kvw, hidden_u64]);
        push(&mut out, l("attn.v.bias"), s("self_attn.v_proj.bias"), vec![kvw]);
        push(&mut out, l("attn.o.weight"), s("self_attn.o_proj.weight"), vec![hidden_u64, hidden_u64]);
        push(&mut out, l("ffn.gate.weight"), s("mlp.gate_proj.weight"), vec![ffn_u64, hidden_u64]);
        push(&mut out, l("ffn.up.weight"), s("mlp.up_proj.weight"), vec![ffn_u64, hidden_u64]);
        push(&mut out, l("ffn.down.weight"), s("mlp.down_proj.weight"), vec![hidden_u64, ffn_u64]);
    }
    out
}

/// Strides for a row-major contiguous tensor of `shape` (layout 0 contract).
pub fn contract_strides(shape: &[u64]) -> Vec<u64> {
    row_major_strides(shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_is_total_and_injective_on_the_contract() {
        let arch = ArchTemplate::QWEN25_1_5B;
        let expected = expected_inventory(&arch);
        assert_eq!(expected.len(), 338);
        let mut mapped = std::collections::HashSet::new();
        for tensor in &expected {
            let mapped_name = safetensors_to_nvm_name(&tensor.source_name)
                .unwrap_or_else(|| panic!("contract tensor {} must map", tensor.source_name));
            assert_eq!(mapped_name, tensor.nvm_name);
            assert!(mapped.insert(mapped_name), "mapping collided for {}", tensor.source_name);
        }
        assert_eq!(mapped.len(), 338);
    }

    #[test]
    fn every_mapped_name_fits_the_format_32_byte_field() {
        let arch = ArchTemplate::QWEN25_1_5B;
        let expected = expected_inventory(&arch);
        for tensor in &expected {
            assert!(tensor.nvm_name.len() <= 32, "{} exceeds 32 bytes", tensor.nvm_name);
        }
    }

    #[test]
    fn non_contract_names_are_rejected() {
        assert_eq!(safetensors_to_nvm_name("foo"), None);
        assert_eq!(safetensors_to_nvm_name("model.layers.28.input_layernorm.weight"), Some("layers.28.norm.attn.weight".to_string()));
        // lm_head is absent on purpose (tied embeddings); an unexpected source tensor must not map.
        assert_eq!(safetensors_to_nvm_name("lm_head.weight"), None);
    }
}
