//! Phase 2 gate: DART full-residual forward stays within tolerance of F16.

#![cfg(feature = "dart-backend")]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use nova_engine::RealModel;
use nova_models::nvm_write::{row_major_strides, tensor_dtype, write_nvm, ArchTemplate, NvmTensor};

fn temp(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("nova-dart-parity-{}-{tag}", std::process::id()));
    p
}

fn f16_payload(elements: usize) -> Vec<u8> {
    // Magnitudes in the range of a real fine-tune's weights (±0.015…±0.125).
    const VALUES: [u16; 10] = [
        0x2800, 0x2c00, 0x3000, 0x3200, 0x3400, 0xa800, 0xac00, 0xb000, 0xb200, 0xb400,
    ];
    let mut bytes = Vec::with_capacity(elements * 2);
    for i in 0..elements {
        bytes.extend_from_slice(&VALUES[i % VALUES.len()].to_le_bytes());
    }
    bytes
}

fn fixture_tensors() -> Vec<NvmTensor> {
    let mut tensors = Vec::new();
    let mut push = |name: &str, shape: Vec<u64>| {
        let count = shape.iter().product::<u64>() as usize;
        tensors.push(NvmTensor {
            name: name.to_string(),
            dtype: tensor_dtype::F16,
            shape: shape.clone(),
            layout: 0,
            strides: row_major_strides(&shape),
            quant_params: (1.0, 0.0, 0, 0),
            payload: f16_payload(count),
        });
    };
    push("embed.weight", vec![262, 64]);
    push("final_norm.weight", vec![64]);
    for layer in 0..4 {
        push(&format!("layers.{layer}.norm.attn.weight"), vec![64]);
        push(&format!("layers.{layer}.norm.ffn.weight"), vec![64]);
        push(&format!("layers.{layer}.attn.q.weight"), vec![64, 64]);
        push(&format!("layers.{layer}.attn.k.weight"), vec![32, 64]);
        push(&format!("layers.{layer}.attn.v.weight"), vec![32, 64]);
        push(&format!("layers.{layer}.attn.o.weight"), vec![64, 64]);
        push(&format!("layers.{layer}.ffn.gate.weight"), vec![256, 64]);
        push(&format!("layers.{layer}.ffn.up.weight"), vec![256, 64]);
        push(&format!("layers.{layer}.ffn.down.weight"), vec![64, 256]);
    }
    tensors
}

#[test]
fn dart_full_residual_forward_matches_f16_within_tolerance() {
    let template = ArchTemplate {
        block_count: 4,
        head_count: 4,
        head_dim: 16,
        kv_head_count: 2,
        ffn_width: 256,
        norm_type: 1,
        position_type: 1,
        vocab_size: 262,
        tying_flags: 1,
        quant_scheme_id: 0,
    };
    let model_path = temp("model.nvm");
    let dart_path = temp("model.dart");
    write_nvm(
        &model_path,
        &template,
        2,
        b"nova-dart parity fixture",
        br#"{"tool":"dart-parity"}"#,
        fixture_tensors(),
    )
    .expect("fixture writes");

    let converted = Command::new(env!("CARGO_BIN_EXE_nova"))
        .args([
            "convert",
            "--model",
            model_path.to_str().unwrap(),
            "--out",
            dart_path.to_str().unwrap(),
        ])
        .output()
        .expect("nova convert runs");
    assert!(converted.status.success(), "{}", String::from_utf8_lossy(&converted.stderr));

    let f16 = RealModel::load(&model_path).expect("F16 model loads");
    let dart = RealModel::load_dart(model_path.to_str().unwrap(), dart_path.to_str().unwrap())
        .expect("DART model loads");

    nova_engine::dart_perf_reset();
    let prompt = [7u32, 11, 3, 1, 4];
    let a = f16.forward(&prompt).expect("F16 forward");
    let b = dart.forward(&prompt).expect("DART forward");
    assert_eq!(a.len(), b.len());

    let max_abs = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let rmse = (a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f32>()
        / a.len() as f32)
        .sqrt();
    eprintln!("max_abs_forward_error={max_abs} rmse={rmse}");
    eprintln!("dart_perf={:?} io={:?}", nova_engine::dart_perf_snapshot(), nova_dart::dart_io_snapshot());
    // With the activation-weighted residual application fixed, full residual
    // reconstructs the F16 forward within the project's 1e-3 numeric band.
    assert!(max_abs.is_finite() && max_abs < 1e-3, "max_abs {max_abs} >= 1e-3");

    // C3-D: same prompt, same model, three residual budgets.
    for mode in ["base", "partial", "full"] {
        std::env::set_var("NOVA_DART_BUDGET", mode);
        let variant = RealModel::load_dart(model_path.to_str().unwrap(), dart_path.to_str().unwrap())
            .unwrap_or_else(|e| panic!("DART {mode} load failed: {e:?}"));
        let out = variant.forward(&prompt).expect("mode forward");
        let err = a
            .iter()
            .zip(out.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        eprintln!("mode={mode} max_abs_vs_f16={err}");
    }
    std::env::remove_var("NOVA_DART_BUDGET");
    let _ = fs::remove_file(&model_path);
    let _ = fs::remove_file(&dart_path);
}
