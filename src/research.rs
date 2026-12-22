//! Static Qwen4 text graph audit. Never loads tensors or executes model code.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::num::NonZeroU32 as Dim;

const MODEL: &str = "Qwen/Qwen4-35B-A3B";
const REV: &str = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
const CONFIG_HASH: &str = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba";
const LLAMA: &str = "25dc0073802b2549099074cd56ed7d91e32e1f95";

#[derive(Deserialize)]
struct Config {
    architectures: Vec<String>,
    text_config: Text,
}

#[derive(Deserialize)]
struct Text {
    num_hidden_layers: Dim,
    layer_types: Vec<String>,
    hidden_size: Dim,
    vocab_size: Dim,
    dtype: String,
    hc_count: Dim,
    ple_layer_ids: Vec<Dim>,
    ngram_size: Dim,
    heads_per_ngram: Dim,
    linear_num_key_heads: Dim,
    linear_num_value_heads: Dim,
    linear_key_head_dim: Dim,
    linear_value_head_dim: Dim,
    num_attention_heads: Dim,
    num_key_value_heads: Dim,
    head_dim: Dim,
    num_experts: Dim,
    num_experts_per_tok: Dim,
    moe_intermediate_size: Dim,
    shared_expert_intermediate_size: Dim,
    mtp_num_hidden_layers: Dim,
}

#[derive(Debug, Serialize)]
pub struct ComponentMap {
    name: &'static str,
    source_ref: &'static str,
    tensor_shape: String,
    dtype: &'static str,
    device: &'static str,
    runtime_status: &'static str,
}

#[derive(Debug, Serialize)]
pub struct ArchitectureReport {
    model_id: &'static str,
    source: String,
    config_sha256: &'static str,
    llama_cpp_revision: &'static str,
    architecture: String,
    layer_types: Vec<String>,
    ple_zero_based_layer: u32,
    checkpoint_default_dtype: String,
    components: Vec<ComponentMap>,
    notes: Vec<String>,
}

fn components(c: &Text) -> Result<Vec<ComponentMap>> {
    ensure!(
        c.layer_types.len() == c.num_hidden_layers.get() as usize,
        "inconsistent layer count"
    );
    for (i, kind) in c.layer_types.iter().enumerate() {
        let expected = if i % 4 == 3 {
            "full_attention"
        } else {
            "linear_attention"
        };
        ensure!(kind == expected, "unexpected block at {i}");
    }
    ensure!(
        c.num_experts_per_tok <= c.num_experts,
        "top-k exceeds experts"
    );
    ensure!(
        c.ple_layer_ids.len() == 1 && c.ple_layer_ids[0] <= c.num_hidden_layers,
        "invalid PLE layer"
    );
    ensure!(c.ngram_size.get() >= 2, "invalid ngram_size");
    let heads = u64::from(c.ngram_size.get() - 1) * u64::from(c.heads_per_ngram.get());
    let h = c.hidden_size;
    let v = c.vocab_size;
    let e = c.num_experts;
    let k = c.num_experts_per_tok;
    let node = |name, source_ref, tensor_shape, dtype| ComponentMap {
        name,
        source_ref,
        tensor_shape,
        dtype,
        device: "unmeasured",
        runtime_status: "source-only",
    };
    Ok(vec![
        node(
            "input_embeddings",
            "src/models/qwen4exp.cpp graph::graph / build_inp_embd",
            format!("[T] -> [{h},T]"),
            "i32 IDs / GGUF-dependent weights",
        ),
        node(
            "hyper_connection",
            "src/models/qwen4exp.cpp graph::build_hc_mix",
            format!("[{h},{},T] -> [{h},T]", c.hc_count),
            "runtime-dependent",
        ),
        node(
            "ngram",
            "src/models/qwen4exp.cpp llm_graph_input_qwen4exp_ple::set_input / graph::build_inp_ple",
            format!("[{heads}*T] -> [{heads}*row_dim,T]"),
            "i32 rows / GGUF-dependent weights",
        ),
        node(
            "linear_attention",
            "src/models/qwen4exp.cpp graph::build_layer_attn_linear",
            format!(
                "Q,K [{},{},T], V [{},{},T]",
                c.linear_key_head_dim,
                c.linear_num_key_heads,
                c.linear_value_head_dim,
                c.linear_num_value_heads
            ),
            "runtime-dependent",
        ),
        node(
            "sparse_attention",
            "src/models/qwen4exp.cpp graph::build_layer_attn / graph::build_attn_qsa",
            format!(
                "Q [{},{},T], K,V [{},{},T]",
                c.head_dim, c.num_attention_heads, c.head_dim, c.num_key_value_heads
            ),
            "runtime-dependent",
        ),
        node(
            "moe_router",
            "src/llama-graph.cpp llm_graph_context::build_moe_ffn / ggml_argsort_top_k",
            format!("[{e},T] -> [{k},T]"),
            "i32 expert IDs",
        ),
        node(
            "expert_ffn",
            "src/llama-graph.cpp llm_graph_context::build_lora_mm_id / ggml_mul_mat_id_ext",
            format!(
                "[{h},{},{e}] up -> [{h},{k},T] down",
                c.moe_intermediate_size
            ),
            "GGUF-dependent weights",
        ),
        node(
            "shared_expert",
            "src/models/qwen4exp.cpp graph::build_layer_ffn",
            format!(
                "[{h},T] -> [{},T] -> [{h},T]",
                c.shared_expert_intermediate_size
            ),
            "GGUF-dependent weights",
        ),
        node(
            "output_head",
            "src/models/qwen4exp.cpp graph::graph / build_lora_mm",
            format!("[{h},N] -> [{v},N]"),
            "f32 API logits",
        ),
        node(
            "mtp_head",
            "src/models/qwen4exp.cpp graph_mtp::graph_mtp",
            format!("{} layer(s) -> [{v},N]", c.mtp_num_hidden_layers),
            "f32 API logits",
        ),
    ])
}

fn parse(bytes: &[u8]) -> Result<Text> {
    let cfg: Config = serde_json::from_slice(bytes)?;
    ensure!(
        cfg.architectures == ["Qwen4MoeForConditionalGeneration"],
        "unknown architecture"
    );
    Ok(cfg.text_config)
}

pub async fn inspect(model_id: &str) -> Result<ArchitectureReport> {
    ensure!(model_id == MODEL, "unsupported model, expected {MODEL}");
    let source = format!("https://huggingface.co/{MODEL}/raw/{REV}/config.json");
    let bytes = reqwest::Client::new()
        .get(&source)
        .timeout(std::time::Duration::from_secs(30))
        .send()
        .await?
        .error_for_status()?
        .bytes()
        .await?;
    ensure!(
        hex::encode(Sha256::digest(&bytes)) == CONFIG_HASH,
        "unexpected config digest"
    );
    let c = parse(&bytes)?;
    let components = components(&c)?;
    Ok(ArchitectureReport {
        model_id: MODEL,
        source,
        config_sha256: CONFIG_HASH,
        llama_cpp_revision: LLAMA,
        architecture: "Qwen4MoeForConditionalGeneration".into(),
        layer_types: c.layer_types,
        ple_zero_based_layer: c.ple_layer_ids[0].get() - 1,
        checkpoint_default_dtype: c.dtype,
        components,
        notes: vec![
            "T = tokens, N = output rows, row_dim from GGUF. Source audit only.".into(),
            "Qwen4Tokenizer EOS 248046, text_config EOS 248044. See docs/QWEN4.md.".into(),
            "Softmax, normalized selected weights and separate sigmoid-gated shared expert.".into(),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const FIXTURE: &str = include_str!("../fixtures/qwen4/config.json");

    #[test]
    fn reads_explicit_head_dim_and_top_k() {
        let c = parse(FIXTURE.as_bytes()).unwrap();
        let nodes = components(&c).unwrap();
        let shape = |name| &nodes.iter().find(|n| n.name == name).unwrap().tensor_shape;
        assert_eq!(shape("moe_router"), "[8,T] -> [2,T]");
        assert!(shape("sparse_attention").contains("[16,4,T]"));
        assert!(nodes.iter().all(|n| n.runtime_status == "source-only"));
    }

    #[test]
    fn rejects_missing_fields_and_unknown_architecture() {
        for key in [
            "Qwen4MoeForConditionalGeneration",
            "head_dim",
            "num_experts",
        ] {
            assert!(parse(FIXTURE.replace(key, "unknown").as_bytes()).is_err());
        }
    }

    #[test]
    fn rejects_invalid_layers_and_router() {
        let mut c = parse(FIXTURE.as_bytes()).unwrap();
        c.layer_types.swap(0, 3);
        assert!(components(&c).is_err());
        c.layer_types.swap(0, 3);
        c.num_experts_per_tok = Dim::new(9).unwrap();
        assert!(components(&c).is_err());
        c.num_experts_per_tok = Dim::new(2).unwrap();
        c.ple_layer_ids.clear();
        assert!(components(&c).is_err());
    }
}
