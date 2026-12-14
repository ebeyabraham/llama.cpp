"""Aion conversion regressions; CPU only, no downloaded weights required.

Run: python -m pytest tests/test_conversion_aion.py -q
"""
from copy import deepcopy

import pytest
import torch
from safetensors.torch import save_file

from conversion import get_model_class
from conversion.base import gguf


# Exact irregular schedule from microsoft/Aion-1.0-Instruct-2.3B/config.json.
FULL_LAYERS = {2, 3, 4, 9, 13, 15, 16}


def config():
    return {
        "architectures": ["AionInstructForCausalLM"],
        "model_type": "aion_instruct",
        "num_hidden_layers": 28,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 32,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "attention_bias": False,
        "hidden_act": "silu",
        "sliding_window": 2048,
        "layer_types": ["full_attention" if i in FULL_LAYERS else "sliding_attention" for i in range(28)],
        "rope_parameters": {
            "full_attention": {"rope_type": "yarn", "rope_theta": 32000,
                               "factor": 16.0, "original_max_position_embeddings": 2048,
                               "beta_fast": 32.0, "beta_slow": 1.0},
            "sliding_attention": {"rope_type": "default", "rope_theta": 32000},
        },
    }


def model_for(tmp_path, hparams=None):
    cls = get_model_class("AionInstructForCausalLM")
    save_file({"model.embed_tokens.weight": torch.ones(32, 16)}, str(tmp_path / "model.safetensors"))
    return cls(tmp_path, gguf.LlamaFileType.ALL_F32, tmp_path / "aion.gguf",
               hparams=deepcopy(hparams or config()), eager=True)


@pytest.mark.parametrize("full_theta,swa_theta", [(32000, 32000), (64000, 10000)])
def test_aion_metadata_roundtrip(tmp_path, full_theta, swa_theta):
    hp = config()
    hp["rope_parameters"]["full_attention"]["rope_theta"] = full_theta
    hp["rope_parameters"]["sliding_attention"]["rope_theta"] = swa_theta
    model = model_for(tmp_path, hp)
    model.set_gguf_parameters()
    writer = model.gguf_writer
    writer.write_header_to_file(tmp_path / "metadata.gguf")
    writer.write_kv_data_to_file()
    writer.close()
    reader = gguf.GGUFReader(tmp_path / "metadata.gguf")
    def value(key):
        field = reader.get_field(key)
        assert field is not None, f"Missing GGUF metadata field: {key}"
        return field.contents()
    assert value("general.architecture") == "aion"
    assert value("aion.attention.sliding_window_pattern") == [i not in FULL_LAYERS for i in range(28)]
    assert value("aion.attention.sliding_window") == 2048
    assert value("aion.attention.key_length") == 8  # NOT hidden_size / num_attention_heads
    assert value("aion.attention.value_length") == 8
    assert value("aion.rope.freq_base") == full_theta
    assert value("aion.rope.freq_base_swa") == swa_theta
    assert value("aion.rope.scaling.type") == "yarn"
    assert value("aion.rope.scaling.factor") == 16
    assert value("aion.rope.scaling.original_context_length") == 2048
    assert value("aion.rope.scaling.yarn_beta_fast") == 32
    assert value("aion.rope.scaling.yarn_beta_slow") == 1
    # Release the memory map before Windows temporary-directory cleanup.
    del reader


@pytest.mark.parametrize("eager", [False, True])
def test_qk_norm_and_tied_embedding_tensors(tmp_path, eager):
    tensors = {
        "model.embed_tokens.weight": torch.arange(512, dtype=torch.float32).reshape(32, 16) / 512,
        "model.norm.weight": torch.ones(16),
        "model.layers.0.self_attn.q_norm.weight": torch.arange(8, dtype=torch.float32) / 8 + 1,
        "model.layers.0.self_attn.k_norm.weight": torch.arange(8, dtype=torch.float32) / 16 + 1,
        "model.layers.0.self_attn.q_proj.weight": torch.arange(512, dtype=torch.float32).reshape(32, 16),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    cls = get_model_class("AionInstructForCausalLM")
    model = cls(tmp_path, gguf.LlamaFileType.ALL_F32, tmp_path / "out.gguf", hparams=config(), eager=eager)
    model.prepare_tensors()
    result = model.gguf_writer.tensors[0]
    assert "output.weight" not in result  # no separate head for a tied checkpoint
    for source, target in [
        ("model.embed_tokens.weight", "token_embd.weight"),
        ("model.norm.weight", "output_norm.weight"),
        ("model.layers.0.self_attn.q_norm.weight", "blk.0.attn_q_norm.weight"),
        ("model.layers.0.self_attn.k_norm.weight", "blk.0.attn_k_norm.weight"),
        ("model.layers.0.self_attn.q_proj.weight", "blk.0.attn_q.weight"),
    ]:
        data = gguf.LazyNumpyTensor.to_eager(result[target].tensor)
        assert (data == tensors[source].numpy()).all()


@pytest.mark.parametrize("field,value,match", [
    ("layer_types", ["sliding_attention"], "layer_types"),
    ("layer_types", ["typo"] * 28, "layer type"),
    ("layer_types", ["full_attention"] * 28, "sliding_attention"),
    ("sliding_window", 0, "sliding_window"),
    ("sliding_window", -1, "sliding_window"),
    ("attention_bias", True, "attention_bias"),
    ("hidden_act", "gelu", "hidden_act"),
])
def test_invalid_config(tmp_path, field, value, match):
    hp = config()
    hp[field] = value
    with pytest.raises(ValueError, match=match):
        model_for(tmp_path, hp).set_gguf_parameters()


@pytest.mark.parametrize("layer", ["full_attention", "sliding_attention"])
def test_missing_rope_theta_rejected(tmp_path, layer):
    hp = config()
    del hp["rope_parameters"][layer]["rope_theta"]
    with pytest.raises(ValueError, match=rf"{layer}.*rope_theta"):
        model_for(tmp_path, hp).set_gguf_parameters()


@pytest.mark.parametrize("layer,field,value,match", [
    ("sliding_attention", "rope_type", "yarn", "plain RoPE"),
    ("full_attention", "rope_type", "dynamic", "full_attention"),
    ("full_attention", "truncate", False, "truncate"),
    ("full_attention", "attention_factor", 1.2, "attention_factor"),
    ("full_attention", "attn_factor", 1.2, "attention_factor"),
    ("full_attention", "factor", 0.0, "factor"),
    ("full_attention", "factor", float("nan"), "factor"),
    ("full_attention", "original_max_position_embeddings", 0, "original_max_position_embeddings"),
    ("sliding_attention", "rope_theta", -1, "rope_theta"),
])
def test_invalid_rope_config(tmp_path, layer, field, value, match):
    hp = config()
    hp["rope_parameters"][layer][field] = value
    with pytest.raises(ValueError, match=match):
        model_for(tmp_path, hp).set_gguf_parameters()
