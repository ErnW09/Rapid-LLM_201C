"""Project 1 (AFD), C8: per-side memory for dense layers (Llama-3.1-8B).

The attention GPU keeps Q, K, V, O, the embedding, the output head and the KV cache; the FFN GPU keeps
the MLP. Hand values: hidden 4096, 32 layers, 32 heads, 8 KV heads, MLP width 14,336, vocab 128,256,
bf16, untied embeddings.
"""

import pytest

import afd_sweep as sw
from memory_estimation import MemoryEstimator

L, H, HEADS, KV, FFN, VOCAB = 32, 4096, 32, 8, 14336, 128256
HEAD_DIM = H // HEADS
B, PROMPT, OUT = 32, 2048, 256
CTX = PROMPT + OUT


def _mem(side):
    s = sw.Setup(model="llama3_8b", side=side)
    tc = sw._timing(s)
    return MemoryEstimator(tc).build_memory_data(
        mode="inference", batch_size=B, seq_len=1, gemm_shapes=sw.decode_shapes(tc, B, CTX),
        kv_cache_tokens=CTX, afd_side=side)


def _static(d):
    return {
        "weights": d["weight_mem_per_layer_dense"] * L,
        "kv": d["kv_cache_bytes_per_layer"] * L,
        "embed_head": sum(d["extra_static_bytes_per_device"].values()),
    }


def test_dense_sides_partition_the_single_gpu_static_memory():
    one, att, ffn = _static(_mem("both")), _static(_mem("attention")), _static(_mem("ffn"))
    for k in one:
        assert att[k] + ffn[k] == pytest.approx(one[k], rel=1e-12)
    assert ffn["kv"] == 0.0 and ffn["embed_head"] == 0.0


def test_dense_side_weights_match_hand_values():
    att, ffn = _static(_mem("attention")), _static(_mem("ffn"))
    attention = H * (HEADS * HEAD_DIM) + 2 * H * (KV * HEAD_DIM) + (HEADS * HEAD_DIM) * H
    assert att["weights"] == pytest.approx(L * attention * 2, rel=1e-12)
    assert ffn["weights"] == pytest.approx(L * 3 * FFN * H * 2, rel=1e-12)
    assert ffn["weights"] / 2 ** 30 == pytest.approx(10.5, abs=0.01)
    # KV: 32 layers x (K, V) x 8 heads x 128 x 2 B = 128 KiB per token.
    assert att["kv"] == L * 2 * KV * HEAD_DIM * 2 * B * CTX


def test_dense_moe_copies_follow_the_split():
    d = _mem("ffn")
    assert d["weight_mem_per_layer_moe"] == d["weight_mem_per_layer_dense"]


def test_mixed_and_moe_models_unchanged_by_the_dense_split():
    # Qwen3-30B-A3B is all MoE: its per-side MoE weights are what P3 measured.
    s = sw.Setup(side="ffn")
    assert sw.decode_peak_gib(s, 32) == pytest.approx(54.03, abs=0.005)


def test_dense_largest_batch_per_side():
    one, _ = sw.b_max(sw.Setup(model="llama3_8b", side="both"))
    att, _ = sw.b_max(sw.Setup(model="llama3_8b", side="attention"))
    # Hand estimate in proposed_studies.md C8: about 231 vs 268 (only ~16% more).
    assert 200 < one < att < 300
