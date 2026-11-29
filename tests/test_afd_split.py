"""Project 1 (AFD): decode timing split (afd_side), the P4 breakdown line and per-side memory.

Timing: inference_timing.py, _build_decode_transformer_results. See docs/current_state.md.
Breakdown (P4): TimeCalculationLLMInference.afd_breakdown and afd_breakdown_line.
Memory: memory_estimation.py, build_memory_data(afd_side=...). See docs/proposed_memory.md.

The end-to-end peak check runs the whole simulator (about 16 s per side) and is opt-in:
RAPID_AFD_SLOW=1 .venv/bin/python -m pytest tests/test_afd_split.py
"""

import copy
import math
import os
import re
from pathlib import Path

import pytest

import config
import llm_util
from inference_timing import TimeCalculationLLMInference
from memory_estimation import AFD_ATTENTION_KINDS, AFD_FFN_KINDS, MemoryEstimator, MemKind

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "configs" / "model-config" / "course_project"
MODEL_YAML = MODEL_DIR / "qwen3_30b_a3b_inf.yaml"
DENSE_YAML = MODEL_DIR / "Llama3.1-8B_inf.yaml"
HW_YAML = PROJECT_ROOT / "configs" / "hardware-config" / "course_project" / "a100_80GB_1gpu.yaml"

# Required evaluation point: B = 32, prompt 2048, output 256, 100 GB/s, 5 us.
B = 32
PROMPT = 2048
CONTEXT = 2304
LAYERS = 48
H = 2048
GIB = 2.0 ** 30


def _tc(model_yaml=MODEL_YAML, moe_dp=1, **project):
    hw = config.parse_config(str(HW_YAML), config_type="hardware")
    # Expert pool size (parallelism.inference.moe_dp), set in memory: the shared YAML is untouched.
    hw.sch_config.inference.moe_dp = moe_dp
    model = config.parse_config(str(model_yaml), config_type="LLM")
    config.validate_configs(hw, model)
    tc = TimeCalculationLLMInference(hw, model, "LLM")
    tc.project_param = {**tc.project_param, **project}
    return tc


def _decode_shapes(tc, context):
    return llm_util.process_decode_gemm_shapes(
        tc,
        batch_size=B,
        current_seq_len=context,
        d_model=tc.hidden_dim,
        num_heads=tc.num_heads,
        kv_heads=tc.kv_heads,
        intermediate_size=tc.moe_intermediate_size if tc.use_moe else tc.intermediate_size,
        vocab_size=tc.vocab_size,
        model_type=tc.model_type,
        query_tokens=1,
    )


def _step(side, **project):
    """Per-layer decode time and output-head time for one MoE layer at the first decode step."""
    tc = _tc(afd_side=side, **project)
    _, nb = tc._build_decode_transformer_results(
        batch_size=B,
        total_seq_len=PROMPT + 1,
        use_moe_layer=True,
        gemm_shapes=_decode_shapes(tc, PROMPT + 1),
    )
    return nb["transformer_time_f"], nb["linear_softmax_f"]


def _one_way_tc(bw_GBps=100, lat_us=5):
    return lat_us * 1e-6 + B * H * 2 / (bw_GBps * 1e9)


# ---------------------------------------------------------------- timing


def test_default_is_both():
    tc = _tc()
    tc.project_param = {k: v for k, v in tc.project_param.items() if k != "afd_side"}
    _, nb = tc._build_decode_transformer_results(
        batch_size=B, total_seq_len=PROMPT + 1, use_moe_layer=True,
        gemm_shapes=_decode_shapes(tc, PROMPT + 1),
    )
    assert (nb["transformer_time_f"], nb["linear_softmax_f"]) == _step("both")


def test_neutral_check_free_link_reproduces_both_exactly():
    # Kickoff slide 29: A and F with zero transfer must reproduce the original decode timing exactly.
    free = _step("no_overlap", afd_link_bw_GBps=math.inf, afd_link_latency_us=0)
    assert free == _step("both")


def test_attention_plus_ffn_equals_both():
    attn, _ = _step("attention")
    ffn, _ = _step("ffn")
    both, _ = _step("both")
    assert attn + ffn == pytest.approx(both, rel=1e-12)


def test_no_overlap_adds_two_one_way_transfers():
    both, head_both = _step("both")
    no_overlap, head = _step("no_overlap")
    # 2 x (5 us + 32 x 2048 x 2 B / 100 GB/s) per layer, about 12.6 us.
    assert no_overlap - both == pytest.approx(2 * _one_way_tc(), rel=1e-9)
    assert head == head_both


def test_overlap_is_the_slowest_of_three_stages():
    attn, _ = _step("attention")
    ffn, _ = _step("ffn")
    overlap, _ = _step("overlap")
    assert overlap == max(attn, ffn, _one_way_tc())


def test_overlap_becomes_link_bound_on_a_slow_link():
    # 0.01 GB/s: B x H x 2 B = 128 KiB takes about 13 ms, more than either side.
    attn, _ = _step("attention")
    ffn, _ = _step("ffn")
    overlap, _ = _step("overlap", afd_link_bw_GBps=0.01)
    slow_tc = _one_way_tc(bw_GBps=0.01)
    assert slow_tc > max(attn, ffn)
    assert overlap == pytest.approx(slow_tc, rel=1e-12)


def test_output_head_lives_on_the_attention_gpu():
    _, head_both = _step("both")
    _, head_attn = _step("attention")
    _, head_ffn = _step("ffn")
    assert head_both > 0
    assert head_attn == head_both
    assert head_ffn == 0.0


# ---------------------------------------------------------------- P4 breakdown


def _breakdown(side="both", moe_dp=1, **project):
    tc = _tc(moe_dp=moe_dp, afd_side=side, **project)
    tc._build_decode_transformer_results(
        batch_size=B, total_seq_len=PROMPT + 1, use_moe_layer=True,
        gemm_shapes=_decode_shapes(tc, PROMPT + 1),
    )
    return tc.afd_breakdown["moe"]


def test_breakdown_parts_add_up():
    d = _breakdown()
    assert d["tA"] == pytest.approx(d["qkv"] + d["attn"] + d["out_proj"] + d["ln1"], rel=1e-12)
    assert d["tF"] == pytest.approx(
        d["router"] + d["experts"] + d["dispatch"] + d["combine"] + d["ln2"], rel=1e-12
    )
    assert d["tc"] == d["tc_lat"] + d["tc_data"]
    assert d["tc"] == pytest.approx(_one_way_tc(), rel=1e-12)
    assert d["layer"] == pytest.approx(d["tA"] + d["tF"], rel=1e-12)
    assert d["head"] == d["h"] > 0
    # One GPU holds every expert, so nothing is dispatched.
    assert d["ep"] == 1
    assert d["dispatch"] == d["combine"] == 0.0


@pytest.mark.parametrize("side", ["attention", "ffn", "no_overlap", "overlap"])
def test_breakdown_terms_do_not_depend_on_the_side(side):
    both = _breakdown("both")
    other = _breakdown(side)
    for key, value in both.items():
        if key not in ("layer", "head"):
            assert other[key] == value, key
    # Only what the side's graph is built from changes.
    assert other["layer"] == {
        "attention": both["tA"],
        "ffn": both["tF"],
        "no_overlap": both["layer"] + 2 * both["tc"],
        "overlap": max(both["tA"], both["tF"], both["tc"]),
    }[side]
    assert other["head"] == (0.0 if side == "ffn" else both["h"])


def test_breakdown_splits_out_the_expert_pool_all_to_all():
    one = _breakdown("ffn")
    pool = _breakdown("ffn", moe_dp=2)
    assert pool["ep"] == 2
    assert pool["dispatch"] > 0 and pool["combine"] > 0
    # Half the experts per GPU, so the expert part gets cheaper. Attention doesn't move.
    assert pool["experts"] < one["experts"]
    assert pool["tA"] == one["tA"]


def test_no_breakdown_line_outside_project_1():
    tc = _tc()
    tc._build_decode_transformer_results(
        batch_size=B, total_seq_len=PROMPT + 1, use_moe_layer=True,
        gemm_shapes=_decode_shapes(tc, PROMPT + 1),
    )
    assert tc.afd_breakdown_line(0) is not None
    tc.project_param = {}
    assert tc.afd_breakdown_line(0) is None


@pytest.mark.parametrize("side", ["both", "attention", "ffn", "no_overlap", "overlap"])
def test_breakdown_rebuilds_each_sampled_step(side, monkeypatch, capsys):
    # Decode only (no prefill), so this runs in well under a second.
    recorded = []
    original = TimeCalculationLLMInference.afd_breakdown_line

    def record(self, step_id):
        recorded.append(copy.deepcopy(self.afd_breakdown))
        return original(self, step_id)

    monkeypatch.setattr(TimeCalculationLLMInference, "afd_breakdown_line", record)
    hw = config.parse_config(str(HW_YAML), config_type="hardware")
    model = config.parse_config(str(MODEL_YAML), config_type="LLM")
    model.model_config.global_batch_size = B
    model.project_param["afd_side"] = side
    config.validate_configs(hw, model)
    _, _, samples = TimeCalculationLLMInference(hw, model, "LLM").calc_decode_time()

    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[afd] step ")]
    assert len(samples) == len(recorded) == len(lines) >= 2
    for sample, terms, line in zip(samples, recorded, lines):
        moe = terms["moe"]
        # L x per-layer time + output head is exactly the simulator's sampled step.
        assert LAYERS * moe["layer"] + moe["head"] == pytest.approx(sample.execution_time, rel=1e-12)
        fields = dict(re.findall(r"(\w+)=([\w.]+)", line))
        assert line.startswith(f"[afd] step {sample.step_id}: ")
        assert fields["side"] == side
        assert int(fields["seq_len"]) == sample.current_seq_len
        assert (int(fields["B"]), fields["kind"], int(fields["layers"]), int(fields["ep"])) == (B, "moe", LAYERS, 1)
        assert float(fields["step_ms"]) == pytest.approx(sample.execution_time * 1e3, abs=1e-4)
        assert float(fields["tc_us"]) == pytest.approx(_one_way_tc() * 1e6, abs=1e-3)


# ---------------------------------------------------------------- memory


def _decode_memory(side, model_yaml=MODEL_YAML):
    tc = _tc(model_yaml)
    return MemoryEstimator(tc).build_memory_data(
        mode="inference",
        batch_size=B,
        seq_len=1,
        gemm_shapes=_decode_shapes(tc, CONTEXT),
        kv_cache_tokens=CONTEXT,
        afd_side=side,
    )


def _static(d):
    return {
        "weights": d["weight_mem_per_layer_moe"] * LAYERS,
        "kv": d["kv_cache_bytes_per_layer"] * LAYERS,
        "embed_head": sum(d["extra_static_bytes_per_device"].values()),
    }


@pytest.mark.parametrize("side", ["both", "no_overlap", "overlap"])
def test_memory_unchanged_unless_split(side):
    base = _decode_memory(None)
    other = _decode_memory(side)
    assert _static(other) == _static(base)
    for key in ("persistent_bytes_by_kind_moe", "transient_bytes_by_kind_moe",
                "persistent_bytes_by_kind_dense", "transient_bytes_by_kind_dense"):
        assert other[key] == base[key]


def test_sides_partition_the_single_gpu_static_memory():
    one = _static(_decode_memory("both"))
    attn = _static(_decode_memory("attention"))
    ffn = _static(_decode_memory("ffn"))
    for key in one:
        assert attn[key] + ffn[key] == pytest.approx(one[key], rel=1e-12)
    # Embedding, output head and KV cache are all on the attention side.
    assert ffn["kv"] == 0.0
    assert ffn["embed_head"] == 0.0
    assert attn["kv"] == one["kv"]
    assert attn["embed_head"] == one["embed_head"]


def test_side_static_memory_matches_hand_values():
    attn = _static(_decode_memory("attention"))
    ffn = _static(_decode_memory("ffn"))
    # Attention: Q (2048 x 4096), K and V (2048 x 512 each), O (4096 x 2048), bf16.
    assert attn["weights"] == LAYERS * (2048 * 4096 + 2 * 2048 * 512 + 4096 * 2048) * 2
    # Embedding + untied output head: 2 x 151,936 x 2048, bf16.
    assert attn["embed_head"] == 2 * 151936 * 2048 * 2
    # KV: 48 layers x (K, V) x 4 heads x 128 x 2 B = 96 KiB per token, x 32 x 2304 tokens.
    assert attn["kv"] == LAYERS * 2 * 4 * 128 * 2 * B * CONTEXT
    assert attn["kv"] / GIB == pytest.approx(6.75)
    # FFN: 128 experts x 3 x 2048 x 768 plus the 2048 x 128 router, bf16.
    assert ffn["weights"] == LAYERS * (128 * 3 * 2048 * 768 + 2048 * 128) * 2
    assert ffn["weights"] / GIB == pytest.approx(54.0234375)


def test_side_activations_are_split_by_kind():
    one = _decode_memory("both")
    attn = _decode_memory("attention")
    ffn = _decode_memory("ffn")
    for key in ("transient_bytes_by_kind_moe", "transient_bytes_by_kind_dense"):
        for kind, value in one[key].items():
            if kind in AFD_FFN_KINDS:
                assert attn[key][kind] == 0.0 and ffn[key][kind] == value
            elif kind in AFD_ATTENTION_KINDS:
                assert ffn[key][kind] == 0.0 and attn[key][kind] == value
    # Sanity: the split is not vacuous at this point.
    assert one["transient_bytes_by_kind_moe"][MemKind.MLP] > 0
    assert one["transient_bytes_by_kind_moe"][MemKind.SOFTMAX] > 0


def test_dense_layers_are_split_too():
    # C8 added the dense-layer split; its checks are in tests/test_afd_dense_split.py.
    d = _decode_memory("attention", model_yaml=DENSE_YAML)
    assert d["weight_mem_per_layer_dense"] > 0


# ---------------------------------------------------------------- end to end (opt-in)


@pytest.mark.skipif(not os.environ.get("RAPID_AFD_SLOW"), reason="set RAPID_AFD_SLOW=1 (about 16 s per side)")
@pytest.mark.parametrize(
    "side, decode_peak_gib",
    [("both", 63.63), ("attention", 9.61), ("ffn", 54.03)],
)
def test_decode_peak_per_side_at_the_required_point(tmp_path, side, decode_peak_gib):
    hw = config.parse_config(str(HW_YAML), config_type="hardware")
    model = config.parse_config(str(MODEL_YAML), config_type="LLM")
    model.model_config.global_batch_size = B
    model.project_param["afd_side"] = side
    config.validate_configs(hw, model)
    summary = llm_util.estimate_inference_memory(hw, model, mode="LLM", output_dir=str(tmp_path))
    assert summary["decode_peak_gb"] == pytest.approx(decode_peak_gib, abs=0.005)
    # Prefill runs on one GPU in every mode.
    assert summary["prefill_peak_gb"] == pytest.approx(81.42, abs=0.005)
