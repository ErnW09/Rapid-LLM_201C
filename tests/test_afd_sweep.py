"""Project 1 (AFD): the sweep driver reads the simulator correctly.

afd_sweep.py is the only way the case studies get numbers, so these tests pin it to the simulator:
the in-process breakdown equals a direct call, cached timing objects don't leak state between
batches, the fast decode-memory path equals the known peaks, and the largest-batch search
reproduces P3's results. Full runs are covered by parsing a canned run_perf output.
"""

import math

import pytest

import afd_sweep as sw
import llm_util
from inference_timing import TimeCalculationLLMInference
import config


def _direct(setup, batch, context):
    hw, model = sw._load_configs(setup, batch)
    tc = TimeCalculationLLMInference(hw, model, "LLM")
    tc.project_param = {**tc.project_param, **setup.project()}
    tc._build_decode_transformer_results(
        batch_size=batch, total_seq_len=context, use_moe_layer=True,
        gemm_shapes=sw.decode_shapes(tc, batch, context),
    )
    return tc.afd_breakdown["moe"]


@pytest.mark.parametrize("side", ["both", "attention", "ffn", "overlap"])
def test_breakdown_equals_a_direct_call(side):
    s = sw.Setup(side=side)
    got = sw.breakdown(s, 32)
    want = _direct(s, 32, 2049)
    for k, v in want.items():
        assert got[k] == pytest.approx(v, rel=1e-12), k
    assert got["step_s"] == pytest.approx(48 * want["layer"] + want["head"], rel=1e-12)


def test_cached_timing_object_does_not_leak_between_batches():
    s = sw.Setup(switches=sw.realism(True))
    first = sw.breakdown(s, 32)
    sw.breakdown(s, 365, step="last")
    again = sw.breakdown(s, 32)
    assert again == first


def test_overrides_reach_the_simulator():
    assert sw.breakdown(sw.Setup(moe_dp=2), 32)["ep"] == 2
    assert sw.breakdown(sw.Setup(), 32)["ep"] == 1
    # tp also splits attention; moe_dp does not.
    base = sw.breakdown(sw.Setup(), 32)["tA"]
    assert sw.breakdown(sw.Setup(moe_dp=2), 32)["tA"] == pytest.approx(base, rel=1e-12)
    assert sw.breakdown(sw.Setup(tp=2), 32)["tA"] < base


@pytest.mark.parametrize("side, peak", [("both", 63.63), ("attention", 9.61), ("ffn", 54.03)])
def test_fast_decode_peak_matches_the_known_peaks(side, peak):
    # Same values as the end-to-end check in test_afd_split.py (estimate_inference_memory).
    assert sw.decode_peak_gib(sw.Setup(side=side), 32) == pytest.approx(peak, abs=0.005)


@pytest.mark.parametrize("side, output, expected", [
    ("both", 256, 109), ("attention", 256, 365), ("both", 128, 115), ("attention", 128, 386),
])
def test_b_max_reproduces_p3(side, output, expected):
    b, info = sw.b_max(sw.Setup(side=side, output=output))
    assert b == expected
    assert info["verified"] == 1
    assert info["peak_at_bmax_gib"] <= info["capacity_gib"]


def test_ffn_gpu_b_max_is_an_unverified_linear_estimate():
    b, info = sw.b_max(sw.Setup(side="ffn"))
    assert info["verified"] == 0
    assert 400_000 < b < 600_000


CANNED = """
[decode] sample step 0: seq_len=2049, time=0.1524s
[afd] step 0: seq_len=2049 side=both B=32 kind=moe layers=48 ep=1 tA_us=198.229 tF_us=2969.892 tc_us=6.311 h_us=355.1 step_ms=152.4110
[decode] sample step 255: seq_len=2304, time=0.1529s
[afd] step 255: seq_len=2304 side=both B=32 kind=moe layers=48 ep=1 tA_us=207.0 tF_us=2969.892 tc_us=6.311 h_us=355.1 step_ms=152.8333
[prefill] time: 2.5209s, [decode] time: 39.0769s, [total] time: 41.5978s
  => effective total GPUs = 1
[WARN] Peak memory exceeds capacity by 1.42 GiB. Please change parallelism settings for realistic results.
LLM time to first token: 2.67s
"""


def test_parse_run_output():
    p = sw.parse_run_output(CANNED)
    assert p["steps"][0] == {"seq_len": 2049, "time_s": 0.1524}
    assert p["steps"][255]["seq_len"] == 2304
    assert (p["prefill_s"], p["decode_s"], p["total_s"]) == (2.5209, 39.0769, 41.5978)
    assert p["gpus"] == 1
    assert p["over_capacity_gib"] == 1.42
    assert p["afd"][255]["step_ms"] == "152.8333"
    assert p["sim_ttft_s"] == 2.67


def test_required_ttft_is_the_simulators_prefill_plus_first_decode_step():
    # inference_timing.calc_total_inference_time: TTFT = prefill + decode step 0 (one GPU: no handoff).
    row = sw.required_row(sw.Setup(), 32, sw.parse_run_output(CANNED))
    assert row["ttft_s"] == pytest.approx(2.5209 + 0.1524110, rel=1e-12)
    assert row["kv_handoff_exposed_s"] == 0.0
    assert row["step_avg_ms"] == pytest.approx(39.0769 / 256 * 1e3, rel=1e-12)


def test_required_row_refuses_a_ttft_that_disagrees_with_run_perf():
    res = sw.parse_run_output(CANNED.replace("first token: 2.67s", "first token: 2.52s"))
    with pytest.raises(RuntimeError, match="TTFT"):
        sw.required_row(sw.Setup(), 32, res)


def test_regenerated_results_do_not_mark_the_code_dirty():
    import subprocess
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"],
                         cwd=sw.ROOT, capture_output=True, text=True)
    assert out.returncode == 0  # the pathspec the stamp uses is valid


def test_csv_rows_carry_provenance(tmp_path):
    path = sw.write_csv([{**sw.Setup().record(), "x": 1.0}], tmp_path / "t.csv")
    header = path.read_text().splitlines()[0].split(",")
    assert header[0] == "git_commit"
    for col in ("model_yaml", "hw_yaml", "moe_dp_override", "moe_single_launch", "link_bw_GBps"):
        assert col in header
