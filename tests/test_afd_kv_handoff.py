"""Project 1 (AFD), decision 16: the prefill GPU streams each layer's KV to the attention GPU.

AFD is three GPUs (prefill, attention, FFN). TTFT = prefill + the part of the layer-by-layer KV
stream that prefill does not hide + decode step 0. One GPU has no handoff.

The end-to-end test runs the simulator three times (about 16 s each):

RAPID_AFD_SLOW=1 .venv/bin/python -m pytest tests/test_afd_kv_handoff.py
"""

import os
import random

import pytest

import afd_sweep as sw
from inference_timing import kv_handoff_exposed, prefill_kv_segments, streamed_kv_handoff


def _uniform(e, tau, L, h, nbytes):
    return prefill_kv_segments({"embedding": e, "layers": [tau] * L, "head": h}, nbytes)


@pytest.mark.parametrize("seed", range(20))
def test_identical_layers_follow_the_closed_form(seed):
    # Last message lands at e + tau + (L - 1) * max(tau, K) + K, K = latency + bytes / bw.
    rng = random.Random(seed)
    e, tau, h = rng.uniform(0, 1e-3), rng.uniform(1e-3, 0.1), rng.uniform(0, 0.3)
    L, nbytes, lat, bw = rng.randint(1, 96), rng.uniform(1e6, 1e9), rng.uniform(0, 1e-4), rng.uniform(1e8, 1e11)
    K = lat + nbytes / bw
    end, landed = streamed_kv_handoff(_uniform(e, tau, L, h, nbytes), lat, bw)
    assert end == pytest.approx(e + L * tau + h, rel=1e-12)
    assert landed == pytest.approx(max(end, e + tau + (L - 1) * max(tau, K) + K), rel=1e-12)


def test_a_fast_link_shows_only_the_last_layer_and_the_head_hides_it():
    # tau = 50 ms, K = 2 ms: each layer's KV lands before the next layer is done.
    seg = _uniform(0.0, 0.05, 48, 0.0, 2e6)
    assert kv_handoff_exposed({"embedding": 0.0, "layers": [0.05] * 48, "head": 0.0}, 2e6, 0.0, 1e9) == \
        pytest.approx(0.002, rel=1e-12)
    assert kv_handoff_exposed({"embedding": 0.0, "layers": [0.05] * 48, "head": 0.003}, 2e6, 0.0, 1e9) == 0.0
    assert streamed_kv_handoff(seg, 0.0, 1e9)[1] == pytest.approx(48 * 0.05 + 0.002, rel=1e-12)


def test_a_slow_link_sets_the_pace_and_still_beats_sending_after_prefill():
    # K = 0.2 s > tau = 0.05 s: lands at tau + L x K; sending after prefill would land at L x tau + L x K.
    split = {"embedding": 0.0, "layers": [0.05] * 48, "head": 0.0}
    exposed = kv_handoff_exposed(split, 2e8, 0.0, 1e9)
    assert exposed == pytest.approx(0.05 + 48 * 0.2 - 48 * 0.05, rel=1e-12)
    assert exposed < 48 * 0.2


def test_no_kv_means_no_handoff():
    assert kv_handoff_exposed({"embedding": 1.0, "layers": [0.05] * 4, "head": 0.1}, 0.0, 5e-6, 1e9) == 0.0


SPLIT_LINES = """
[prefill] split: embedding_s=4.300000000e-04 layers=48 layer_first_s=4.871900000e-02 layer_last_s=4.871900000e-02 layers_sum_s=2.338512000e+00 head_s=1.817000000e-01
[afd] kv handoff: streamed per layer, layers=48 bytes_per_layer=134217728 per_layer_s=1.347177280e-03 exposed_s=0.000000000e+00
"""


def test_parse_the_prefill_split_and_the_handoff_lines():
    p = sw.parse_run_output(SPLIT_LINES)
    assert p["prefill_split"] == {"embedding": 4.3e-4, "layers": [0.048719] * 48, "head": 0.1817}
    assert p["kv_handoff_exposed_s"] == 0.0
    assert p["afd"] == {}  # the handoff line is not a per-step [afd] line


def test_parse_refuses_layers_that_differ():
    with pytest.raises(NotImplementedError):
        sw.parse_run_output(SPLIT_LINES.replace("layer_last_s=4.871900000e-02", "layer_last_s=5.0e-02"))


@pytest.mark.skipif(not os.environ.get("RAPID_AFD_SLOW"), reason="set RAPID_AFD_SLOW=1 (three ~16 s runs)")
def test_simulator_ttft_adds_the_exposed_handoff_only_for_afd():
    runs = {(s.side, s.link_bw_GBps): r for s, _, r in sw.full_runs(
        [(sw.Setup(side="overlap"), 32), (sw.Setup(side="overlap", link_bw_GBps=1.0), 32), (sw.Setup(side="both"), 32)],
        workers=3)}
    fast, slow, single = runs[("overlap", 100.0)], runs[("overlap", 1.0)], runs[("both", 100.0)]
    split = slow["prefill_split"]
    # The split is the prefill: embedding + layers + head.
    assert split["embedding"] + sum(split["layers"]) + split["head"] == pytest.approx(slow["prefill_s"], abs=1e-4)
    # 100 GB/s: prefill hides the stream; 1 GB/s: the closed form; one GPU: no handoff line at all.
    assert fast["kv_handoff_exposed_s"] == 0.0
    nbytes = 32 * 2048 * 2 * 4 * 128 * 2  # one layer's KV for the batch
    assert slow["kv_handoff_exposed_s"] == pytest.approx(kv_handoff_exposed(split, nbytes, 5e-6, 1e9), rel=1e-6)
    assert "kv_handoff_exposed_s" not in single
    assert slow["total_s"] == pytest.approx(slow["prefill_s"] + slow["kv_handoff_exposed_s"] + slow["decode_s"], abs=2e-4)
    for r in (fast, slow):
        row = sw.r1_row(sw.Setup(side="overlap"), 32, r)  # checks TTFT against run_perf's own
        assert row["ttft_s"] == pytest.approx(r["prefill_s"] + r["kv_handoff_exposed_s"] + r["steps"][0]["time_s"], abs=1e-3)
