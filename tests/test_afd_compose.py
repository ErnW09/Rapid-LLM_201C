"""Project 1 (AFD): the composition script (afd_compose.py) agrees with the simulator where it must.

See docs/proposed_ffn_parallelism.md ("Tests") and decision 9 in docs/proposed_studies.md.
"""

import math

import numpy as np
import pytest

import afd_compose as ac
import afd_sweep as sw

STOCK = sw.Setup()
REAL = sw.Setup(switches=sw.realism(True))


@pytest.mark.parametrize("base", [STOCK, REAL], ids=["stock", "realism"])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("batch", [1, 32, 365])
def test_one_to_one_reproduces_the_simulator(base, overlap, batch):
    side = "overlap" if overlap else "no_overlap"
    p = ac.afd(base, 1, 1, batch, overlap=overlap)
    assert p.first_s == pytest.approx(ac.terms(base.with_(side=side), batch, "first")["step_s"], rel=1e-12)
    assert p.last_s == pytest.approx(ac.terms(base.with_(side=side), batch, "last")["step_s"], rel=1e-12)


@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("overlap", [False, True])
def test_two_hops_at_m1_reproduce_the_simulator_for_every_n(n, overlap):
    side = "overlap" if overlap else "no_overlap"
    p = ac.afd(REAL, 1, n, 32, transfer="twohop", overlap=overlap)
    sim = ac.terms(REAL.with_(side=side, moe_dp=n), 32, "first")["step_s"]
    assert p.first_s == pytest.approx(sim, rel=1e-12)


def test_fan_out_factor():
    assert ac.fan_out(1) == 1.0
    for n in (2, 4, 8, 16):
        assert 1.0 < ac.fan_out(n) <= min(n, 8)
    assert ac.fan_out(8) == pytest.approx(5.34, abs=0.005)
    # Monte Carlo: distinct GPUs per token with top-8 of 128 experts, 16 per GPU.
    rng = np.random.default_rng(0)
    experts = np.argsort(rng.random((20000, 128)), axis=1)[:, :8]
    distinct = np.array([len(set(row // 16)) for row in experts])
    assert distinct.mean() == pytest.approx(ac.fan_out(8), abs=4 * distinct.std() / np.sqrt(len(distinct)))


def test_n1_transfer_is_c4():
    # m attention GPUs into one FFN GPU: the FFN port carries all m streams.
    for m in (1, 2, 4):
        p = ac.afd(STOCK, m, 1, 32)
        assert p.parts["tc_us"] == pytest.approx((5e-6 + m * 32 * 2048 * 2 / 100e9) * 1e6, rel=1e-12)


def test_fan_out_ffn_side_has_no_pool_all_to_all_and_moves_the_router():
    p = ac.afd(REAL, 1, 8, 32)
    F = ac.terms(REAL.with_(side="ffn", moe_dp=8), 32, "first")
    A = ac.terms(REAL.with_(side="attention"), 32, "first")
    assert p.parts["tF_us"] == pytest.approx((F["experts"] + F["ln2"]) * 1e6, rel=1e-12)
    assert p.parts["tA_us"] == pytest.approx((A["tA"] + F["router"]) * 1e6, rel=1e-12)


def test_tp2_correction_swaps_all_to_alls_for_one_reduction():
    d = ac.terms(STOCK.with_(hw="a100_tp2"), 488, "first")
    asis = ac.tp2(STOCK, 488, corrected=False).first_s
    corr = ac.tp2(STOCK, 488, corrected=True).first_s
    assert asis == pytest.approx(d["step_s"], rel=1e-12)
    assert asis - corr == pytest.approx(48 * (d["dispatch"] + d["combine"] - d["comm_output_proj"]), rel=1e-9)
    assert corr < asis


def test_pp2_matches_the_full_run():
    # Full run_perf with pp = 2 at B = 32: 0.1524 s per step (first sample).
    assert ac.pp2(STOCK, 32).first_s == pytest.approx(0.1524, abs=5e-5)


def test_straggler():
    assert ac.straggler(32, 1) == 1.0
    assert ac.straggler(365, 8) == 1.0  # every expert active
    s8 = ac.straggler(8, 8)
    assert 1.2 < s8 < 1.7
    assert ac.straggler(32, 8) < s8
    assert ac.straggler(8, 8) == s8  # seeded


def test_one_micro_batch_is_no_overlap():
    for base in (STOCK, REAL):
        a = ac.afd_microbatched(base, 1, 64, 1)
        b = ac.afd(base, 1, 1, 64, overlap=False)
        assert a.first_s == pytest.approx(b.first_s, rel=1e-12)


def test_micro_batches_never_beat_the_overlap_bound():
    for micro in (2, 4):
        p = ac.afd_microbatched(REAL, 1, 64, micro)
        assert p.first_s >= ac.afd(REAL, 1, 1, 64, overlap=True).first_s


def test_kv_handoff_bytes_per_token():
    # 48 layers x (K, V) x 4 KV heads x 128 x 2 B = 96 KiB.
    assert ac.kv_bytes_per_token(STOCK) == 48 * 2 * 4 * 128 * 2


def test_dp_ep_runs_attention_on_half_the_sequences():
    p = ac.dp_ep(REAL, 64)
    A32 = ac.terms(REAL.with_(side="attention"), 32, "first")
    F = ac.terms(REAL.with_(side="ffn", moe_dp=2), 64, "first")
    assert p.parts["tA_us"] == pytest.approx((A32["tA"] + F["router"]) * 1e6, rel=1e-12)
    assert p.gpus == 2 and p.batch_total == 64


# ---------------------------------------------------------------------------- C7 TTFT (decision 14)

def _point(first_s, last_s, batch=100):
    return ac.Point("single", "test", 1, batch, first_s, last_s, {})


def test_pool_ttft_waits_for_the_prefill_the_kv_of_the_batch_and_one_average_step():
    p = _point(0.050, 0.070)
    link = (25e9, 20e-6)
    prompt, p_batch, t_prefill = 1024, 48, 1.5
    r = ac.pool_system(REAL, prompt, 32, 2, ("single", 1, 6, p), p_batch, t_prefill, link)
    h = 20e-6 + prompt * ac.kv_bytes_per_token(REAL) / 25e9
    assert r["kv_handoff_s"] == pytest.approx(h, rel=1e-12)
    # Request i of the prefill batch gets its KV i * h after the prefill; the mean is (B_P + 1) / 2 * h.
    assert r["kv_wait_s"] == pytest.approx(np.mean([i * h for i in range(1, p_batch + 1)]), rel=1e-12)
    assert r["ttft_s"] == pytest.approx(t_prefill + r["kv_wait_s"] + p.avg_s, rel=1e-12)
    assert r["ttft_max_s"] == pytest.approx(t_prefill + p_batch * h + p.avg_s, rel=1e-12)
    assert r["first_step_ms"] == pytest.approx(60.0, rel=1e-12)


def test_unified_ttft_waits_for_the_whole_static_batch_then_decode_step_0():
    base = REAL.with_(prompt=1024, output=32)
    lim = ac.design_bmax(base)["single"]
    p_batch, t_prefill = 48, 1.5
    r = ac.unified_system(base, 1024, 32, "single", p_batch, t_prefill)
    step0 = ac.single_gpu(base, lim).first_s
    assert r["ttft_s"] == pytest.approx(math.ceil(lim / p_batch) * t_prefill + step0, rel=1e-12)
    assert r["ttft_max_s"] == r["ttft_s"]
    assert r["kv_wait_s"] == 0.0


def test_pool_and_unified_ttft_agree_when_they_should():
    # One prefill chunk, a free link, and a step that doesn't grow with context: same TTFT.
    pool = ac.pool_ttft(1.5, 48, 0.0, 0.06)
    unified = ac.unified_ttft(1.5, 0.06)
    assert pool["ttft_s"] == unified["ttft_s"] == pool["ttft_max_s"]
