"""Project 1 (AFD), the gain-end study: where the gain ends as transfer time or prompt length grows (afd_compose.py)."""

import math

import pytest

import afd_compose as ac
import afd_sweep as sw

STOCK = sw.Setup()
REAL = sw.Setup(switches=sw.realism(True))


@pytest.mark.parametrize("base", [STOCK, REAL], ids=["stock", "realism"])
def test_terms_do_not_depend_on_the_afd_link(base):
    """What afd() now reads on the default link is the same on any link (except tc and the composed layer)."""
    other = base.with_(link_bw_GBps=7.0, link_latency_us=300.0)
    for side in ("attention", "ffn"):
        a = ac.terms(base.with_(side=side), 365, "first")
        b = ac.terms(other.with_(side=side), 365, "first")
        for key in ("tA", "tF", "router", "experts", "ln2", "dispatch", "combine", "head", "layers"):
            assert a[key] == b[key], (side, key)


@pytest.mark.parametrize("overlap", [False, True])
def test_afd_on_a_slow_link_matches_the_simulator(overlap):
    """The link-neutral term lookup still reproduces the simulator on a link far from the default."""
    s = REAL.with_(link_bw_GBps=7.0, link_latency_us=300.0)
    side = "overlap" if overlap else "no_overlap"
    p = ac.afd(s, 1, 1, 64, overlap=overlap)
    assert p.first_s == pytest.approx(ac.terms(s.with_(side=side), 64, "first")["step_s"], rel=1e-12)


def test_at_tc_sets_the_transfer_by_latency_alone():
    p = ac.afd(REAL, 1, 1, 64)
    q = ac.afd(ac.at_tc(REAL, p.parts["tc_us"] * 1e-6), 1, 1, 64)
    assert q.parts["tc_us"] == pytest.approx(p.parts["tc_us"], rel=1e-9)
    assert q.first_s == pytest.approx(p.first_s, rel=1e-9)


def test_c9_units_match_c7_units_on_the_default_link():
    for ov in (False, True):
        a = ac._decode_units(REAL, 6, ov)
        b = ac._gain_end_units(REAL, 6, ov, allow_afd=True)
        assert [(n, s, u) for n, s, u, _ in a] == [(n, s, u) for n, s, u, _ in b]
        for (_, _, _, p), (_, _, _, q) in zip(a, b):
            assert q.avg_s == pytest.approx(p.avg_s, rel=1e-12)
    assert not any(n.startswith("afd") for n, *_ in ac._gain_end_units(REAL, 6, True, allow_afd=False))


def test_tc_end_is_where_the_decode_gain_reaches_one():
    end = ac.tc_end(REAL, True)
    assert 0.0 < end < math.inf
    assert ac.pair_gain(ac.at_tc(REAL, end), True)[2] == pytest.approx(1.0, abs=1e-6)
    assert ac.pair_gain(ac.at_tc(REAL, 0.9 * end), True)[2] > 1.0
    assert ac.pair_gain(ac.at_tc(REAL, 1.1 * end), True)[2] < 1.0


def test_link_at_tc_inverts_the_transfer():
    hs = 2048 * 2.0
    tc = 100e-6
    out = ac.link_at_tc(tc, 365, hs)
    assert out["latency_end_us_at_25GBps"] * 1e-6 + 365 * hs / 25e9 == pytest.approx(tc)
    assert 1e-6 + 365 * hs / (out["bw_end_GBps_at_1us"] * 1e9) == pytest.approx(tc)
    assert ac.link_at_tc(0.0, 365, hs)["bw_end_GBps_at_1us"] == ""


def test_prompt_end_interpolates_after_the_peak():
    s = [1024, 2048, 4096, 8192]
    assert ac.prompt_end(s, [1.2, 1.5, 1.1, 0.9])["prompt_end"] == pytest.approx(2 ** (12 + 0.5))
    assert ac.prompt_end(s, [1.2, 1.5, 1.1, 0.9])["peak_prompt"] == 2048
    assert ac.prompt_end(s, [0.8, 0.9, 0.7, 0.6])["status"] == "never gains"
    assert ac.prompt_end(s, [1.2, 1.5, 1.4, 1.3])["status"] == "still gains at the sweep limit"
    # A dip below 1 before the peak is not the end.
    assert ac.prompt_end(s, [0.9, 1.5, 1.2, 1.1])["status"] == "still gains at the sweep limit"
    assert ac.prompt_end(s, [1.1, None, 1.2, 0.8])["prompt_end"] == pytest.approx(2 ** (12 + 0.5))


@pytest.mark.parametrize("prompt", [1024, 32768])
@pytest.mark.parametrize("overlap", [False, True])
def test_three_pools_over_pd_decode_capacity_is_the_pair_gain(prompt, overlap):
    """The 8-GPU slide figure's ratio (3A+3F over 6 decode GPUs) is the gain-end study's decode-pool gain."""
    s = REAL.with_(prompt=prompt, output=128, link_bw_GBps=25.0, link_latency_us=20.0)
    pools = ac._named_pool(s, prompt, 128, "2P+3A+3F", overlap, 8, 1.0)
    pd_ = ac._named_pool(s, prompt, 128, "2P+6D", False, 8, 1.0)
    assert pools["decode_req_s"] / pd_["decode_req_s"] == pytest.approx(ac.pair_gain(s, overlap)[2], rel=1e-12)


def test_tpot_sweep_uses_one_batch_for_every_architecture(tmp_path):
    import pandas as pd

    f = pd.read_csv(ac.study_gain_end_tpot(tmp_path))
    assert set(f.architecture) == {"Unified", "P/D", "Three pools"}
    for _, g in f.groupby(["realism", "prompt", "output", "bw_GBps", "latency_us"]):
        assert g.batch_per_worker.nunique() == 1 and (g.batch_total == g.batch_per_worker).all()
        uni, pd_ = g[g.architecture == "Unified"].tpot_ms.iloc[0], g[g.architecture == "P/D"].tpot_ms.iloc[0]
        assert uni == pd_
        pools = g[g.architecture == "Three pools"].set_index("overlap").tpot_ms
        assert pools[1] <= pools[0]  # overlap is never slower than no overlap
    # Only the AFD pair depends on the link.
    one = f[(f.realism == 1) & (f.prompt == 1024) & (f.output == 128) & (f.architecture == "P/D")]
    assert one.tpot_ms.nunique() == 1


def test_prefill_candidates_cover_the_prompt_sweep():
    assert set(ac.GAIN_END_PREFILL_CANDIDATES) == set(ac.SYSTEM_PROMPTS)
    for cands in ac.GAIN_END_PREFILL_CANDIDATES.values():
        assert list(cands) == sorted(cands) and cands[0] >= 1


def test_link_ends_on_a_known_boundary():
    # The gain holds while latency + 1000 / bw < 100 (us, GB/s).
    def f(bw, lat):
        return 100.0 - (lat + 1000.0 / bw)

    out = ac._link_ends(f, free=1.0)
    assert out["latency_end_us_at_25GBps"] == pytest.approx(60.0, rel=1e-6)
    assert out["latency_end_us_at_400GBps"] == pytest.approx(97.5, rel=1e-6)
    assert out["bw_end_GBps_at_1us"] == pytest.approx(1000.0 / 99.0, rel=1e-6)
    assert out["bw_end_GBps_at_20us"] == pytest.approx(1000.0 / 80.0, rel=1e-6)
    assert ac._link_ends(f, free=-1.0)["status"] == "never gains"
