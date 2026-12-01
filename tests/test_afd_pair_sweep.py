"""Project 1 (AFD), C10: the 1A + 1F pair sweep agrees with the required evaluation (R1)."""

from pathlib import Path

import pandas as pd
import pytest

import afd_compose as ac
import afd_sweep as sw

R1 = Path(sw.RESULTS) / "r" / "r1_runs.csv"
C10 = Path(sw.RESULTS) / "c10" / "pair.csv"


def test_batch_grid_ends_at_the_attention_gpu_limit():
    base = sw.Setup(prompt=2048, output=256)
    batches, lim = ac.c10_batches(base)
    assert batches[-1] == lim == 365 and batches == sorted(batches) and 32 in batches
    assert 109 in batches  # one GPU's largest batch, so its best throughput is on the grid


def test_chunked_prefill():
    assert ac.chunked_prefill(20, 24, 2.0, 1.7) == (1.7, 1, 20)  # one run
    assert ac.chunked_prefill(64, 24, 2.0, None) == (6.0, 3, 16)  # 24 + 24 + 16
    assert ac.chunked_prefill(48, 24, 2.0, None) == (4.0, 2, 24)


def test_kv_landed():
    # One run: the batch's KV crosses after the prefill, one request after another.
    assert ac.kv_landed(10, 1, 24, 2.0, 1.5, 0.1) == pytest.approx(1.5 + 1.0)
    # Chunks of 2 every 1 s, 0.1 s per request: the link keeps up, so the last chunk sets the time.
    assert ac.kv_landed(6, 3, 2, 1.0, 3.0, 0.1) == pytest.approx(3.0 + 0.2)
    # A slow link (1 s per request) falls behind the prefill: 1 + 6 x 1 s.
    assert ac.kv_landed(6, 3, 2, 1.0, 3.0, 1.0) == pytest.approx(7.0)


@pytest.mark.parametrize("output", [128, 256])
@pytest.mark.parametrize("overlap", [False, True])
def test_pair_terms_reproduce_r1(output, overlap):
    """TPOT (mean of first and last step) and TTFT (R1's prefill + first step) at the required point."""
    r1 = pd.read_csv(R1)
    r = r1[(r1.output == output) & (r1.afd_side == ("overlap" if overlap else "no_overlap"))].iloc[0]
    p = ac.afd(sw.Setup(output=output), 1, 1, 32, overlap=overlap)
    assert p.avg_s * 1e3 == pytest.approx(r.step_avg_ms, rel=2e-3)
    assert r.prefill_s + p.first_s == pytest.approx(r.ttft_s, rel=1e-6)


@pytest.mark.skipif(not C10.exists(), reason="run `python afd_compose.py c10` first")
def test_c10_csv_matches_r1_at_the_required_point():
    f = pd.read_csv(C10)
    r1 = pd.read_csv(R1)
    for output in (128, 256):
        for ov, side in ((0, "no_overlap"), (1, "overlap")):
            row = f[(f.realism == 0) & (f.prompt == 2048) & (f.output == output) & (f.batch == 32)
                    & (f.design == "AFD 1A+1F") & (f.overlap == ov) & (f.bw_GBps == 100) & (f.latency_us == 5)].iloc[0]
            r = r1[(r1.output == output) & (r1.afd_side == side)].iloc[0]
            assert row.ttft_s == pytest.approx(r.ttft_s, rel=1e-6)
            assert row.tpot_ms == pytest.approx(r.step_avg_ms, rel=2e-3)
            assert row.ttft_with_kv_handoff_s > row.ttft_s
