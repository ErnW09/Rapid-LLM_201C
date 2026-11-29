"""Project 1 (AFD), F3: moe_active_experts with the experts spread over a pool of GPUs.

Each of n GPUs holds E / n experts and receives T * k / n routed tokens; on average it touches
(E / n) * (1 - (1 - k/E)^T) of its experts. See train_timing._moe_active_experts and
docs/proposed_ffn_parallelism.md (F3).
"""

import pytest

import afd_sweep as sw

E, K = 128, 8


def _tc(n, **switches):
    s = sw.Setup(moe_dp=n, switches={**sw.STOCK, **switches})
    return sw._timing(s)


@pytest.mark.parametrize("tokens", [1, 8, 32, 365, 2048])
def test_one_gpu_is_unchanged(tokens):
    # The pre-F3 formula, verbatim.
    routed = tokens * K
    active = max(1, min(E, routed, int(round(E * (1 - (1 - K / E) ** tokens)))))
    assert _tc(1)._moe_active_experts(tokens, E) == (active, -(-routed // active))


@pytest.mark.parametrize("n", [2, 4, 8, 16])
@pytest.mark.parametrize("tokens", [1, 8, 32, 365])
def test_pool_mean_adds_up_to_the_one_gpu_count(n, tokens):
    active, per_expert = _tc(n)._moe_active_experts(tokens, E // n)
    whole = E * (1 - (1 - K / E) ** tokens)
    # Each GPU's count is rounded, so n of them can differ from the whole by up to n / 2.
    assert abs(n * active - whole) <= n / 2 + 1e-9
    assert active <= E // n
    # Routed tokens per GPU, spread over its active experts.
    assert per_expert == -(-(-(-tokens * K // n)) // active)


def test_switch_off_is_unchanged_for_any_pool():
    for n in (1, 2, 8):
        off = sw.breakdown(sw.Setup(moe_dp=n), 32)
        assert off["ep"] == n
        # Off means the original path: every local expert priced.
        on = sw.breakdown(sw.Setup(moe_dp=n, switches={"moe_single_launch": False, "moe_active_experts": True}), 32)
        assert on["experts"] <= off["experts"]


def test_no_change_once_every_local_expert_is_busy():
    # 365 tokens touch all 128 experts (and all 64 per GPU at n = 2).
    s_off = sw.Setup(moe_dp=2, switches={"moe_single_launch": True, "moe_active_experts": False})
    s_on = sw.Setup(moe_dp=2, switches={"moe_single_launch": True, "moe_active_experts": True})
    assert sw.breakdown(s_on, 365)["experts"] == pytest.approx(sw.breakdown(s_off, 365)["experts"], rel=1e-12)


def test_small_batch_prices_only_the_touched_experts():
    # One token touches 8 experts in total, so on average 1 of the 16 per GPU at n = 8.
    active, per_expert = _tc(8)._moe_active_experts(1, 16)
    assert (active, per_expert) == (1, 1)


def test_realism_now_runs_with_an_expert_pool():
    d = sw.breakdown(sw.Setup(moe_dp=8, switches=sw.REALISM), 32)
    assert d["ep"] == 8 and d["experts"] > 0
