"""Project 1 (AFD): compose decode designs from the simulator's per-layer terms (P4).

Every design's decode step is built from ``afd_sweep.breakdown`` terms, with one set of
communication rules for all of them (decision 9 in docs/proposed_studies.md):

* AFD m:n, fan-out: each token's hidden state goes from its attention GPU straight to every FFN GPU
  that holds one of its k experts, once per GPU (d(n) copies), and the latency is paid once per
  direction. The router runs on the attention GPU when n > 1 (on the FFN GPU at n = 1).
* AFD m:n, two hops (pessimistic comparison): one transfer to a lead FFN GPU, then the simulator's
  in-pool all-to-all.
* TP2: dispatch is 0 (the tokens are already on both GPUs after the attention reduction) and the
  combine is one reduction of B x H over the TP group, priced exactly like the simulator prices the
  attention output reduction. The "as-is" variant keeps the simulator's in-pool all-to-alls.
* DP attention + EP (n GPUs): each GPU runs attention for B / n of the sequences; the FFN pool of n
  GPUs serves all B tokens; each GPU sends its tokens to the other GPUs holding their experts, once
  per GPU, latency once, on the pool's link. The "as-is" variant is the simulator's moe_dp, which
  copies attention and the whole KV cache onto every GPU.
* PP2: the simulator's per-layer time plus one B x H send per stage boundary (no decode
  micro-batching, which the simulator does not model).

Step times are per decode step (one token for every sequence). "avg" is the mean of the first and
last decode steps (the step time is linear in context). Throughput is tok/s per GPU.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import math
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

import afd_sweep as sw

E_DEFAULT, K_DEFAULT = 128, 8
GEMM_BAND_TOKENS_PER_EXPERT = 128  # see docs/proposed_ffn_parallelism.md (limitation)


# ---------------------------------------------------------------------------- routing statistics

def fan_out(n: int, num_experts: int = E_DEFAULT, top_k: int = K_DEFAULT) -> float:
    """Expected number of distinct GPUs a token's top-k experts live on, with E/n experts per GPU."""
    if n <= 1:
        return 1.0
    per = num_experts // n
    return n * (1.0 - comb(num_experts - per, top_k) / comb(num_experts, top_k))


@functools.lru_cache(maxsize=4096)
def straggler(tokens: int, n: int, num_experts: int = E_DEFAULT, top_k: int = K_DEFAULT, trials: int = 400) -> float:
    """E[max over GPUs] / mean of the active experts per GPU, uniform top-k routing (seeded Monte Carlo).

    The expert GEMMs are weight-read bound at decode batch sizes, so the busiest GPU is the one with
    the most active experts. Returns 1.0 for one GPU or once every expert is expected to be active.
    """
    if n <= 1 or tokens <= 0:
        return 1.0
    per = num_experts // n
    expected = per * (1.0 - (1.0 - top_k / num_experts) ** tokens)
    if expected >= per - 1e-3:
        return 1.0
    rng = np.random.default_rng(tokens * 1000 + n)
    ratios = []
    chunk = max(1, int(2_000_000 // max(1, tokens * num_experts)))
    done = 0
    while done < trials:
        t = min(chunk, trials - done)
        experts = np.argpartition(rng.random((t, tokens, num_experts)), top_k, axis=2)[:, :, :top_k]
        touched = np.zeros((t, num_experts), dtype=bool)
        np.put_along_axis(touched, experts.reshape(t, -1), True, axis=1)
        per_gpu = touched.reshape(t, n, per).sum(axis=2)
        ratios.extend(per_gpu.max(axis=1) / np.maximum(per_gpu.mean(axis=1), 1e-12))
        done += t
    return float(np.mean(ratios))


# ---------------------------------------------------------------------------- terms

@functools.lru_cache(maxsize=65536)
def terms(setup: sw.Setup, batch: int, step: str) -> Dict[str, float]:
    return sw.breakdown(setup, int(batch), step=step)


@functools.lru_cache(maxsize=1024)
def bmax(setup: sw.Setup) -> int:
    return sw.b_max(setup)[0]


def _hidden_bytes(setup: sw.Setup) -> float:
    tc = sw._timing(setup)
    return float(tc.hidden_dim) * float(tc.precision.activations)


def _link(setup: sw.Setup, axis: str) -> Tuple[float, float]:
    link = sw._timing(setup).links[axis]
    return float(link.bandwidth), float(link.latency)


@dataclass
class Point:
    """One composed decode configuration at one batch."""

    design: str
    variant: str
    gpus: int
    batch_total: int
    first_s: float
    last_s: float
    parts: Dict[str, float]

    @property
    def avg_s(self) -> float:
        return 0.5 * (self.first_s + self.last_s)

    def row(self) -> Dict[str, object]:
        avg = self.avg_s
        return {
            "design": self.design,
            "variant": self.variant,
            "gpus": self.gpus,
            "batch_total": self.batch_total,
            "step_first_ms": self.first_s * 1e3,
            "step_last_ms": self.last_s * 1e3,
            "step_avg_ms": avg * 1e3,
            "tok_per_s": self.batch_total / avg,
            "tok_per_s_per_gpu": self.batch_total / avg / self.gpus,
            **self.parts,
        }


# ---------------------------------------------------------------------------- designs

def single_gpu(base: sw.Setup, batch: int) -> Point:
    s = base.with_(side="both")
    f, l = terms(s, batch, "first"), terms(s, batch, "last")
    return Point("single", "simulator", 1, batch, f["step_s"], l["step_s"],
                 {"tA_us": f["tA"] * 1e6, "tF_us": f["tF"] * 1e6, "h_ms": f["head"] * 1e3})


def _afd_layer(base: sw.Setup, att_setup: sw.Setup, ffn_setup: sw.Setup, m: int, n: int, batch: int,
               step: str, transfer: str, overlap: bool, use_straggler: bool) -> Tuple[float, Dict[str, float]]:
    """Per-step time of an m:n AFD group at ``batch`` sequences per attention GPU."""
    A = terms(att_setup, batch, step)
    F = terms(ffn_setup, m * batch, step)
    L = A["layers"]
    hs = _hidden_bytes(base)
    bw = base.link_bw_GBps * 1e9
    alpha = base.link_latency_us * 1e-6
    router = F["router"]
    experts = F["experts"]
    factor = straggler(m * batch, n) if (use_straggler and n > 1) else 1.0
    experts *= factor
    if transfer == "fanout":
        moved = router if n > 1 else 0.0  # the sender must route before it sends
        tA = A["tA"] + moved
        tF = router - moved + experts + F["ln2"]
        d = fan_out(n)
        tc = alpha + max(batch * d / bw, m * batch * d / (n * bw)) * hs
    elif transfer == "twohop":
        tA = A["tA"]
        tF = router + experts + F["dispatch"] + F["combine"] + F["ln2"]
        tc = alpha + m * batch * hs / bw
    else:
        raise ValueError(transfer)
    layer = max(tA, tF, tc) if overlap else tA + tF + 2 * tc
    step_s = L * layer + A["head"]
    parts = {"tA_us": tA * 1e6, "tF_us": tF * 1e6, "tc_us": tc * 1e6, "h_ms": A["head"] * 1e3,
             "straggler": factor, "pooled_tokens": m * batch,
             "tokens_per_expert": m * batch * K_DEFAULT / E_DEFAULT,
             "gemm_band_flag": int(m * batch * K_DEFAULT / E_DEFAULT >= GEMM_BAND_TOKENS_PER_EXPERT)}
    return step_s, parts


def afd(base: sw.Setup, m: int, n: int, batch: int, *, transfer: str = "fanout", overlap: bool = True,
        use_straggler: bool = False, att_hw: Optional[str] = None, ffn_hw: Optional[str] = None) -> Point:
    """m attention GPUs (batch sequences each) feeding one FFN group of n GPUs (EP = n)."""
    att = base.with_(side="attention", hw=att_hw or base.hw)
    ffn = base.with_(side="ffn", hw=ffn_hw or base.hw, moe_dp=n if n > 1 else None)
    f, pf = _afd_layer(base, att, ffn, m, n, batch, "first", transfer, overlap, use_straggler)
    l, _ = _afd_layer(base, att, ffn, m, n, batch, "last", transfer, overlap, use_straggler)
    variant = f"{transfer}{'_overlap' if overlap else '_nooverlap'}{'_straggler' if use_straggler else ''}"
    return Point(f"afd_{m}:{n}", variant, m + n, m * batch, f, l, {"m": m, "n": n, **pf})


def tp2(base: sw.Setup, batch: int, *, corrected: bool = True) -> Point:
    s = base.with_(side="both", hw="a100_tp2")

    def one(step):
        d = terms(s, batch, step)
        layer = d["layer"]
        if corrected and (d["dispatch"] + d["combine"]) > 0:  # dense layers have nothing to correct
            # Tokens are already on both GPUs: no dispatch. Combine = one B x H reduction over the TP
            # group, priced like the attention output reduction of the same tensor.
            layer = layer - d["dispatch"] - d["combine"] + d.get("comm_output_proj", 0.0)
        return d["layers"] * layer + d["head"], d

    f, df = one("first")
    l, _ = one("last")
    return Point("tp2", "corrected" if corrected else "simulator", 2, batch, f, l,
                 {"tA_us": df["tA"] * 1e6, "tF_us": df["tF"] * 1e6, "dispatch_combine_us": (df["dispatch"] + df["combine"]) * 1e6,
                  "reduction_us": df.get("comm_output_proj", 0.0) * 1e6, "h_ms": df["head"] * 1e3})


def pp2(base: sw.Setup, batch: int) -> Point:
    s = base.with_(side="both", pp=2)
    bw, lat = _link(s, "pp")
    send = lat + batch * _hidden_bytes(base) / bw

    def one(step):
        d = terms(s, batch, step)
        return d["step_s"] + send

    return Point("pp2", "simulator", 2, batch, one("first"), one("last"), {"stage_send_us": send * 1e6})


def dp_ep(base: sw.Setup, batch_total: int, n: int = 2, *, composed: bool = True) -> Point:
    """DP attention + EP over n GPUs, ``batch_total`` sequences in all (batch_total / n per GPU)."""
    if not composed:
        s = base.with_(side="both", moe_dp=n)
        f, l = terms(s, batch_total, "first"), terms(s, batch_total, "last")
        return Point(f"dp_ep{n}", "simulator", n, batch_total, f["step_s"], l["step_s"], {})
    per = batch_total // n
    att = base.with_(side="attention")
    ffn = base.with_(side="ffn", moe_dp=n)
    hs = _hidden_bytes(base)
    bw, alpha = _link(ffn, "ep")
    # Each token goes to the other GPUs that hold one of its experts: d(n) * (n - 1) / n copies.
    remote = fan_out(n) * (n - 1) / n

    def one(step):
        A = terms(att, per, step)
        F = terms(ffn, batch_total, step)
        tA = A["tA"] + F["router"]
        tF = F["experts"] + F["ln2"]
        tc = alpha + per * remote * hs / bw
        return A["layers"] * (tA + tF + 2 * tc) + A["head"], (tA, tF, tc)

    f, (tA, tF, tc) = one("first")
    l, _ = one("last")
    return Point(f"dp_ep{n}", "composed", n, per * n, f, l, {"tA_us": tA * 1e6, "tF_us": tF * 1e6, "tc_us": tc * 1e6})


# ---------------------------------------------------------------------------- largest batch per design

def design_bmax(base: sw.Setup) -> Dict[str, int]:
    """Largest decode batch per design (sequences per unit), from the decode memory peak."""
    return {
        "single": bmax(base.with_(side="both")),
        "afd_attention_gpu": bmax(base.with_(side="attention")),
        "tp2": bmax(base.with_(side="both", hw="a100_tp2")),
        "pp2": bmax(base.with_(side="both", pp=2)),
        # Composed DP attention + EP2: each GPU holds attention, half the experts and the KV cache
        # of its own half of the sequences. The simulator's moe_dp=2 memory at batch b is exactly
        # that GPU's memory with b sequences, so the pair holds twice its largest b.
        "dp_ep2": 2 * bmax(base.with_(side="both", moe_dp=2)),
        "dp_ep2_simulator": bmax(base.with_(side="both", moe_dp=2)),
    }


# ---------------------------------------------------------------------------- studies

B_GRID = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def _grid(limit: int) -> List[int]:
    return sorted({b for b in B_GRID if b <= limit} | {limit})


def study_c1(out: Path = sw.RESULTS / "c1") -> Path:
    """C1: tok/s per GPU vs ms per token for every 2-GPU design (and one GPU), stock and realism."""
    rows = []
    for real in (False, True):
        base = sw.Setup(switches=sw.realism(real))
        lim = design_bmax(base)
        tag = {"realism": int(real)}
        for b in _grid(lim["single"]):
            rows.append({**tag, **single_gpu(base, b).row(), "b_max": lim["single"]})
        for b in _grid(lim["afd_attention_gpu"]):
            for ov in (False, True):
                rows.append({**tag, **afd(base, 1, 1, b, overlap=ov).row(), "b_max": lim["afd_attention_gpu"]})
            # Fairness check: AFD on the same 50 GiB/s, 5 us link as TP and EP.
            same_link = base.with_(link_bw_GBps=50 * 2 ** 30 / 1e9)
            p = afd(same_link, 1, 1, b, overlap=False)
            p.variant += "_ep_link"
            rows.append({**tag, **p.row(), "b_max": lim["afd_attention_gpu"]})
        for b in _grid(lim["tp2"]):
            for corr in (True, False):
                rows.append({**tag, **tp2(base, b, corrected=corr).row(), "b_max": lim["tp2"]})
        for b in _grid(lim["pp2"]):
            rows.append({**tag, **pp2(base, b).row(), "b_max": lim["pp2"]})
        for b in _grid(lim["dp_ep2"]):
            if b % 2 == 0:
                rows.append({**tag, **dp_ep(base, b).row(), "b_max": lim["dp_ep2"]})
        for b in _grid(lim["dp_ep2_simulator"]):
            rows.append({**tag, **dp_ep(base, b, composed=False).row(), "b_max": lim["dp_ep2_simulator"]})
    return sw.write_csv(rows, out / "frontier.csv")


def study_c2(out: Path = sw.RESULTS / "c2") -> Path:
    """C2: context length. Each system at its largest batch; first/last step; realism and stock."""
    rows = []
    for real in (False, True):
        for prompt in (1024, 2048, 8192, 32768):
            base = sw.Setup(prompt=prompt, switches=sw.realism(real))
            lim = design_bmax(base)
            tag = {"realism": int(real), "prompt": prompt}
            pts = [(single_gpu(base, lim["single"]), lim["single"]),
                   (afd(base, 1, 1, lim["afd_attention_gpu"], overlap=False), lim["afd_attention_gpu"]),
                   (afd(base, 1, 1, lim["afd_attention_gpu"], overlap=True), lim["afd_attention_gpu"]),
                   (tp2(base, lim["tp2"]), lim["tp2"]),
                   (dp_ep(base, lim["dp_ep2"] - lim["dp_ep2"] % 2), lim["dp_ep2"])]
            for p, b in pts:
                rows.append({**tag, **p.row(), "b_max": b})
    return sw.write_csv(rows, out / "context.csv")


def study_c3(out: Path = sw.RESULTS / "c3") -> Path:
    """C3: link latency x bandwidth for the AFD pair at B = 32 and at B_max (stock and realism)."""
    rows = []
    for real in (False, True):
        base = sw.Setup(switches=sw.realism(real))
        lim = design_bmax(base)
        single = {b: single_gpu(base, b) for b in (32, lim["single"])}
        for b in (32, lim["afd_attention_gpu"]):
            for lat, bw in itertools.product((1, 2, 5, 10, 20, 50, 100), (10, 25, 50, 100, 200, 400)):
                s = base.with_(link_bw_GBps=float(bw), link_latency_us=float(lat))
                for ov in (False, True):
                    p = afd(s, 1, 1, b, overlap=ov)
                    ref = single[32] if b == 32 else single[lim["single"]]
                    rows.append({"realism": int(real), "latency_us": lat, "bw_GBps": bw, **p.row(),
                                 "gain_vs_single_per_gpu": p.row()["tok_per_s_per_gpu"] / ref.row()["tok_per_s_per_gpu"]})
    return sw.write_csv(rows, out / "link.csv")


def dp_ep_bmax(base: sw.Setup, n: int) -> int:
    """Largest total batch of DP attention + EP over n GPUs (each GPU: 1/n of the experts, its own KV)."""
    return n * bmax(base.with_(side="both", moe_dp=n))


def study_mn(out: Path = sw.RESULTS / "mn") -> Path:
    """F5: m attention GPUs : one FFN group of n GPUs. Realism on; stock contrast at B = 32 and B_max.

    Baselines at the same GPU counts: DP attention + EP over n = 2, 4, 8, 16 GPUs (composed, same
    transfer rules), each up to its own largest batch.
    """
    rows = []
    for real in (True, False):
        base = sw.Setup(switches=sw.realism(real))
        lim = design_bmax(base)
        batches = _grid(lim["afd_attention_gpu"]) if real else [32, lim["afd_attention_gpu"]]
        for m, n, b in itertools.product((1, 2, 4, 8), (1, 2, 4, 8, 16), batches):
            for transfer in ("fanout", "twohop"):
                for ov in (False, True):
                    p = afd(base, m, n, b, transfer=transfer, overlap=ov)
                    row = {"realism": int(real), **p.row(), "b_max": lim["afd_attention_gpu"]}
                    if transfer == "fanout" and n > 1:
                        q = afd(base, m, n, b, transfer=transfer, overlap=ov, use_straggler=True)
                        row["step_avg_straggler_ms"] = q.avg_s * 1e3
                        row["tok_per_s_per_gpu_straggler"] = q.row()["tok_per_s_per_gpu"]
                    rows.append(row)
        for n in (2, 4, 8, 16):
            lim_n = dp_ep_bmax(base, n)
            per_gpu = [b for b in B_GRID if b <= lim_n // n] + [lim_n // n]
            for b in sorted(set(per_gpu)) if real else sorted({32, lim_n // n}):
                p = dp_ep(base, b * n, n)
                rows.append({"realism": int(real), **p.row(), "m": n, "n": n, "b_max": lim_n,
                             "pooled_tokens": b * n, "gemm_band_flag": int(b * n * K_DEFAULT / E_DEFAULT >= GEMM_BAND_TOKENS_PER_EXPERT)})
    return sw.write_csv(rows, out / "mn.csv")


# ---------------------------------------------------------------------------- C5 micro-batches

def afd_microbatched(base: sw.Setup, m: int, batch: int, micro: int, transfer: str = "fanout") -> Point:
    """m:1 AFD with ``micro`` micro-batches taking turns (ping-pong), batch sequences per attention GPU.

    Per layer: max(tA(b) + 2 tc(b) + tF(b), micro x max(tA(b), tF(b), tc(b))) with b = batch / micro
    (the formula in docs/current_state.md). Each micro-batch re-reads the expert weights, so tF(b) is
    taken from the simulator at the micro-batch size, not scaled down from tF(batch).
    """
    b = batch // micro
    att = base.with_(side="attention")
    ffn = base.with_(side="ffn")

    def one(step):
        A = terms(att, b, step)
        F = terms(ffn, m * b, step)
        hs = _hidden_bytes(base)
        tc = base.link_latency_us * 1e-6 + m * b * hs / (base.link_bw_GBps * 1e9)
        tA, tF = A["tA"], F["tF"]
        layer = max(tA + 2 * tc + tF, micro * max(tA, tF, tc))
        head = terms(att, batch, step)["head"]
        return A["layers"] * layer + head, (tA, tF, tc)

    f, (tA, tF, tc) = one("first")
    l, _ = one("last")
    return Point(f"afd_{m}:1", f"microbatch_{micro}", m + 1, m * batch, f, l,
                 {"m": m, "n": 1, "micro": micro, "tA_us": tA * 1e6, "tF_us": tF * 1e6, "tc_us": tc * 1e6})


def study_c5(out: Path = sw.RESULTS / "c5") -> Path:
    """C5: what micro-batching costs, against the no-overlap time and the perfect-overlap bound."""
    rows = []
    for real in (False, True):
        base = sw.Setup(switches=sw.realism(real))
        lim = design_bmax(base)["afd_attention_gpu"]
        for m in (1, 4):
            for b in _grid(lim):
                for micro in (1, 2, 4):
                    if b < micro:
                        continue
                    b_used = b - b % micro  # e.g. 364 at B_max = 365, so the largest batch is covered
                    if micro == 1:
                        for ov in (False, True):
                            rows.append({"realism": int(real), **afd(base, m, 1, b, overlap=ov).row(), "micro": 1, "b_max": lim})
                    else:
                        rows.append({"realism": int(real), **afd_microbatched(base, m, b_used, micro).row(), "b_max": lim})
    return sw.write_csv(rows, out / "microbatch.csv")


# ---------------------------------------------------------------------------- C6 mixed hardware

def study_c6(out: Path = sw.RESULTS / "c6") -> Path:
    """C6: attention side on one GPU type, FFN side on another (AFD 1:1 and 4:1), realism and stock."""
    rows = []
    pairs = [("a100", "a100"), ("a100", "h100"), ("h100", "a100"), ("h100", "h100"),
             ("a100_2x_capacity", "a100"), ("a100", "a100_3x_bandwidth"), ("a100_2x_capacity", "a100_3x_bandwidth")]
    for real in (False, True):
        base = sw.Setup(switches=sw.realism(real))
        for att_hw, ffn_hw in pairs:
            b = bmax(base.with_(side="attention", hw=att_hw))
            for m in (1, 4):
                for ov in (False, True):
                    p = afd(base, m, 1, b, overlap=ov, att_hw=att_hw, ffn_hw=ffn_hw)
                    rows.append({"realism": int(real), "att_hw": att_hw, "ffn_hw": ffn_hw, **p.row(), "b_max": b})
        for hw in ("a100", "h100", "a100_2x_capacity", "a100_3x_bandwidth"):
            s = base.with_(hw=hw)
            b = bmax(s.with_(side="both"))
            rows.append({"realism": int(real), "att_hw": hw, "ffn_hw": hw, **single_gpu(s, b).row(), "b_max": b})
    return sw.write_csv(rows, out / "mixed_hardware.csv")


# ---------------------------------------------------------------------------- C7 pools of 8 GPUs
#
# TTFT follows the simulator (inference_timing.calc_total_inference_time, and R1): prefill emits no
# token, and the first token comes out of the first decode step the request takes part in. It is
# counted from the moment the request is admitted into a batch; there is no queueing before that.
#
# * Pool (prefill GPUs + decode units): T_prefill(own prefill batch) + KV wait + one decode step.
#   The B_P prompts of a prefill batch finish together, and their KV leaves over the prefill GPU's
#   link one request after another, so request i lands i * h after the prefill (h = alpha + S * KV
#   bytes per token / bw). The mean wait is (B_P + 1) / 2 * h; the last request waits B_P * h. The
#   decode unit is modeled always full (decode rate = units * B_D / (O * step)), i.e. it admits a
#   request as soon as its KV lands (continuous admission). The request then joins a running batch
#   at mixed contexts, so its first step takes the average step. The wait for the running step to
#   end (at most one step) is not modeled.
# * Unified (static batches): a GPU prefills its decode batch B in ceil(B / B_P) chunks, then
#   decodes all of it together, so every request's first token is the batch's decode step 0:
#   ceil(B / B_P) * T_prefill + step 0. Mean and worst case are the same.
#
# So the two TTFTs differ in batching policy as well as in placement: continuous admission in the
# pools, static batches on the unified GPUs, as in their throughput formulas.

KV_HANDOFF_SETUPS = ("2P+6D", "2P+3A+3F")


def pool_ttft(t_prefill: float, p_batch: int, handoff: float, step_s: float) -> Dict[str, float]:
    """TTFT of a pool system (see the note above): mean over the prefill batch, and the last request."""
    kv_wait = 0.5 * (p_batch + 1) * handoff
    return {"ttft_s": t_prefill + kv_wait + step_s, "ttft_max_s": t_prefill + p_batch * handoff + step_s,
            "kv_wait_s": kv_wait, "first_step_ms": step_s * 1e3}


def unified_ttft(t_fill: float, step0_s: float) -> Dict[str, float]:
    """TTFT of a unified GPU with static batches (see the note above): every request waits for the fill."""
    return {"ttft_s": t_fill + step0_s, "ttft_max_s": t_fill + step0_s, "kv_wait_s": 0.0,
            "first_step_ms": step0_s * 1e3}


def kv_bytes_per_token(base: sw.Setup) -> float:
    tc = sw._timing(base)
    head_dim = getattr(tc, "head_dim", None) or tc.hidden_dim // tc.num_heads
    return 2.0 * tc.kv_heads * head_dim * tc.num_layers * float(tc.precision.activations)


_PREFILL: Dict[Tuple[sw.Setup, int], Tuple[float, bool]] = {}


def _prefill_key(base: sw.Setup, batch: int) -> Tuple[sw.Setup, int]:
    # Prefill does not depend on the output length, the AFD side or the AFD link.
    return base.with_(output=1, side="both", link_bw_GBps=100.0, link_latency_us=5.0), int(batch)


def prefill_runs(jobs: Iterable[Tuple[sw.Setup, int]], workers: int = 6) -> None:
    """Run the missing prefill full runs in parallel and cache them."""
    todo = sorted({_prefill_key(s, b) for s, b in jobs} - set(_PREFILL), key=str)
    for setup, batch, res in sw.full_runs(todo, workers=workers):
        _PREFILL[(setup, batch)] = (float(res["prefill_s"]), "over_capacity_gib" not in res)


def prefill(base: sw.Setup, batch: int) -> Tuple[float, bool]:
    """(prefill seconds, fits in memory) for ``batch`` prompts on base.hw, from a full run."""
    key = _prefill_key(base, batch)
    if key not in _PREFILL:
        prefill_runs([key], workers=1)
    return _PREFILL[key]


def prefill_batch(base: sw.Setup, candidates: Iterable[int]) -> Tuple[int, float]:
    """Largest candidate prefill batch that fits; returns (batch, prefill seconds)."""
    best = None
    for b in sorted(candidates):
        t, fits = prefill(base, b)
        if not fits:
            break
        best = (b, t)
    if best is None:
        raise RuntimeError(f"no prefill batch fits for {base}")
    return best


def _decode_units(base: sw.Setup, gpus: int, overlap: bool) -> List[Tuple[str, int, int, Point]]:
    """Homogeneous decode-unit options for ``gpus`` GPUs: (name, unit size, units, point at B_max)."""
    lim = design_bmax(base)
    opts = [("single", 1, single_gpu(base, lim["single"])), ("tp2", 2, tp2(base, lim["tp2"])),
            ("dp_ep2", 2, dp_ep(base, lim["dp_ep2"] - lim["dp_ep2"] % 2))]
    for m, n in itertools.product(range(1, 8), (1, 2, 4)):
        if m + n <= gpus:
            opts.append((f"afd_{m}:{n}", m + n, afd(base, m, n, lim["afd_attention_gpu"], overlap=overlap)))
    out = []
    for name, size, p in opts:
        units = gpus // size
        if units >= 1:
            out.append((name, size, units, p))
    return out


def pool_system(base: sw.Setup, prompt: int, output: int, prefill_gpus: int, unit: Tuple[str, int, int, Point],
                p_batch: int, t_prefill: float, kv_link: Tuple[float, float]) -> Dict[str, object]:
    """Disaggregated prefill pool + decode units. Steady state, no queueing, decode units always full."""
    name, size, units, p = unit
    prefill_rate = prefill_gpus * p_batch / t_prefill
    decode_rate = units * p.batch_total / (output * p.avg_s)
    req = min(prefill_rate, decode_rate)
    bw, alpha = kv_link
    handoff = alpha + prompt * kv_bytes_per_token(base) / bw
    gpus = prefill_gpus + units * size
    return {"prefill_gpus": prefill_gpus, "decode_unit": name, "units": units, "decode_gpus": units * size,
            "gpus_used": gpus, "prefill_batch": p_batch, "prefill_s": t_prefill, "decode_batch_per_unit": p.batch_total,
            "decode_step_ms": p.avg_s * 1e3, "prefill_req_s": prefill_rate, "decode_req_s": decode_rate,
            "req_s": req, "tok_s": output * req, "tok_s_per_gpu": output * req / 8.0,
            **pool_ttft(t_prefill, p_batch, handoff, p.avg_s), "kv_handoff_s": handoff, "ms_per_token": p.avg_s * 1e3}


def unified_system(base: sw.Setup, prompt: int, output: int, unit: str, p_batch: int, t_prefill: float) -> Dict[str, object]:
    """Every GPU (or TP2 pair) prefills its own batch in chunks, then decodes it (static batches)."""
    lim = design_bmax(base)
    if unit == "single":
        size, b, p = 1, lim["single"], single_gpu(base, lim["single"])
    else:
        size, b, p = 2, lim["tp2"], tp2(base, lim["tp2"])
    units = 8 // size
    t_fill = math.ceil(b / p_batch) * t_prefill
    cycle = t_fill + output * p.avg_s
    req = units * b / cycle
    return {"prefill_gpus": 0, "decode_unit": unit, "units": units, "decode_gpus": 8, "gpus_used": 8,
            "prefill_batch": p_batch, "prefill_s": t_prefill, "decode_batch_per_unit": b, "decode_step_ms": p.avg_s * 1e3,
            "prefill_req_s": "", "decode_req_s": "", "req_s": req, "tok_s": output * req, "tok_s_per_gpu": output * req / 8.0,
            **unified_ttft(t_fill, p.first_s), "kv_handoff_s": 0.0, "ms_per_token": p.avg_s * 1e3}


def study_c7(out: Path = sw.RESULTS / "c7") -> Path:
    """C7: 8 GPUs, four named setups plus a search over every split, on the slides' 16-point grid."""
    rows = []
    cands_for = {1024: (4, 8, 16, 24, 32, 48, 64), 32768: (1, 2)}
    prefill_runs([(sw.Setup(prompt=p, switches=sw.realism(r), hw=hw), b)
                  for r in (False, True) for p, cands in cands_for.items() for hw in ("a100", "a100_tp2") for b in cands])
    for real in (False, True):
        for prompt, output in itertools.product((1024, 32768), (32, 128)):
            base = sw.Setup(prompt=prompt, output=output, switches=sw.realism(real))
            cands = cands_for[prompt]
            p1, t1 = prefill_batch(base, cands)
            p2, t2 = prefill_batch(base.with_(hw="a100_tp2"), cands)
            for bw, lat in itertools.product((25, 400), (1, 20)):
                link = (bw * 1e9, lat * 1e-6)
                s = base.with_(link_bw_GBps=float(bw), link_latency_us=float(lat))
                tag = {"realism": int(real), "prompt": prompt, "output": output, "bw_GBps": bw, "latency_us": lat}
                rows.append({**tag, "setup": "8 single (unified)", "overlap": "", **unified_system(s, prompt, output, "single", p1, t1)})
                rows.append({**tag, "setup": "4 x TP2 (unified)", "overlap": "", **unified_system(s, prompt, output, "tp2", p2, t2)})
                rows.append({**tag, "setup": "2P+6D", "overlap": "",
                             **pool_system(s, prompt, output, 2, ("single", 1, 6, single_gpu(s, design_bmax(s)["single"])), p1, t1, link)})
                for ov in (False, True):
                    afd_unit = ("afd_1:1", 2, 3, afd(s, 1, 1, design_bmax(s)["afd_attention_gpu"], overlap=ov))
                    rows.append({**tag, "setup": "2P+3A+3F", "overlap": int(ov), **pool_system(s, prompt, output, 2, afd_unit, p1, t1, link)})
                    # Search: every prefill pool size and every homogeneous decode unit.
                    best = None
                    for pg in range(1, 8):
                        for unit in _decode_units(s, 8 - pg, ov):
                            r = pool_system(s, prompt, output, pg, unit, p1, t1, link)
                            if best is None or r["tok_s_per_gpu"] > best["tok_s_per_gpu"]:
                                best = r
                    rows.append({**tag, "setup": "best split (search)", "overlap": int(ov), **best})
    return sw.write_csv(rows, out / "pools.csv")


# ---------------------------------------------------------------------------- C8 dense model

def study_c8(out: Path = sw.RESULTS / "c8") -> Path:
    """C8: dense Llama-3.1-8B. Largest batch per side, then the C1 frontier against 2-GPU baselines.

    The realism switches only change MoE layers, so a dense model has one setting. DP attention + EP
    does not apply (no experts); TP2 has no MoE dispatch to correct.
    """
    base = sw.Setup(model="llama3_8b")
    lim = {
        "single": bmax(base.with_(side="both")),
        "afd_attention_gpu": bmax(base.with_(side="attention")),
        "afd_ffn_gpu": bmax(base.with_(side="ffn")),
        "tp2": bmax(base.with_(side="both", hw="a100_tp2")),
        "pp2": bmax(base.with_(side="both", pp=2)),
    }
    rows = [{"kind": "memory", "design": k, "b_max": v,
             "decode_peak_b32_gib": sw.decode_peak_gib(base.with_(side={"single": "both", "afd_attention_gpu": "attention",
                                                                           "afd_ffn_gpu": "ffn"}.get(k, "both"),
                                                                     **({"hw": "a100_tp2"} if k == "tp2" else {}),
                                                                     **({"pp": 2} if k == "pp2" else {})), 32)}
            for k, v in lim.items()]
    for b in _grid(lim["single"]):
        rows.append({"kind": "frontier", **single_gpu(base, b).row(), "b_max": lim["single"]})
    for b in _grid(lim["afd_attention_gpu"]):
        for m in (1, 2, 4):
            for ov in (False, True):
                rows.append({"kind": "frontier", **afd(base, m, 1, b, overlap=ov).row(), "b_max": lim["afd_attention_gpu"]})
    for b in _grid(lim["tp2"]):
        rows.append({"kind": "frontier", **tp2(base, b, corrected=False).row(), "b_max": lim["tp2"]})
    for b in _grid(lim["pp2"]):
        rows.append({"kind": "frontier", **pp2(base, b).row(), "b_max": lim["pp2"]})
    return sw.write_csv(rows, out / "dense.csv")


def main(argv: Optional[List[str]] = None) -> None:
    studies = {"c1": study_c1, "c2": study_c2, "c3": study_c3, "mn": study_mn, "c5": study_c5, "c6": study_c6,
               "c7": study_c7, "c8": study_c8}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=sorted(studies) + ["all"])
    args = parser.parse_args(argv)
    for name in (sorted(studies) if args.study == "all" else [args.study]):
        print(f"{name}: {studies[name]().relative_to(sw.ROOT)}")


if __name__ == "__main__":
    main()
