"""Project 1 (AFD): compose decode designs from the simulator's per-layer terms.

Every design's decode step is built from ``afd_sweep.breakdown`` terms, with one set of
communication rules for all of them:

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
from inference_timing import prefill_kv_segments, streamed_kv_handoff

E_DEFAULT, K_DEFAULT = 128, 8
GEMM_BAND_TOKENS_PER_EXPERT = 128  # above this, tokens per expert leave the memory-bound band (flagged only)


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


def _no_link(setup: sw.Setup) -> sw.Setup:
    """The same setup on the default AFD link. The simulator's per-layer terms (other than tc and the
    composed layer time) and the decode memory do not depend on the AFD link, so keying them on one
    link avoids building a new timing object for every link value a sweep visits."""
    default = sw.Setup()
    return setup.with_(link_bw_GBps=default.link_bw_GBps, link_latency_us=default.link_latency_us)


@functools.lru_cache(maxsize=1024)
def bmax(setup: sw.Setup) -> int:
    return _bmax(_no_link(setup))


@functools.lru_cache(maxsize=1024)
def _bmax(setup: sw.Setup) -> int:
    return sw.b_max(setup)[0]


def _hidden_bytes(setup: sw.Setup) -> float:
    tc = sw._timing(_no_link(setup))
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
    # The terms come from the default link; base keeps the real link, which only sets tc in _afd_layer.
    att = _no_link(base).with_(side="attention", hw=att_hw or base.hw)
    ffn = _no_link(base).with_(side="ffn", hw=ffn_hw or base.hw, moe_dp=n if n > 1 else None)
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


def dp_ep(base: sw.Setup, batch_total: int, n: int = 2, *, composed: bool = True,
          link: Optional[Tuple[float, float]] = None) -> Point:
    """DP attention + EP over n GPUs, ``batch_total`` sequences in all (batch_total / n per GPU).
    ``link`` (bytes/s, s) prices the all-to-all; None uses the hardware's EP link."""
    if not composed:
        s = base.with_(side="both", moe_dp=n)
        f, l = terms(s, batch_total, "first"), terms(s, batch_total, "last")
        return Point(f"dp_ep{n}", "simulator", n, batch_total, f["step_s"], l["step_s"], {})
    per = batch_total // n
    att = base.with_(side="attention")
    ffn = base.with_(side="ffn", moe_dp=n)
    hs = _hidden_bytes(base)
    bw, alpha = link if link is not None else _link(ffn, "ep")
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


def study_two_gpu(out: Path = sw.RESULTS / "two_gpu") -> Path:
    """Two GPUs: tok/s per GPU vs ms per token for every 2-GPU design (and one GPU), stock and realism."""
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


def study_context(out: Path = sw.RESULTS / "context") -> Path:
    """Context length. Each system at its largest batch; first/last step; realism and stock."""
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


def study_link(out: Path = sw.RESULTS / "link") -> Path:
    """Link latency x bandwidth for the AFD pair at B = 32 and at B_max (stock and realism)."""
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
    """m attention GPUs : one FFN group of n GPUs. Realism on; stock contrast at B = 32 and B_max.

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


# ---------------------------------------------------------------------------- micro-batches

def afd_microbatched(base: sw.Setup, m: int, batch: int, micro: int, transfer: str = "fanout") -> Point:
    """m:1 AFD with ``micro`` micro-batches taking turns (ping-pong), batch sequences per attention GPU.

    Per layer: max(tA(b) + 2 tc(b) + tF(b), micro x max(tA(b), tF(b), tc(b))) with b = batch / micro.
    Each micro-batch re-reads the expert weights, so tF(b) is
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


def study_microbatch(out: Path = sw.RESULTS / "microbatch") -> Path:
    """What micro-batching costs, against the no-overlap time and the perfect-overlap bound."""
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


# ---------------------------------------------------------------------------- mixed hardware

def study_hardware(out: Path = sw.RESULTS / "hardware") -> Path:
    """Attention side on one GPU type, FFN side on another (AFD 1:1 and 4:1), realism and stock."""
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


# ---------------------------------------------------------------------------- pools of 8 GPUs
#
# TTFT follows the simulator (inference_timing.calc_total_inference_time): prefill emits no
# token, and the first token comes out of the first decode step the request takes part in. It is
# counted from the moment the request is admitted into a batch; there is no queueing before that.
#
# * Pool (prefill GPUs + decode units): T_prefill(own prefill batch) + KV wait + one decode step.
#   The KV handoff is streamed layer by layer (``kv_handoff_exposed``): the prefill GPU
#   sends each layer's KV for its whole prefill batch (alpha + B_P * S * KV bytes per token per layer
#   / bw) as soon as that layer is done, while it computes the next layer. The KV wait is the part
#   prefill does not hide; every request of the prefill batch has the same wait. The link is taken to
#   be idle when each prefill batch starts. The decode unit is modeled always full (decode rate =
#   units * B_D / (O * step)), i.e. it admits a request as soon as its KV lands (continuous
#   admission). The request then joins a running batch at mixed contexts, so its first step takes the
#   average step. The wait for the running step to end (at most one step) is not modeled.
# * Unified (static batches): a GPU prefills its decode batch B in ceil(B / B_P) chunks, then
#   decodes all of it together, so every request's first token is the batch's decode step 0:
#   ceil(B / B_P) * T_prefill + step 0. Mean and worst case are the same.
#
# So the two TTFTs differ in batching policy as well as in placement: continuous admission in the
# pools, static batches on the unified GPUs, as in their throughput formulas.

KV_HANDOFF_SETUPS = ("2P+6D", "2P+3A+3F")
# Prefill batch candidates per prompt length (8-GPU and gain-end studies); the largest that fits is used.
PREFILL_CANDIDATES = {1024: (4, 8, 16, 24, 32, 48, 64), 32768: (1, 2)}


def pool_ttft(t_prefill: float, kv_wait: float, step_s: float) -> Dict[str, float]:
    """TTFT of a pool system (see the note above). With the streamed handoff every request of a prefill
    batch waits the same exposed handoff, so the mean and the last request agree."""
    ttft = t_prefill + kv_wait + step_s
    return {"ttft_s": ttft, "ttft_max_s": ttft, "kv_wait_s": kv_wait, "first_step_ms": step_s * 1e3}


def unified_ttft(t_fill: float, step0_s: float) -> Dict[str, float]:
    """TTFT of a unified GPU with static batches (see the note above): every request waits for the fill."""
    return {"ttft_s": t_fill + step0_s, "ttft_max_s": t_fill + step0_s, "kv_wait_s": 0.0,
            "first_step_ms": step0_s * 1e3}


def kv_bytes_per_token(base: sw.Setup) -> float:
    tc = sw._timing(base)
    head_dim = getattr(tc, "head_dim", None) or tc.hidden_dim // tc.num_heads
    return 2.0 * tc.kv_heads * head_dim * tc.num_layers * float(tc.precision.activations)


def kv_layer_message_s(base: sw.Setup, prompt: int, batch: int, link: Tuple[float, float]) -> float:
    """One layer's KV for ``batch`` prompts over ``link`` (bandwidth B/s, latency s): one message."""
    bw, alpha = link
    return alpha + batch * prompt * kv_bytes_per_token(base) / sw._timing(base).num_layers / bw


def kv_handoff_exposed(base: sw.Setup, prompt: int, chunks: List[int], split: Dict[str, object],
                       link: Tuple[float, float]) -> float:
    """The streamed KV handoff's time after prefill ends, for prefill chunks of ``chunks``
    prompts run one after another on one prefill GPU, each with ``split``'s times (as the chunked
    prefill time counts every chunk as a full one). Each layer's KV leaves as soon as the layer is
    done; the link carries one message at a time (inference_timing.streamed_kv_handoff)."""
    bw, alpha = link
    per_prompt = prompt * kv_bytes_per_token(base) / sw._timing(base).num_layers
    segments = []
    for size in chunks:
        segments += prefill_kv_segments(split, size * per_prompt)
    end, landed = streamed_kv_handoff(segments, alpha, bw)
    return max(0.0, landed - end)


_PREFILL: Dict[Tuple[sw.Setup, int], Tuple[float, bool, Dict[str, object]]] = {}


def _prefill_key(base: sw.Setup, batch: int) -> Tuple[sw.Setup, int]:
    # Prefill does not depend on the output length, the AFD side or the AFD link.
    return base.with_(output=1, side="both", link_bw_GBps=100.0, link_latency_us=5.0), int(batch)


def prefill_runs(jobs: Iterable[Tuple[sw.Setup, int]], workers: int = 6) -> None:
    """Run the missing prefill full runs in parallel and cache them."""
    todo = sorted({_prefill_key(s, b) for s, b in jobs} - set(_PREFILL), key=str)
    for setup, batch, res in sw.full_runs(todo, workers=workers):
        _PREFILL[(setup, batch)] = (float(res["prefill_s"]), "over_capacity_gib" not in res, res["prefill_split"])


def prefill(base: sw.Setup, batch: int) -> Tuple[float, bool]:
    """(prefill seconds, fits in memory) for ``batch`` prompts on base.hw, from a full run."""
    key = _prefill_key(base, batch)
    if key not in _PREFILL:
        prefill_runs([key], workers=1)
    return _PREFILL[key][:2]


def prefill_split(base: sw.Setup, batch: int) -> Dict[str, object]:
    """The prefill's embedding, per-layer and head times for ``batch`` prompts, from the same full run."""
    key = _prefill_key(base, batch)
    if key not in _PREFILL:
        prefill_runs([key], workers=1)
    return _PREFILL[key][2]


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
    kv_wait = kv_handoff_exposed(base, prompt, [p_batch], prefill_split(base, p_batch), kv_link)
    gpus = prefill_gpus + units * size
    return {"prefill_gpus": prefill_gpus, "decode_unit": name, "units": units, "decode_gpus": units * size,
            "gpus_used": gpus, "prefill_batch": p_batch, "prefill_s": t_prefill, "decode_batch_per_unit": p.batch_total,
            "decode_step_ms": p.avg_s * 1e3, "prefill_req_s": prefill_rate, "decode_req_s": decode_rate,
            "req_s": req, "tok_s": output * req, "tok_s_per_gpu": output * req / 8.0,
            **pool_ttft(t_prefill, kv_wait, p.avg_s),
            "kv_layer_message_s": kv_layer_message_s(base, prompt, p_batch, kv_link), "ms_per_token": p.avg_s * 1e3}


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
            **unified_ttft(t_fill, p.first_s), "kv_layer_message_s": 0.0, "ms_per_token": p.avg_s * 1e3}


def study_eight_gpu(out: Path = sw.RESULTS / "eight_gpu") -> Path:
    """8 GPUs: four named setups plus a search over every split, on the slides' 16-point grid."""
    rows = []
    cands_for = PREFILL_CANDIDATES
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


# ---------------------------------------------------------------------------- dense model

def study_dense(out: Path = sw.RESULTS / "dense") -> Path:
    """Dense Llama-3.1-8B. Largest batch per side, then the 2-GPU frontier against 2-GPU baselines.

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


# ---------------------------------------------------------------------------- where the gain ends
#
# The slide asks where the gain ends as transfer time or prompt length grows. "Gain" is measured
# three ways:
#
# * G_dec (decode pool): tok/s per GPU of one AFD pair, its attention GPU at its largest batch, over
#   one ordinary GPU at its largest batch. This is what 2P+3A+3F's decode pool gains over 2P+6D's,
#   GPU for GPU. The pair depends on the link only through the one-way per-layer transfer
#   tc = alpha + B x H x 2 B / bw, so G_dec is swept and crossed over in tc, then converted to the
#   latency (at a given bandwidth) or the bandwidth (at a given latency) where it ends.
# * G_sys (8 GPUs): system tok/s per GPU of the best split with AFD decode units allowed over the
#   best split without them (the 8-GPU search). It ends where AFD drops out of the best split.
# * TTFT: a disaggregated setup's mean TTFT against the unified one's. The KV handoff, streamed
#   layer by layer, costs nothing while the link sends one layer's KV faster than
#   prefill computes one layer, then grows with transfer time; the gain ends where the pool's TTFT
#   reaches the unified TTFT.

QWEN3_MAX_POSITIONS = 40_960  # Qwen3-30B-A3B: 32K prompt + 8K output natively; beyond needs YaRN
GAIN_END_LINK_PROMPTS = (1024, 2048, 32768)
GAIN_END_PROMPTS = (1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 122880)
GAIN_END_OUTPUTS = (32, 128)
SLIDE_LINKS = ((25.0, 1.0), (25.0, 20.0), (400.0, 1.0), (400.0, 20.0))  # (GB/s, us)
GAIN_END_TC_US = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0)
SYSTEM_LATENCY_US = (1.0, 20.0, 100.0, 300.0, 1000.0, 3000.0)
SYSTEM_BW_GBPS = (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 400.0)
_FREE_BW_GBPS = 1e15  # makes the data term of tc vanish, so the latency alone sets tc


def at_tc(base: sw.Setup, tc_s: float) -> sw.Setup:
    """``base`` on an AFD link whose one-way per-layer transfer is ``tc_s`` at any batch."""
    return base.with_(link_bw_GBps=_FREE_BW_GBPS, link_latency_us=tc_s * 1e6)


@functools.lru_cache(maxsize=4096)
def _fits(setup: sw.Setup, batch: int) -> bool:
    """Whether ``batch`` sequences fit in decode memory (b_max does not verify B = 1)."""
    setup = _no_link(setup)
    return batch >= 1 and sw.decode_peak_gib(setup, batch) <= sw.capacity_gib(setup)


def pair_gain(base: sw.Setup, overlap: bool) -> Optional[Tuple[Point, Point, float]]:
    """G_dec: (AFD 1:1 at the attention GPU's largest batch, one GPU at its largest batch, ratio of
    tok/s per GPU). None if either side cannot hold one sequence."""
    att, one = _no_link(base).with_(side="attention"), _no_link(base).with_(side="both")
    b_a, b_s = bmax(att), bmax(one)
    if not (_fits(att, b_a) and _fits(one, b_s)):
        return None
    p = afd(base, 1, 1, b_a, overlap=overlap)
    s = single_gpu(_no_link(base), b_s)
    return p, s, p.row()["tok_per_s_per_gpu"] / s.row()["tok_per_s_per_gpu"]


def _bisect(f, lo: float, hi: float, *, log: bool = False, iters: int = 60) -> float:
    """Boundary between f > 0 (at lo) and f <= 0 (at hi)."""
    for _ in range(iters):
        mid = math.sqrt(lo * hi) if log else 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi) if log else 0.5 * (lo + hi)


def tc_end(base: sw.Setup, overlap: bool, hi: float = 1.0) -> float:
    """One-way per-layer transfer time (s) at which G_dec falls to 1.
    0 if the pair does not gain even on a free link; inf if it still gains at ``hi``."""
    def f(tc: float) -> float:
        return pair_gain(at_tc(base, tc), overlap)[2] - 1.0

    if f(0.0) <= 0:
        return 0.0
    if f(hi) > 0:
        return math.inf
    return _bisect(f, 0.0, hi)


def link_at_tc(tc_s: float, batch: int, hidden_bytes: float) -> Dict[str, object]:
    """The slide's links, re-expressed at one per-layer transfer tc: the latency that reaches tc at
    25 and 400 GB/s, and the bandwidth that reaches it at 1 and 20 us ("" when none does)."""
    out: Dict[str, object] = {}
    ok = 0.0 < tc_s < math.inf
    for bw in (25.0, 400.0):
        data = batch * hidden_bytes / (bw * 1e9)
        out[f"latency_end_us_at_{bw:g}GBps"] = (tc_s - data) * 1e6 if ok and tc_s > data else ""
    for lat in (1.0, 20.0):
        out[f"bw_end_GBps_at_{lat:g}us"] = batch * hidden_bytes / (tc_s - lat * 1e-6) / 1e9 if ok and tc_s > lat * 1e-6 else ""
    return out


def _status(end: float) -> str:
    return "never gains" if end == 0.0 else ("still gains at the sweep limit" if math.isinf(end) else "ends")


def study_gain_end_link(out: Path) -> Tuple[Path, Path]:
    """G_dec against the per-layer transfer time, at the slide's prompts (and the required 2K)."""
    rows, ends = [], []
    for real in (False, True):
        for prompt, output in itertools.product(GAIN_END_LINK_PROMPTS, GAIN_END_OUTPUTS):
            base = sw.Setup(prompt=prompt, output=output, switches=sw.realism(real))
            hs = _hidden_bytes(base)
            for ov in (False, True):
                tag = {"realism": int(real), "prompt": prompt, "output": output, "overlap": int(ov)}

                def row(kind, bw, lat, res):
                    p, s, g = res
                    return {**tag, "link": kind, "bw_GBps": bw, "latency_us": lat, "tc_us": p.parts["tc_us"],
                            "gain_dec": g, "b_afd": p.batch_total, "b_single": s.batch_total,
                            "afd_step_avg_ms": p.avg_s * 1e3, "single_step_avg_ms": s.avg_s * 1e3,
                            "afd_tok_s_per_gpu": p.row()["tok_per_s_per_gpu"],
                            "single_tok_s_per_gpu": s.row()["tok_per_s_per_gpu"],
                            "tA_us": p.parts["tA_us"], "tF_us": p.parts["tF_us"]}

                for tc_us in GAIN_END_TC_US:
                    rows.append(row("tc sweep", "", "", pair_gain(at_tc(base, tc_us * 1e-6), ov)))
                for bw, lat in SLIDE_LINKS:
                    rows.append(row("slide", bw, lat, pair_gain(base.with_(link_bw_GBps=bw, link_latency_us=lat), ov)))
                p, s, g0 = pair_gain(at_tc(base, 0.0), ov)
                end = tc_end(base, ov)
                ends.append({**tag, "gain_free_link": g0, "status": _status(end),
                             "tc_end_us": end * 1e6 if _status(end) == "ends" else "",
                             "b_afd": p.batch_total, "b_single": s.batch_total,
                             "tA_us": p.parts["tA_us"], "tF_us": p.parts["tF_us"],
                             **link_at_tc(end, p.batch_total, hs)})
    return sw.write_csv(rows, out / "link.csv"), sw.write_csv(ends, out / "link_ends.csv")


def prompt_end(prompts: List[int], gains: List[Optional[float]]) -> Dict[str, object]:
    """Peak of G_dec over the prompt grid and where it falls to 1 after the peak, interpolated in
    log2(prompt) between the last grid point above 1 and the first at or below it."""
    pts = [(s, g) for s, g in zip(prompts, gains) if g is not None]
    if not pts:
        return {"status": "infeasible", "peak_prompt": "", "peak_gain": "", "prompt_end": ""}
    i_peak = max(range(len(pts)), key=lambda i: pts[i][1])
    peak_s, peak_g = pts[i_peak]
    res = {"peak_prompt": peak_s, "peak_gain": peak_g, "last_feasible_prompt": pts[-1][0]}
    if peak_g <= 1.0:
        return {**res, "status": "never gains", "prompt_end": ""}
    for (s0, g0), (s1, g1) in zip(pts[i_peak:], pts[i_peak + 1:]):
        if g1 <= 1.0:
            x0, x1 = math.log2(s0), math.log2(s1)
            x = x0 + (g0 - 1.0) / (g0 - g1) * (x1 - x0)
            return {**res, "status": "ends", "prompt_end": 2.0 ** x}
    return {**res, "status": "still gains at the sweep limit", "prompt_end": ""}


def study_gain_end_prompt(out: Path) -> Tuple[Path, Path]:
    """G_dec against the prompt length, at the slide's four links."""
    rows, ends = [], []
    for real in (False, True):
        for output, (bw, lat), ov in itertools.product(GAIN_END_OUTPUTS, SLIDE_LINKS, (False, True)):
            tag = {"realism": int(real), "output": output, "bw_GBps": bw, "latency_us": lat, "overlap": int(ov)}
            gains = []
            for prompt in GAIN_END_PROMPTS:
                base = sw.Setup(prompt=prompt, output=output, switches=sw.realism(real),
                                link_bw_GBps=bw, link_latency_us=lat)
                res = pair_gain(base, ov)
                ctx = {**tag, "prompt": prompt, "beyond_native_context": int(prompt + output > QWEN3_MAX_POSITIONS)}
                if res is None:
                    gains.append(None)
                    rows.append({**ctx, "gain_dec": "", "note": "a side cannot hold one sequence"})
                    continue
                p, s, g = res
                gains.append(g)
                rows.append({**ctx, "gain_dec": g, "b_afd": p.batch_total, "b_single": s.batch_total,
                             "afd_step_avg_ms": p.avg_s * 1e3, "single_step_avg_ms": s.avg_s * 1e3,
                             "afd_tok_s_per_gpu": p.row()["tok_per_s_per_gpu"],
                             "single_tok_s_per_gpu": s.row()["tok_per_s_per_gpu"],
                             "tA_us": p.parts["tA_us"], "tF_us": p.parts["tF_us"], "tc_us": p.parts["tc_us"]})
            end = prompt_end(list(GAIN_END_PROMPTS), gains)
            if end.get("prompt_end"):
                end["prompt_end_beyond_native"] = int(end["prompt_end"] + output > QWEN3_MAX_POSITIONS)
            ends.append({**tag, **end})
    return sw.write_csv(rows, out / "prompt.csv"), sw.write_csv(ends, out / "prompt_ends.csv")


def _gain_end_units(base: sw.Setup, gpus: int, overlap: bool, allow_afd: bool) -> List[Tuple[str, int, int, Point]]:
    """The 8-GPU decode-unit options (``_decode_units``), optionally without the AFD units. Only the AFD
    units depend on the AFD link, so the others are built on the default link."""
    nb = _no_link(base)
    lim = design_bmax(nb)
    opts = [("single", 1, single_gpu(nb, lim["single"])), ("tp2", 2, tp2(nb, lim["tp2"])),
            ("dp_ep2", 2, dp_ep(nb, lim["dp_ep2"] - lim["dp_ep2"] % 2))]
    if allow_afd:
        for m, n in itertools.product(range(1, 8), (1, 2, 4)):
            if m + n <= gpus:
                opts.append((f"afd_{m}:{n}", m + n, afd(base, m, n, lim["afd_attention_gpu"], overlap=overlap)))
    return [(name, size, gpus // size, p) for name, size, p in opts if gpus // size >= 1]


def best_split(base: sw.Setup, prompt: int, output: int, overlap: bool, allow_afd: bool,
               p_batch: int, t_prefill: float) -> Dict[str, object]:
    """The 8-GPU search over prefill pool sizes and homogeneous decode units, on base's link."""
    link = (base.link_bw_GBps * 1e9, base.link_latency_us * 1e-6)
    best = None
    for pg in range(1, 8):
        for unit in _gain_end_units(base, 8 - pg, overlap, allow_afd):
            r = pool_system(_no_link(base), prompt, output, pg, unit, p_batch, t_prefill, link)
            if best is None or r["tok_s_per_gpu"] > best["tok_s_per_gpu"]:
                best = r
    return best


def _named_pool(base: sw.Setup, prompt: int, output: int, setup: str, overlap: bool,
                p_batch: int, t_prefill: float) -> Dict[str, object]:
    """2P+6D or 2P+3A+3F on base's link."""
    nb = _no_link(base)
    lim = design_bmax(nb)
    if setup == "2P+6D":
        unit = ("single", 1, 6, single_gpu(nb, lim["single"]))
    else:
        unit = ("afd_1:1", 2, 3, afd(base, 1, 1, lim["afd_attention_gpu"], overlap=overlap))
    link = (base.link_bw_GBps * 1e9, base.link_latency_us * 1e-6)
    return pool_system(nb, prompt, output, 2, unit, p_batch, t_prefill, link)


def study_gain_end_system(out: Path) -> Tuple[Path, Path]:
    """G_sys and TTFT on 8 GPUs against the AFD link (which also carries the KV handoff), at the
    slide's prompts and outputs."""
    prefill_runs([(sw.Setup(prompt=p, switches=sw.realism(r)), b)
                  for r in (False, True) for p, cands in PREFILL_CANDIDATES.items() for b in cands])
    rows, ends = [], []
    for real in (False, True):
        for prompt, output in itertools.product((1024, 32768), GAIN_END_OUTPUTS):
            base = sw.Setup(prompt=prompt, output=output, switches=sw.realism(real))
            p1, t1 = prefill_batch(base, PREFILL_CANDIDATES[prompt])
            unified = unified_system(_no_link(base), prompt, output, "single", p1, t1)
            without = best_split(base, prompt, output, False, False, p1, t1)  # tok/s does not depend on the link
            tag = {"realism": int(real), "prompt": prompt, "output": output}
            for lat, bw in itertools.product(SYSTEM_LATENCY_US, SYSTEM_BW_GBPS):
                s = base.with_(link_bw_GBps=bw, link_latency_us=lat)
                ltag = {**tag, "bw_GBps": bw, "latency_us": lat}
                rows.append({**ltag, "setup": "8 single (unified)", "overlap": "", **unified,
                             "ttft_vs_unified": 1.0})
                for name in KV_HANDOFF_SETUPS:
                    for ov in ((False, True) if name == "2P+3A+3F" else (False,)):
                        r = _named_pool(s, prompt, output, name, ov, p1, t1)
                        rows.append({**ltag, "setup": name, "overlap": int(ov) if name == "2P+3A+3F" else "", **r,
                                     "ttft_vs_unified": r["ttft_s"] / unified["ttft_s"]})
                w = best_split(s, prompt, output, False, False, p1, t1)
                rows.append({**ltag, "setup": "best split, no AFD", "overlap": "", **w,
                             "ttft_vs_unified": w["ttft_s"] / unified["ttft_s"]})
                for ov in (False, True):
                    r = best_split(s, prompt, output, ov, True, p1, t1)
                    rows.append({**ltag, "setup": "best split, AFD allowed", "overlap": int(ov), **r,
                                 "gain_sys": r["tok_s_per_gpu"] / without["tok_s_per_gpu"],
                                 "ttft_vs_unified": r["ttft_s"] / unified["ttft_s"]})

            # G_sys: AFD in the best split, as latency grows (at 25 and 400 GB/s) or bandwidth falls (at 1 and 20 us).
            for ov in (False, True):
                def afd_wins(s: sw.Setup) -> float:
                    r = best_split(s, prompt, output, ov, True, p1, t1)
                    return 1.0 if str(r["decode_unit"]).startswith("afd") and r["tok_s_per_gpu"] > without["tok_s_per_gpu"] else -1.0
                free = afd_wins(base.with_(link_bw_GBps=_FREE_BW_GBPS, link_latency_us=0.0))
                end = {**tag, "gain": "G_sys", "setup": "best split, AFD allowed", "overlap": int(ov),
                       "gain_free_link": best_split(base.with_(link_bw_GBps=_FREE_BW_GBPS, link_latency_us=0.0),
                                                    prompt, output, ov, True, p1, t1)["tok_s_per_gpu"] / without["tok_s_per_gpu"]}
                end.update(_link_ends(lambda bw, lat: afd_wins(base.with_(link_bw_GBps=bw, link_latency_us=lat)), free))
                ends.append(end)

            # TTFT: a disaggregated setup against the unified one, as the KV handoff grows.
            for name, ov in (("2P+6D", False), ("2P+3A+3F", False), ("2P+3A+3F", True)):
                def better(bw: float, lat: float, name=name, ov=ov) -> float:
                    s = base.with_(link_bw_GBps=bw, link_latency_us=lat)
                    return unified["ttft_s"] - _named_pool(s, prompt, output, name, ov, p1, t1)["ttft_s"]
                free = better(_FREE_BW_GBPS, 0.0)
                end = {**tag, "gain": "TTFT", "setup": name, "overlap": int(ov) if name == "2P+3A+3F" else "",
                       "gain_free_link": unified["ttft_s"] / _named_pool(base.with_(link_bw_GBps=_FREE_BW_GBPS, link_latency_us=0.0),
                                                                        prompt, output, name, ov, p1, t1)["ttft_s"]}
                end.update(_link_ends(better, free))
                ends.append(end)
    return sw.write_csv(rows, out / "system.csv"), sw.write_csv(ends, out / "system_ends.csv")


def _link_ends(f, free: float, lat_hi_us: float = 1e8, bw_lo: float = 1e-6, bw_hi: float = 1e15) -> Dict[str, object]:
    """Where f(bw GB/s, latency us) > 0 (the gain holds) stops: the latency at 25 and 400 GB/s, and the
    bandwidth at 1 and 20 us. f must fall as latency grows and as bandwidth falls."""
    out: Dict[str, object] = {"status": "ends" if free > 0 else "never gains"}
    for bw in (25.0, 400.0):
        key = f"latency_end_us_at_{bw:g}GBps"
        if free <= 0 or f(bw, 0.0) <= 0:
            out[key] = "" if free <= 0 else "gone at zero latency"
        elif f(bw, lat_hi_us) > 0:
            out[key] = "beyond sweep"
        else:
            out[key] = _bisect(lambda lat: f(bw, lat), 0.0, lat_hi_us)
    for lat in (1.0, 20.0):
        key = f"bw_end_GBps_at_{lat:g}us"
        if free <= 0 or f(bw_hi, lat) <= 0:
            out[key] = "" if free <= 0 else "no bandwidth suffices"
        elif f(bw_lo, lat) > 0:
            out[key] = "below sweep"
        else:
            out[key] = _bisect(lambda bw: f(bw, lat), bw_hi, bw_lo, log=True)
    return out


# The three named splits on 8 GPUs against the prompt length. The prefill batch candidates keep
# B x S near the largest that fits (the simulator keeps logits for every prompt token).
SYSTEM_PROMPTS = (1024, 2048, 4096, 8192, 16384, 32768)
GAIN_END_PREFILL_CANDIDATES = {1024: PREFILL_CANDIDATES[1024], 2048: (4, 8, 16, 24, 32), 4096: (2, 4, 8, 12, 16),
                         8192: (1, 2, 4, 6, 8), 16384: (1, 2, 3, 4), 32768: PREFILL_CANDIDATES[32768]}
SYSTEM_PROMPT_LINKS = ((400.0, 1.0), (25.0, 20.0))  # the slide's fastest and slowest link


def study_gain_end_system_prompt(out: Path) -> Path:
    """Unified, P/D and three pools (plus the best split) on 8 GPUs against the prompt length."""
    prefill_runs([(sw.Setup(prompt=p, switches=sw.realism(r)), b)
                  for r in (False, True) for p, cands in GAIN_END_PREFILL_CANDIDATES.items() for b in cands])
    rows = []
    for real in (False, True):
        for prompt, output in itertools.product(SYSTEM_PROMPTS, GAIN_END_OUTPUTS):
            base = sw.Setup(prompt=prompt, output=output, switches=sw.realism(real))
            p1, t1 = prefill_batch(base, GAIN_END_PREFILL_CANDIDATES[prompt])
            unified = unified_system(_no_link(base), prompt, output, "single", p1, t1)
            for bw, lat in SYSTEM_PROMPT_LINKS:
                s = base.with_(link_bw_GBps=bw, link_latency_us=lat)
                tag = {"realism": int(real), "prompt": prompt, "output": output, "bw_GBps": bw, "latency_us": lat}
                rows.append({**tag, "setup": "8 single (unified)", "overlap": "", **unified})
                rows.append({**tag, "setup": "2P+6D", "overlap": "", **_named_pool(s, prompt, output, "2P+6D", False, p1, t1)})
                for ov in (False, True):
                    rows.append({**tag, "setup": "2P+3A+3F", "overlap": int(ov),
                                 **_named_pool(s, prompt, output, "2P+3A+3F", ov, p1, t1)})
                rows.append({**tag, "setup": "best split, no AFD", "overlap": "",
                             **best_split(s, prompt, output, False, False, p1, t1)})
                for ov in (False, True):
                    rows.append({**tag, "setup": "best split, AFD allowed", "overlap": int(ov),
                                 **best_split(s, prompt, output, ov, True, p1, t1)})
    return sw.write_csv(rows, out / "system_prompt.csv")


def study_gain_end_tpot(out: Path) -> Path:
    """Decode time per token of each architecture at one fixed batch, on the slide's four links.

    The batch is the largest every architecture can hold per decode worker: one GPU's largest batch
    (the attention GPU of an AFD pair holds more). Unified and P/D decode on the same single GPU, so
    their TPOT is the same; only the AFD pair depends on the link.
    """
    rows = []
    for real in (False, True):
        for prompt, output in itertools.product((1024, 32768), GAIN_END_OUTPUTS):
            base = sw.Setup(prompt=prompt, output=output, switches=sw.realism(real))
            nb = _no_link(base)
            batch = bmax(nb.with_(side="both"))
            single = single_gpu(nb, batch)
            for bw, lat in SLIDE_LINKS:
                s = base.with_(link_bw_GBps=bw, link_latency_us=lat)
                tag = {"realism": int(real), "prompt": prompt, "output": output, "bw_GBps": bw, "latency_us": lat,
                       "batch_per_worker": batch}
                for arch in ("Unified", "P/D"):
                    rows.append({**tag, "architecture": arch, "overlap": "", "tpot_ms": single.avg_s * 1e3, **single.row()})
                for ov in (False, True):
                    p = afd(s, 1, 1, batch, overlap=ov)
                    rows.append({**tag, "architecture": "Three pools", "overlap": int(ov), "tpot_ms": p.avg_s * 1e3, **p.row()})
    return sw.write_csv(rows, out / "tpot.csv")


def study_gain_end(out: Path = sw.RESULTS / "gain_end") -> Path:
    """Where the gain ends as transfer time or prompt length grows (the slide's red line)."""
    study_gain_end_link(out)
    study_gain_end_prompt(out)
    study_gain_end_system(out)
    study_gain_end_system_prompt(out)
    study_gain_end_tpot(out)
    return out


# ---------------------------------------------------------------------------- the 1A + 1F pair
#
# TTFT and TPOT of one attention GPU + one FFN GPU (the PROJECTS.md setup), with and without overlap,
# against batch, prompt, output and link, next to one GPU at the same batch.
#
# * TPOT: mean of the first and last decode steps (the step time is linear in context), as the required evaluation's
#   decode time / O.
# * TTFT (as the required evaluation and run_perf.py): prefill + the exposed KV handoff + the first decode
#   step, with a static batch: decoding starts when the whole batch is prefilled and its KV has
#   landed. A batch larger than the largest prefill candidate (GAIN_END_PREFILL_CANDIDATES) is prefilled in
#   ceil(B / B_P) chunks of B_P, the largest candidate that fits in memory (the simulator keeps
#   logits for every prompt token), as in the 8-GPU unified setup. Batches up to the largest candidate are
#   prefilled in one run, as the required evaluation does at B = 32 (``prefill_fits_one_gpu`` = 0 when that run is over
#   memory).
# * AFD is three GPUs, prefill + attention + FFN: the prefill GPU streams each layer's KV to the
#   attention GPU over the AFD link while it computes the next layer, chunk after chunk
#   (``kv_handoff_exposed``). One GPU prefills its own batch, with no handoff.
# * tok/s per GPU counts decode GPUs only.

PAIR_PROMPTS = (1024, 2048, 4096, 8192, 16384, 32768)
PAIR_OUTPUTS = (32, 128, 256)
PAIR_BATCHES = (1, 8, 32, 64, 128, 256, 512)
# Every bandwidth at every latency, down to where the transfer stops hiding behind compute (it
# includes the slide's four links), plus the required 100 GB/s / 5 µs.
PAIR_BANDWIDTHS_GBPS = (0.1, 0.25, 0.5, 1.0, 2.5, 10.0, 25.0, 100.0, 400.0)
PAIR_LATENCIES_US = (1.0, 10.0, 20.0)
PAIR_REQUIRED_LINK = (100.0, 5.0)
DP_EP_DESIGN = "DP attention + EP2"
R_PROMPT_2K = 2048  # the link panels' prompt
# Latency alone at the required 100 GB/s, for the latency panel.
PAIR_LAT_SWEEP_US = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0)
PAIR_LINKS = tuple(dict.fromkeys(tuple(itertools.product(PAIR_BANDWIDTHS_GBPS, PAIR_LATENCIES_US)) + (PAIR_REQUIRED_LINK,)
                                + tuple((PAIR_REQUIRED_LINK[0], lat) for lat in PAIR_LAT_SWEEP_US)))


def pair_batches(base: sw.Setup) -> Tuple[List[int], int]:
    """The batch grid up to the attention GPU's largest batch. Both largest batches (the attention
    GPU's and one GPU's) are included, so each design's best throughput is on the grid."""
    lim = bmax(_no_link(base).with_(side="attention"))
    lim_single = bmax(_no_link(base).with_(side="both"))
    return sorted({b for b in PAIR_BATCHES if b <= lim} | {lim, min(lim_single, lim)}), lim


def chunked_prefill(batch: int, p_batch: int, t_p_batch: float, t_small: Optional[float]) -> Tuple[float, int, int]:
    """(prefill seconds for ``batch``, number of chunks, size of the last chunk). With ``t_small`` the
    batch is one run; otherwise chunks of ``p_batch``, each taking ``t_p_batch``."""
    if t_small is not None:
        return t_small, 1, batch
    chunks = math.ceil(batch / p_batch)
    return chunks * t_p_batch, chunks, batch - (chunks - 1) * p_batch


def study_pair(out: Path = sw.RESULTS / "pair") -> Path:
    """TTFT and TPOT of the 1A + 1F pair (overlap and no overlap) and of one GPU."""
    plan, jobs = [], []
    for real in (False, True):
        for prompt, output in itertools.product(PAIR_PROMPTS, PAIR_OUTPUTS):
            base = sw.Setup(prompt=prompt, output=output, switches=sw.realism(real))
            batches, lim = pair_batches(base)
            plan.append((real, prompt, output, base, batches, lim))
            cands = GAIN_END_PREFILL_CANDIDATES[prompt]
            jobs += [(base, b) for b in cands]
            jobs += [(base, b) for b in batches if b <= cands[-1]]  # small batches: one prefill run each
            # DP attention + EP2: each GPU prefills half the batch (moe_dp=2 runs are per GPU).
            for ep, ep_batches in _pair_dp_ep_plan(real, base):
                jobs += [(ep, b) for b in cands]
                jobs += [(ep, b // 2) for b in ep_batches if b // 2 <= cands[-1]]
    prefill_runs(jobs)
    rows = []
    for real, prompt, output, base, batches, lim in plan:
        nb = _no_link(base)
        lim_single = bmax(nb.with_(side="both"))
        cands = GAIN_END_PREFILL_CANDIDATES[prompt]
        p_batch, t_p = prefill_batch(base, cands)
        for b in batches:
            t_small, fits = prefill(base, b) if b <= cands[-1] else (None, True)
            t_pre, chunks, last = chunked_prefill(b, p_batch, t_p, t_small)
            # The chunks the prefill GPU runs, and the run whose split prices each of them.
            if chunks == 1:
                chunk_sizes, split = [b], prefill_split(base, b)
            else:
                chunk_sizes, split = [p_batch] * (chunks - 1) + [last], prefill_split(base, p_batch)
            tag = {"realism": int(real), "prompt": prompt, "output": output, "batch": b,
                   "b_max_attention_gpu": lim, "b_max_single_gpu": lim_single,
                   "prefill_batch": b if chunks == 1 else p_batch, "prefill_chunks": chunks, "prefill_s": t_pre,
                   "prefill_fits_one_gpu": int(fits)}
            if b <= lim_single:
                p = single_gpu(nb, b)
                rows.append({**tag, "design": "1 GPU", "overlap": "", "bw_GBps": "", "latency_us": "",
                             "tpot_ms": p.avg_s * 1e3, "first_step_ms": p.first_s * 1e3, "last_step_ms": p.last_s * 1e3,
                             "ttft_s": t_pre + p.first_s, "kv_handoff_exposed_s": 0.0,
                             "kv_layer_message_s": 0.0, "tok_s": b / p.avg_s, "tok_s_per_gpu": b / p.avg_s,
                             "tA_us": p.parts["tA_us"], "tF_us": p.parts["tF_us"], "tc_us": 0.0})
            for bw, lat in PAIR_LINKS:
                s = base.with_(link_bw_GBps=bw, link_latency_us=lat)
                link = (bw * 1e9, lat * 1e-6)
                exposed = kv_handoff_exposed(nb, prompt, chunk_sizes, split, link)
                message = kv_layer_message_s(nb, prompt, chunk_sizes[0], link)
                for ov in (False, True):
                    p = afd(s, 1, 1, b, overlap=ov)
                    rows.append({**tag, "design": "AFD 1A+1F", "overlap": int(ov), "bw_GBps": bw, "latency_us": lat,
                                 "tpot_ms": p.avg_s * 1e3, "first_step_ms": p.first_s * 1e3, "last_step_ms": p.last_s * 1e3,
                                 "ttft_s": t_pre + exposed + p.first_s, "kv_handoff_exposed_s": exposed,
                                 "kv_layer_message_s": message, "tok_s": b / p.avg_s, "tok_s_per_gpu": b / p.avg_s / 2,
                                 "tA_us": p.parts["tA_us"], "tF_us": p.parts["tF_us"], "tc_us": p.parts["tc_us"]})
        rows += _pair_dp_ep_rows(real, prompt, output, base, lim, lim_single)
    return sw.write_csv(rows, out / "pair.csv")


def pair_dp_ep_batches(base: sw.Setup) -> Tuple[List[int], int]:
    """DP attention + EP2 batches (sequences on both GPUs, even): the pair grid and 2, up to its limit."""
    lim = design_bmax(_no_link(base))["dp_ep2"]
    return sorted({b for b in PAIR_BATCHES + (2,) if b % 2 == 0 and b <= lim} | {lim}), lim


def _pair_dp_ep_plan(real: bool, base: sw.Setup) -> List[Tuple[sw.Setup, List[int]]]:
    """DP attention + EP2's runs: (setup with its EP link set, batches). Its all-to-all uses the same
    link as the AFD pair. Every batch at the required link (the batch and prompt panels); at the
    other links only batch 32 and its largest batch, at prompt 2K, realism on (the link panels)."""
    batches, lim = pair_dp_ep_batches(base)
    plan = []
    for bw, lat in PAIR_LINKS:
        ep = base.with_(moe_dp=2, ep_bw_GBps=bw, ep_latency_us=lat)
        if (bw, lat) == PAIR_REQUIRED_LINK:
            plan.append((ep, batches))
        elif real and base.prompt == R_PROMPT_2K:
            plan.append((ep, sorted({b for b in (32, lim) if b <= lim})))
    return plan


def _pair_dp_ep_rows(real: bool, prompt: int, output: int, base: sw.Setup, lim_att: int, lim_single: int) -> List[Dict]:
    """DP attention + EP2 next to the pair, on the same link. Each GPU prefills half the batch (the
    simulator's moe_dp=2 run with its EP link set to the swept link, chunked like the others), then
    decodes it (composed dp_ep, its all-to-all priced on the same link)."""
    nb = _no_link(base)
    _, lim = pair_dp_ep_batches(base)
    cands = GAIN_END_PREFILL_CANDIDATES[prompt]
    rows = []
    for ep, batches in _pair_dp_ep_plan(real, base):
        bw, lat = ep.ep_bw_GBps, ep.ep_latency_us
        p_batch, t_p = prefill_batch(ep, cands)
        for b in batches:
            half = b // 2
            t_small, fits = prefill(ep, half) if half <= cands[-1] else (None, True)
            t_pre, chunks, _ = chunked_prefill(half, p_batch, t_p, t_small)
            p = dp_ep(nb, b, link=(bw * 1e9, lat * 1e-6))
            rows.append({"realism": int(real), "prompt": prompt, "output": output, "batch": b,
                         "b_max_attention_gpu": lim_att, "b_max_single_gpu": lim_single, "b_max_dp_ep2": lim,
                         "prefill_batch": half if chunks == 1 else p_batch, "prefill_chunks": chunks,
                         "prefill_s": t_pre, "prefill_fits_one_gpu": int(fits), "design": DP_EP_DESIGN,
                         "overlap": "", "bw_GBps": bw, "latency_us": lat, "tpot_ms": p.avg_s * 1e3,
                         "first_step_ms": p.first_s * 1e3, "last_step_ms": p.last_s * 1e3,
                         "ttft_s": t_pre + p.first_s, "kv_handoff_exposed_s": 0.0, "kv_layer_message_s": 0.0,
                         "tok_s": b / p.avg_s, "tok_s_per_gpu": b / p.avg_s / 2,
                         "tA_us": p.parts["tA_us"], "tF_us": p.parts["tF_us"], "tc_us": p.parts["tc_us"]})
    return rows


def main(argv: Optional[List[str]] = None) -> None:
    studies = {"two_gpu": study_two_gpu, "context": study_context, "link": study_link, "mn": study_mn, "microbatch": study_microbatch, "hardware": study_hardware,
               "eight_gpu": study_eight_gpu, "dense": study_dense, "gain_end": study_gain_end, "pair": study_pair}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=sorted(studies) + ["all"])
    args = parser.parse_args(argv)
    for name in (sorted(studies) if args.study == "all" else [args.study]):
        print(f"{name}: {studies[name]().relative_to(sw.ROOT)}")


if __name__ == "__main__":
    main()
