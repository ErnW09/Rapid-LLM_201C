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
        if corrected:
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


def study_mn(out: Path = sw.RESULTS / "mn") -> Path:
    """F5: m attention GPUs : one FFN group of n GPUs. Realism on; stock contrast at B = 32 and B_max."""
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
    return sw.write_csv(rows, out / "mn.csv")


def main(argv: Optional[List[str]] = None) -> None:
    studies = {"c1": study_c1, "c2": study_c2, "c3": study_c3, "mn": study_mn}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=sorted(studies) + ["all"])
    args = parser.parse_args(argv)
    for name in (sorted(studies) if args.study == "all" else [args.study]):
        print(f"{name}: {studies[name]().relative_to(sw.ROOT)}")


if __name__ == "__main__":
    main()
