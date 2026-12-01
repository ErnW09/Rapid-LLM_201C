"""Project 1 (AFD): sweep driver and simulator access layer.

Three ways to get numbers out of RAPID-LLM, from fastest to slowest:

* ``breakdown(...)``: the per-layer decode terms (tA, tF and their parts, tc, h) for one decode
  step, read in-process from ``_build_decode_transformer_results``. Milliseconds per point.
* ``decode_peak_gib(...)`` / ``b_max(...)``: the decode memory peak (the decode half of
  ``llm_util.estimate_inference_memory``, without the slow prefill part) and the largest batch
  whose decode peak fits on the GPU. About a second per peak.
* ``full_run(...)``: a complete ``run_perf.py`` run in a subprocess (prefill, sampled decode steps,
  memory), parsed from its output. 15 to 60 s per run. Used for the required evaluation and
  spot checks.

Parallelism variants (``tp``, ``pp``, ``moe_dp``) are set on the parsed hardware config in memory,
so no hardware YAML is written or edited. Every CSV row records the git commit and every input.

CLI (run_all.py runs these for you):
    python afd_sweep.py required          # required evaluation: results/required/*.csv
    python afd_sweep.py required_tables   # print its tables from those CSVs
    python afd_sweep.py slide_numbers     # the instructor's numbers: results/slide_numbers/
    python afd_sweep.py validation        # against published A100 measurements: results/validation/
"""

from __future__ import annotations

import argparse
import copy
import csv
import functools
import math
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import llm_util  # noqa: E402
from inference_timing import TimeCalculationLLMInference  # noqa: E402
from llm_execution import LLMExecutionDispatcher  # noqa: E402
from memory_estimation import MemoryEstimator  # noqa: E402

GIB = 2.0 ** 30
RESULTS = ROOT / "results"

MODELS = {
    "qwen3_30b_a3b": "configs/model-config/course_project/qwen3_30b_a3b_inf.yaml",
    "llama3_8b": "configs/model-config/course_project/Llama3.1-8B_inf.yaml",
    "qwen3_16x6144_top1": "configs/model-config/afd_variants/qwen3_30b_a3b_16x6144_top1.yaml",
}

# Published A100 measurements for the validation: (label, batch, prompt, output, ms per token).
VALIDATION_MEASURED = (
    ("A1 blog: A100-SXM4-80GB, SGLang, concurrency 2, 512 in / 128 out", 2, 512, 128, 9.10),
    ("A2 EVICT paper: A100 SXM4 80GB, SGLang, batch 1 (lengths not stated; 512/128 assumed)", 1, 512, 128, 1e3 / 144.46),
)
HARDWARE = {
    "a100": "configs/hardware-config/course_project/a100_80GB_1gpu.yaml",
    "a100_tp2": "configs/hardware-config/course_project/a100_80GB.yaml",
    "h100": "configs/hardware-config/course_project/H100_SXM5_80GB.yaml",
    "a100_2x_capacity": "configs/hardware-config/afd_whatif/a100_80GB_1gpu_2x_capacity.yaml",
    "a100_3x_bandwidth": "configs/hardware-config/afd_whatif/a100_80GB_1gpu_3x_bandwidth.yaml",
}

# The realism setting used for conclusions: fused MoE launch and active experts only.
STOCK: Dict[str, bool] = {"moe_single_launch": False, "moe_active_experts": False}
REALISM: Dict[str, bool] = {"moe_single_launch": True, "moe_active_experts": True}

# Required evaluation (PROJECTS.md): B = 32, prompt 2048, output 128 and 256, 100 GB/s, 5 us.
R_BATCH = 32
R_PROMPT = 2048
R_OUTPUTS = (128, 256)
R_SIDES = ("both", "attention", "ffn", "no_overlap", "overlap")


@dataclass(frozen=True)
class Setup:
    """Everything that selects a simulator configuration, except the batch and the context."""

    model: str = "qwen3_30b_a3b"
    hw: str = "a100"
    prompt: int = R_PROMPT
    output: int = 256
    side: str = "both"
    switches: Tuple[Tuple[str, bool], ...] = tuple(sorted(STOCK.items()))
    link_bw_GBps: float = 100.0
    link_latency_us: float = 5.0
    tp: Optional[int] = None
    pp: Optional[int] = None
    moe_dp: Optional[int] = None
    # The hardware's expert-parallel link (DP attention + EP all-to-all), GB/s and µs; None keeps the YAML's.
    ep_bw_GBps: Optional[float] = None
    ep_latency_us: Optional[float] = None

    def __post_init__(self):
        # Accept a dict of switches; store a sorted tuple so Setup stays hashable (it keys caches).
        if isinstance(self.switches, dict):
            object.__setattr__(self, "switches", tuple(sorted(self.switches.items())))

    @property
    def seq_len(self) -> int:
        return self.prompt + self.output

    def project(self) -> Dict[str, object]:
        return {
            "afd_side": self.side,
            "afd_link_bw_GBps": self.link_bw_GBps,
            "afd_link_latency_us": self.link_latency_us,
            **dict(self.switches),
        }

    def with_(self, **changes) -> "Setup":
        if "switches" in changes and isinstance(changes["switches"], dict):
            changes["switches"] = tuple(sorted(changes["switches"].items()))
        fields = {**self.__dict__, **changes}
        return Setup(**fields)

    def record(self) -> Dict[str, object]:
        """Flat provenance columns for a CSV row."""
        sw = dict(self.switches)
        return {
            "model": self.model,
            "model_yaml": MODELS.get(self.model, self.model),
            "hw": self.hw,
            "hw_yaml": HARDWARE.get(self.hw, self.hw),
            "tp_override": "" if self.tp is None else self.tp,
            "pp_override": "" if self.pp is None else self.pp,
            "moe_dp_override": "" if self.moe_dp is None else self.moe_dp,
            "prompt": self.prompt,
            "output": self.output,
            "afd_side": self.side,
            "moe_single_launch": int(bool(sw.get("moe_single_launch", False))),
            "moe_active_experts": int(bool(sw.get("moe_active_experts", False))),
            "link_bw_GBps": self.link_bw_GBps,
            "link_latency_us": self.link_latency_us,
        }


def realism(on: bool) -> Tuple[Tuple[str, bool], ...]:
    return tuple(sorted((REALISM if on else STOCK).items()))


def _path(key_or_path: str, table: Dict[str, str]) -> Path:
    rel = table.get(key_or_path, key_or_path)
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def _hw_with_overrides(setup: Setup) -> Optional[Dict[str, object]]:
    """The hardware YAML as a dict with this setup's overrides, or None when it has none."""
    if all(v is None for v in (setup.tp, setup.pp, setup.moe_dp, setup.ep_bw_GBps, setup.ep_latency_us)):
        return None
    with open(_path(setup.hw, HARDWARE)) as f:
        hw = yaml.safe_load(f)
    par = hw["parallelism"]
    if setup.tp is not None:
        par["tp"] = int(setup.tp)
    if setup.pp is not None:
        par["pp"] = int(setup.pp)
    if setup.moe_dp is not None:
        par["inference"]["moe_dp"] = int(setup.moe_dp)
    for dim in hw["network"]["dimensions"]:
        if "ep" in dim.get("parallelisms", []):
            if setup.ep_bw_GBps is not None:
                dim["topology"]["bandwidth"] = float(setup.ep_bw_GBps) * 1e9  # bytes/s (a number, not "GB")
            if setup.ep_latency_us is not None:
                dim["topology"]["latency"] = float(setup.ep_latency_us) * 1e-6
    return hw


def _load_configs(setup: Setup, batch: int):
    hw_path = _path(setup.hw, HARDWARE)
    if setup.ep_bw_GBps is not None or setup.ep_latency_us is not None:
        hw_path = Path(tempfile.mkdtemp(prefix="afd_hw_")) / "hardware.yaml"
        with open(hw_path, "w") as f:
            yaml.safe_dump(_hw_with_overrides(setup), f, sort_keys=False)
    hw = config.parse_config(str(hw_path), config_type="hardware")
    model = config.parse_config(str(_path(setup.model, MODELS)), config_type="LLM")
    mc = model.model_config
    mc.global_batch_size = int(batch)
    if hasattr(mc, "batch_size"):
        mc.batch_size = int(batch)
    mc.seq_len = int(setup.seq_len)
    mc.decode_len = int(setup.output)
    sch = hw.sch_config
    if setup.tp is not None:
        sch.tp = int(setup.tp)
    if setup.pp is not None:
        sch.pp = int(setup.pp)
    if setup.moe_dp is not None:
        sch.inference.moe_dp = int(setup.moe_dp)
    model.project_param = {**(getattr(model, "project_param", None) or {}), **setup.project()}
    config.validate_configs(hw, model)
    return hw, model


@functools.lru_cache(maxsize=256)
def _timing(setup: Setup) -> TimeCalculationLLMInference:
    """One timing object per Setup. The batch and context are passed per call, not stored."""
    hw, model = _load_configs(setup, R_BATCH)
    tc = TimeCalculationLLMInference(hw, model, "LLM", output_dir=tempfile.mkdtemp(prefix="afd_sweep_"))
    tc.project_param = {**tc.project_param, **setup.project()}
    return tc


def decode_shapes(tc, batch: int, context: int):
    return llm_util.process_decode_gemm_shapes(
        tc,
        batch_size=batch,
        current_seq_len=context,
        d_model=tc.hidden_dim,
        num_heads=tc.num_heads,
        kv_heads=tc.kv_heads,
        intermediate_size=tc.moe_intermediate_size if tc.use_moe else tc.intermediate_size,
        vocab_size=tc.vocab_size,
        model_type=tc.model_type,
        query_tokens=1,
    )


def context_for(setup: Setup, step: str) -> int:
    """Context length of the first or last decode step (as run_perf samples them)."""
    if step == "first":
        return setup.prompt + 1
    if step == "last":
        return setup.seq_len
    raise ValueError(step)


def breakdown(setup: Setup, batch: int, step: str = "first", context: Optional[int] = None) -> Dict[str, float]:
    """Terms for one decode step, in seconds (per layer, except h per step), plus the step time.

    Returns the keys of ``afd_breakdown`` plus ``layers`` (number of layers of that kind),
    ``context`` and ``step_s`` = layers x layer + head, which is this side's decode step time.
    """
    tc = _timing(setup)
    ctx = int(context if context is not None else context_for(setup, step))
    use_moe = bool(tc.use_moe and any(getattr(tc, "moe_layer_mask", []) or []))
    timings, _ = tc._build_decode_transformer_results(
        batch_size=int(batch),
        total_seq_len=ctx,
        use_moe_layer=use_moe,
        gemm_shapes=decode_shapes(tc, int(batch), ctx),
    )
    kind = "moe" if use_moe else "dense"
    d = dict(tc.afd_breakdown[kind])
    d["layers"] = float(tc.num_layers)
    d["context"] = float(ctx)
    d["step_s"] = d["layers"] * d["layer"] + d["head"]
    # Communication time of each operation (TP reductions, MoE dispatch/combine), per layer.
    for name, op in timings.items():
        fwd = getattr(op, "forward", None)
        if fwd is not None and getattr(fwd, "comm_time", 0.0):
            d[f"comm_{name}"] = float(fwd.comm_time)
    return d


def decode_peak_gib(setup: Setup, batch: int) -> float:
    """Decode memory peak per GPU at the last decode step (the decode half of estimate_inference_memory)."""
    hw, model = _load_configs(setup, batch)
    with tempfile.TemporaryDirectory(prefix="afd_mem_") as out:
        tc = TimeCalculationLLMInference(hw, model, "LLM", output_dir=out)
        tc.project_param = {**tc.project_param, **setup.project()}
        b = tc._effective_transformer_batch()
        seq_len = setup.seq_len
        shapes = llm_util.process_decode_gemm_shapes(
            tc,
            batch_size=b,
            current_seq_len=seq_len,
            d_model=tc.hidden_dim,
            num_heads=tc.num_heads,
            kv_heads=tc.kv_heads,
            intermediate_size=tc.moe_intermediate_size if tc.use_moe else tc.intermediate_size,
            vocab_size=tc.vocab_size,
            model_type=tc.model_type,
        )
        graphs, _ = tc.prepare_decode_graphs(batch_size=b, total_seq_len=seq_len, gemm_shapes=shapes)
        (pipe_g, pipe_root, _, _, tr_g, tr_f, tr_b, moe_g, moe_f, moe_b, inter) = graphs
        root = LLMExecutionDispatcher(
            time_calc=tc,
            pipeline_graph=pipe_g,
            pipeline_root=pipe_root,
            interconnect_params=inter,
            transformer_graph=tr_g,
            transformer_forward_root=tr_f,
            transformer_backward_root=tr_b,
            moe_transformer_graph=moe_g,
            moe_transformer_forward_root=moe_f,
            moe_transformer_backward_root=moe_b,
        ).build_flattened_root_for_memory()
        est = MemoryEstimator(tc)
        data = est.build_memory_data(
            mode="inference",
            batch_size=b,
            seq_len=1,
            gemm_shapes=shapes,
            kv_cache_tokens=0 if getattr(tc, "disable_kv_cache", False) else seq_len,
            afd_side=setup.side,
        )
        tc.pipeline_graph = pipe_g
        _, peak = est.simulate_peak(root, data, mode="inference", filename=None)
    return float(peak)


def capacity_gib(setup: Setup) -> float:
    hw = config.parse_config(str(_path(setup.hw, HARDWARE)), config_type="hardware")
    return float(hw.tech_config.DRAM.size) / GIB


def b_max(setup: Setup, verify_limit: int = 20_000) -> Tuple[int, Dict[str, float]]:
    """Largest batch whose decode peak fits on one GPU of ``setup``.

    The decode peak is linear in B (KV cache and activations). Fit it at B = 32 and 64, then step
    by one batch at a time around the estimate until peak(B) fits and peak(B + 1) does not. Above
    ``verify_limit`` the linear estimate is returned unverified (the FFN GPU's limit is ~486,000).
    """
    cap = capacity_gib(setup)
    p32, p64 = decode_peak_gib(setup, 32), decode_peak_gib(setup, 64)
    slope = (p64 - p32) / 32.0
    info = {"capacity_gib": cap, "peak_b32_gib": p32, "slope_mib_per_seq": slope * 1024.0, "verified": 0}
    if slope <= 0:
        return -1, info
    est = int(math.floor(32 + (cap - p32) / slope))
    if est > verify_limit:
        info["peak_at_bmax_gib"] = p32 + slope * (est - 32)
        return est, info
    b = max(1, est)
    peak = decode_peak_gib(setup, b)
    while peak > cap and b > 1:
        b -= 1
        peak = decode_peak_gib(setup, b)
    while True:
        nxt = decode_peak_gib(setup, b + 1)
        if nxt > cap:
            break
        b, peak = b + 1, nxt
    info.update(peak_at_bmax_gib=peak, verified=1)
    return b, info


# ---------------------------------------------------------------------------- full runs

_RE = {
    "step": re.compile(r"\[decode\] sample step (\d+): seq_len=(\d+), time=([0-9.eE+-]+)s"),
    "times": re.compile(r"\[prefill\] time: ([0-9.eE+-]+)s, \[decode\] time: ([0-9.eE+-]+)s, \[total\] time: ([0-9.eE+-]+)s"),
    "gpus": re.compile(r"effective total GPUs = (\d+)"),
    "afd": re.compile(r"^\[afd\] step (\d+): (.*)$"),
    "afd_peak": re.compile(r"AFD (\w+) GPU decode peak: ([0-9.]+) GiB"),
    "warn_peak": re.compile(r"\[WARN\] Peak memory exceeds capacity by ([0-9.]+) GiB"),
    "ttft": re.compile(r"LLM time to first token: ([0-9.eE+-]+)s"),
    "prefill_split": re.compile(r"^\[prefill\] split: (.*)$"),
    "kv_handoff": re.compile(r"^\[afd\] kv handoff: .*exposed_s=([0-9.eE+-]+)"),
}


def _prefill_split(fields: Dict[str, str]) -> Dict[str, object]:
    """The ``[prefill] split`` line as embedding / per-layer list / head (seconds). The line gives the
    first and last layer and the sum; the AFD studies' models have identical layers, which is checked."""
    n = int(fields["layers"])
    first, last, total = (float(fields[k]) for k in ("layer_first_s", "layer_last_s", "layers_sum_s"))
    if first != last or abs(total - n * first) > 1e-9 * max(1.0, total):
        raise NotImplementedError(f"prefill layers are not identical: {fields}")
    return {"embedding": float(fields["embedding_s"]), "layers": [first] * n, "head": float(fields["head_s"])}


def parse_run_output(text: str) -> Dict[str, object]:
    """Parse the lines of a run_perf.py inference run that the AFD study needs."""
    out: Dict[str, object] = {"steps": {}, "afd": {}}
    for line in text.splitlines():
        line = line.strip()
        m = _RE["step"].search(line)
        if m:
            out["steps"][int(m.group(1))] = {"seq_len": int(m.group(2)), "time_s": float(m.group(3))}
            continue
        m = _RE["times"].search(line)
        if m:
            out["prefill_s"], out["decode_s"], out["total_s"] = map(float, m.groups())
            continue
        m = _RE["gpus"].search(line)
        if m:
            out["gpus"] = int(m.group(1))
            continue
        m = _RE["afd"].match(line)
        if m:
            fields = dict(kv.split("=", 1) for kv in m.group(2).split() if "=" in kv)
            out["afd"][int(m.group(1))] = fields
            continue
        m = _RE["afd_peak"].search(line)
        if m:
            out["afd_side_peak_gib"] = float(m.group(2))
            continue
        m = _RE["warn_peak"].search(line)
        if m:
            out["over_capacity_gib"] = float(m.group(1))
            continue
        m = _RE["ttft"].search(line)
        if m:
            out["sim_ttft_s"] = float(m.group(1))
            continue
        m = _RE["prefill_split"].match(line)
        if m:
            out["prefill_split"] = _prefill_split(dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv))
            continue
        m = _RE["kv_handoff"].match(line)
        if m:
            out["kv_handoff_exposed_s"] = float(m.group(1))
    return out


def _write_yaml_overrides(setup: Setup, batch: int, workdir: Path) -> Tuple[Path, Path]:
    with open(_path(setup.model, MODELS)) as f:
        model = yaml.safe_load(f)
    mp = model["model_param"]
    mp["global_batch_size"] = int(batch)
    mp["seq_len"] = int(setup.seq_len)
    mp["decode_len"] = int(setup.output)
    model.setdefault("project_param", {}).update(setup.project())
    model_path = workdir / "model.yaml"
    with open(model_path, "w") as f:
        yaml.safe_dump(model, f, sort_keys=False)
    hw_path = _path(setup.hw, HARDWARE)
    hw = _hw_with_overrides(setup)
    if hw is not None:
        hw_path = workdir / "hardware.yaml"
        with open(hw_path, "w") as f:
            yaml.safe_dump(hw, f, sort_keys=False)
    return model_path, hw_path


def full_run(setup: Setup, batch: int) -> Dict[str, object]:
    """Run run_perf.py on ``setup`` in a private working directory and parse its output."""
    with tempfile.TemporaryDirectory(prefix="afd_run_") as tmp:
        work = Path(tmp)
        model_path, hw_path = _write_yaml_overrides(setup, batch, work)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "run_perf.py"), "--hardware_config", str(hw_path), "--model_config", str(model_path)],
            cwd=work,
            capture_output=True,
            text=True,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"run_perf failed for {setup} B={batch}:\n{proc.stderr[-2000:]}")
    parsed = parse_run_output(proc.stdout)
    parsed["batch"] = int(batch)
    return parsed


def _full_run_job(args):
    setup, batch = args
    return setup, batch, full_run(setup, batch)


def full_runs(jobs: Iterable[Tuple[Setup, int]], workers: int = 6):
    jobs = list(jobs)
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as pool:
        return list(pool.map(_full_run_job, jobs))


# ---------------------------------------------------------------------------- CSV

@functools.lru_cache(maxsize=1)
def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        # Regenerating results/ rewrites committed CSVs; that must not mark the code as dirty.
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def write_csv(rows: List[Dict[str, object]], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["git_commit"] + keys)
        w.writeheader()
        for r in rows:
            w.writerow({"git_commit": git_commit(), **{k: _fmt(r.get(k, "")) for k in keys}})
    return path


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.9g}"
    return v


# ---------------------------------------------------------------------------- studies

def required_row(setup: Setup, batch: int, res: Dict[str, object]) -> Dict[str, object]:
    """One row of the required runs, from a parsed full run.

    TTFT follows the simulator (``calc_total_inference_time`` in inference_timing.py): prefill emits
    no token, so the first token comes out of decode step 0. AFD is three GPUs (prefill, attention,
    FFN): the prefill GPU streams each layer's KV to the attention GPU, and TTFT =
    prefill + the part of that handoff prefill does not hide + step 0. One GPU has no handoff. The O
    decode steps make the O output tokens; ms per token is decode time / O (every step, step 0
    included), which is also what tok/s is built from. tok/s per GPU counts decode GPUs only: the
    prefill GPU's share is a system question (the 8-GPU and gain-end studies).
    """
    steps = res["steps"]
    first = steps[min(steps)]["time_s"]
    last = steps[max(steps)]["time_s"]
    # The [afd] lines carry the same step times with more digits (ms, 4 decimals).
    if res["afd"]:
        first = float(res["afd"][min(res["afd"])]["step_ms"]) / 1e3
        last = float(res["afd"][max(res["afd"])]["step_ms"]) / 1e3
    avg = res["decode_s"] / setup.output
    gpus = 1 if setup.side in ("both", "attention", "ffn") else 2  # decode GPUs
    handoff = float(res.get("kv_handoff_exposed_s", 0.0))
    ttft = res["prefill_s"] + handoff + first
    # run_perf.py prints the same TTFT, rounded to 10 ms.
    if "sim_ttft_s" in res and abs(ttft - res["sim_ttft_s"]) > 0.0051:
        raise RuntimeError(f"TTFT {ttft:.4f} s disagrees with run_perf's {res['sim_ttft_s']} s for {setup}")
    return {
        **setup.record(),
        "batch": batch,
        "step_first_ms": first * 1e3,
        "step_last_ms": last * 1e3,
        "step_avg_ms": avg * 1e3,
        "decode_s": res["decode_s"],
        "prefill_s": res["prefill_s"],
        "total_s": res["total_s"],
        "tok_per_s": batch / avg,
        "gpus": gpus,
        "tok_per_s_per_gpu": batch / avg / gpus,
        "ttft_s": ttft,
        "kv_handoff_exposed_s": handoff,
        "over_capacity_gib": res.get("over_capacity_gib", 0.0),
        "afd_side_decode_peak_gib": res.get("afd_side_peak_gib", ""),
    }


def study_required(workers: int = 6) -> Dict[str, Path]:
    """Required evaluation (R): 2 outputs x 5 modes, full runs, plus per-layer terms and memory."""
    base = Setup()
    jobs = [(base.with_(output=o, side=s), R_BATCH) for o in R_OUTPUTS for s in R_SIDES]
    runs = full_runs(jobs, workers=workers)
    run_rows, layer_rows = [], []
    for setup, batch, res in runs:
        run_rows.append(required_row(setup, batch, res))
        for step_id, fields in sorted(res["afd"].items()):
            layer_rows.append({**setup.record(), "batch": batch, "step_id": step_id,
                               **{k: _num(v) for k, v in fields.items()}})
    mem_rows = []
    for o in R_OUTPUTS:
        for side in ("both", "attention", "ffn"):
            s = base.with_(output=o, side=side)
            bm, info = b_max(s)
            mem_rows.append({**s.record(), "decode_peak_b32_gib": decode_peak_gib(s, R_BATCH), "b_max": bm, **info})
    out = RESULTS / "required"
    return {
        "runs": write_csv(run_rows, out / "runs.csv"),
        "layers": write_csv(layer_rows, out / "layers.csv"),
        "memory": write_csv(mem_rows, out / "memory.csv"),
    }


def _num(v: str):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def required_tables(out: Path = RESULTS / "required") -> str:
    """Markdown tables the required tables from the CSVs written by study_required."""
    import pandas as pd

    runs = pd.read_csv(out / "runs.csv")
    layers = pd.read_csv(out / "layers.csv")
    mem = pd.read_csv(out / "memory.csv")
    names = {"both": "Single GPU", "no_overlap": "AFD, no overlap", "overlap": "AFD, overlap",
             "attention": "Attention GPU alone", "ffn": "FFN GPU alone"}
    lines = ["**Time per token** (B = 32, prompt 2048, 100 GB/s, 5 µs, stock)", "",
             "| System | O | Step first / last / avg (ms) | Decode (s) | tok/s | tok/s per decode GPU | TTFT (s) |",
             "|---|---|---|---|---|---|---|"]
    for side in ("both", "no_overlap", "overlap"):
        for _, r in runs[runs.afd_side == side].sort_values("output").iterrows():
            lines.append(
                f"| {names[side]} | {r.output} | {r.step_first_ms:.1f} / {r.step_last_ms:.1f} / {r.step_avg_ms:.1f} "
                f"| {r.decode_s:.2f} | {r.tok_per_s:.0f} | {r.tok_per_s_per_gpu:.0f} | {r.ttft_s:.2f} |")
    handoff = runs[runs.afd_side.isin(["no_overlap", "overlap"])].kv_handoff_exposed_s.max()
    hidden = "all of it" if handoff < 5e-5 else f"all but {handoff * 1e3:.1f} ms of it"
    lines += ["", "TTFT = prefill + exposed KV handoff + the first decode step, as `run_perf.py` prints it (the "
              "simulator's prefill emits no token). AFD is three GPUs: a prefill GPU streams each layer's KV to "
              f"the attention GPU while it computes the next layer; prefill hides {hidden} here. The single GPU "
              "prefills its own batch. tok/s per decode GPU leaves out the prefill GPU.",
              "", "**Per-layer terms, O = 256 (µs per layer; h in ms per step).** The terms are the same "
              "in every side's run; shown from the `both` run.", "",
              "| Decode step | tA (qkv / attn / out_proj / ln1) | tF (router / experts / dispatch + combine / ln2) "
              "| tc (latency + data) | h (ms) |",
              "|---|---|---|---|---|"]
    both = layers[(layers.output == 256) & (layers.afd_side == "both")].sort_values("step_id")
    for _, r in both.iterrows():
        lines.append(
            f"| {int(r.step_id)} (context {int(r.seq_len)}) | {r.tA_us:.1f} ({r.qkv_us:.1f} / {r.attn_us:.1f} / "
            f"{r.out_proj_us:.1f} / {r.ln1_us:.1f}) | {r.tF_us:.1f} ({r.router_us:.1f} / {r.experts_us:.1f} / "
            f"{r.dispatch_us + r.combine_us:.1f} / {r.ln2_us:.1f}) | {r.tc_us:.2f} ({r.tc_lat_us:.0f} + "
            f"{r.tc_data_us:.2f}) | {r.h_us / 1e3:.3f} |")
    lines += ["", "Kernel launches in tF (stock): 9 µs × 128 experts × 2 GEMMs = 2,304 µs per layer.", "",
              "**Decode memory and largest batch**", "",
              "| GPU | O | Decode peak at B = 32 (GiB) | Largest batch |", "|---|---|---|---|"]
    gpu = {"both": "Single GPU", "attention": "Attention GPU", "ffn": "FFN GPU"}
    for side in ("both", "attention", "ffn"):
        for _, r in mem[mem.afd_side == side].sort_values("output").iterrows():
            bm = f"≈ {int(r.b_max):,} (linear estimate)" if not r.verified else f"{int(r.b_max)}"
            lines.append(f"| {gpu[side]} | {r.output} | {r.decode_peak_b32_gib:.2f} | {bm} |")
    over = runs.over_capacity_gib.max()
    lines += ["", f"Footnote: the single-GPU prefill peak at B = 32 is over the 80 GiB card by {over:.2f} GiB "
              "(81.42 GiB). 18.55 GiB of it is logits for every prompt token (B × S × vocab × 2 B); with "
              "last-token logits the peak would be about 63 GiB (hand estimate)."]
    return "\n".join(lines)


def study_slide_numbers() -> Path:
    """The instructor's numbers (transfer per step, memory per side), recomputed."""
    rows = []
    s = Setup()
    L = 48
    for b in (32, 64):
        d = breakdown(s.with_(side="no_overlap"), b)
        rows.append({"check": f"transfer latency per step, B={b} (us)", "value": 2 * L * d["tc_lat"] * 1e6,
                     "instructor": 480.0})
        rows.append({"check": f"transfer data per step, B={b} (us)", "value": 2 * L * d["tc_data"] * 1e6,
                     "instructor": 252.0 if b == 64 else ""})
    for side, label, instr in (("both", "single GPU weights (GB)", 61.0), ("attention", "attention GPU weights (GB)", 3.0),
                               ("ffn", "FFN GPU weights (GB)", 58.0)):
        tc = _timing(s.with_(side=side))
        data = MemoryEstimator(tc).build_memory_data(
            mode="inference", batch_size=R_BATCH, seq_len=1, gemm_shapes=decode_shapes(tc, R_BATCH, s.seq_len),
            kv_cache_tokens=s.seq_len, afd_side=side)
        weights = data["weight_mem_per_layer_moe"] * L + sum(data["extra_static_bytes_per_device"].values())
        rows.append({"check": label, "value": weights / 1e9, "instructor": instr})
    return write_csv(rows, RESULTS / "slide_numbers" / "slide_numbers.csv")


def study_validation() -> Path:
    """Single-GPU decode step against published measurements, stock and realism, plus the
    16-larger-experts variant that separates kernel-launch cost from weight reads."""
    rows = []
    for label, b, prompt, output, measured in VALIDATION_MEASURED:
        for real in (False, True):
            s = Setup(prompt=prompt, output=output, switches=realism(real))
            f, l = breakdown(s, b, "first"), breakdown(s, b, "last")
            avg = 0.5 * (f["step_s"] + l["step_s"])
            rows.append({"kind": "measured", "label": label, **s.record(), "batch": b,
                         "sim_ms_per_token": avg * 1e3, "measured_ms_per_token": measured,
                         "ratio_sim_over_measured": avg * 1e3 / measured,
                         "experts_us": f["experts"] * 1e6, "tA_us": f["tA"] * 1e6, "tF_us": f["tF"] * 1e6})
    for model in ("qwen3_30b_a3b", "qwen3_16x6144_top1"):
        for b in (1, 8, 32, 109):
            for sw_name, sws in (("stock", STOCK), ("single_launch", {"moe_single_launch": True, "moe_active_experts": False}),
                                 ("realism", REALISM)):
                s = Setup(model=model, switches=sws)
                f = breakdown(s, b, "first")
                rows.append({"kind": "variant", "label": sw_name, **s.record(), "batch": b,
                             "sim_ms_per_token": f["step_s"] * 1e3, "experts_us": f["experts"] * 1e6,
                             "tA_us": f["tA"] * 1e6, "tF_us": f["tF"] * 1e6})
    return write_csv(rows, RESULTS / "validation" / "validation.csv")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=["required", "required_tables", "slide_numbers", "validation"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    if args.study == "required":
        for name, path in study_required(workers=args.workers).items():
            print(f"{name}: {path.relative_to(ROOT)}")
        print(required_tables())
    elif args.study == "required_tables":
        print(required_tables())
    elif args.study == "slide_numbers":
        print(study_slide_numbers().relative_to(ROOT))
    elif args.study == "validation":
        print(study_validation().relative_to(ROOT))


if __name__ == "__main__":
    main()
