"""Project 1 (AFD): rebuild every result with one command.

    python run_all.py                          # every study, then the figures (about 15 min)
    python run_all.py --list                   # the steps, in order
    python run_all.py --only eight_gpu pair    # just these steps
    python run_all.py --skip required plots    # everything except these
    python run_all.py --keep-going             # run the remaining steps after a failure

Each step writes its CSVs under results/<step>/ and the plots step draws the figures into
results/figures/. Every study runs both the base simulator and the revised MoE pricing; the
validation also runs each MoE switch on its own. The figures need matplotlib; without it the plots
step is skipped, not failed.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


class Skipped(Exception):
    """A step that cannot run here (e.g. no matplotlib). Reported, not counted as a failure."""


@dataclass(frozen=True)
class Step:
    name: str
    what: str
    run: Callable[[argparse.Namespace], object]


def _r(args):
    import afd_sweep as sw

    for name, path in sw.study_required(workers=args.workers).items():
        print(f"  {name}: {path.relative_to(ROOT)}")
    print(sw.required_tables())


def _sweep(name):
    def run(args):
        import afd_sweep as sw

        print(f"  {getattr(sw, f'study_{name}')().relative_to(ROOT)}")
    return run


def _compose(name):
    def run(args):
        import afd_compose as ac

        print(f"  {getattr(ac, f'study_{name}')().relative_to(ROOT)}")
    return run


def _plots(args):
    if importlib.util.find_spec("matplotlib") is None:
        raise Skipped("matplotlib is not installed (pip install matplotlib)")
    subprocess.run([sys.executable, str(ROOT / "results" / "plot.py")], cwd=ROOT, check=True)


STEPS: Tuple[Step, ...] = (
    Step("required", "required evaluation: B = 32, prompt 2048, output 128/256, 100 GB/s, 5 µs, 5 modes", _r),
    Step("slide_numbers", "instructor's numbers: transfer per step, weights per side", _sweep("slide_numbers")),
    Step("validation", "single-GPU decode against published A100 measurements, switch by switch", _sweep("validation")),
    Step("two_gpu", "2-GPU designs: tok/s per GPU against ms per token", _compose("two_gpu")),
    Step("context", "context length 1K-32K at each design's largest batch", _compose("context")),
    Step("link", "link latency x bandwidth for the AFD pair", _compose("link")),
    Step("mn", "m attention : n FFN GPUs, against DP attention + EP", _compose("mn")),
    Step("microbatch", "micro-batching against the perfect-overlap bound", _compose("microbatch")),
    Step("hardware", "mixed and what-if hardware per side", _compose("hardware")),
    Step("eight_gpu", "8 GPUs: unified, P/D, three pools, best split (slide grid)", _compose("eight_gpu")),
    Step("dense", "dense Llama-3.1-8B: memory per side and the 2-GPU frontier", _compose("dense")),
    Step("gain_end", "where the gain ends as transfer time or prompt length grows", _compose("gain_end")),
    Step("pair", "the 1A + 1F pair: TTFT and TPOT against batch, prompt, output and link", _compose("pair")),
    Step("plots", "figures from the CSVs into results/figures/", _plots),
)


def select(steps: Sequence[Step], only: Optional[List[str]], skip: Optional[List[str]]) -> List[Step]:
    """The steps to run, always in the canonical order (later studies reuse earlier caches)."""
    names = [s.name for s in steps]
    unknown = sorted((set(only or []) | set(skip or [])) - set(names))
    if unknown:
        raise SystemExit(f"unknown step(s): {', '.join(unknown)}. Steps: {', '.join(names)}")
    chosen = [s for s in steps if (not only or s.name in only) and s.name not in (skip or [])]
    if not chosen:
        raise SystemExit("nothing to run")
    return chosen


def run(steps: Sequence[Step], args: argparse.Namespace) -> Dict[str, Tuple[str, float, str]]:
    """Run the steps in order. Returns name -> (status, seconds, message)."""
    results: Dict[str, Tuple[str, float, str]] = {}
    for i, step in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] {step.name}: {step.what}", flush=True)
        t0 = time.time()
        try:
            step.run(args)
            results[step.name] = ("ok", time.time() - t0, "")
        except Skipped as e:
            results[step.name] = ("skipped", time.time() - t0, str(e))
            print(f"  skipped: {e}")
        except Exception as e:  # noqa: BLE001 - report every failure, then decide whether to stop
            results[step.name] = ("FAILED", time.time() - t0, f"{type(e).__name__}: {e}")
            print(f"  FAILED: {type(e).__name__}: {e}")
            if not args.keep_going:
                break
    return results


def _stamp() -> str:
    try:
        import afd_sweep as sw

        return sw.git_commit()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="STEP", help="run only these steps")
    parser.add_argument("--skip", nargs="+", metavar="STEP", help="run everything except these steps")
    parser.add_argument("--list", action="store_true", help="list the steps and exit")
    parser.add_argument("--keep-going", action="store_true", help="continue after a failed step")
    parser.add_argument("--workers", type=int, default=6, help="parallel full simulator runs (required evaluation)")
    args = parser.parse_args(argv)

    if args.list:
        for s in STEPS:
            print(f"{s.name:14s} {s.what}")
        return 0

    steps = select(STEPS, args.only, args.skip)
    stamp = _stamp()
    print(f"Rebuilding {len(steps)} step(s) at commit {stamp}: {' '.join(s.name for s in steps)}")
    if stamp.endswith("-dirty"):
        print("  note: uncommitted code changes; every CSV row will be stamped -dirty")
    t0 = time.time()
    results = run(steps, args)

    print("\nSummary")
    for s in steps:
        status, secs, msg = results.get(s.name, ("not run", 0.0, "stopped after an earlier failure"))
        print(f"  {s.name:14s} {status:8s} {secs:7.1f} s  {msg}")
    print(f"  total {time.time() - t0:.0f} s")
    return 1 if any(r[0] == "FAILED" for r in results.values()) or len(results) < len(steps) else 0


if __name__ == "__main__":
    sys.exit(main())
