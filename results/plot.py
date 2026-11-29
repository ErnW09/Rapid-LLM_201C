"""Project 1 (AFD): rebuild every figure from the committed CSVs.

    uv sync --group plots
    uv run --group plots python results/plot.py

Figures go to results/figures/ (gitignored, decision 7). Colors: a fixed categorical order, one hue
per design wherever it appears (validated palette: blue, orange, aqua, yellow, magenta, green).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {  # design -> fixed hue (never cycled)
    "single": "#257de0",
    "afd_1:1": "#f47230",
    "tp2": "#00b894",
    "pp2": "#f2a600",
    "dp_ep2": "#ee7fac",
    "afd_4:1": "#008a17",
}
LABEL = {"single": "1 GPU (2 independent)", "afd_1:1": "AFD 1:1", "tp2": "TP2", "pp2": "PP2",
         "dp_ep2": "DP attention + EP2", "afd_4:1": "AFD 4:1"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 150,
    "axes.axisbelow": True,
})


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)
    print(FIG.relative_to(HERE.parent) / name)


def _frontier_panel(ax, f, title, designs):
    for design, variant, style in designs:
        d = f[(f.design == design) & (f.variant == variant)].sort_values("batch_total")
        if d.empty:
            continue
        key = design if design in COLOR else design.split("_")[0]
        label = LABEL.get(design, design) + ("" if style == "-" else " (no overlap)")
        ax.plot(d.step_avg_ms, d.tok_per_s_per_gpu, style, color=COLOR[key], label=label, marker="o", markersize=3)
        end = d.iloc[-1]
        ax.plot(end.step_avg_ms, end.tok_per_s_per_gpu, "o", color=COLOR[key], markersize=7,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"B={int(end.batch_total)}", (end.step_avg_ms, end.tok_per_s_per_gpu), textcoords="offset points",
                    xytext=(5, 2), fontsize=7, color=INK2)
    ax.set_title(title, color=INK, loc="left")
    ax.set_xlabel("ms per token (average decode step)")
    ax.set_ylabel("tok/s per GPU")


C1_DESIGNS = [("single", "simulator", "-"), ("afd_1:1", "fanout_overlap", "-"), ("afd_1:1", "fanout_nooverlap", "--"),
              ("tp2", "corrected", "-"), ("pp2", "simulator", "-"), ("dp_ep2", "composed", "-")]


def fig_c1():
    f = pd.read_csv(HERE / "c1" / "frontier.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, real, title in zip(axes, (0, 1), ("stock", "realism on")):
        _frontier_panel(ax, f[f.realism == real], f"C1: 2 GPUs, Qwen3-30B-A3B, S=2048, {title}", C1_DESIGNS)
    axes[1].legend(fontsize=7, loc="upper left")
    _save(fig, "c1_frontier.png")


def fig_c8():
    f = pd.read_csv(HERE / "c8" / "dense.csv")
    f = f[f.kind == "frontier"]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    _frontier_panel(ax, f, "C8: dense Llama-3.1-8B, 2 GPUs",
                    [("single", "simulator", "-"), ("afd_1:1", "fanout_overlap", "-"), ("afd_1:1", "fanout_nooverlap", "--"),
                     ("tp2", "simulator", "-"), ("pp2", "simulator", "-")])
    ax.legend(fontsize=7)
    _save(fig, "c8_dense_frontier.png")


def _heat(ax, piv, title, fmt="{:.0f}", flags=None, cmap="Blues"):
    im = ax.imshow(piv.values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), [str(c) for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]), [str(i) for i in piv.index])
    ax.grid(False)
    vmax = np.nanmax(piv.values)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isnan(v):
                continue
            mark = "*" if flags is not None and flags.values[i, j] else ""
            ax.text(j, i, fmt.format(v) + mark, ha="center", va="center", fontsize=7,
                    color="white" if v > 0.6 * vmax else INK)
    ax.set_title(title, loc="left", color=INK)
    return im


def fig_mn():
    f = pd.read_csv(HERE / "mn" / "mn.csv")
    r = f[(f.realism == 1) & f.design.str.startswith("afd") & (f.batch_total == f.m * f.b_max)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, v, title in zip(axes, ("fanout_overlap", "fanout_nooverlap"), ("overlap bound", "no overlap")):
        d = r[r.variant == v]
        piv = d.pivot(index="m", columns="n", values="tok_per_s_per_gpu")
        flags = d.pivot(index="m", columns="n", values="gemm_band_flag")
        _heat(ax, piv, f"m attention : n FFN GPUs, tok/s per GPU ({title})", flags=flags)
        ax.set_xlabel("n (FFN GPUs, expert parallel)")
        ax.set_ylabel("m (attention GPUs, 365 sequences each)")
    dp = f[(f.realism == 1) & f.design.str.startswith("dp_ep")]
    best = dp.loc[dp.groupby("design").tok_per_s_per_gpu.idxmax()].sort_values("gpus")
    note = ", ".join(f"{d.replace('dp_ep', 'DP+EP')}: {v:,.0f}" for d, v in zip(best.design, best.tok_per_s_per_gpu))
    fig.text(0.01, 0.005, f"Realism on, fan-out transfer. * = GEMM-step band (limitation). Baselines at their largest batch: {note}",
             fontsize=7, color=INK2)
    _save(fig, "mn_heatmap.png")


def fig_c3():
    f = pd.read_csv(HERE / "c3" / "link.csv")
    d = f[(f.realism == 1) & (f.variant == "fanout_nooverlap") & (f.batch_total > 32)]
    piv = d.pivot(index="latency_us", columns="bw_GBps", values="gain_vs_single_per_gpu")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    _heat(ax, piv, "C3: AFD 1:1 (no overlap) tok/s per GPU / 1 GPU, B_max", fmt="{:.2f}")
    ax.set_xlabel("link bandwidth (GB/s)")
    ax.set_ylabel("link latency (µs)")
    _save(fig, "c3_link.png")


def fig_c2():
    f = pd.read_csv(HERE / "c2" / "context.csv")
    f = f[f.realism == 1]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for design, variant, style in C1_DESIGNS:
        d = f[(f.design == design) & (f.variant == variant)].sort_values("prompt")
        if d.empty:
            continue
        ax.plot(d.prompt, d.tok_per_s_per_gpu, style, marker="o", markersize=4, color=COLOR[design],
                label=LABEL[design] + ("" if style == "-" else " (no overlap)"))
    ax.set_xscale("log", base=2)
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("tok/s per GPU at largest batch")
    ax.set_title("C2: context length (realism on)", loc="left", color=INK)
    ax.legend(fontsize=7)
    _save(fig, "c2_context.png")


def fig_c5():
    f = pd.read_csv(HERE / "c5" / "microbatch.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, m in zip(axes, (1, 4)):
        d = f[(f.realism == 1) & (f.m == m)]
        for variant, style, label in (("fanout_nooverlap", "--", "no overlap"), ("microbatch_2", "-", "2 micro-batches"),
                                      ("microbatch_4", "-.", "4 micro-batches"), ("fanout_overlap", ":", "perfect-overlap bound")):
            dd = d[d.variant == variant].sort_values("batch_total")
            ax.plot(dd.batch_total / m, dd.step_avg_ms, style, color=COLOR[f"afd_{m}:1"] if m == 4 else COLOR["afd_1:1"],
                    label=label, marker="o", markersize=3)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("sequences per attention GPU")
        ax.set_ylabel("ms per decode step")
        ax.set_title(f"C5: AFD {m}:1, realism on", loc="left", color=INK)
        ax.legend(fontsize=7)
    _save(fig, "c5_microbatch.png")


def fig_c7():
    f = pd.read_csv(HERE / "c7" / "pools.csv")
    f = f[(f.realism == 1) & (f.bw_GBps == 400) & (f.latency_us == 1)]
    setups = ["8 single (unified)", "4 x TP2 (unified)", "2P+6D", "2P+3A+3F", "best split (search)"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=False)
    for ax, ((prompt, output), d) in zip(axes, f.groupby(["prompt", "output"])):
        vals, labels = [], []
        for s in setups:
            dd = d[d.setup == s]
            if s in ("2P+3A+3F", "best split (search)"):
                for ov in (0, 1):
                    x = dd[dd.overlap == ov]
                    if not x.empty:
                        vals.append(float(x.tok_s_per_gpu.iloc[0]))
                        labels.append(f"{s}\n{'overlap' if ov else 'no overlap'}" + (f"\n[{x.decode_unit.iloc[0]}]" if 'best' in s else ""))
            elif not dd.empty:
                vals.append(float(dd.tok_s_per_gpu.iloc[0]))
                labels.append(s)
        ax.bar(range(len(vals)), vals, color="#257de0", width=0.7)
        ax.set_xticks(range(len(vals)), labels, rotation=90, fontsize=6)
        ax.set_title(f"S={prompt}, O={output}", loc="left", color=INK)
        ax.set_ylabel("system tok/s per GPU")
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=6, color=INK)
    fig.suptitle("C7: 8 A100s, realism on, link 400 GB/s / 1 µs", x=0.01, ha="left", color=INK)
    _save(fig, "c7_pools.png")


def fig_v2():
    f = pd.read_csv(HERE / "v2" / "v2.csv")
    m = f[f.kind == "measured"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    labels, x = [], 0
    for label, d in m.groupby("label", sort=False):
        stock = d[d.moe_single_launch == 0].sim_ms_per_token.iloc[0]
        real = d[d.moe_single_launch == 1].sim_ms_per_token.iloc[0]
        meas = d.measured_ms_per_token.iloc[0]
        for i, (v, c, name) in enumerate(((meas, INK2, "measured"), (stock, COLOR["single"], "simulator, stock"),
                                          (real, COLOR["afd_1:1"], "simulator, realism"))):
            ax.bar(x + i * 0.28, v, width=0.26, color=c, label=name if x == 0 else None)
            ax.text(x + i * 0.28, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
        labels.append(label.split(":")[0])
        x += 1
    ax.set_yscale("log")
    ax.set_xticks([i + 0.28 for i in range(len(labels))], labels)
    ax.set_ylabel("ms per token (log)")
    ax.set_title("V2: one A100, Qwen3-30B-A3B decode", loc="left", color=INK)
    ax.legend(fontsize=7)
    _save(fig, "v2_validation.png")


def main():
    for fn in (fig_c1, fig_mn, fig_c2, fig_c3, fig_c5, fig_c7, fig_c8, fig_v2):
        try:
            fn()
        except FileNotFoundError as e:
            print(f"skip {fn.__name__}: {e.filename} not found")


if __name__ == "__main__":
    main()
