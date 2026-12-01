"""Project 1 (AFD): rebuild every figure from the committed CSVs.

    uv sync --group plots
    uv run --group plots python results/plot.py

Figures go to results/figures/ (gitignored). Colors: a fixed categorical order, one hue
per design wherever it appears (validated palette: blue, orange, aqua, yellow, magenta, green).
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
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
# AFD without overlap gets its own hue (not a lighter or dashed orange), so the two AFD lines differ by
# color as well as by line style. Every figure uses it for the no-overlap AFD series.
NO_OVERLAP = "#9b2fae"
OVERLAP = COLOR["afd_1:1"]


def _afd_color(overlap):
    return OVERLAP if overlap else NO_OVERLAP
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
        color = NO_OVERLAP if "nooverlap" in variant else COLOR[key]
        ax.plot(d.step_avg_ms, d.tok_per_s_per_gpu, style, color=color, label=label, marker="o", markersize=3)
        end = d.iloc[-1]
        ax.plot(end.step_avg_ms, end.tok_per_s_per_gpu, "o", color=color, markersize=7,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"B={int(end.batch_total)}", (end.step_avg_ms, end.tok_per_s_per_gpu), textcoords="offset points",
                    xytext=(5, 2), fontsize=7, color=INK2)
    ax.set_title(title, color=INK, loc="left")
    ax.set_xlabel("ms per token (average decode step)")
    ax.set_ylabel("tok/s per GPU")


TWO_GPU_DESIGNS = [("single", "simulator", "-"), ("afd_1:1", "fanout_overlap", "-"), ("afd_1:1", "fanout_nooverlap", "--"),
              ("tp2", "corrected", "-"), ("pp2", "simulator", "-"), ("dp_ep2", "composed", "-")]


def fig_dense():
    f = pd.read_csv(HERE / "dense" / "dense.csv")
    f = f[f.kind == "frontier"]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    _frontier_panel(ax, f, "Dense Llama-3.1-8B, 2 GPUs",
                    [("single", "simulator", "-"), ("afd_1:1", "fanout_overlap", "-"), ("afd_1:1", "fanout_nooverlap", "--"),
                     ("tp2", "simulator", "-"), ("pp2", "simulator", "-")])
    ax.legend(fontsize=7)
    _save(fig, "dense_frontier.png")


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


def fig_link():
    f = pd.read_csv(HERE / "link" / "link.csv")
    d = f[(f.realism == 1) & (f.variant == "fanout_nooverlap") & (f.batch_total > 32)]
    piv = d.pivot(index="latency_us", columns="bw_GBps", values="gain_vs_single_per_gpu")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    _heat(ax, piv, "AFD 1:1 (no overlap) tok/s per GPU / 1 GPU, B_max", fmt="{:.2f}")
    ax.set_xlabel("link bandwidth (GB/s)")
    ax.set_ylabel("link latency (µs)")
    _save(fig, "link.png")


def fig_context():
    f = pd.read_csv(HERE / "context" / "context.csv")
    f = f[f.realism == 1]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for design, variant, style in TWO_GPU_DESIGNS:
        d = f[(f.design == design) & (f.variant == variant)].sort_values("prompt")
        if d.empty:
            continue
        ax.plot(d.prompt, d.tok_per_s_per_gpu, style, marker="o", markersize=4, color=COLOR[design],
                label=LABEL[design] + ("" if style == "-" else " (no overlap)"))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_yticks([200, 300, 500, 1000, 2000, 3000, 5000])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("tok/s per GPU at largest batch (log)")
    ax.set_title("Context length (realism on)", loc="left", color=INK)
    ax.legend(fontsize=7)
    _save(fig, "context.png")


def fig_microbatch():
    f = pd.read_csv(HERE / "microbatch" / "microbatch.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, m in zip(axes, (1, 4)):
        d = f[(f.realism == 1) & (f.m == m)]
        for variant, style, label in (("fanout_nooverlap", "--", "no overlap"), ("microbatch_2", "-", "2 micro-batches"),
                                      ("microbatch_4", "-.", "4 micro-batches"), ("fanout_overlap", ":", "perfect-overlap bound")):
            dd = d[d.variant == variant].sort_values("batch_total")
            ax.plot(dd.batch_total / m, dd.step_avg_ms, style, color=COLOR[f"afd_{m}:1"] if m == 4 else COLOR["afd_1:1"],
                    label=label, marker="o", markersize=3)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("batch size per attention GPU")
        ax.set_ylabel("ms per decode step")
        ax.set_title(f"AFD {m}:1, realism on", loc="left", color=INK)
        ax.legend(fontsize=7)
    _save(fig, "microbatch.png")


# AFD 4:1 drawn next to 1:1 on one axis: the palette green (#008a17) and orange fail the red-green CVD check
# (protan ΔE 3.6), so this figure uses a darker step of the same green (ΔE 12.9).
AFD_4_DARK = "#006c12"


def fig_microbatch_throughput():
    """AFD 1:1 vs 4:1 tok/s per decode GPU, one panel per schedule (4 micro-batches omitted: always worse)."""
    f = pd.read_csv(HERE / "microbatch" / "microbatch.csv")
    f = f[f.realism == 1]
    designs = ((1, "AFD 1:1 (2 GPUs)", COLOR["afd_1:1"], "o"), (4, "AFD 4:1 (5 GPUs)", AFD_4_DARK, "s"))
    schedules = (("fanout_nooverlap", "No overlap"), ("microbatch_2", "2 micro-batches"),
                 ("fanout_overlap", "Perfect-overlap bound"))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True, sharex=True)
    for ax, (variant, title) in zip(axes, schedules):
        end = {}
        for m, label, color, marker in designs:
            d = f[(f.m == m) & (f.variant == variant)].sort_values("batch_total")
            x, y = d.batch_total / m, d.tok_per_s_per_gpu
            ax.plot(x, y, "-", color=color, marker=marker, markersize=4.5, label=label)
            end[m] = y.iloc[-1]
            ax.annotate(f"{y.iloc[-1]:,.0f}", (x.iloc[-1], y.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
        ax.text(0.03, 0.95, f"at the largest batch: 4:1 = {end[4] / end[1]:.2f}× 1:1", transform=ax.transAxes,
                fontsize=8, color=INK2, va="top")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("batch size per attention GPU")
        ax.set_title(title, loc="left", color=INK)
    axes[0].set_xlim(0.75, 1100)  # room for the end labels
    axes[0].set_ylabel("tok/s per decode GPU")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[0].legend(fontsize=8, loc="center left")
    fig.suptitle("AFD 1:1 vs 4:1 throughput (realism on). Equal step times would give 1.6×: "
                 "4 of 5 GPUs run attention vs 1 of 2.", x=0.01, ha="left", fontsize=9, color=INK2)
    _save(fig, "microbatch_throughput.png")


def fig_eight_gpu():
    f = pd.read_csv(HERE / "eight_gpu" / "pools.csv")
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
    fig.suptitle("8 A100s, realism on, link 400 GB/s / 1 µs", x=0.01, ha="left", color=INK)
    _save(fig, "eight_gpu_pools.png")


def fig_validation():
    f = pd.read_csv(HERE / "validation" / "validation.csv")
    m = f[f.kind == "measured"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    labels, x = [], 0
    for label, d in m.groupby("label", sort=False):
        base = d[d.moe_single_launch == 0].sim_ms_per_token.iloc[0]  # stock MoE pricing
        revised = d[d.moe_single_launch == 1].sim_ms_per_token.iloc[0]  # MoE realism switches on
        meas = d.measured_ms_per_token.iloc[0]
        for i, (v, c, name) in enumerate(((meas, INK2, "measured"), (base, COLOR["single"], "simulator, base"),
                                          (revised, COLOR["afd_1:1"], "simulator, revised"))):
            ax.bar(x + i * 0.28, v, width=0.26, color=c, label=name if x == 0 else None)
            ax.text(x + i * 0.28, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
        # The source without its study code ("A1 blog" -> "blog"), and the batch it was measured at.
        labels.append(f"{re.sub(r'^[A-Z][0-9]+ ', '', label.split(':')[0])}\n(batch {int(d.batch.iloc[0])})")
        x += 1
    ax.set_yscale("log")
    ax.set_xticks([i + 0.28 for i in range(len(labels))], labels)
    ax.set_ylabel("ms per token (log)")
    ax.set_title("One A100, Qwen3-30B-A3B decode", loc="left", color=INK)
    ax.legend(fontsize=7)
    _save(fig, "validation.png")


def fig_gain_end():
    """where the decode-pool gain (AFD pair over one GPU, per GPU) ends, against the per-layer
    transfer time and against the prompt length. Realism on, O = 128."""
    link = pd.read_csv(HERE / "gain_end" / "link.csv")
    prompt = pd.read_csv(HERE / "gain_end" / "prompt.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))

    ax = axes[0]
    shades = {1024: "#f47230", 2048: "#c85a1e", 32768: "#7a3510"}
    d = link[(link.realism == 1) & (link.output == 128)]
    for s, color in shades.items():
        for ov, style in ((1, "-"), (0, "--")):
            sweep = d[(d.prompt == s) & (d.overlap == ov) & (d.link == "tc sweep") & (d.tc_us >= 0.5)].sort_values("tc_us")
            ax.plot(sweep.tc_us, sweep.gain_dec, style, color=color, marker="o", markersize=3,
                    label=f"S = {s // 1024}K" + ("" if ov else ", no overlap"))
            slide = d[(d.prompt == s) & (d.overlap == ov) & (d.link == "slide")]
            ax.plot(slide.tc_us, slide.gain_dec, "s", color=color, markersize=6, markeredgecolor="white")
    ax.axhline(1.0, color=INK2, linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("one-way transfer per layer, tc (µs); squares = the slide's four links")
    ax.set_ylabel("AFD pair / one GPU, tok/s per GPU")
    ax.set_title("Gain against transfer time (realism, O = 128)", loc="left", color=INK)
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1]
    d = prompt[(prompt.output == 128) & (prompt.bw_GBps == 25) & (prompt.latency_us == 20)].dropna(subset=["gain_dec"])
    for real, ov, style, color, label in ((1, 1, "-", COLOR["afd_1:1"], "realism, overlap"),
                                          (1, 0, "--", NO_OVERLAP, "realism, no overlap"),
                                          (0, 1, "-", COLOR["single"], "stock, overlap")):
        dd = d[(d.realism == real) & (d.overlap == ov)].sort_values("prompt")
        ax.plot(dd.prompt, dd.gain_dec, style, color=color, marker="o", markersize=3, label=label)
    ax.axhline(1.0, color=INK2, linewidth=1)
    ax.axvline(40_960 - 128, color=INK2, linewidth=1, linestyle=":")
    ax.text(40_960, ax.get_ylim()[1], " native context", va="top", fontsize=7, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("AFD pair / one GPU, tok/s per GPU")
    ax.set_title("Gain against prompt length (25 GB/s, 20 µs, O = 128)", loc="left", color=INK)
    ax.legend(fontsize=7)
    _save(fig, "gain_end.png")


# ---------------------------------------------------------------------------- slides: the three splits
#
# The slide's question ("Which split is worth it?") on 8 A100s, realism on: Unified 8 x (P+A+F),
# P/D 2P + 6(A+F), three pools 2P + 3A + 3F (AFD, with and without overlap). Larger type for slides.

SPLITS = [  # (label, setup in the CSVs, overlap, color, style)
    ("Unified 8×(P+A+F)", "8 single (unified)", None, "#257de0", "-"),
    ("P/D 2P+6(A+F)", "2P+6D", None, "#00b894", "-"),
    ("3 pools 2P+3A+3F, overlap", "2P+3A+3F", 1, "#f47230", "-"),
    ("3 pools 2P+3A+3F, no overlap", "2P+3A+3F", 0, NO_OVERLAP, "--"),
]
SLIDE_RC = {"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 10,
            "xtick.labelsize": 10, "ytick.labelsize": 10}


def _split_rows(f, label_setup, ov):
    d = f[f.setup == label_setup]
    if ov is not None:
        d = d[d.overlap == ov]
    return d


def _per_gpu_batch(d):
    """Decode sequences per decode GPU: an AFD pair's batch lives on 2 GPUs."""
    return d.decode_batch_per_unit / np.where(d.decode_unit.astype(str).str.startswith("afd_1:1"), 2.0, 1.0)


def fig_slide_scorecard():
    """Who wins what: the four metrics the slide asks for, at a short and a long prompt."""
    f = pd.read_csv(HERE / "gain_end" / "system_prompt.csv")
    f = f[(f.realism == 1) & (f.output == 128) & (f.bw_GBps == 25) & (f.latency_us == 20)]
    metrics = [("tok_s_per_gpu", "Throughput\n(tok/s per GPU, ↑)", "{:,.0f}"),
               ("ttft_s", "TTFT\n(s, ↓)", "{:.2f}"),
               ("ms_per_token", "TPOT\n(ms per token, ↓)", "{:.0f}"),
               ("batch", "Max decode batch\n(sequences per decode GPU, ↑)", "{:g}")]
    with plt.rc_context(SLIDE_RC):
        fig, axes = plt.subplots(2, 4, figsize=(14, 6.2))
        for row, prompt in enumerate((1024, 32768)):
            g = f[f.prompt == prompt]
            for col, (key, title, fmt) in enumerate(metrics):
                ax = axes[row, col]
                vals, colors, hatches = [], [], []
                for label, setup, ov, color, style in SPLITS:
                    d = _split_rows(g, setup, ov)
                    v = float(_per_gpu_batch(d).iloc[0]) if key == "batch" else float(d[key].iloc[0])
                    vals.append(v)
                    colors.append(color)
                    hatches.append("//" if style == "--" else "")
                bars = ax.bar(range(len(vals)), vals, color=colors, hatch=hatches, edgecolor="white", width=0.75)
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=10, color=INK)
                ax.set_xticks([])
                ax.set_ylim(0, max(vals) * 1.2)
                ax.grid(axis="x", visible=False)
                if row == 0:
                    ax.set_title(title, color=INK)
                if col == 0:
                    ax.set_ylabel(f"S = {prompt // 1024}K, O = 128", fontsize=12, color=INK)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c, hatch="//" if s == "--" else "", ec="white")
                   for _, _, _, c, s in SPLITS]
        fig.legend(handles, [s[0] for s in SPLITS], loc="lower center", ncol=4, frameon=False)
        fig.suptitle("Which split is worth it? 8 A100s, Qwen3-30B-A3B, 25 GB/s / 20 µs link", x=0.01, ha="left",
                     color=INK, fontsize=13)
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / "slide_splits_scorecard.png")
        plt.close(fig)
        print(FIG.relative_to(HERE.parent) / "slide_splits_scorecard.png")


def fig_slide_prompt():
    """Where each split's advantage ends as the prompt grows (8 GPUs, O = 128)."""
    f = pd.read_csv(HERE / "gain_end" / "system_prompt.csv")
    f = f[(f.realism == 1) & (f.output == 128) & (f.bw_GBps == 25) & (f.latency_us == 20)]
    panels = [("tok_s_per_gpu", "Throughput (tok/s per GPU, log)", True),
              ("ttft_s", "TTFT (s, log)", True),
              ("ms_per_token", "TPOT (ms per token)", False)]
    with plt.rc_context(SLIDE_RC):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
        for ax, (key, ylabel, logy) in zip(axes, panels):
            # P/D last and on top, thinner: in throughput and TTFT it sits on the 3-pools line.
            for label, setup, ov, color, style in SPLITS[:1] + SPLITS[2:] + SPLITS[1:2]:
                d = _split_rows(f, setup, ov).sort_values("prompt")
                pd_line = setup == "2P+6D"
                ax.plot(d.prompt, d[key], style, color=color, marker="s" if pd_line else "o",
                        markersize=5 if pd_line else 4, linewidth=1.4 if pd_line else 2.4, label=label, zorder=4 if pd_line else 3)
            if key == "tok_s_per_gpu":
                d = _split_rows(f, "best split, AFD allowed", 1).sort_values("prompt")
                ax.plot(d.prompt, d[key], ":", color=INK2, marker="s", markersize=3, label="best split found (search)")
                ax.text(6000, 700, "P/D = 3 pools:\nboth limited by\n2 prefill GPUs", fontsize=9, color=INK2)
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(f.prompt.unique()), [f"{p // 1024}K" for p in sorted(f.prompt.unique())])
            if logy:
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                if key == "ttft_s":
                    ax.set_yticks([1, 2, 5, 10, 20, 50])
            ax.set_xlabel("prompt length S")
            ax.set_ylabel(ylabel)
        axes[0].legend(loc="lower left", fontsize=9)
        fig.suptitle("As the prompt grows: 8 A100s, O = 128, 25 GB/s / 20 µs link", x=0.01, ha="left",
                     color=INK, fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / "slide_splits_vs_prompt.png")
        plt.close(fig)
        print(FIG.relative_to(HERE.parent) / "slide_splits_vs_prompt.png")


def fig_slide_link():
    """Where each split's advantage ends as the link slows (8 GPUs, S = 1K, O = 128, 20 µs)."""
    f = pd.read_csv(HERE / "gain_end" / "system.csv")
    f = f[(f.realism == 1) & (f.prompt == 1024) & (f.output == 128) & (f.latency_us == 20)]
    se = pd.read_csv(HERE / "gain_end" / "system_ends.csv")
    se = se[(se.realism == 1) & (se.prompt == 1024) & (se.output == 128) & (se.gain == "TTFT") & (se.setup == "2P+6D")]
    le = pd.read_csv(HERE / "gain_end" / "link_ends.csv")
    le = le[(le.realism == 1) & (le.prompt == 1024) & (le.output == 128)]
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")

    def slide_range(ax):
        ax.axvspan(25, 400, color="#f2f2f2", zorder=0)
        ax.text(100, 0.98, "slide's\nrange", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=9, color=INK2)

    with plt.rc_context(SLIDE_RC):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        ax = axes[0]
        for label, setup, ov, color, style in SPLITS:
            d = _split_rows(f, setup, ov).sort_values("bw_GBps")
            ax.plot(d.bw_GBps, d.ttft_s, style, color=color, marker="o", markersize=4, label=label)
        end = float(se.bw_end_GBps_at_20us.iloc[0])
        ax.axvline(end, color="#00b894", linewidth=1.2, linestyle="-.")
        ax.text(end * 1.1, 20, f"P/D's TTFT edge\nends ≈ {end:.1f} GB/s", fontsize=9, color="#008f73")
        slide_range(ax)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_yticks([1, 2, 5, 10, 20])
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_formatter(fmt)
            a.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("link bandwidth (GB/s), latency 20 µs")
        ax.set_ylabel("TTFT (s, log)")
        ax.set_title("TTFT: disaggregation beats unified\nuntil the KV handoff is too slow", loc="left", color=INK)
        ax.legend(loc="lower left", fontsize=9)

        # Decode capacity of the 3A+3F pool over P/D's 6 decode GPUs (the gain-end study's decode-pool gain).
        ax = axes[1]
        pd_ = _split_rows(f, "2P+6D", None).sort_values("bw_GBps")
        for ov, style in ((1, "-"), (0, "--")):
            d = _split_rows(f, "2P+3A+3F", ov).sort_values("bw_GBps")
            ax.plot(d.bw_GBps, d.decode_req_s.values / pd_.decode_req_s.values, style, color=_afd_color(ov), marker="o",
                    markersize=4, label="3 pools ÷ P/D" + (", overlap" if ov else ", no overlap"))
        ov_end = le[le.overlap == 1].bw_end_GBps_at_20us
        if len(ov_end) and pd.notna(ov_end.iloc[0]) and str(ov_end.iloc[0]) != "":
            end = float(ov_end.iloc[0])
            ax.axvline(end, color="#c85a1e", linewidth=1.2, linestyle="-.")
            ax.text(end * 1.1, 0.04, f"AFD's decode gain\nends ≈ {end:.1f} GB/s", fontsize=9, color="#c85a1e")
        ax.axhline(1.0, color=INK2, linewidth=1)
        slide_range(ax)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(fmt)
        ax.set_ylim(0, 1.45)
        ax.set_xlabel("link bandwidth (GB/s), latency 20 µs")
        ax.set_ylabel("decode capacity, 3 pools ÷ P/D")
        ax.set_title("Decode capacity: AFD (with overlap) gains 1.27×\nuntil each layer's transfer nears attention", loc="left", color=INK)
        ax.legend(loc="lower right", fontsize=9)
        fig.suptitle("As the link slows: 8 A100s, S = 1K, O = 128", x=0.01, ha="left", color=INK, fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / "slide_splits_vs_link.png")
        plt.close(fig)
        print(FIG.relative_to(HERE.parent) / "slide_splits_vs_link.png")


def fig_slide_capacity():
    """Why the splits tie on throughput, and where AFD's benefit is and ends: requests per second each
    pool can sustain. Delivered throughput is the lower of the prefill pool and the decode pool."""
    f = pd.read_csv(HERE / "gain_end" / "system_prompt.csv")
    f = f[(f.realism == 1) & (f.output == 128) & (f.bw_GBps == 25) & (f.latency_us == 20)]
    pd_ = _split_rows(f, "2P+6D", None).sort_values("prompt")
    with plt.rc_context(SLIDE_RC):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
        ax = axes[0]
        ax.plot(pd_.prompt, pd_.prefill_req_s, "-", color=INK, marker="s", markersize=4,
                label="prefill supply, 2 prefill GPUs (both P/D and 3 pools)")
        ax.plot(pd_.prompt, pd_.decode_req_s, "-", color="#00b894", marker="o", markersize=4,
                label="decode capacity, P/D: 6 × (A+F)")
        for ov, style in ((1, "-"), (0, "--")):
            d = _split_rows(f, "2P+3A+3F", ov).sort_values("prompt")
            ax.plot(d.prompt, d.decode_req_s, style, color=_afd_color(ov), marker="o", markersize=4,
                    label="decode capacity, 3 pools: 3A + 3F" + (", overlap" if ov else ", no overlap"))
        ax.fill_between(pd_.prompt, 1e-3, pd_.prefill_req_s, color="#f2f2f2", zorder=0)
        ax.text(pd_.prompt.iloc[-1], pd_.prefill_req_s.iloc[-1] * 0.6, "delivered ≤ prefill supply",
                ha="right", va="top", fontsize=9, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.1)
        ax.set_xticks(pd_.prompt, [f"{p // 1024}K" for p in pd_.prompt])
        ax.set_xlabel("prompt length S")
        ax.set_ylabel("requests per second (log)")
        ax.set_title("Each pool's capacity (8 A100s, O = 128)", loc="left", color=INK)
        ax.legend(loc="lower left", fontsize=9)

        # The ratio of decode capacities is the gain-end study's decode-pool gain (one AFD pair over one GPU, per GPU),
        # which the gain-end study also has past 32K, where no prefill fits on one GPU.
        ax = axes[1]
        g = pd.read_csv(HERE / "gain_end" / "prompt.csv")
        g = g[(g.realism == 1) & (g.output == 128) & (g.bw_GBps == 25) & (g.latency_us == 20)].dropna(subset=["gain_dec"])
        ends = pd.read_csv(HERE / "gain_end" / "prompt_ends.csv")
        ends = ends[(ends.realism == 1) & (ends.output == 128) & (ends.bw_GBps == 25) & (ends.latency_us == 20)]
        for ov, style in ((1, "-"), (0, "--")):
            d = g[g.overlap == ov].sort_values("prompt")
            ax.plot(d.prompt, d.gain_dec, style, color=_afd_color(ov), marker="o", markersize=4,
                    label="3 pools ÷ P/D" + (", overlap" if ov else ", no overlap"))
            if ov:
                for x, y in zip(d.prompt, d.gain_dec):
                    if x in (1024, 4096, 8192, 32768, 65536):
                        ax.annotate(f"{y:.2f}×", (x, y), textcoords="offset points", xytext=(0, 7), ha="center",
                                    fontsize=9, color="#f47230")
                end = ends[ends.overlap == 1].prompt_end
                if len(end) and pd.notna(end.iloc[0]):
                    end_k = end.iloc[0] / 1024
                    ax.axvline(end.iloc[0], color="#c85a1e", linewidth=1.2, linestyle="-.")
                    ax.text(end.iloc[0], 1.5, f"gain ends\nS ≈ {end_k:.0f}K ", fontsize=9, color="#c85a1e", ha="right")
                    ax.set_title(f"AFD's decode advantage peaks at 4–8K, ends at S ≈ {end_k:.0f}K", loc="left", color=INK)
        ax.axhline(1.0, color=INK2, linewidth=1)
        ax.axvline(40_960 - 128, color=INK2, linewidth=1, linestyle=":")
        ax.text(40_960, 1.72, " Qwen3 native\n context", fontsize=8, color=INK2, va="top")
        ax.axvspan(1024, 32768, color="#f6f6f6", zorder=0)
        ax.text(1100, 1.72, "8-GPU runs (left)", fontsize=8, color=INK2, va="top")
        ax.set_ylim(0.55, 1.8)
        ax.set_xscale("log", base=2)
        xt = [1024, 4096, 16384, 65536, 122880]
        ax.set_xticks(xt, [f"{p // 1024}K" for p in xt])
        ax.set_xlabel("prompt length S")
        ax.set_ylabel("decode capacity, 3 pools ÷ P/D")
        ax.legend(loc="lower left", fontsize=9)
        fig.tight_layout()
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / "slide_splits_capacity.png")
        plt.close(fig)
        print(FIG.relative_to(HERE.parent) / "slide_splits_capacity.png")


def _table(ax, title, header, rows, col_widths, shade_rows=(), left_cols=(0,)):
    """A table that fills ``ax`` exactly (header row taller, for two-line labels)."""
    ax.axis("off")
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=4)
    total = sum(col_widths)
    t = ax.table(cellText=rows, colLabels=header, colWidths=[w / total for w in col_widths],
                 cellLoc="center", bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(10.5)
    n = len(rows)
    head_h, row_h = 1.7 / (n + 1.7), 1.0 / (n + 1.7)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#d9d9d9")
        cell.set_height(head_h if r == 0 else row_h)
        if r == 0:
            cell.set_facecolor("#eef3fb")
            cell.set_text_props(color=INK, weight="bold")
        elif r - 1 in shade_rows:
            cell.set_facecolor("#f7f7f7")
        if c in left_cols and r > 0:
            cell.set_text_props(ha="left")
            cell._loc = "left"


def fig_slide_required_table():
    """The required evaluation (PROJECTS.md) as one table figure: B = 32, prompt 2048, output 128 and
    256, 100 GB/s, 5 us, stock simulator. From results/required/."""
    runs = pd.read_csv(HERE / "required" / "runs.csv")
    layers = pd.read_csv(HERE / "required" / "layers.csv")
    mem = pd.read_csv(HERE / "required" / "memory.csv")
    bmax = {(r.afd_side, r.output): int(r.b_max) for r in mem.itertuples()}
    peak = {(r.afd_side, r.output): r.decode_peak_b32_gib for r in mem.itertuples()}

    names = (("both", "Single GPU", 1), ("no_overlap", "AFD, no overlap", 2), ("overlap", "AFD, perfect overlap", 2))
    main_rows, shade = [], []
    for i, out in enumerate((128, 256)):
        for side, name, gpus in names:
            r = runs[(runs.afd_side == side) & (runs.output == out)].iloc[0]
            batch = f"{bmax[('both', out)]}" if side == "both" else f"{bmax[('attention', out)]} (attention GPU)"
            main_rows.append([str(out), name, str(gpus), f"{r.step_first_ms:.1f} / {r.step_last_ms:.1f}",
                              f"{r.step_avg_ms:.1f}", f"{r.decode_s:.2f}", f"{r.tok_per_s:.0f}",
                              f"{r.tok_per_s_per_gpu:.0f}", f"{r.ttft_s:.2f}", batch])
            if i == 1:
                shade.append(len(main_rows) - 1)

    lay = layers[(layers.output == 256) & (layers.afd_side == "both")].sort_values("step_id")
    layer_rows = [[f"{int(r.step_id)} (context {int(r.seq_len)})", f"{r.tA_us:.1f}", f"{r.tF_us:.1f}",
                   f"{r.tc_us:.2f} ({r.tc_lat_us:.0f} + {r.tc_data_us:.2f})", f"{r.h_us / 1e3:.3f}"]
                  for r in lay.itertuples()]
    mem_rows = [[name, f"{peak[(side, 128)]:.2f} / {peak[(side, 256)]:.2f}",
                 (f"{bmax[(side, 128)]} / {bmax[(side, 256)]}" if side != "ffn"
                  else f"≈ {bmax[(side, 256)]:,} (memory never limits)")]
                for side, name in (("both", "Single GPU"), ("attention", "Attention GPU"), ("ffn", "FFN GPU"))]
    prefill = runs.prefill_s.iloc[0]
    over = runs.over_capacity_gib.max()
    exposed = runs.kv_handoff_exposed_s.max()
    hidden = "all of it" if exposed < 5e-5 else f"all but {exposed * 1e3:.1f} ms of it"

    with plt.rc_context(SLIDE_RC):
        fig = plt.figure(figsize=(14, 7.6))
        _table(fig.add_axes([0.01, 0.47, 0.98, 0.39]), "Time per token and throughput",
               ["Output\ntokens", "System", "Decode\nGPUs", "Decode step\nfirst / last (ms)", "TPOT\n(ms)", "Decode\ntime (s)",
                "tok/s", "tok/s per\ndecode GPU", "TTFT\n(s)", "Largest batch"],
               main_rows, [0.7, 1.9, 0.6, 1.5, 0.8, 0.9, 0.7, 0.9, 0.7, 1.9], shade, left_cols=(1,))
        _table(fig.add_axes([0.01, 0.13, 0.50, 0.22]), "Per-layer terms, output 256 (µs per layer)",
               ["Decode step", "Attention\ntA", "FFN\ntF", "Transfer tc, one way\n(latency + data)", "Output head\n(ms per step)"],
               layer_rows, [1.9, 0.9, 0.9, 1.7, 1.1], left_cols=(0,))
        _table(fig.add_axes([0.54, 0.13, 0.45, 0.22]), "Decode memory per GPU at B = 32, and largest batch",
               ["GPU", "Decode peak (GiB)\nO = 128 / 256", "Largest batch\nO = 128 / 256"],
               mem_rows, [1.2, 1.5, 2.1], left_cols=(0,))
        fig.text(0.01, 0.95, "Required evaluation: Qwen3-30B-A3B on one A100 80 GB, batch 32, prompt 2048, "
                 "link 100 GB/s / 5 µs (stock simulator)", ha="left", va="top", color=INK, fontsize=14)
        fig.text(0.01, 0.015,
                 f"TPOT = decode time / output tokens. TTFT = prefill ({prefill:.2f} s) + exposed KV handoff + first decode "
                 f"step; AFD's prefill GPU streams each layer's KV to the attention GPU, and prefill hides {hidden}.\n"
                 f"tok/s per decode GPU divides by 2 for AFD (the prefill GPU is not counted). Transfer adds 2 × 48 × tc ≈ "
                 f"{2 * 48 * lay.tc_us.iloc[0] / 1e3:.2f} ms per step.\n"
                 f"The FFN is mostly kernel-launch overhead (9 µs × 128 experts × 2 GEMMs = 2,304 µs per layer). "
                 f"The one-GPU prefill peak is {over:.2f} GiB over the 80 GiB card (logits for every prompt token).",
                 fontsize=9, color=INK2)
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / "slide_required_eval_table.png", bbox_inches="tight")
        plt.close(fig)
        print(FIG.relative_to(HERE.parent) / "slide_required_eval_table.png")


# ---------------------------------------------------------------------------- slides: the 4-graph story
#
# Does disaggregation increase memory capacity? Does it improve latency? Does that become more
# throughput on the same 8 GPUs? Unified 8 x (P+A+F), P/D 2P + 6(A+F), three pools 2P + 3A + 3F.
# Realism on, output 128 unless stated. Data: results/eight_gpu/pools.csv, results/gain_end/tpot.csv, results/slide_numbers/.

ARCH = {  # name -> (color, hatch)
    "Unified": ("#257de0", ""),
    "P/D": ("#00b894", ""),
    "Three pools, no overlap": (NO_OVERLAP, "//"),
    "Three pools, perfect overlap": ("#f47230", ""),
}
ARCH_SETUP = {"Unified": ("8 single (unified)", None), "P/D": ("2P+6D", None),
              "Three pools, no overlap": ("2P+3A+3F", 0), "Three pools, perfect overlap": ("2P+3A+3F", 1)}
SLOW, FAST = (25, 20), (400, 1)


def _save_slide(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(FIG.relative_to(HERE.parent) / name)


def _pools(output=128, link=SLOW):
    f = pd.read_csv(HERE / "eight_gpu" / "pools.csv")
    return f[(f.realism == 1) & (f.output == output) & (f.bw_GBps == link[0]) & (f.latency_us == link[1])]


def _arch_row(f, arch, prompt):
    setup, ov = ARCH_SETUP[arch]
    d = f[(f.setup == setup) & (f.prompt == prompt)]
    if ov is not None:
        d = d[d.overlap == ov]
    return d.iloc[0]


def fig_story_1_batch():
    """Graph 1: largest decode batch per worker (one GPU, or one A/F pair), and in the whole system."""
    f = _pools()
    nums = pd.read_csv(HERE / "slide_numbers" / "slide_numbers.csv").set_index("check").value
    archs = [("Unified", "8 workers × 1 GPU"), ("P/D", "6 decode workers × 1 GPU"), ("Three pools", "3 A/F pairs")]
    with plt.rc_context(SLIDE_RC):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, prompt in zip(axes, (1024, 32768)):
            for i, (arch, workers) in enumerate(archs):
                r = _arch_row(f, "Three pools, perfect overlap" if arch == "Three pools" else arch, prompt)
                b = int(r.decode_batch_per_unit)
                total = int(r.units) * b
                color = ARCH["Three pools, perfect overlap" if arch == "Three pools" else arch][0]
                ax.bar(i, b, color=color, width=0.65)
                ax.text(i, b, f"{b}", ha="center", va="bottom", fontsize=12, color=INK, weight="bold")
                ax.annotate(f"{workers}\n= {total:,} sequences\nin flight", (i, 0), xytext=(0, -26),
                            textcoords="offset points", ha="center", va="top", fontsize=9, color=INK2)
            ax.set_xticks(range(len(archs)), [a for a, _ in archs])
            ax.tick_params(axis="x", pad=2)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
            ax.set_ylabel("max decode batch per worker")
            ax.set_title(f"Prompt S = {prompt // 1024}K, output 128", loc="left", color=INK)
            ax.grid(axis="x", visible=False)
        fig.text(0.01, -0.13,
                 f"Weights per GPU: unified / P/D decode GPU {nums['single GPU weights (GB)']:.0f} GB, "
                 f"attention GPU {nums['attention GPU weights (GB)']:.1f} GB, FFN GPU {nums['FFN GPU weights (GB)']:.0f} GB "
                 "(80 GB A100). Moving the experts off the attention GPU leaves ~75 GB for KV cache instead of ~20 GB.",
                 fontsize=9, color=INK2)
        fig.suptitle("1. Memory: an A/F pair holds 3.3–3.6× the sequences of one GPU", x=0.01, ha="left",
                     color=INK, fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        _save_slide(fig, "story_1_max_batch.png")


def fig_story_2_tpot():
    """Graph 2: decode time per token on the slide's four links, at one batch every worker can hold."""
    f = pd.read_csv(HERE / "gain_end" / "tpot.csv")
    f = f[(f.realism == 1) & (f.output == 128)]
    links = [(25, 20), (25, 1), (400, 20), (400, 1)]
    labels = [f"{bw} GB/s\n{lat} µs" for bw, lat in links]
    series = [("Unified = P/D (1 GPU)", "P/D", None, "#00b894", "-", "s"),
              ("Three pools, no overlap", "Three pools", 0, NO_OVERLAP, "--", "o"),
              ("Three pools, perfect overlap", "Three pools", 1, "#f47230", "-", "o")]
    with plt.rc_context(SLIDE_RC):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, prompt in zip(axes, (1024, 32768)):
            g = f[f.prompt == prompt]
            for label, arch, ov, color, style, marker in series:
                d = g[g.architecture == arch]
                d = d[d.overlap == ov] if ov is not None else d
                ys = [float(d[(d.bw_GBps == bw) & (d.latency_us == lat)].tpot_ms.iloc[0]) for bw, lat in links]
                ax.plot(range(4), ys, style, color=color, marker=marker, markersize=6, label=label)
                below = arch == "P/D"  # the 1-GPU line sits just under the no-overlap line: label it below
                for x, y in zip(range(4), ys):
                    ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, -15 if below else 7),
                                ha="center", fontsize=9, color=color)
            ax.set_xticks(range(4), labels)
            ax.set_xlim(-0.4, 3.4)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
            ax.set_ylabel("TPOT, ms per output token")
            ax.set_title(f"S = {prompt // 1024}K, batch {int(g.batch_per_worker.iloc[0])} per worker", loc="left", color=INK)
            ax.set_xlabel("link (bandwidth, latency per transfer)")
        axes[0].legend(loc="lower left", fontsize=9)
        fig.text(0.01, -0.06,
                 "Same batch per worker for every architecture (one GPU's largest). Output 128, realism on. "
                 "Three pools uses 2 GPUs per worker, so it has 3 workers where P/D has 6.",
                 fontsize=9, color=INK2)
        fig.suptitle("2. Decode latency: perfect overlap cuts TPOT ~45%; without overlap the link adds up to 9%",
                     x=0.01, ha="left", color=INK, fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        _save_slide(fig, "story_2_tpot.png")


def fig_story_3_ttft():
    """Graph 3: modeled TTFT (no queueing), split into prefill, KV handoff and the first decode step."""
    archs = ["Unified", "P/D", "Three pools, no overlap", "Three pools, perfect overlap"]
    parts = [("prefill (unified: waits for its static batch)", "#9db7d9"), ("KV handoff to decode", "#f2a600"),
             ("first decode step", "#444444")]
    with plt.rc_context(SLIDE_RC):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        ttft, kv_slow = {}, 0.0
        for ax, prompt in zip(axes, (1024, 32768)):
            xt, xl = [], []
            for g, (link, lname) in enumerate(((SLOW, "25 GB/s, 20 µs"), (FAST, "400 GB/s, 1 µs"))):
                f = _pools(link=link)
                for i, arch in enumerate(archs):
                    r = _arch_row(f, arch, prompt)
                    x = g * (len(archs) + 1) + i
                    step = r.first_step_ms / 1e3
                    kv = r.kv_wait_s
                    ttft[(prompt, g, arch)] = r.ttft_s
                    if g == 0:
                        kv_slow = max(kv_slow, kv)
                    pre = r.ttft_s - step - kv
                    bottom = 0.0
                    for (pname, pcolor), v in zip(parts, (pre, kv, step)):
                        ax.bar(x, v, bottom=bottom, color=pcolor, width=0.8, edgecolor=ARCH[arch][0], linewidth=2,
                               label=pname if (g == 0 and i == 0) else None)
                        bottom += v
                    ax.text(x, bottom, f"{bottom:.2f}" if bottom < 10 else f"{bottom:.1f}", ha="center", va="bottom",
                            fontsize=9, color=INK)
                    xt.append(x)
                    xl.append({"Unified": "Unified", "P/D": "P/D", "Three pools, no overlap": "3 pools\nno ovl.",
                               "Three pools, perfect overlap": "3 pools\noverlap"}[arch])
                ax.text(g * (len(archs) + 1) + 1.5, -0.2, lname, transform=ax.get_xaxis_transform(), ha="center",
                        fontsize=10, color=INK)
            ax.set_xticks(xt, xl, fontsize=9)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
            ax.set_ylabel("modeled TTFT (s), excluding queueing")
            ax.set_title(f"S = {prompt // 1024}K, output 128", loc="left", color=INK)
            ax.grid(axis="x", visible=False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, -0.06))
        fig.text(0.01, -0.13,
                 "Bar outline = architecture. Disaggregated: own prefill batch + the part of the layer-by-layer KV "
                 "stream that prefill does not hide + one decode step. Unified: prefill of its whole static decode "
                 "batch + decode step 0.",
                 fontsize=9, color=INK2)
        cuts = [ttft[(p, g, "Unified")] / v for (p, g, a), v in ttft.items() if a != "Unified"]
        kv_text = ("the streamed KV handoff is fully hidden even at 25 GB/s" if kv_slow < 5e-4
                   else f"the streamed KV handoff adds ≤ {kv_slow:.2f} s at 25 GB/s")
        fig.suptitle(f"3. TTFT: separating prefill cuts TTFT {min(cuts):.1f}–{max(cuts):.1f}×; {kv_text}",
                     x=0.01, ha="left", color=INK, fontsize=14)
        fig.tight_layout(rect=(0, 0.02, 1, 0.95))
        _save_slide(fig, "story_3_ttft.png")


def fig_story_4_throughput():
    """Graph 4: system output tok/s on 8 GPUs (O x min(prefill, decode) requests/s for the pools)."""
    rows = ["Unified", "P/D", "Three pools, no overlap", "Three pools, perfect overlap", "Best split found"]
    cols = [(1024, 32), (1024, 128), (32768, 32), (32768, 128)]
    with plt.rc_context(SLIDE_RC):
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
        for ax, (link, lname) in zip(axes, ((SLOW, "slow link: 25 GB/s, 20 µs"), (FAST, "fast link: 400 GB/s, 1 µs"))):
            vals = np.zeros((len(rows), len(cols)))
            notes = [["" for _ in cols] for _ in rows]
            for j, (prompt, output) in enumerate(cols):
                f = _pools(output=output, link=link)
                unified = float(_arch_row(f, "Unified", prompt).tok_s)
                for i, arch in enumerate(rows):
                    if arch == "Best split found":
                        d = f[(f.setup == "best split (search)") & (f.prompt == prompt)]
                        r = d.loc[d.tok_s.idxmax()]
                        unit = str(r.decode_unit).replace("single", "1 GPU").replace("afd_", "AFD ")
                        notes[i][j] = f"\n{int(r.prefill_gpus)}P + {int(r.units)}× {unit}"
                    else:
                        r = _arch_row(f, arch, prompt)
                    vals[i, j] = float(r.tok_s)
                    notes[i][j] = f"{r.tok_s:,.0f}\n{r.tok_s / unified:.2f}×" + notes[i][j]
            # Color by speedup over unified (log scale, centered on 1), so every column reads the same way.
            speed = vals / vals[0:1, :]
            im = ax.imshow(np.log2(speed), cmap="RdBu", vmin=-2, vmax=2, aspect="auto")
            for i in range(len(rows)):
                for j in range(len(cols)):
                    ax.text(j, i, notes[i][j], ha="center", va="center", fontsize=9,
                            color="white" if abs(np.log2(speed[i, j])) > 1.3 else INK)
            ax.set_xticks(range(len(cols)), [f"S = {p // 1024}K\nO = {o}" for p, o in cols])
            ax.set_yticks(range(len(rows)), rows if ax is axes[0] else [""] * len(rows))
            ax.axhline(3.5, color="white", linewidth=3)
            ax.grid(False)
            ax.set_title(lname, loc="left", color=INK)
            for s in ax.spines.values():
                s.set_visible(False)
        cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, ticks=[-2, -1, 0, 1, 2])
        cbar.ax.set_yticklabels(["0.25×", "0.5×", "1×", "2×", "4×"])
        cbar.set_label("system tok/s ÷ unified")
        fig.text(0.01, -0.08,
                 "Cells: system output tok/s on 8 A100s, and speedup over unified. Pools: O × min(prefill requests/s, "
                 "decode requests/s), steady state, no queueing; unified: static batches. Realism on.",
                 fontsize=9, color=INK2)
        fig.suptitle("4. Throughput: with 2 prefill GPUs both disaggregated splits are prefill-bound and lose to unified",
                     x=0.01, ha="left", color=INK, fontsize=14)
        _save_slide(fig, "story_4_throughput.png")


# ---------------------------------------------------------------------------- the 1A + 1F pair

PAIR_SERIES = [  # (label, design, overlap, color, style, marker). All solid: line style is the link latency.
    ("1 GPU", "1 GPU", None, "#257de0", "-", "s"),
    ("AFD 1A+1F, no overlap", "AFD 1A+1F", 0, NO_OVERLAP, "-", "o"),
    ("AFD 1A+1F, overlap", "AFD 1A+1F", 1, "#f47230", "-", "o"),
    ("DP attention + EP2", "DP attention + EP2", None, COLOR["dp_ep2"], "-", "D"),
]
DP_EP = "DP attention + EP2"
PAIR_BASE = {"prompt": 2048, "output": 128, "batch": 32, "link": (100.0, 5.0)}  # the required point, O = 128
# The bandwidth panels sweep bandwidth on the x axis; line style tells the link latency apart (µs).
PAIR_LATENCY_STYLES = ((1.0, "-"), (10.0, "--"), (20.0, ":"))


def _pair(f, design, ov, link):
    """``design``'s rows (``ov``: AFD's overlap) at ``link``, for designs that use the link."""
    d = f[f.design == design]
    if ov is not None:
        d = d[d.overlap == ov]
    if d.bw_GBps.notna().any():  # one GPU has no link
        d = d[(d.bw_GBps == link[0]) & (d.latency_us == link[1])]
    return d


def _linked(g, design, ov):
    """``design``'s rows on every swept link (``ov``: AFD's overlap, None for others)."""
    d = g[g.design == design]
    return d if ov is None else d[d.overlap == ov]


def _pair_at_limit(d, design):
    """Rows of ``design`` at its own largest batch."""
    lim = {"1 GPU": d.b_max_single_gpu, DP_EP: d.b_max_dp_ep2}.get(design, d.b_max_attention_gpu)
    return d[d.batch == lim]


def _pair_limits(g):
    """Every design's largest batch at one prompt and output: one GPU, the attention GPU, DP + EP2."""
    return {int(g.b_max_single_gpu.iloc[0]), int(g.b_max_attention_gpu.iloc[0]),
            int(g[g.design == DP_EP].b_max_dp_ep2.iloc[0])}


def _batch_ticks(ax, bt):
    """Batch ticks; a tick too close to the one before it drops a line so the two stay readable."""
    labels = [("\n" if i and bt[i] / bt[i - 1] < 1.6 else "") + str(b) for i, b in enumerate(bt)]
    ax.set_xticks(bt, labels, fontsize=9)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def _label_ends(ax, d_by_series, metric):
    """Mark each design's largest batch and label it with B and tok/s per GPU. Ends near the right
    edge get their labels in a column past the last batch, spread so they do not overlap."""
    ends = []
    for (label, design, ov, color, style, marker), d in d_by_series:
        end = _pair_at_limit(d, design)
        if not end.empty:
            ends.append((end.iloc[0], color))
    right = max(e.batch for e, _ in ends)
    gap = 0.16 * max(e[metric] for e, _ in ends)  # two-line labels
    column = sorted([x for x in ends if x[0].batch >= right / 2], key=lambda x: -x[0][metric])
    ys = []
    for e, _ in column:
        ys.append(min(e[metric], ys[-1] - gap) if ys else e[metric])
    for e, color in ends:
        ax.plot(e.batch, e[metric], "o", color=color, markersize=8, markeredgecolor="white",
                markeredgewidth=1.5, zorder=5)
    text = lambda e: f"B={int(e.batch)}\n{e.tok_s_per_gpu:,.0f} tok/s per GPU"
    for (e, color), y in zip(column, ys):
        ax.annotate(text(e), (e.batch, e[metric]), xytext=(right * 1.45, y), textcoords="data", fontsize=8,
                    color=color, va="center", zorder=6, arrowprops=dict(arrowstyle="-", color=color, lw=0.8),
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    for e, color in ends:
        if e.batch < right / 2:
            ax.annotate(text(e), (e.batch, e[metric]), textcoords="offset points", xytext=(-6, 6), fontsize=8,
                        color=color, ha="right", va="bottom", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def _flat(ax, g, metric, xs):
    """Designs with no link (one GPU): a flat line across ``xs``."""
    for label, design, ov, color, _, marker in PAIR_SERIES:
        d = g[g.design == design]
        if not d.empty and d.bw_GBps.isna().all():
            y = float(g[g.design == design][metric].iloc[0])
            ax.plot([xs[0], xs[-1]], [y, y], "-", color=color, label=label)


def _pair_link_panel(ax, g, metric, pb, where, note=False, others="left panels"):
    """``metric`` against link bandwidth (log), one line per latency. ``g``: the rows to draw (one batch
    per design). The AFD pair and DP attention + EP2 use the same link; one GPU has none, so it is
    flat. Stars: the required link of the left panels."""
    afd = g[g.design == "AFD 1A+1F"]
    bws = sorted(afd[afd.latency_us.isin([lat for lat, _ in PAIR_LATENCY_STYLES])].bw_GBps.unique())
    _flat(ax, g, metric, bws)
    for label, design, ov, color, _, marker in PAIR_SERIES:
        d = _linked(g, design, ov)
        if d.bw_GBps.isna().all():
            continue
        for lat, style in PAIR_LATENCY_STYLES:
            s = d[d.latency_us == lat].sort_values("bw_GBps")
            ax.plot(s.bw_GBps, s[metric], style, color=color, marker=marker, markersize=3)
        req = d[(d.bw_GBps == pb["link"][0]) & (d.latency_us == pb["link"][1])]
        ax.plot(req.bw_GBps, req[metric], "*", color=color, markersize=11, markeredgecolor="white", zorder=5)
    ax.set_xscale("log")
    ax.set_xticks(bws, [f"{b:g}" for b in bws], fontsize=8)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(f"link bandwidth, GB/s ({where})")
    handles = [matplotlib.lines.Line2D([], [], color=INK2, linestyle=style, label=f"{lat:g} µs")
               for lat, style in PAIR_LATENCY_STYLES]
    handles.append(matplotlib.lines.Line2D([], [], color=INK2, marker="*", markersize=9, linestyle="",
                                           label=f"{pb['link'][0]:g} GB/s, {pb['link'][1]:g} µs ({others})"))
    ax.legend(handles=handles, title="link latency", loc="upper right", fontsize=8, title_fontsize=8)
    if note:  # TPOT: where the link stops hiding
        at = afd[afd.latency_us.isin([lat for lat, _ in PAIR_LATENCY_STYLES])]
        ov = at[at.overlap == 1]
        flat = ov.tpot_ms.min()
        lowest = ov.groupby("bw_GBps").tpot_ms.max()
        spread = at[at.overlap == 0].groupby("bw_GBps").tpot_ms.agg(lambda v: v.max() - v.min())
        text = (f"with overlap the transfer hides behind\nthe FFN down to "
                f"{lowest[lowest <= flat * 1.001].index.min():g} GB/s. 1 → 20 µs latency\nadds "
                f"{spread.max():.1f} ms without overlap, and\nnothing with overlap while the link hides")
        ax.text(0.98, 0.42, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)


def _pair_latency_panel(ax, g, metric, pb, where):
    """``metric`` against link latency (log) at the required bandwidth. Star: the required latency."""
    bw = pb["link"][0]
    afd = g[(g.design == "AFD 1A+1F") & (g.bw_GBps == bw)]
    lats = sorted(afd.latency_us.unique())
    _flat(ax, g, metric, lats)
    for label, design, ov, color, style, marker in PAIR_SERIES:
        d = _linked(g, design, ov)
        if d.bw_GBps.isna().all():
            continue
        d = d[d.bw_GBps == bw].sort_values("latency_us")
        ax.plot(d.latency_us, d[metric], style, color=color, marker=marker, markersize=3, label=label)
        req = d[d.latency_us == pb["link"][1]]
        ax.plot(req.latency_us, req[metric], "*", color=color, markersize=11, markeredgecolor="white", zorder=5)
    ax.set_xscale("log")
    ax.set_xticks(lats, [f"{v:g}" for v in lats], fontsize=8)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(f"link latency, µs ({bw:g} GB/s; {where})")


def _pair_figure(metric, ylabel, name, title):
    """One row of four panels for ``metric``: against batch, prompt, link bandwidth and link latency
    (other inputs at the required point: prompt 2048, output 128, batch 32, 100 GB/s / 5 µs). Realism on."""
    f = pd.read_csv(HERE / "pair" / "pair.csv")
    f = f[f.realism == 1]
    pb = PAIR_BASE
    with plt.rc_context(SLIDE_RC):
        fig, axes = plt.subplots(1, 4, figsize=(20, 4.4))
        by_series = []
        for series in PAIR_SERIES:
            label, design, ov, color, style, marker = series
            # 1. against batch
            d = _pair(f[(f.prompt == pb["prompt"]) & (f.output == pb["output"])], design, ov, pb["link"]).sort_values("batch")
            axes[0].plot(d.batch, d[metric], style, color=color, marker=marker, markersize=4, label=label)
            by_series.append((series, d))
            # 2. against prompt
            d = _pair(f[(f.batch == pb["batch"]) & (f.output == pb["output"])], design, ov, pb["link"]).sort_values("prompt")
            axes[1].plot(d.prompt, d[metric], style, color=color, marker=marker, markersize=4, label=label)
        # 3 and 4. against link bandwidth (one line per latency), then link latency
        g = f[(f.prompt == pb["prompt"]) & (f.output == pb["output"]) & (f.batch == pb["batch"])]
        where = f"prompt {pb['prompt'] // 1024}K, batch {pb['batch']}"
        _pair_link_panel(axes[2], g, metric, pb, where, note=metric == "tpot_ms")
        _pair_latency_panel(axes[3], g, metric, pb, where)
        if metric == "tpot_ms":
            _label_ends(axes[0], by_series, metric)
        axes[0].set_xscale("log", base=2)
        gb = f[(f.prompt == pb["prompt"]) & (f.output == pb["output"])]
        limits = _pair_limits(gb)
        # Keep every design's limit; drop grid batches too close to one to read (115 vs 128 at 2K).
        bt = sorted(limits | {int(b) for b in gb.batch.unique() if all(max(b, l) / min(b, l) >= 1.6 for l in limits)})
        _batch_ticks(axes[0], bt)
        if metric == "tpot_ms":
            axes[0].set_xlim(0.8, max(limits) * 9)  # room for the label column right of the end points
        axes[0].set_xlabel(f"batch (prompt {pb['prompt'] // 1024}K; each design up to its limit)")
        axes[1].set_xscale("log", base=2)
        xt = sorted(f[(f.batch == pb["batch"]) & (f.output == pb["output"])].prompt.unique())
        axes[1].set_xticks(xt, [f"{p // 1024}K" for p in xt])
        axes[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes[1].set_xlabel(f"prompt length (batch {pb['batch']})")
        short = sorted(set(f.prompt.unique()) - set(_pair(f[(f.batch == pb["batch"]) & (f.output == pb["output"])],
                                                          "AFD 1A+1F", 1, pb["link"]).prompt))
        if short and metric != "ttft_s":  # TTFT has no notes
            lim = f[(f.prompt == short[0]) & (f.output == pb["output"])].b_max_attention_gpu.iloc[0]
            axes[1].text(0.98, 0.04, f"batch {pb['batch']} does not fit the attention GPU at {short[0] // 1024}K\n"
                         f"(it holds {lim}); 1 GPU stops where it runs out of memory",
                         transform=axes[1].transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
        for ax in axes:
            ax.set_ylabel(ylabel)
        if metric == "ttft_s":
            for ax in axes[:3]:  # batch, prompt and bandwidth span decades
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            axes[2].set_ylim(1, axes[2].get_ylim()[1] * 4)  # a labelled tick under the flat lines; room above
            axes[3].set_ylim(0, axes[3].get_ylim()[1] * 1.15)
        else:
            for ax in axes:
                ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
        axes[0].legend(loc="upper left", fontsize=9)
        fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        _save_slide(fig, name)


def fig_pair_throughput():
    """tok/s per GPU: against batch (prompt 2K), and at each design's largest batch against prompt,
    link bandwidth and link latency. Two-GPU designs count 2 GPUs. Realism on, output 128,
    100 GB/s / 5 µs unless swept."""
    f = pd.read_csv(HERE / "pair" / "pair.csv")
    f = f[(f.realism == 1) & (f.output == PAIR_BASE["output"])]
    pb = PAIR_BASE
    at_limit = _pair_at_limit

    with plt.rc_context(SLIDE_RC):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        axes = axes.flatten()  # batch, prompt / bandwidth, latency
        g2k = f[f.prompt == pb["prompt"]]
        for label, design, ov, color, style, marker in PAIR_SERIES:
            # 1. against batch, with each design's largest batch labelled
            d = _pair(g2k, design, ov, pb["link"]).sort_values("batch")
            axes[0].plot(d.batch, d.tok_s_per_gpu, style, color=color, marker=marker, markersize=4, label=label)
            end = at_limit(d, design).iloc[0]
            axes[0].plot(end.batch, end.tok_s_per_gpu, "o", color=color, markersize=8, markeredgecolor="white",
                         markeredgewidth=1.5, zorder=5)
            right = design != "1 GPU"  # the other end points sit at the right edge: label them to the right
            axes[0].annotate(f"{end.tok_s_per_gpu:,.0f}\n(B={int(end.batch)})", (end.batch, end.tok_s_per_gpu),
                             textcoords="offset points", xytext=(9, 0) if right else (-10, 4),
                             ha="left" if right else "right", va="center" if right else "bottom",
                             fontsize=9, color=color)
            # 2. at the largest batch, against prompt
            d = at_limit(_pair(f, design, ov, pb["link"]), design).sort_values("prompt")
            axes[1].plot(d.prompt, d.tok_s_per_gpu, style, color=color, marker=marker, markersize=4, label=label)
        # 3 and 4. at each design's largest batch, against link bandwidth, then link latency
        g = pd.concat([at_limit(g2k[g2k.design == design], design) for design in g2k.design.unique()])
        where = f"prompt {pb['prompt'] // 1024}K, largest batch"
        _pair_link_panel(axes[2], g, "tok_s_per_gpu", pb, where, others="top panels")
        _pair_latency_panel(axes[3], g, "tok_s_per_gpu", pb, where)
        axes[2].legend_.set_loc("lower right")
        axes[0].set_xscale("log", base=2)
        limits = _pair_limits(g2k)
        # Tick every grid batch except those too close to a design's limit to read; keep the limits.
        bt = sorted(limits | {int(b) for b in g2k.batch.unique() if all(max(b, l) / min(b, l) >= 1.6 for l in limits)})
        _batch_ticks(axes[0], bt)
        axes[0].set_xlim(0.8, max(limits) * 2.6)
        axes[0].set_xlabel(f"batch (prompt {pb['prompt'] // 1024}K)")
        axes[1].set_xscale("log", base=2)
        axes[1].set_yscale("log")
        axes[1].set_yticks([200, 500, 1000, 2000, 4000])
        axes[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        axes[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        xt = sorted(f.prompt.unique())
        axes[1].set_xticks(xt, [f"{p // 1024}K" for p in xt])
        axes[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes[1].set_xlabel("prompt length (each design at its largest batch)")
        for ax in (axes[0], axes[2], axes[3]):
            ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        for ax in axes:
            ax.set_ylabel("tok/s per GPU")
        axes[0].legend(loc="upper left", fontsize=9)
        fig.suptitle("Throughput per GPU", x=0.01, ha="left", color=INK, fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        _save_slide(fig, "pair_throughput.png")


def fig_pair_tpot():
    _pair_figure("tpot_ms", "TPOT (ms per output token)", "pair_tpot.png", "TPOT")


def fig_pair_ttft():
    _pair_figure("ttft_s", "TTFT (s)", "pair_ttft.png", "TTFT")


# ---------------------------------------------------------------------------- slide figures: memory, overlap timeline

MEM_COLORS = {"weights": "#d8c8ec", "fixed": "#bcd7f2", "kv": "#c6ead0", "free": "#e8ebef"}


def fig_memory():
    """What each GPU holds (80 GB card) and the largest decode batch, single GPU vs the AFD pair.
    Weights from the slide-number check; largest batch and capacity from the required evaluation's
    memory table (prompt 2048, output 128)."""
    nums = pd.read_csv(HERE / "slide_numbers" / "slide_numbers.csv").set_index("check").value
    mem = pd.read_csv(HERE / "required" / "memory.csv")
    mem = mem[mem.output == 128].set_index("afd_side")
    cap = float(mem.capacity_gib.iloc[0])
    gib = lambda gb: gb * 1e9 / 2 ** 30  # the check reports GB; memory is in GiB like the capacity
    rows = [("Single GPU", [(gib(nums["single GPU weights (GB)"]), "weights", "weights")], "kv"),
            ("AFD attention GPU", [(gib(nums["attention GPU weights (GB)"]), "fixed", "fixed weights")], "kv"),
            ("AFD FFN GPU", [(gib(nums["FFN GPU weights (GB)"]), "weights", "weights")], "free")]
    with plt.rc_context(SLIDE_RC):
        fig, (ax, axb) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
        for i, (name, parts, rest) in enumerate(rows):
            y, left = 1.4 * (len(rows) - 1 - i), 0.0
            for size, kind, label in parts + [(cap - sum(p[0] for p in parts), rest, None)]:
                ax.barh(y, size, left=left, color=MEM_COLORS[kind], edgecolor="white", height=0.6)
                text = f"{size:.1f} GiB" if size > 6 else f"{size:.2f} GiB"
                text += f" {label}" if label else ""
                if size > 6:
                    ax.text(left + size / 2, y, text, ha="center", va="center", fontsize=11, color=INK)
                else:
                    ax.text(left + size + 0.8, y - 0.42, text, ha="left", va="center", fontsize=9, color=INK2)
                left += size
            ax.text(0, y + 0.4, name, ha="left", va="bottom", fontsize=12, color=INK, fontweight="bold")
        ax.set_xlim(0, cap)
        ax.set_ylim(-0.7, 1.4 * (len(rows) - 1) + 0.9)
        ax.set_yticks([])
        ax.set_xlabel(f"GiB ({cap:.0f} GiB per GPU)")
        handles = [matplotlib.patches.Patch(color=MEM_COLORS[k], label=l) for k, l in
                   (("weights", "weights"), ("fixed", "attention weights + embedding + head"),
                    ("kv", "KV cache"), ("free", "unused (no KV on the FFN GPU)"))]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=9, frameon=False)
        ax.set_title("GPU memory, Qwen3-30B-A3B", loc="left", color=INK)
        one, att = int(mem.loc["both", "b_max"]), int(mem.loc["attention", "b_max"])
        axb.bar([0, 1], [one, att], color=[COLOR["single"], COLOR["afd_1:1"]], width=0.6)
        for x, v in ((0, one), (1, att)):
            axb.text(x, v, f"{v}", ha="center", va="bottom", fontsize=16, fontweight="bold", color=INK)
        axb.set_xticks([0, 1], ["Single GPU", "AFD (1A+1F)"])
        axb.set_ylim(0, att * 1.2)
        axb.set_ylabel("sequences")
        axb.set_title("Largest decode batch (2K prompt + 128 output)", loc="left", color=INK)
        _save_slide(fig, "memory.png")


def _timeline_schedule(tA, tF, tc, layers, micro):
    """Start times of each (layer, micro-batch) on the attention GPU and the FFN GPU. Each GPU runs one
    job at a time in order; a layer's FFN waits for its attention plus one transfer, and the next
    layer's attention waits for that FFN plus one transfer."""
    att, ffn, a_free, f_free, back = [], [], 0.0, 0.0, {}
    for layer in range(layers):
        for m in range(micro):
            a0 = max(a_free, back.get(m, 0.0))
            att.append((a0, m)); a_free = a0 + tA
            f0 = max(f_free, a_free + tc)
            ffn.append((f0, m)); f_free = f0 + tF
            back[m] = f_free + tc
    return att, ffn, max(f_free, a_free)


def fig_overlap_timeline():
    """Slide figure: no overlap vs the ideal overlap vs 2 micro-batches, for 3 layers of the AFD pair at
    its largest batch, drawn to scale from the micro-batch study's per-layer terms (revised MoE pricing,
    prompt 2048, output 256, 100 GB/s, 5 µs)."""
    f = pd.read_csv(HERE / "microbatch" / "microbatch.csv")
    f = f[(f.realism == 1) & (f.m == 1)]
    whole = f[(f.micro == 1) & (f.variant == "fanout_nooverlap")].sort_values("batch_total").iloc[-1]
    half = f[f.micro == 2].sort_values("batch_total").iloc[-1]
    layers, gray, mb = 3, "#9aa0a6", ("#3b78d8", "#e8a838")
    no_a, no_f, no_end = _timeline_schedule(whole.tA_us, whole.tF_us, whole.tc_us, layers, 1)
    step = max(whole.tA_us, whole.tF_us, whole.tc_us)
    ideal = ([(i * step, 0) for i in range(layers)], [(i * step, 0) for i in range(layers)])
    mb_a, mb_f, mb_end = _timeline_schedule(half.tA_us, half.tF_us, half.tc_us, layers, 2)
    rows = [("No overlap: the GPUs take turns", no_a, no_f, whole, False),
            ("Ideal overlap, no micro-batches: only the bigger job counts", *ideal, whole, False),
            ("2 micro-batches: both GPUs work at once, finishes sooner", mb_a, mb_f, half, True)]
    with plt.rc_context(SLIDE_RC):
        fig, ax = plt.subplots(figsize=(9, 6.2))
        y = 0.0
        for title, att, ffn, t, split in rows:
            ax.text(0, y + 0.25, title, fontsize=10.5, color=INK, va="bottom")
            for lane, jobs, dur, name in ((y - 0.45, att, t.tA_us, "Attention GPU"), (y - 1.15, ffn, t.tF_us, "FFN GPU")):
                for start, m in jobs:
                    ax.barh(lane, dur, left=start, height=0.5, color=mb[m] if split else gray, edgecolor="white")
                ax.text(-40, lane, name, ha="right", va="center", fontsize=10, color=INK2)
            y -= 2.2
        ax.axvline(no_end, color=INK2, linestyle=":", linewidth=1.2)
        ax.text(no_end, 0.35, " no overlap done", fontsize=9, color=INK2, va="bottom")
        ax.set_xlim(-20, no_end * 1.12)
        ax.set_ylim(y + 0.6, 1.0)
        ax.set_yticks([])
        ax.set_xlabel(f"time (µs), {layers} layers")
        for side in ("left", "top", "right"):
            ax.spines[side].set_visible(False)
        handles = [matplotlib.patches.Patch(color=gray, label=f"whole batch ({int(whole.batch_total)})"),
                   matplotlib.patches.Patch(color=mb[0], label="micro-batch 1"),
                   matplotlib.patches.Patch(color=mb[1], label="micro-batch 2")]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=9)
        ax.set_title(f"Large batch: attention is the big job (tA {whole.tA_us:,.0f} µs, tF {whole.tF_us:,.0f} µs per layer)",
                     loc="left", color=INK, fontsize=12)
        ax.text(0.0, -0.2, f"Splitting halves attention ({half.tA_us:,.0f} µs per micro-batch), which now hides behind "
                 f"the FFN ({half.tF_us:,.0f} µs).\nThe FFN also runs twice, but it was the smaller job.",
                transform=ax.transAxes, va="top", fontsize=9.5, color=INK2)
        _save_slide(fig, "overlap_timeline.png")


def main():
    for fn in (fig_mn, fig_context, fig_link, fig_microbatch, fig_microbatch_throughput, fig_eight_gpu, fig_dense,
               fig_validation, fig_gain_end,
               fig_slide_scorecard, fig_slide_prompt, fig_slide_link, fig_slide_capacity, fig_slide_required_table,
               fig_story_1_batch, fig_story_2_tpot, fig_story_3_ttft, fig_story_4_throughput,
               fig_pair_tpot, fig_pair_ttft, fig_pair_throughput, fig_memory, fig_overlap_timeline):
        try:
            fn()
        except FileNotFoundError as e:
            print(f"skip {fn.__name__}: {e.filename} not found")


if __name__ == "__main__":
    main()
