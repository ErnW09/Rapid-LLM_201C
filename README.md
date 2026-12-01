# Project 1: Attention/FFN Disaggregation (AFD) on Qwen3-30B-A3B

This branch adds AFD to RAPID-LLM: decode attention and the FFN (the experts) run on separate GPUs,
with the hidden state sent between them at every layer. One script, `run_all.py`, runs every study
and draws every figure in the presentation.

## 1. Environment

- Python 3.12 or newer
- Python packages: numpy, pandas, pyyaml, graphviz (the Python package only), matplotlib, pytest.

## 2. Setup

The project is on the `straight_shot` branch (the default branch, `main`, does not have it):

```bash
git clone -b straight_shot https://github.com/ErnW09/Rapid-LLM_201C.git
cd Rapid-LLM_201C
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt matplotlib pytest
```

Check that it works (about 2 minutes):

```bash
pytest -q
```

## 3. Inputs

You don't need to edit anything. The scripts read these files and write temporary copies with the
batch, prompt, output and link of each run.

| File | What it is |
|---|---|
| `configs/model-config/course_project/qwen3_30b_a3b_inf.yaml` | The model. Its `project_param` block holds the AFD settings (see section 6). |
| `configs/hardware-config/course_project/a100_80GB_1gpu.yaml` | One A100 80 GB. |

## 4. Run everything

```bash
python run_all.py
```

It takes about 15 minutes. It writes every result as a CSV under `results/` and every figure
under `results/figures/`, then prints a summary of the steps.

Useful options:

```bash
python run_all.py --list          # list the steps
python run_all.py --only r        # just the required evaluation (about 1 minute)
python run_all.py --only plots    # redraw the figures from the existing CSVs
```

The CSVs from our runs are already committed, so `--only plots` gives the presentation figures
straight away.

## 5. Where each presentation result comes from

Most results use the "revised" MoE pricing (section 6). The required evaluation uses the unmodified
("base") simulator.

| Presentation result | Step | CSV | Figure |
|---|---|---|---|
| Required evaluation: B = 32, prompt 2048, output 128 and 256, 100 GB/s, 5 µs | `r` | `results/r/r1_runs.csv` (TTFT, TPOT, tok/s), `r2_layers.csv` (tA, tF, tc per layer), `r3_memory.csv` (largest batch per side) | `slide_required_eval_table.png` |
| Validation against measured A100 numbers | `v2` | `results/v2/v2.csv` | `validation.png` |
| Checks against the instructor's numbers (transfer per step, weights per side) | `v1` | `results/v1/v1.csv` | |
| 1 attention + 1 FFN GPU against 1 GPU and DP attention + EP2: TTFT, TPOT, throughput against batch, prompt, link bandwidth and link latency | `c10` | `results/c10/pair.csv` | `pair_ttft.png`, `pair_tpot.png`, `pair_throughput.png` |
| 8 GPUs: Unified, P/D (2P + 6D), three pools (2P + 3A + 3F), best split | `c7`, `c9` | `results/c7/pools.csv`, `results/c9/system*.csv` | `slide_splits_scorecard.png`, `slide_splits_vs_prompt.png`, `slide_splits_vs_link.png`, `slide_splits_capacity.png`, `story_1_max_batch.png` to `story_4_throughput.png`, `c7_pools.png` |
| Where the AFD gain ends (transfer time, prompt length) | `c9` | `results/c9/link*.csv`, `prompt*.csv`, `tpot.csv` | `c9_gain_end.png` |
| Context length 1K–32K | `c2` | `results/c2/context.csv` | `c2_context.png` |
| Link latency × bandwidth | `c3` | `results/c3/link.csv` | `c3_link.png` |
| m attention : n FFN GPUs | `mn` | `results/mn/mn.csv` | `mn_heatmap.png` |
| Micro-batching against perfect overlap | `c5` | `results/c5/microbatch.csv` | `c5_microbatch.png`, `c5_throughput.png` |
| Mixed hardware per side | `c6` | `results/c6/mixed_hardware.csv` | |
| Dense model (Llama-3.1-8B) | `c8` | `results/c8/dense.csv` | `c8_dense_frontier.png` |
| 2-GPU designs, TP2 and PP2 included (table only) | `c1` | `results/c1/frontier.csv` | |

All figures are in `results/figures/`. Each CSV's first column is the git commit that made it.

## 6. What we changed, and running one config by hand

| File | Change |
|---|---|
| `inference_timing.py` | The AFD decode step (`_build_decode_transformer_results`) and the prefill-to-attention KV handoff in TTFT |
| `memory_estimation.py` | What each GPU holds, for the largest batch per side |
| `train_timing.py` | The two MoE switches ("revised" pricing) |
| `afd_sweep.py`, `afd_compose.py` | The studies |
| `results/plot.py` | The figures |
| `run_all.py` | Runs everything |

The AFD settings are in the `project_param` block of the model YAML:

```yaml
project_param:
  afd_side: "both"            # both (1 GPU), attention, ffn, no_overlap or overlap
  afd_link_bw_GBps: 100       # link bandwidth, each direction
  afd_link_latency_us: 5      # latency per transfer
  moe_single_launch: false    # true: one kernel launch per grouped expert GEMM
  moe_active_experts: false   # true: count only the experts the batch uses
```

To run one config by hand, edit a copy of the model YAML (for example set `afd_side: "overlap"`)
and run:

```bash
python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
                   --model_config path/to/your_copy.yaml
```

It prints the prefill time, decode time and TTFT. The full summary is in `output/LLM/`.
`docs/summary.md` explains the method and results in more detail.
