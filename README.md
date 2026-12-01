# ECE201C Project 1: Attention/FFN Disaggregation (AFD) on Qwen3-30B-A3B

This fork of RAPID-LLM adds attention/FFN disaggregation: decode attention (with the KV cache) runs
on one GPU and the FFN (the experts) on another, with the hidden state sent between them at every
layer. One script, `run_all.py`, runs every case study and draws every figure in the presentation.

RAPID-LLM's own guide (setup, running a config, how a decode step is priced) is in
[RAPID_LLM_README.md](RAPID_LLM_README.md). The course's project descriptions are in
[PROJECTS.md](PROJECTS.md) and [COURSE_README.md](COURSE_README.md).

## 1. Environment

- Python 3.12 or newer, on macOS or Linux. No GPU is needed: RAPID-LLM is an analytical model.
- Python packages: numpy, pandas, pyyaml, graphviz (the Python package only), matplotlib, pytest.

## 2. Setup

The project is on the `proj_imp` branch:

```bash
git clone -b proj_imp https://github.com/ErnW09/Rapid-LLM_201C.git
cd Rapid-LLM_201C
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt matplotlib pytest
```

Check that it works (about 2 minutes):

```bash
pytest -q
```

A few tests compare against results that `run_all.py` writes; they are skipped until you have run it.

## 3. Inputs

You don't need to edit anything. The scripts read these files and write temporary copies with the
batch, prompt, output and link of each run.

| File | What it is |
|---|---|
| `configs/model-config/course_project/qwen3_30b_a3b_inf.yaml` | The model. Its `project_param` block holds the AFD settings (section 7). |
| `configs/hardware-config/course_project/a100_80GB_1gpu.yaml` | One A100 80 GB. |

## 4. Reproduce everything (one command)

```bash
python run_all.py
```

It takes about 15 minutes. It runs every case study, writes each one's results as CSVs under
`results/<step>/`, draws every figure into `results/figures/`, and prints a summary of the steps.

Useful options:

```bash
python run_all.py --list               # list the steps
python run_all.py --only required      # just the required evaluation (about 1 minute)
python run_all.py --only plots         # redraw the figures from existing CSVs
```

## 5. Figures and results in the presentation

All figures are drawn by `run_all.py` into `results/figures/`. The slides use these, in order:

| Slide | What it shows | Step | Figure (`results/figures/`) | Data (`results/`) |
|---|---|---|---|---|
| 5. MoE inference modifications | Base RAPID-LLM overestimates single-GPU TPOT more than 10× at small batch (numbers only, no figure) | `validation` | | `validation/validation.csv` |
| 6. Memory | What each GPU holds, and the largest decode batch: 115 (single GPU) → 386 (AFD attention GPU) at 2K prompt + 128 output | `slide_numbers`, `required` | `memory.png` | `slide_numbers/slide_numbers.csv` (weights per GPU), `required/memory.csv` (largest batch) |
| 7. TTFT/TPOT | 1 GPU vs AFD 1A+1F (with and without overlap) vs DP attention + EP2, against batch, prompt, link bandwidth and link latency | `pair` | `pair_tpot.png`, `pair_ttft.png` | `pair/pair.csv` |
| 8. Throughput | Throughput per GPU for the same four sweeps | `pair` | `pair_throughput.png` | `pair/pair.csv` |
| 9. Efficient GPU utilization | No overlap vs ideal overlap vs 2 micro-batches, to scale for the AFD pair at its largest batch | `microbatch` | `overlap_timeline.png` | `microbatch/microbatch.csv` |
| 10. Multi-attention GPUs | AFD 1:1 vs 4:1 throughput per decode GPU: no overlap, 2 micro-batches, perfect-overlap bound (2K input, 256 output, 100 GB/s, 5 µs) | `microbatch` | `microbatch_throughput.png` | `microbatch/microbatch.csv` |

The slide-7 and slide-8 defaults (when a panel does not sweep them): Qwen3-30B-A3B on one A100 80 GB,
prompt 2048, output 128, batch 32 (TTFT and TPOT; throughput uses each design's largest batch),
100 GB/s per direction and 5 µs latency, revised MoE pricing.

## 6. Other results (not in the slides)

The same command also produces these:

| Result | Step | Figure (`results/figures/`) | Data (`results/`) |
|---|---|---|---|
| Required evaluation: batch 32, prompt 2048, output 128 and 256, 100 GB/s, 5 µs (base simulator): TTFT, TPOT, tok/s, per-layer terms, largest batch per side | `required` | `slide_required_eval_table.png` | `required/runs.csv`, `layers.csv`, `memory.csv` |
| Validation: base vs revised MoE pricing against measured A100 numbers | `validation` | `validation.png` | `validation/validation.csv` |
| Check of the instructor's numbers (transfer per step, weights per side) | `slide_numbers` | | `slide_numbers/slide_numbers.csv` |
| 8 GPUs: unified, P/D (2P + 6D), three pools (2P + 3A + 3F), best split | `eight_gpu`, `gain_end` | `slide_splits_scorecard.png`, `slide_splits_vs_prompt.png`, `slide_splits_vs_link.png`, `slide_splits_capacity.png`, `story_1_max_batch.png` to `story_4_throughput.png`, `eight_gpu_pools.png` | `eight_gpu/pools.csv`, `gain_end/system*.csv` |
| Where the AFD gain ends (transfer time, prompt length) | `gain_end` | `gain_end.png` | `gain_end/link*.csv`, `prompt*.csv`, `tpot.csv` |
| Micro-batching against perfect overlap (step time) | `microbatch` | `microbatch.png` | `microbatch/microbatch.csv` |
| Context length 1K–32K | `context` | `context.png` | `context/context.csv` |
| Link latency × bandwidth | `link` | `link.png` | `link/link.csv` |
| m attention : n FFN GPUs | `mn` | `mn_heatmap.png` | `mn/mn.csv` |
| Dense model (Llama-3.1-8B) | `dense` | `dense_frontier.png` | `dense/dense.csv` |
| Mixed hardware per side | `hardware` | | `hardware/mixed_hardware.csv` |
| 2-GPU designs, TP2 and PP2 included | `two_gpu` | | `two_gpu/frontier.csv` |

Each CSV's first column is the git commit that produced it.

## 7. What we changed, and running one config by hand

| File | Change |
|---|---|
| `inference_timing.py` | The AFD decode step (`_build_decode_transformer_results`) and the prefill-to-attention KV handoff in TTFT |
| `memory_estimation.py` | What each GPU holds, for the largest batch per side |
| `train_timing.py` | The two MoE switches ("revised" pricing) |
| `afd_sweep.py`, `afd_compose.py` | The case studies |
| `results/plot.py` | The figures |
| `run_all.py` | Runs everything |

The AFD settings are in the `project_param` block of the model YAML:

```yaml
project_param:
  afd_side: "both"            # both (1 GPU), attention, ffn, no_overlap or overlap
  afd_link_bw_GBps: 100       # link bandwidth, each direction
  afd_link_latency_us: 5      # latency per transfer
  moe_single_launch: false    # true: one kernel launch per grouped expert GEMM ("revised")
  moe_active_experts: false   # true: count only the experts the batch uses ("revised")
```

To run one config by hand, edit a copy of the model YAML (for example set `afd_side: "overlap"`)
and run:

```bash
python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
                   --model_config path/to/your_copy.yaml
```

It prints the prefill time, decode time and TTFT. The full summary is in `output/LLM/`.
