# Project 1 (AFD): current state

As of 2026-11-28, branch `straight_shot` (from `proj_imp` at `0a03647`). Decisions 3–13 were
settled on 2026-11-28; see proposed_studies.md ("Decisions to confirm"). The plan for results and case studies is in
[proposed_studies.md](proposed_studies.md). The plan for FFN-side parallelism and m attention :
n FFN GPUs (pyramid included) is in [proposed_ffn_parallelism.md](proposed_ffn_parallelism.md).

The assignment is in [PROJECTS.md](../PROJECTS.md#project-1-attentionffn-disaggregation-afd), and
the code pointers are in [COURSE_README.md](../COURSE_README.md#project-1-attentionffn-disaggregation-qwen3-30b-a3b).
In short: estimate decode on two GPUs (attention plus KV cache on one, the experts on the other),
with a B × H hidden-state transfer each way at every layer. Report time per token without and
with overlap, and the largest batch each side can hold.

**Required evaluation:** `qwen3_30b_a3b_inf.yaml` on `a100_80GB_1gpu.yaml`, batch 32,
prompt 2048, output 128 and 256, link 100 GB/s with 5 µs latency.

## Done

| Commit | Who | What |
|---|---|---|
| `e910ccd` | ErnW09 | uv environment (`pyproject.toml`, `uv.lock`, Python ≥ 3.12). |
| `183b404` | chenr4731 | AFD decode timing switch (details below). Its commit message says "prefill and decode sides", but the split is between the **attention** and **FFN** sides of decode. Prefill is unchanged. |
| `f3149f2` | ErnW09 | One-way `tc` in overlap; exact `no_overlap` (see Decisions). |
| `c69f61d` | ErnW09 | MoE realism switches, off by default ([moe_realism_switches.md](moe_realism_switches.md)). |
| `0a03647` | ErnW09 | Per-side decode memory and largest batch, AFD tests (`tests/test_afd_split.py`), `.python-version` pinned to 3.12, P4 breakdown line and its tests, FFN parallelism proposal. |

### AFD timing switch (`183b404`)

**Config:** the `project_param` block in `configs/model-config/course_project/qwen3_30b_a3b_inf.yaml`.

```yaml
project_param:
  afd_side: "both"          # both | attention | ffn | no_overlap | overlap
  afd_link_bw_GBps: 100
  afd_link_latency_us: 5
```

**Code:** `inference_timing.py`, in `_build_decode_transformer_results`, right after
`transformer_forward` is computed. It sets the per-layer `transformer_time_f` like this:

| `afd_side` | Per-layer decode time | Output head (`linear_softmax_f`) |
|---|---|---|
| `both` (default) | Unchanged single-GPU time | kept |
| `attention` | MHA + layernorm1 (+ its reduction) | kept |
| `ffn` | MLP (incl. MoE router, dispatch, combine) + layernorm2 (+ its reduction) | **0**, because the head sits on the attention GPU |
| `no_overlap` | unsplit layer time + 2·tc (attention, send, FFN, send back) | kept, added after the layers |
| `overlap` | max(attention, FFN, tc) | kept, added after the layers |

`tc = latency + B × H × bytes_per_activation / bandwidth` is the **one-way** transfer of the hidden
state. No-overlap pays it twice per layer. Overlap counts it once, because each link direction is
its own stage (see Decisions). `no_overlap` adds 2·tc to the unsplit layer time rather than summing
the two sides, so that a free link (latency 0, infinite bandwidth) reproduces `both` exactly.

### Check run (2026-11-25)

This was a sanity check, not the final evaluation. It used batch 32, prompt 2048, output 256, and
scratch copies of the YAML with only `global_batch_size` and `afd_side` changed. All five modes
ran without errors.

| `afd_side` | Decode step, first (ms) | Decode step, last (ms) | Total decode (s) |
|---|---|---|---|
| `both` | 152.4 | 152.9 | 39.08 |
| `attention` | 9.9 | 10.3 | 2.58 |
| `ffn` | 142.6 | 142.6 | 36.49 |
| `no_overlap` | 153.0 | 153.5 | 39.23 |
| `overlap` | 142.9 | 142.9 | 36.59 |

**Consistency checks:**

- Prefill is 2.52 s in every mode.
- attention + ffn = both, to within rounding.
- no_overlap − both ≈ 0.6 ms per step. This matches the hand value of
  48 layers × 2 × (5 µs + 32·2048·2 B / 100 GB/s) ≈ 0.61 ms.

Peak memory on one GPU (baseline): prefill 81.42 GiB (**1.42 GiB over the 80 GiB A100**), decode
63.63 GiB. `both`, `no_overlap` and `overlap` report this single-GPU memory. `attention` and `ffn`
report their own side's decode peak (next section).

### Per-side memory and largest batch (2026-11-27, `0a03647`)

Implements [proposed_memory.md](proposed_memory.md) as designed.

**Code:**
- `MemoryEstimator.build_memory_data(..., afd_side=...)` (memory_estimation.py). With
  `"attention"` or `"ffn"`, it keeps only that GPU's share: weights per layer, embedding and output
  head, KV cache, and activation kinds (`AFD_ATTENTION_KINDS` / `AFD_FFN_KINDS`). Any other value
  changes nothing. It raises `NotImplementedError` on models with dense layers.
- Only the **decode** memory call passes `afd_side`, in both `calc_time` (inference_timing.py) and
  the memory-only path `RAPID_MEM_ONLY=1` (llm_util.py). Prefill stays one GPU.
- For `attention` and `ffn` runs, a new line prints the side's decode peak, judged against 80 GiB
  without the one-GPU prefill, e.g. `AFD attention GPU decode peak: 9.61 GiB (headroom 70.39 GiB)`.
  It also goes into `memory_capacity_comparison.txt`. The existing `[WARN] Peak memory` line still
  fires at B = 32, because prefill (one GPU) is still 81.42 GiB.

**Decode peak at B = 32** (matches the hand values exactly):

| Output | `both` (one GPU) | Attention GPU | FFN GPU |
|---|---|---|---|
| 256 | 63.63 GiB | 9.61 GiB | 54.03 GiB |
| 128 | 63.25 GiB | 9.23 GiB | 54.03 GiB |

**Largest batch (decode peak ≤ 80 GiB).** Found by a linear fit at B = 32 and 64, then confirmed by
running B_max (fits) and B_max + 1 (doesn't) with full-precision peaks:

| Output (final context) | Single GPU, decode only | Attention GPU | FFN GPU |
|---|---|---|---|
| 256 (2304) | **109** (79.89 / 80.10 GiB at 109 / 110) | **365** (79.94 / 80.15 GiB at 365 / 366) | ≈ 486,000 (fitted) |
| 128 (2176) | **115** (79.81 / 80.01 GiB at 115 / 116) | **386** (79.85 / 80.05 GiB at 386 / 387) | ≈ 486,000 (fitted) |

- Attention GPU: 2.85 GiB fixed (attention weights 1.69 GiB, embedding + head 1.16 GiB) + KV per
  sequence (216 MiB at 2304 tokens). AFD raises the decode batch limit by about 3.35×.
- FFN GPU: 54.02 GiB fixed (experts + router), then 56 KiB of activations per sequence, whatever
  the context. Memory never limits it. Its limit is time (see C4 in proposed_studies.md).
- These were run by hand (scratch YAMLs). `afd_sweep.py` (P5) should reproduce them.

### AFD breakdown line (P4, 2026-11-28, `0a03647`)

**Code:**

- `_build_decode_transformer_results` (inference_timing.py) now always computes the split. It
  stores every term in `self.afd_breakdown["moe" | "dense"]`, in seconds. `layer` and `head` are
  what this side's decode graph is built from.
- `afd_breakdown_line(step_id)` formats the terms. `simulate_inference_graph.py` prints them after
  each `[decode] sample step` line.
- The line is printed only when the model YAML has `project_param.afd_side`, so other models'
  output doesn't change. Timing results don't change at all.

**Format:** one line per layer kind. Qwen3-30B-A3B has only MoE layers. Times are µs per layer,
except `h_us` (once per step):

```
[afd] step 0: seq_len=2049 side=both B=32 kind=moe layers=48 ep=1 tA_us=198.227 qkv_us=18.996
  attn_us=125.634 out_proj_us=17.091 ln1_us=36.507 tF_us=2969.941 router_us=18.523
  experts_us=2914.911 dispatch_us=0.000 combine_us=0.000 ln2_us=36.507 tc_us=6.311
  tc_lat_us=5.000 tc_data_us=1.311 h_us=355.422 step_ms=152.4275
```

(It prints as one line; it is wrapped here.)

- tA = qkv + attn + out_proj + ln1.
- tF = router + experts + dispatch + combine + ln2. Dispatch and combine are the expert pool's
  all-to-all. They are 0 with one GPU and nonzero once `moe_dp` > 1. They are split out so the
  composition script can replace them with its own transfer model.
- `tc` is one way.
- `step_ms` = layers × the side's per-layer time + the side's head. Tests check that this equals
  the simulator's sampled step time to 1e-12, for all five modes.
- All terms except `layer` and `head` are the same in every `afd_side` mode, so one run of any mode
  gives everything C3 needs.

**In-process use:** `tc.afd_breakdown` after one `_build_decode_transformer_results` call takes
milliseconds, against about 16 s for a full `run_perf.py`. The expert pool can be set in memory with
`hw.sch_config.inference.moe_dp = n` before building the timing object, with no YAML copy. This
reproduces the hand-made `moe_dp` YAML probes exactly.

**Measured with it (single launch on, prompt 2048):**

| B | 32 | 128 | 256 | 365 |
|---|---|---|---|---|
| Attention GPU step, first / last (ms) | 9.9 / 10.3 | 24.6 / 26.4 | 44.7 / 48.2 | 61.6 / 66.5 |
| FFN GPU step (ms) | 32.8 | | 33.6 | 33.7 |

Attention overtakes the single-launch FFN near B ≈ 185. At B_max = 365 attention takes about twice
the FFN time. C1's hand estimate of about 48 ms at B = 365 was low.

## Decisions

- **Per-side memory choices (2026-11-27), as proposed in proposed_memory.md.** The router goes on
  the FFN side, as in the timing split (24 MiB, so it barely matters). Transfer buffers are
  ignored (B × H × 2 B = 128 KiB at B = 32). Each side's memory comes from its own run
  (`afd_side: attention` / `ffn`). `overlap` and `no_overlap` still report single-GPU memory.

- **Overlap uses the one-way transfer: max(tA, tF, tc) (2026-11-25).** This follows the course
  slides (`docs/given/ECE201C_RAPID_LLM_Project_Options_v10.pdf`, "What exactly should the team
  implement?"). The link is taken as full duplex, with 100 GB/s in each direction, so the A→F and
  F→A transfers of different micro-batches run at the same time. A shared (half-duplex) link would
  make it max(tA, tF, 2·tc). Neither changes any result here: at B = 32, tc ≈ 6 µs per layer while
  tF ≈ 2,970 µs. Verified at B = 32 / output 256: `no_overlap` 153.0 ms and `overlap` 142.9 ms per
  step, the same as before the change. `no_overlap` with a free link matches `both` exactly.
- **MoE realism switches, both off by default (2026-11-25).** `project_param.moe_single_launch`
  charges one kernel launch per grouped expert GEMM instead of one per expert.
  `project_param.moe_active_experts` prices only the E·(1 − (1 − k/E)^tokens) experts the batch is
  expected to touch, instead of all 128. The required evaluation uses the stock simulator. The same
  tables, plus validation and case studies, also get the switched-on numbers. Why, and measured
  effects: [moe_realism_switches.md](moe_realism_switches.md). Tests:
  `tests/test_afd_moe_switches.py`. With both on at B = 32: one GPU 39.2 ms per step, FFN side
  29.3 ms, attention side 9.9 ms, overlap 29.6 ms.
- **TTFT is the simulator's everywhere (2026-11-30, decisions 14 and 16 in proposed_studies.md).**
  - **The convention:** `calc_total_inference_time` (inference_timing.py) prices TTFT as prefill +
    exposed KV handoff + decode step 0. Prefill emits no token; the O decode steps make the O
    tokens.
  - **AFD is three GPUs: prefill, attention, FFN (decision 16).** The prefill GPU streams each
    layer's KV for the batch to the attention GPU as soon as that layer is done, over the AFD link
    (`streamed_kv_handoff`). Only the part prefill does not hide is added, to TTFT and to the total.
    It applies to `overlap` and `no_overlap`; `both` (one GPU) has no handoff. At the required
    point (B = 32, 2K, 100 GB/s) one layer's KV is 128 MiB, 1.35 ms against 48.7 ms of prefill per
    layer, so the handoff is fully hidden. It starts to show below about 2.8 GB/s.
  - **R1** (`afd_sweep.r1_row`): prefill + exposed handoff + step 0, checked against the TTFT that
    `run_perf.py` prints.
  - **C7/C9** (`afd_compose.pool_ttft` / `unified_ttft`):
    - Pools: prefill + exposed streamed handoff + one average step. Every request of a prefill
      batch waits the same.
    - Unified: ⌈B / B_P⌉ · prefill + step 0.
  - **C10:** `ttft_s` includes the handoff for the AFD pair; `kv_handoff_exposed_s` gives it.
  - **Throughput is per decode GPU (decision 15).** The prefill GPU is not counted in tok/s per GPU;
    C7/C9 count prefill GPUs for every design.

## Things to know when interpreting results

- **Decode is FFN-bound (stock).** The FFN is about 93% of the step at B = 32. About 75% of the FFN
  time is kernel-launch overhead: 9 µs (`kernel_launch_overhead` in the hardware YAML) × 128
  experts × 2 GEMMs per layer. `_batched_gemm_forward_compute` (train_timing.py) multiplies the
  per-expert time, launch overhead included, by the expert count. As a result, `overlap` ≈ `ffn`,
  and AFD's speedup over single-GPU is small (~6%). This is mostly a modeling artifact. With both
  realism switches on, the FFN is 75% of the step and overlap saves 25%.
- **Overlap is an upper bound.** Overlap needs micro-batches. With m micro-batches of size
  b = B/m, a layer takes max(tA(b) + 2·tc(b) + tF(b), m · max(tA(b), tF(b), tc(b))). The overlap
  formula is the limit where stage times shrink in proportion to b. Our FFN time barely changes
  with batch (142.5 ms at B = 16 vs 142.6 ms at B = 32), so m = 2 would nearly double the step.
  The report should say this. Case study C5 will quantify it.
- **Output head placement.** In `overlap` and `no_overlap`, the output head runs serially after the
  layers, on the attention GPU.
- **Transfer size ignores `query_tokens`.** It uses `batch_size × hidden_dim`, which is fine for
  normal decode (1 token per step).
- **Per-token time.** Time per token is the time of one decode step, during which every sequence
  in the batch produces one token. Decide how the report will state it (per-step latency,
  aggregate tok/s, or both).
- **Decode attention is priced as many small GEMMs (limitation, decided 2026-11-28: no change).**
  Attention is B × kv_heads batched GEMMs (8 query heads × 128 × context), each priced alone and
  multiplied, not a fused decode kernel. Per layer it costs 2.0× the K/V read at B = 32 (2K
  context), 1.6× at B = 365, and 1.2× at B = 25 with 32K context. Every design pays it, but the
  ones limited by attention (AFD at B_max, m : 1) pay the most.
- **Expert GEMM step at 128 tokens per expert (limitation, no change).** See
  proposed_ffn_parallelism.md. It only affects 2,048 or more tokens pooled into one FFN group.
- **Use `transformer_time_f`, not the op table.** The op table lists softmax twice (`attention`
  already includes `attention_scale_softmax`), so sum the pieces of `transformer_time_f`.

## Left to do

Everything in the plan is done on branch `straight_shot` (2026-11-29). The results and the story are
in [summary.md](summary.md); the CSVs are under `results/`. On 2026-11-30 the TTFT definitions were
unified (decision 14), then AFD's TTFT gained the streamed KV handoff from a prefill GPU (decisions
15 and 16, branch `kv_stream`), and every study was regenerated.

### Required by PROJECTS.md

- [x] **Largest batch per side**: reproduced by `afd_sweep.py` (`results/r/r3_memory.csv`).
- [x] **Official evaluation**: `python afd_sweep.py r` (10 full runs, `results/r/`, tables R1–R3).
- [x] **Prefill over memory at B = 32**: reported as-is, with the logits footnote. P7 is deferred.
- [ ] **Deferred (decision 8):** whether to set `global_batch_size: 32` in the committed model YAML
  so `run_perf.py` alone reproduces the required point. Decide once the results are final.

### Case studies and validation

- [x] V1 (`results/v1/`), V2 (`results/v2/`, sources in [validation_sources.md](validation_sources.md)), V3
  (paper quotes in validation_sources.md).
- [x] C1 frontier with 2-GPU baselines, C2 context, C3 link, the m:n sweep (replaces C4), C5
  micro-batches, C6 mixed hardware (two what-if files in `configs/hardware-config/afd_whatif/`),
  C7 8-GPU pools, C8 dense Llama-3.1-8B (adds the dense memory split).
- [x] F3: `moe_active_experts` with an expert pool.

### Housekeeping

- [x] **Tests**: `tests/test_afd_*.py`, about 150 tests in about 7 s. Beyond the P3/P4/P8 tests
  listed in earlier commits:
  - the sweep layer equals direct simulator calls;
  - the composition reproduces the simulator exactly (1:1, and two hops for every n);
  - F3;
  - the dense memory split;
  - the what-if files differ from their sources only where declared.
- [x] **Report**: replaced by a brief [summary.md](summary.md) (decision 13).

## How to run

```bash
uv sync                                    # once; .python-version pins 3.12
uv run python -m pytest tests/ -q          # about 7 s
RAPID_AFD_SLOW=1 uv run python -m pytest tests/test_afd_split.py -q   # + end-to-end memory
uv run python afd_sweep.py r               # required evaluation -> results/r/, prints R1-R3
uv run python afd_sweep.py v1              # instructor-number check -> results/v1/
uv run python afd_sweep.py v2              # published-number check -> results/v2/
uv run python afd_compose.py all           # C1-C3, m:n, C5-C8 -> results/<study>/ (C7 about 10 min)
uv sync --group plots && uv run --group plots python results/plot.py  # -> results/figures/
```

A single simulator run, as the course documents it:

```bash
uv run python run_perf.py \
  --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
  --model_config configs/model-config/course_project/qwen3_30b_a3b_inf.yaml
```

Change `afd_side` (and `global_batch_size`, `seq_len`, `decode_len`) in the model YAML between
runs. Results go to `output/LLM/`, with peak memory in `output/LLM/memory-summary/`.

On screen, look for these lines:

- `[decode] sample step ...` gives the per-step time.
- `[afd] step ...` (P4) gives tA, tF, tc and h at that step, split into parts (see above).
- `[prefill] time` is the prefill time.
- `[prefill] split` gives the prefill's embedding, per-layer and head times (decision 16).
- `[afd] kv handoff` (only with `overlap` / `no_overlap`) gives the per-layer KV message and the
  part of the streamed handoff that prefill does not hide (`exposed_s`), which TTFT and the total
  include.
- `[WARN] Peak memory` appears when a run goes over memory (prefill included).
- `AFD attention GPU decode peak` / `AFD ffn GPU decode peak` (only with `afd_side: attention` or
  `ffn`) gives that side's decode memory.

A full run takes about 16 s on this machine, mostly GEMM traffic accounting for the prefill output
head. `RAPID_MEM_ONLY=1` skips timing but not that cost, so it isn't faster.
