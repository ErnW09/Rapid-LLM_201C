# Proposal: FFN-group parallelism and m:n AFD (Project 1, case study)

**Status:** decided 2026-11-28; being built on branch `straight_shot`. Only F1 (= P4, the breakdown line) is
built. Numbers marked *probe* are P4 terms read in-process. The probe:

- sets `moe_dp` on the parsed hardware config, in memory, with `tp = 1`;
- uses prompt 2048 and the first decode step unless stated;
- turns on `moe_single_launch` but **not** `moe_active_experts`, which can't run under EP yet (F3);
- composes both bounds (no overlap, and the perfect-overlap bound), with mean routing and no
  stragglers.

The EP rows match the earlier hand-made YAML copies exactly. Numbers marked *hand estimate* are
arithmetic, not results. Every probe number below was re-checked on 2026-11-28 against the P4
breakdown (`afd_breakdown`).

Depends on P4 (breakdown line) and P5 (`afd_sweep.py`) in [proposed_studies.md](proposed_studies.md).
This replaces case study C4 there: C4 is the `n = 1` slice of the design below.

## Goal

Two ideas, one design:

1. **Sweep parallelism inside the FFN side only.** Attention stays on one GPU per batch:
   - its weights are small (1.69 GiB);
   - sharding it would add an all-reduce per layer and save no memory that matters;
   - its limit is KV capacity, which is solved by adding attention GPUs, not by sharding.

   Prefill is ordinary single-GPU inference, as the spec says.
2. **A pyramid:** one attention GPU feeding a cluster of FFN GPUs.

**Generalization:** m attention GPUs feed one FFN group of n GPUs. Each attention GPU keeps its own
batch of B sequences and its own KV cache. The FFN group holds the 128 experts with expert
parallelism (EP = n).

| Shape | m | n | What it tests |
|---|---|---|---|
| The required AFD pair | 1 | 1 | Baseline (R in proposed_studies.md) |
| Pyramid | 1 | > 1 | Latency at small batch |
| Old C4 | > 1 | 1 | How many attention GPUs one FFN GPU can serve |
| MegaScale-Infer's M:N | > 1 | > 1 | Throughput at scale |

The result to report is a frontier: **latency (ms per token) against tok/s per GPU**, one point per
(m, n, B), for each link setting.

## What the simulator already does

In inference, MoE layers already run on an expert pool:

- **Pool size:** EP = `tp` × `parallelism.inference.moe_dp`, from the hardware YAML
  (`_moe_routing_group`, `train_timing.py:429`). Each GPU holds E / EP experts.
  `config.py:2570` rejects a pool larger than the 128 experts.
- **Work per GPU:** the pool serves the same B owner tokens, so each GPU receives B·k / EP routed
  tokens (`_moe_local_share_divisor`, `train_timing.py:435`).
- **Dispatch and combine:** each is an ALL_TO_ALL of S = B·k·H·s bytes over EP participants on
  `links["ep"]` (`inference_timing.py:341-369`, `_moe_comm_time` at `train_timing.py:562`). In
  `a100_80GB_1gpu.yaml` that link is network `dim0`: "50 GB", which the simulator reads as
  50·2^30 B/s (the probe numbers only fit that), and 5 µs.
- **Its cost** (`_analytical_all_to_all`, `base_timing.py:357`) is ((S/n)/bw + α)·(n − 1). That is
  one port pushing (n − 1)/n of all k copies of every token, plus the latency paid once per peer, in
  series.

So setting `parallelism.inference.moe_dp = n` and running `afd_side: ffn` already gives an FFN group
of n GPUs. No YAML file is needed: set it on the parsed hardware config in memory, as
`estimate_inference_memory` already does (`llm_util.py:868`). The shared configs are never edited.

Keep `tp = 1`. In inference `tp` also enlarges the expert pool, but unlike `moe_dp` it splits
attention too (9.51 → 7.75 ms per step at `tp = 2`). `moe_dp` leaves the attention side unchanged.

**Probe:** FFN time per decode step (48 × tF, ms).

| EP (n) | Stock, B = 32 | Single launch, B = 32 | Single launch, B = 256 | Of which dispatch + combine, B = 32 / 256 |
|---|---|---|---|---|
| 1 | 142.6 | 32.8 | 33.6 | 0 / 0 |
| 2 | 74.5 | 20.0 | 27.2 | 1.4 / 8.0 |
| 4 | 41.1 | 14.3 | 24.7 | 2.8 / 12.7 |
| 8 | 25.9 | 12.9 | 25.0 | 5.0 / 16.5 |
| 16 | 21.2 | 15.1 | 27.9 | 9.0 / 21.3 |

Without dispatch and combine, the single-launch FFN cost does keep falling with n: 32.8, 18.6, 11.5,
7.9 and 6.2 ms at B = 32. The all-to-all is what flattens the table, and at n = 16 it reverses it.

What dominates the all-to-all depends on B:

- **B = 32: mostly latency.** At n = 8, 35 of the 52 µs per all-to-all is the 7 serial α.
- **B = 256: mostly bandwidth.** At n = 8, the latency is 20% of the 172 µs.

## Four problems with using it as it is

1. **Launch artifact.** Stock EP = 8 looks 5.5× faster, mostly because each GPU launches 16
   experts instead of 128 (P6, [moe_realism_switches.md](moe_realism_switches.md)). With
   `moe_single_launch` the gain is 2.5× at B = 32, and nothing past EP = 4 at B = 256. **Run every
   point of this study with the realism switches on.** Stock numbers appear only as a caution.
2. **TP is not a separate axis.** On the FFN side, `tp = 2` and `moe_dp = 2` give identical times,
   because inference forces `tp_ep = False` (`base_timing.py:94`): `tp` only enlarges the expert
   pool.
   - Expert tensor parallelism (splitting each expert's 768 width) would be plumbing, not new
     modeling. The training path already does it (`use_tp_sharded`, `train_timing.py:2341`).
   - Compared with EP, each GPU reads the same weight bytes. Expert TP sends more: every token goes
     to all n GPUs (n copies vs d(n), defined under the fan-out transfer), and the outputs need a
     reduction.
   - Its one advantage is perfect balance, with no straggler. That only matters at very small B
     (see stragglers below).
   - So it stays out of scope. Revisit it only if the straggler bound turns out large.

   **The only axis is n** (`moe_dp`, with `tp = 1`), plus the links.
3. **The dispatch model doesn't match AFD.** The in-pool all-to-all already looks like one sender
   fanning out: one port pushes (n − 1)/n of the batch. But it differs from a direct AFD sender in
   three ways:
   - **Copies:** it moves all k = 8 copies of each token. A direct sender sends one copy per
     destination GPU: d(n) = 5.34 at n = 8, so the all-to-all moves 1.5× the bytes.
   - **Latency:** it pays α once per peer, in series. At B = 32 and n = 8 that is two thirds of its
     time.
   - **A second hop:** it runs on the pool's link, after the AFD `tc` has already moved the hidden
     state to the FFN side. Adding `tc` on top counts the transfer twice.

   At B = 256 the all-to-all is two thirds of the EP = 8 time in the probe, so **this choice
   decides the result.**
4. **`moe_active_experts` raises under EP.** `_moe_active_experts` (`train_timing.py:2287`) needs
   one GPU holding every expert. The pyramid's regime is small batches, which is exactly where
   active-expert pricing matters and where the busiest GPU runs above the average: 1.12× the mean
   at B = 32 and n = 8, and 1.44× at B = 8 (table below).
   - `model_param.moe.expert_imbalance_factor` already models a straggler, but as a fixed
     one-hot-expert factor. The uniform-routing straggler changes with B and n.

## Proposed model

### Composition

All per-layer terms come from the P4 breakdown. Nothing here needs a full simulator run.

| Term | Source |
|---|---|
| tA(B, c) | attention side, `a100_80GB_1gpu.yaml`, batch B |
| tF_core(m·B, n) | FFN side at batch m·B with `moe_dp = n`: router + experts + layernorm2. Dispatch and combine are **left out** (P4 prints them separately). Under fan-out with n > 1 the router moves to tA (see below). |
| tc(m, n, B) | the fan-out transfer below |
| h(B) | output head, once per step, on each attention GPU |

Time per decode step, with L = 48:

| Mode | Step time |
|---|---|
| No overlap | L·(tA + tF_core + 2·tc) + h |
| Perfect overlap (bound) | L·max(tA, tF_core, tc) + h |

**Throughput:** tok/s per GPU = m·B / step / (m + n). **Latency:** the step time.

C5 (micro-batches) applies unchanged: it is what makes the overlap bound reachable.

### Fan-out transfer (direct M2N)

Each token's hidden state goes straight from its attention GPU to every FFN GPU that holds one of
its k experts, once per GPU. The FFN GPU applies all its local experts to that copy. This is the
shape of MegaScale-Infer's M2N and of DeepEP-style dispatch.

With E / n experts per GPU and top-k without replacement, the expected number of distinct FFN GPUs
per token is:

d(n) = n · (1 − C(E − E/n, k) / C(E, k))

| n | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| d(n) | 1 | 1.99 | 3.63 | 5.34 | 6.60 |

**Bytes per layer, one way:**

- out of each attention GPU: B·H·s·d(n)
- into each FFN GPU: m·B·H·s·d(n) / n (balanced)

**One-way time:**

tc = α + max( B·d(n) / bw_A , m·B·d(n) / (n·bw_F) ) · H·s

- bw_A and bw_F are the attention and FFN GPUs' ports. By default both are `afd_link_bw_GBps`.
- **Latency once:** the sends to a token's d(n) GPUs go out in parallel, so α is paid once per
  direction. The in-pool all-to-all pays it n − 1 times.
- **Return path:** each FFN GPU sums its local experts' outputs for a token before sending it back,
  so the combine moves the same bytes. The same `tc` is used both ways.
- **Checks:** m = n = 1 gives today's `tc`. n = 1 gives C4's α + m·B·H·s / bw.
- **The FFN group's internal link carries nothing** in this model, because no token moves between
  FFN GPUs.

**Router placement:** the sender must know each token's experts before it sends, so in the fan-out
model with **n > 1 the router runs on the attention GPU.** Move its time from tF to tA: 18.5 µs per
layer (probe), so tA goes from 198 to 217 µs at B = 32.

- **At n = 1 the router stays on the FFN GPU.** There is only one destination, so the sender needs
  no routing decision. This also keeps m = n = 1 identical to the simulator (test 1).
- Memory keeps P3's placement (24 MiB of router weights on the FFN side).

**Alternative: two hops.** One `tc` to a lead FFN GPU, then the simulator's existing in-pool
all-to-all. This needs no new formulas, but each token crosses two links, moves k copies and pays
α n − 1 times. Keep it as a pessimistic comparison. At n = 1 the two models are identical.

### Active experts and stragglers under EP

- **Mean per GPU (simulator change):** with T = m·B tokens, each GPU touches
  (E/n)·(1 − (1 − k/E)^T) experts on average and receives T·k / n routed tokens. That is a small
  change to `_moe_active_experts`: replace E with `experts_per_rank` in the leading factor, and drop
  the `NotImplementedError`.
- **Busiest GPU (composition):** the step waits for the slowest FFN GPU. Under uniform top-k
  routing, `afd_compose.py` estimates E[max over GPUs] of the active experts with a seeded Monte
  Carlo. It then scales the expert part of tF_core by max / mean. Report the mean and the
  straggler bound side by side.
- **Active experts, not tokens:** use active experts because the expert GEMMs here are bound by
  weight reads.

  *Probe (Monte Carlo, 2,000 trials):* busiest GPU's active experts / mean.

  | B (tokens into the group) | n = 2 | n = 4 | n = 8 |
  |---|---|---|---|
  | 8 | 1.08 | 1.22 | 1.44 |
  | 32 | 1.03 | 1.07 | 1.12 |
  | 365 | 1.00 | 1.00 | 1.00 |

  The straggler only matters in the pyramid's small-batch corner.

### Out of scope

- Expert tensor parallelism (problem 2).
- Sharding attention (see Goal).
- Network contention between groups, queueing and continuous batching.
- Expert imbalance beyond uniform routing. `expert_imbalance_factor` exists but has no data
  behind it.

## Sweep

| Axis | Values |
|---|---|
| m (attention GPUs) | 1, 2, 4, 8 |
| n (FFN GPUs, must divide 128) | 1, 2, 4, 8, 16, set as `moe_dp` with `tp = 1` |
| B per attention GPU | 1, 4, 8, 16, 32, 64, 128, 256, 365 (B_max at O = 256) |
| Link bandwidth (GB/s) | 25, 100, 400 |
| Link latency α (µs) | 1, 5, 20 |
| Switches | realism on (main); stock (one contrast figure) |

Defaults: Qwen3-30B-A3B, A100, S = 2048, O = 256. Report the first and the last decode step.

**Cost:**

- tA depends on B and context only: 9 B values × 2 steps.
- tF_core doesn't depend on context: one point per distinct (m·B, n), about 25 × 5.
- The transfer and the composition are arithmetic.

The breakdown comes from `_build_decode_transformer_results`, which takes milliseconds. A full
`run_perf.py` run takes about 16 s, so use it only for spot checks (the P4 test checks that the two
agree).

For EP, set `moe_dp` on the parsed hardware config in memory, so no YAML file is written. Write a
YAML copy only for the spot checks.

## Expected results

**Hand estimates and probe numbers, to check against the runs.**

**H1. The pyramid buys latency, not throughput.** Probe at B = 32. Each cell is the step time (ms)
/ tok/s per GPU. Per layer, attention takes 198 µs, or 217 µs once the router moves to it (fan-out,
n > 1).

| 1 : n | Overlap bound, in-pool | Overlap bound, fan-out | No overlap, in-pool | No overlap, fan-out |
|---|---|---|---|---|
| 1 : 1 | 33.2 / 482 | 33.2 / 482 | 43.3 / 369 | 43.3 / 369 |
| 1 : 2 | 20.4 / 523 | 18.1 / 590 | 30.5 / 350 | 29.2 / 365 |
| 1 : 4 | 14.7 / 436 | 11.0 / 584 | 24.8 / 258 | 22.3 / 287 |
| 1 : 8 | 13.3 / 268 | 10.8 / 330 | 23.4 / 152 | 19.0 / 188 |

- **Latency:** the pyramid cuts the step time about 3× with overlap (33 to 11 ms) and about 2×
  without it (43 to 22 ms).
- **Throughput depends on reaching overlap (C5).**
  - With overlap, fan-out tok/s per GPU peaks at 1 : 2 to 1 : 4, about 20% above 1 : 1.
  - Without overlap, 1 : 1 is the best. 1 : 2 costs 1% of tok/s per GPU (365 vs 369) for a third
    less latency.
- At 1 : 8 attention is the limit (217 µs against an FFN cost of 147 µs per layer), so the extra
  FFN GPUs sit idle.

**H2. Throughput comes from m > 1.**

- At B = 365 an attention GPU takes 61.6 ms per step (first step) to 66.5 ms (last step).
- One FFN GPU with single launch takes 33.7 ms for those 365 sequences.
- So at 1 : 1 the FFN GPU is idle about half the time.
- **The C1 hand estimate of 48 ms for attention at B = 365 was low.** C1 assumed 0.114 ms per
  sequence, about what reading the KV cache alone takes. The simulator's slope is 0.155 ms per
  sequence, 1.5 to 1.6× that.
  - Check P4's `qkv` / `attn` / `out_proj` split to see where the extra time comes from.
  - With realism on, C1's crossover (tA = tF) moves from about B = 200 to about B = 185.

Probe at B = 365 per attention GPU, first step. Each cell is the step time (ms) / tok/s per GPU.
At n = 1 the two transfer models are identical (the router stays on the FFN GPU), so the m : 1 rows
show one value per bound.

| m : n | Pooled tokens | Overlap bound, in-pool | Overlap bound, fan-out | No overlap, in-pool | No overlap, fan-out |
|---|---|---|---|---|---|
| 1 : 1 | 365 | 61.6 / 2,963 | same | 97.2 / 1,877 | same |
| 2 : 1 | 730 | 61.6 / 3,951 | same | 99.3 / 2,452 | same |
| 4 : 1 | 1,460 | 61.6 / 4,742 | same | 103.3 / 2,827 | same |
| 6 : 1 | 2,190 | 78.8 / 3,968 | same | 149.0 / 2,100 | same |
| 8 : 1 | 2,920 | 79.4 / 4,087 | same | 152.4 / 2,129 | same |
| 8 : 2 | 2,920 | 129.5 / 2,256 | 62.9 / 4,641 | 202.5 / 1,442 | 116.2 / 2,514 |

- **The best shape is about 4 attention GPUs per FFN GPU.**
  - With overlap: 1.6× the tok/s per GPU of the AFD pair, at the same latency.
  - Without overlap: 1.5×, at 6% more latency (103 vs 97 ms).
  - Unlike the pyramid, this gain survives without overlap.
- **Past that, one FFN GPU becomes the limit** (the step at 128 tokens per expert is the
  limitation below).
  - A second FFN GPU (8 : 2) under fan-out restores about the 4 : 1 throughput with overlap
    (4,641 vs 4,742). Without overlap it falls short (2,514 vs 2,827).
  - Under the in-pool all-to-all, 8 : 2 roughly halves throughput instead. This is the clearest case
    where the transfer model decides the answer.
- MegaScale-Infer chooses M:N by the same balance between the two sides. Quote its numbers from the
  paper in V3.

**H3. The link matters only without overlap.**

- At B = 365, n = 8: B·H·s·d(n) = 8.0 MB per layer one way, which is 80 µs at 100 GB/s.
- No overlap adds 2·L·tc ≈ 8.1 ms per step, against about 62 ms of attention.
- With overlap, tc (at most 125 µs per layer in the H2 table) stays far below tA (1.3 ms), so the
  link never limits anything.
- The two-hop alternative sends k / d(n) ≈ 1.5× the bytes, crosses two links and pays α n − 1
  times on the second.

### Limitation: a step in the expert GEMM cost at 128 tokens per expert

The expert time on one FFN GPU (single launch) jumps from 31.1 ms per step at 127 tokens per expert
to 73.9 ms at 128. That is pooled batch 2,032 vs 2,048, and it is why 6 : 1 and 8 : 1 fall off in
H2.

A roofline doesn't predict this. At 128 tokens per expert:

- compute is about 24 ms per step (7.4 TFLOP at 312 TFLOP/s);
- weight reads are about 29 ms (54 GiB at 1,986 GB/s).

**Probe of one expert GEMM, 9 µs launch removed:**

| Tokens per expert | ffn1 (2048 → 1536) | ffn2 (768 → 2048) |
|---|---|---|
| 127 | 3.1 µs | 1.6 µs |
| 128 | 8.1 µs | 3.6 µs |

- **At 127 tokens each GEMM sits on its weight-read roofline:** 2.95 µs for ffn1 and 1.48 µs for
  ffn2.
- **At 128 the time is 2.2 to 2.6× higher, but DRAM bytes barely change.** Summed over the 128
  experts' ffn1, they go from 831 to 872 MB.
- **The time then stays flat up to 256 tokens.**

So the jump is in the GEMM model's compute term, not its memory traffic.

**Diagnosis (2026-11-28).** The L2 tile is the whole GEMM on both sides of the step, and the
wave-utilization factor is 1. What changes is the per-SM tile the search picks: (63, 256, 192) at
127 tokens, and (128, 64, 384) from 128 on. ffn1 time against its roofline:

| Tokens per expert | 64 | 127 | 128 | 192 | 256 | 512 | 4,096 |
|---|---|---|---|---|---|---|---|
| Simulator / roofline | 1.00 | 0.93 | 2.41 | 2.12 | 1.60 | 1.25 | 1.23 |

The band from 128 to about 400 tokens per expert is priced 1.6 to 2.4× above the roofline. Above
it, the model settles at a steady 1.23×. Prefill sits in that steady regime.

**Decision (2026-11-28): documented as a limitation, no changes.** `tile.py` is not patched, and
no smoothed variant is computed.
- Every point with 2,048 or more tokens pooled into one FFN group, whatever n is, is reported as-is
  and flagged.
- R, C1, C2 and C3 never get there: B ≤ 488 means at most 31 tokens per expert.

## Implementation steps

| # | Item | Where |
|---|---|---|
| F1 | **Done (2026-11-28, uncommitted).** P4: breakdown line with router, experts, dispatch and combine split out, plus n | `inference_timing.py`, `simulate_inference_graph.py` |
| F2 | Fast in-process breakdown helper, and P5's `moe_dp` axis | `afd_sweep.py` |
| F3 | `moe_active_experts` under EP (mean per GPU) | `train_timing.py` |
| F4 | m:n composition, fan-out `tc`, two-hop alternative, straggler Monte Carlo | `afd_compose.py` |
| F5 | Runs, frontier figure, report section | `results/` |

## Tests

1. **m = n = 1 reproduces the simulator.** The composition gives the simulator's `no_overlap` and
   `overlap` step times exactly, from the same P4 numbers. The router stays on the FFN GPU at
   n = 1, so this holds for fan-out too.
2. **Two hops at m = 1 reproduce the simulator for every n.** The two-hop composition with
   `moe_dp = n` gives the simulator's own `no_overlap` and `overlap` step times.
3. **Fan-out factor.** d(1) = 1, d(n) ≤ min(n, k), and the Monte Carlo agrees with the formula
   within its standard error.
4. **n = 1 is C4.** tc = α + m·B·H·s / bw.
5. **Active experts under EP.** At n = 1 the result is unchanged. Summed over the n GPUs, the mean
   active experts equal E·(1 − (1 − k/E)^T).
6. **tF_core doesn't depend on the pool link.** Changing the `ep` link bandwidth changes dispatch
   and combine only.

## Decisions (all decided 2026-11-28)

1. **Transfer model:** fan-out is the main model, and two hops is the pessimistic comparison.
   **Yes.**
2. **Router:** on the attention GPU when n > 1, on the FFN GPU at n = 1. Memory is unchanged.
   **Yes.**
3. **Stragglers:** report the mean, plus the Monte Carlo bound. **Yes.**
4. **Composition in a script** (`afd_compose.py`), not a new simulator mode. **Yes.**
5. **The same communication rules for every design**, including the 2-GPU baselines from decision 3
   in proposed_studies.md. **Yes.**
   - TP2's MoE dispatch is 0, because the tokens are already on both GPUs after the attention
     all-reduce. Its combine is one all-reduce of B·H·s.
   - DP attention + EP uses the fan-out rules.
   - PP2 is unchanged.
   - Every design also gets a "simulator as-is" variant.
6. **Scope:** a case study beyond the required evaluation. PROJECTS.md invites changing the hardware
   in case studies, and multi-GPU is explicitly allowed for AFD. `moe_dp`, `tp` and `pp` are set in
   memory, so no hardware file is touched.
7. **F3 (`moe_active_experts` under EP):** implement it, off by default and timing only.
8. **The GEMM step at 128 tokens per expert:** documented as a limitation, no changes (see above).
