# Proposal: results, validation and case studies (Project 1, AFD)

**Status:** written 2026-11-25 as a proposal. **Everything here except P7 was carried out on 2026-11-29
(branch `straight_shot`).** The results and story are in [summary.md](summary.md). The hypotheses
below are kept as written, so they can be checked against the results. See
[current_state.md](current_state.md) for what exists and [proposed_memory.md](proposed_memory.md)
for the per-side memory design this plan depends on.

**Sources:** [PROJECTS.md](../PROJECTS.md) and the course PDFs in `docs/given/`:

- `ECE201C_RAPID_LLM_Projects.pdf` is the same text as PROJECTS.md. It sets the required evaluation.
- `ECE201C_RAPID_LLM_Project_Options_v10.pdf` (Project 1 slides) gives the transfer and overlap
  formulas, the memory picture and an example case study.
- `RAPID-LLM_for_ECE201C.pdf` (kickoff deck) gives the regression rule on slide 29.

Every number marked *hand estimate* below is arithmetic from the configs. It is a prediction to
check against the runs, not a result.

## What the course expects

The Options slides ("Project Focus") list four things:

1. **Modify RAPID-LLM** to model the technique.
2. **Validate against published data** (papers, blogs, benchmarks).
3. **Case studies that show hardware design impact.** Changing the model, hardware, batch or
   sequence lengths is allowed "within reason". PROJECTS.md adds: find where the feature helps,
   where it stops helping, and why.
4. **Read the background papers** (DistServe, MegaScale-Infer) and decide which approach to model.

They also fix two details that the current code doesn't follow yet:

- **Overlap formula.** No overlap is `tA + tF + 2·tc`, and overlap is `max(tA, tF, tc)`, where `tc`
  is the **one-way** transfer time per layer. The code uses `max(tA, tF, 2·tc)`.
- **Neutral check.** "A and F on one GPU, zero transfer" must reproduce the original decode timing
  **exactly** (kickoff slide 29: "fails on any changed byte").

Kickoff slide 32 describes an earlier version of the project (an `afd:` config block,
`program/device_groups.py`, `course/regress.py`). None of those are in this repo, so this plan
doesn't use them.

## Notation

| Symbol | Meaning | Qwen3-30B-A3B value |
|---|---|---|
| L | layers | 48 |
| H | hidden size | 2048 |
| s | bytes per activation (bf16) | 2 |
| B | sequences in the batch (1 token each per decode step) | |
| S, O | prompt length, output length | |
| c | context at a decode step (S + tokens so far) | |
| tA(B, c) | attention side, per layer: QKV, attention, out proj, layernorm1 | from runs |
| tF(B) | FFN side, per layer: router, experts, dispatch, combine, layernorm2 | from runs |
| h(B) | output head, once per step, on the attention GPU | from runs |
| tc(B) | one-way transfer per layer = α + B·H·s / bw | 6.3 µs at B = 32 |

Time per decode step:

| System | Step time |
|---|---|
| Single GPU | L·(tA + tF) + h |
| AFD, no overlap | L·(tA + tF + 2·tc) + h |
| AFD, perfect overlap | L·max(tA, tF, tc) + h |

## Prerequisites (before any results)

| # | Item | Why |
|---|---|---|
| P1 | **Done (`f3149f2`).** Overlap uses one-way `tc` | Matches the slides. The number barely moves at B = 32, but it matters in the link sweep (C3). |
| P2 | **Done (`f3149f2`).** `no_overlap` = original layer time + 2·`tc` | With a free link it is exactly `both` (verified), which passes the neutral check. |
| P3 | **Done (2026-11-27, uncommitted).** Per-side memory and largest batch | Attention GPU 365 / 386, single GPU 109 / 115 (output 256 / 128). See [current_state.md](current_state.md). Every case study needs B_max. |
| P4 | **Done (2026-11-28, uncommitted).** Print an AFD breakdown line | At each sampled decode step, print `tA`, `tF`, one-way `tc` and `h` (per layer), with tF split into router, experts, dispatch and combine. Then a script can compose C3 to C7 without re-running the simulator. Format: [current_state.md](current_state.md#afd-breakdown-line-p4-2026-11-28-uncommitted). |
| P5 | **Done (2026-11-28, `straight_shot`).** Sweep driver `afd_sweep.py` (plus `afd_compose.py` for C1–C8; results in [summary.md](summary.md)) | Already proposed in proposed_memory.md. Extend it to take a grid (model, hardware, B, S, O, `afd_side`, switches) and append one CSV row per run under `results/`. A run takes about 1.6 s, so grids of hundreds of runs are fine. |
| P6 | **Done.** Realism switches `moe_single_launch` and `moe_active_experts`, off by default | (a) charge the kernel launch once per grouped expert GEMM instead of once per expert; (b) price only the experts that receive tokens, E·(1 − (1 − k/E)^B). Why and measured effects: [moe_realism_switches.md](moe_realism_switches.md). See V2. |
| P7 | Last-token prefill logits (if approved) | Prefill builds logits for every prompt token: 0.58 GiB per sequence at S = 2048 and 9.27 GiB at S = 32K. That limits the prefill batch and breaks C7. Add a `project_param` switch, off by default. |
| P8 | **Done (2026-11-27, uncommitted).** Tests | `tests/test_afd_split.py`: the neutral check (P2), attention + FFN = both, no-overlap − both = 2·`tc` per layer, and the memory checks listed in proposed_memory.md. |

## Comparison rules (used throughout)

- **Latency:** milliseconds per decode step. Every sequence in the batch gets one token per step, so
  this is also the time per output token for one user. Report the first step, the last step and
  the average.
- **Throughput:** B / (average step time) in tok/s, and **tok/s per GPU**. AFD uses two GPUs, so
  comparing it with one GPU at the same B is not fair.
- **Fair comparison:** use the same number of GPUs, run each system at its own largest batch that
  fits, and compare tok/s per GPU at the latency each one reaches. Example at the required point:
  one GPU at B = 32 gives 210 tok/s (210 per GPU). The AFD pair with overlap gives 224 tok/s, which
  is 112 per GPU. AFD only wins when it uses the larger batch it allows.
- **Stock vs realism:** the required evaluation uses the stock simulator. Case studies report stock
  numbers, plus realism-switch numbers wherever the conclusion changes.

## R: Required evaluation (exactly as PROJECTS.md specifies)

`qwen3_30b_a3b_inf.yaml` on `a100_80GB_1gpu.yaml`, B = 32, S = 2048, O = 128 and 256,
link 100 GB/s with α = 5 µs.

**Runs:** 2 output lengths × 5 `afd_side` modes, plus the memory runs and B_max search from
proposed_memory.md.

**Table R1: time per token**

| System | O | Step: first / last / avg (ms) | Total decode (s) | tok/s | tok/s per decode GPU | TTFT (s) |
|---|---|---|---|---|---|---|
| Single GPU | 128, 256 | | | | | |
| AFD, no overlap | 128, 256 | | | | | |
| AFD, overlap | 128, 256 | | | | | |

TTFT is prefill + the exposed KV handoff + the first decode step, as `run_perf.py` prints it
(decisions 14 and 16). AFD's prefill runs on a third GPU that streams the KV layer by layer; the
single GPU prefills its own batch. tok/s per decode GPU leaves the prefill GPU out (decision 15).

**Table R2: per-layer breakdown.** `tA`, `tF`, `tc` (latency part and data part) and `h`. Also how
much of `tF` is kernel launches (9 µs × 128 experts × 2 GEMMs).

**Table R3: memory.** Decode peak and largest batch for the attention GPU, the FFN GPU and a single
GPU, for O = 128 and 256. Footnote: the single-GPU prefill peak is 81.42 GiB, over the 80 GiB card
(see P7).

## Validation

**V1: reproduce the instructor's numbers.** Nearly done by hand already.

- Transfer: 2L·α = 480 µs of latency per step, and 2·L·B·H·s / 100 GB/s = 252 µs of data at B = 64.
- Memory: one GPU holds 61 GB of weights and leaves 19 GB for KV. The attention GPU holds 3 GB of
  weights and 77 GB of KV. The FFN GPU holds 58 GB of weights with 22 GB unused. These match the
  hand estimates in proposed_memory.md (56.87, 2.85 and 54.0 GiB).

**V2: check the single-GPU baseline against published measurements.**

- *Target:* A100 80 GB, bf16, Qwen3-30B-A3B decode numbers from vLLM, SGLang or similar benchmark
  posts, at a few batch sizes. If nothing good exists for this model, use a similar MoE model.
- *What we already know:* the simulator gives a 147.8 ms step at B = 1 (6.8 tok/s for one user) and
  152.4 ms at B = 32. There are two causes:
  - Kernel launches: 9 µs × 128 × 2 × 48 = 110.6 ms per step.
  - Routed tokens are padded so that every expert gets at least one token, so all 128 experts are
    priced at any B. At B = 1 that means reading 54 GiB of weights instead of the 3.4 GiB of the 8
    experts actually used. The expected number of experts in use is 8 at B = 1, about 52 at B = 8,
    about 112 at B = 32, and nearly all 128 from B = 64.
- *Method:* compare the stock simulator with the measurements and explain the gap with the
  breakdown. Then turn on the P6 switches and compare again. Report both.
- *Same parameters, fewer experts:* a copy of the model YAML with 16 experts, top-1 and expert
  width 6144 has the same total and active expert parameters and the same tokens per expert. It
  has 8× fewer launches. Comparing it with the original separates the launch cost from the weight
  reads without changing any code.

**V3: compare with the papers.** Compare our trends with MegaScale-Infer (SIGCOMM 2025, AFD for
MoE) on three things: per-GPU throughput gain, the attention-to-FFN GPU ratio they choose, and how
sensitive they are to the network. For the prefill/decode part of C7, compare with DistServe
(OSDI 2024). Quote their numbers from the papers, not from memory.

## Case studies

Defaults unless stated: Qwen3-30B-A3B, A100, S = 2048, O = 256, 100 GB/s, α = 5 µs.

### C1: When does an AFD pair beat two ordinary GPUs? (core)

- **Question:** at the same GPU count (2), which gives more tok/s per GPU at a given latency?
- **Sweep:** B = 1, 2, 4, 8, 16, 32, 64, 128, 256, then up to each system's B_max.
  - Two single GPUs serving separate batches: up to B ≈ 109 each (decode only, context 2304).
  - The AFD pair: up to B ≈ 365 (attention GPU limit).
  - Do this with the realism switches off and on.
- **Scope:** decode only, in steady state. Prefill is in C7.
- **Figures:**
  - Throughput against latency (tok/s per GPU vs ms per token), one curve per system.
  - Stacked bars of `tA`, `tF` and transfer against B.
- **Hypothesis (hand estimate, stock):** `tF` stays near 143 ms up to B = 365, because it is
  launch-bound and every expert is always priced.
  - Single GPU at B = 109: about 162 ms per step, or about 670 tok/s per GPU.
  - AFD pair at B = 365 with overlap: about 143 ms per step, or about 1,280 tok/s per GPU (≈ 1.9×).
  - AFD pair at B = 365 without overlap: about 193 ms per step, or about 950 tok/s per GPU (≈ 1.4×).
  - *Measured with P4 (first decode step):*

    | Setup | Step (ms) | tok/s per GPU |
    |---|---|---|
    | Single GPU, B = 109 | 164.0 | 665 |
    | AFD pair, B = 365, overlap | 144.0 | 1,267 (1.9×) |
    | AFD pair, B = 365, no overlap | 207.0 | 882 (1.3×) |

    The no-overlap estimate was low because it used about 48 ms for attention at B = 365. The
    simulator gives 61 ms.
- **Hypothesis (realism on):** `tF` drops to about 30 ms. Attention, at about 6.7 ms + 0.114 ms per
  sequence, catches up with the FFN near B ≈ 200, well inside the attention GPU's limit. In the
  stock model that crossover would need B ≈ 1,200, which doesn't fit.
  - *Measured with P4 (first decode step):*
    - **FFN:** 29.3 ms at B = 32 and 33.7 ms at B = 365, with both realism switches on.
      `moe_active_experts` reaches all 128 experts well before the crossover, so single launch alone
      gives the same crossover.
    - **Attention** is about 4.8 ms + 0.155 ms per sequence (4.9 ms at B = 1, 61.0 ms at B = 365).
      The 0.114 slope was about the KV read alone; the simulator charges 1.5 to 1.6× that.
    - **Crossover** (tA = tF per layer) is at B = 187, where tF is 33.5 ms. In the stock model it
      would be at B ≈ 900: still out of reach, but not 1,200.
    - **At B_max** attention takes 61.6 / 66.5 ms per step (first / last, with the head), against
      33.7 ms for the FFN, so the FFN GPU is idle about half the time.

### C2: Context length (core)

- **Question:** attention and KV grow with context and the FFN doesn't. How does the AFD advantage
  change?
- **Sweep:** S = 1K, 2K, 8K, 32K (O = 256), each system at its B_max.
- **Hand estimate of B_max:**

  | S | KV per sequence | Single GPU, decode only | Attention GPU |
  |---|---|---|---|
  | 1K | 0.12 GiB | 197 | 658 |
  | 2K | 0.21 GiB | 109 | 365 |
  | 8K | 0.77 GiB | 29 | 99 |
  | 32K | 3.02 GiB | 7 | 25 |

  The ratio stays at about 3.3× for every context, because it is set by the free memory: 77.15 GiB
  vs 23.13 GiB. What changes is time. At 32K, attention at B = 25 takes about 47 ms per step. In the
  realism model that is more than the FFN, so the FFN GPU sits mostly idle. That leads into C4.
  - *Measured with P4:* attention at 32K and B = 25 takes 49.4 / 49.7 ms per step (first / last).
    The FFN takes 27.3 ms with realism on, so the FFN GPU is idle about 45% of the time.
- **Figures:** B_max vs S, and tok/s per GPU vs S, for both systems.

### C3: The link: latency or bandwidth? (core)

- **Question:** where does the transfer stop being negligible? Does AFD need a fast link or a
  low-latency one?
- **Sweep:** α = 1, 2, 5, 10, 20, 50, 100 µs × bw = 10, 25, 50, 100, 200, 400 GB/s, at B = 32 and
  at B_max. This is arithmetic on the per-layer times from P4, with no new runs.
- **Figure:** a heatmap of the AFD throughput gain over single GPU (no overlap), with the contour
  where the gain reaches 1.0.
- **Hand estimate:**
  - The latency costs 2L·α = 96·α per step, whatever B is: 0.48 ms at 5 µs and 1.9 ms at 20 µs.
  - The data term equals the latency once B·H·s / bw = α, i.e. B ≈ 122 at 100 GB/s and 5 µs.
  - At B = 365 the data term is 5.7 ms per step at 25 GB/s and 0.36 ms at 400 GB/s.
  - With overlap, the link only limits anything when `tc` exceeds `tF` per layer: about 3 ms in the
    stock model, about 0.6 ms with realism. No realistic link gets there.
  - Expected takeaway: link latency matters more than bandwidth, and only without overlap.

### C4: How many attention GPUs can one FFN GPU serve? (next)

**Superseded by [proposed_ffn_parallelism.md](proposed_ffn_parallelism.md)** (2026-11-28). That
plan generalizes C4 to m attention GPUs feeding a group of n FFN GPUs. C4 is its n = 1 slice and the
pyramid is m = 1. Its first composed numbers put the best m : 1 near 4 : 1, at about 1.6× the
tok/s per GPU of the pair. The text below is kept for reference.

- **Question:** MegaScale-Infer's sizing question. The FFN cost hardly changes with batch, so one
  FFN GPU should be able to serve several attention GPUs.
- **Setup:** n attention GPUs, each at B_A = its B_max, feed one FFN GPU at batch n·B_A, with
  n = 1 … 8.
  - Run the FFN side at batch n·B_A. Its memory never runs out, since its limit is in the hundreds
    of thousands.
  - The FFN GPU's link port carries all n streams: `tc_F` = α + n·B_A·H·s / bw.
  - No routing between FFN GPUs is needed, because there is only one.
- **Metric:** tok/s per GPU = n·B_A / step / (n + 1). Find the best n.
- **Hypothesis:** by roofline, the FFN stays memory-bound until about 157 tokens per expert, i.e.
  B ≈ 2,500 in total. With B_A = 365, that is n ≈ 6 to 7 before the FFN becomes the limit. With
  realism on, the best n comes earlier, where `tF`(n·B_A) ≈ `tA`(B_A).

### C5: Can perfect overlap actually be reached? (next)

- **Question:** within one batch, attention and FFN depend on each other, so overlap needs m
  micro-batches taking turns. What does that cost?
- **Setup:** m = 1, 2, 4. Per layer, a step takes about m·max(`tA`(B/m), `tF`(B/m), `tc`(B/m)),
  plus one pipeline fill per step. Run at B/m.
- **Hypothesis:** each micro-batch re-reads every expert's weights. So `tF`(B/m) ≈ `tF`(B), and
  m = 2 roughly doubles the FFN time per step. That is worse than no overlap at all. Perfect overlap
  is then an optimistic bound. Micro-batching only pays off when attention dominates (long context,
  realism on) or the FFN becomes compute-bound. Kickoff slide 32 mentions micro-batches for exactly
  this reason.

### C6: Mixed hardware (next)

- **Question:** each side has a different bottleneck. The FFN needs HBM bandwidth (weights) and the
  attention GPU needs HBM capacity (KV). Does matching the hardware to the side pay off? The slides
  give the example of NVIDIA + Groq, where LPUs run the FFN.
- **Setup:** run the attention side on hardware X and the FFN side on hardware Y, then compose.
  - Use the existing configs: A100 (1,986 GB/s) and `H100_SXM5_80GB.yaml` (3,350 GB/s, tp 1).
    Combinations: A100 + H100 for FFN, H100 + A100 for FFN, and H100 + H100.
  - Optional what-ifs as **new** YAML files (the shared configs are never edited): an attention GPU
    with more HBM capacity, and an FFN GPU with 3× bandwidth.
- **Hypothesis (stock):** moving the FFN to an H100 only cuts the 29 ms weight-read part (to about
  17 ms). The 110 ms of launches stay the same, so the FFN side gets only about 10% faster. With
  realism on, the FFN side is mostly weight reads and gets close to 1.7× faster (the bandwidth
  ratio). Hardware conclusions therefore depend on P6, so report both.

### C7: Eight GPUs in pools (capstone; the instructor's example)

- **Question:** given 8 identical A100s, which is best?
  - **Unified:** 8 GPUs, each doing prefill, attention and FFN.
  - **Prefill/decode split:** 2 prefill GPUs + 6 GPUs that each do attention and FFN.
  - **Three pools:** 2 prefill GPUs + 3 attention GPUs + 3 FFN GPUs.
- **Grid (from the slide):** S = 1K / 32K, O = 32 / 128, bw = 25 / 400 GB/s, α = 1 / 20 µs. That is
  16 points × 3 setups. Optional: search every split of the 8 GPUs, using C4 for FFN GPUs that
  serve more than one attention GPU.
- **Report:** TTFT, ms per token (both overlap cases), max batch, tok/s. Find where the gain ends as
  transfer time or prompt length grows.
- **Model needed (new):**
  - Prefill pool: requests/s = n_P · B_P / T_prefill(B_P, S).
  - Decode pool: requests/s = (number of decode units) · B_D / (O · step time).
  - System: tok/s = O · min(prefill rate, decode rate).
  - Unified, with static batches: requests/s = 8 · B / (⌈B / B_P⌉ · T_prefill(B_P) + O · step time).
    Each GPU prefills its decode batch in chunks of B_P, then decodes it.
  - TTFT (decision 14) follows the simulator: prefill emits no token, so the first token comes out
    of the first decode step. It is counted from admission into a batch, with no queueing before it.
    - Pools: T_prefill + KV wait + one average decode step. The KV is L·S·2 KiB per request:
      96 MiB at 1K and 3 GiB at 32K. It is streamed layer by layer during prefill (decision 16),
      so the wait is only the part prefill does not hide, the same for every request of a prefill
      batch.
    - Unified: ⌈B / B_P⌉ · T_prefill + decode step 0. Every request waits for the whole static
      batch.
  - Assumptions to state: no queueing; the prefill GPUs hold the full model. The decode pools are
    always full, so they admit requests as soon as the KV lands (continuous admission). The unified
    GPUs run static batches. The two TTFTs therefore differ in batching policy, not only in
    placement.
- **Depends on:** P3, P4, P7 (without P7, the 32K prefill batch is 1), and C4.

### C8: Other models (stretch)

- **Dense Llama-3.1-8B** (the kickoff deck mentions it):
  - FFN weights are 10.5 GiB; attention weights plus embeddings are 4.5 GiB.
  - KV is 128 KiB per token.
  - B_max at context 2304: one GPU about 231, attention GPU about 268, only about 16% more (hand
    estimate).
  - A dense FFN reads its weights once per step, whatever B is, and becomes compute-bound near
    B ≈ 157.
  - Expected: AFD helps a dense model much less than an MoE model.
  - Needs: a dense-layer memory split. proposed_memory.md raises `NotImplementedError` for this
    today.
- **Fewer, larger experts:** the V2 variant (16 experts, top-1, width 6144) also works as a case
  study on how the number of experts changes the AFD trade-off.

## Priority and order

| Tier | Items | Notes |
|---|---|---|
| Must | P1–P5, P8, R, V1 | Required evaluation, correct formulas, reproducible runs |
| Core | V2 (+ P6), C1, C2, C3 | Validation and the main story. C2 and C3 need no new simulator code. |
| Next | C4 (now m:n, [proposed_ffn_parallelism.md](proposed_ffn_parallelism.md)), C5, C6 | Reuse P4 and the composition script |
| Capstone | C7 (+ P7) | Needs the throughput model and the prefill/decode handoff |
| Stretch | C8 | Needs the dense memory split |

Suggested order:

1. P1, P2, P8 (small and independent).
2. P3, P4, P5.
3. R and V1.
4. V2. Its result decides whether P6 goes in.
5. C1 to C3.
6. Then work down the tiers.

## Decisions to confirm

1. **Realism switches (P6).** Add them and report stock and realism side by side? Without them, the
   only finding is that the FFN is launch-bound, and validation (V2) will fail on the baseline.
   **Decided: yes, both, off by default. Implemented (P6).**
2. **Overlap formula.** Use the slides' one-way `tc` (P1)? **Decided: yes. Implemented in `f3149f2`.**
3. **Comparison basis.** **Decided (2026-11-28): three layers.**
   - R reports the required same-batch point (B = 32) as-is.
   - The headline is a frontier: tok/s per GPU against ms per token, from B = 1 up to each system's
     B_max, with the B_max point marked. Always normalize per GPU.
   - The frontier includes **2-GPU baselines**:
     - 2 independent GPUs;
     - TP2: the shared `a100_80GB.yaml`, unchanged;
     - PP2: `pp = 2`, set in memory;
     - DP attention + EP2: composed from P4 terms. The simulator's `moe_dp` copies attention and
       the KV cache onto both GPUs, which is not the real design.
     - the AFD pair, without overlap and with the overlap bound.
   - Stock and realism are both reported; conclusions come from realism.
   - Why the baselines matter: TP2 and PP2 hold about 488 sequences (KV split over both GPUs), more
     than the AFD pair's 365. So AFD's case against them can't rest on batch size alone.
   - TP and EP use the shared config's `dim0` link (50 GiB/s, 5 µs). One AFD run on the same link
     checks fairness.
4. **Prefill logits (P7).** **Decided (2026-11-28): deferred, not built.**
   - R stays stock.
   - The 81.42 GiB footnote says that 18.55 GiB of it is logits for every prompt token, and that with
     last-token logits the peak would be about 63 GiB (hand estimate).
   - Long prefills are compute-bound even at batch 1, so C7 doesn't depend on P7 much.
   - P7 stays in the table above as a possible later step.
5. **Scope.** **Decided (2026-11-28): C7 in, C8 in.**
   - C7 has four setups: 8 single GPUs, 4 × TP2, 2 prefill + 6 decode, and 2 prefill + 3 attention +
     3 FFN. It adds a search over every split of the 8 GPUs, using the m:n composition.
   - C8 is in: dense Llama-3.1-8B (needs the dense memory split). The 16-expert variant goes into
     V2.
6. **What-if hardware files (C6).** **Decided (2026-11-28): yes**, in
   `configs/hardware-config/afd_whatif/`.
   - Each file is a copy of a shared config, with a header naming its source and what changed. A test
     checks that each file differs from its source only in the declared fields.
   - There are two what-ifs: an attention GPU with 2× HBM capacity, and an FFN GPU with 3× HBM
     bandwidth.
   - Parallelism variants (`tp`, `pp`, `moe_dp`) get no files: they are set in memory.
   - PROJECTS.md line 11 invites changing the hardware in case studies, so the instructor question is
     settled.
7. **Results in git.** **Decided (2026-11-28): CSVs and scripts are committed. Figures are not.**
   - Figures are generated on demand into `results/figures/`, which is gitignored.
   - Each CSV row records the git commit and every input.
   - Plotting uses matplotlib from a uv `plots` dependency group, so the core environment is
     unchanged.
8. **Reproducing R from the committed model YAML** (`global_batch_size` is still 8). **Deferred
   until the results are final.** `afd_sweep.py` reproduces R with in-memory overrides either way.
9. **Transfer model (from proposed_ffn_parallelism.md).** **Decided (2026-11-28), all five:**
   1. AFD uses the fan-out transfer, with the in-pool all-to-all kept as a two-hop comparison.
   2. The router runs on the attention GPU when n > 1, and on the FFN GPU at n = 1.
   3. Report the average, plus a Monte Carlo straggler bound.
   4. The composition lives in a script.
   5. **Every design follows the same communication rules:**
      - TP2's MoE dispatch is 0, and its combine is one all-reduce of B·H. As-is, the simulator
        charges 15.0 ms per step at B = 488 for moving tokens that are already on both GPUs.
      - DP attention + EP uses the fan-out rules.
      - PP2 is unchanged.
      - Every design also gets a "simulator as-is" variant.
10. **GEMM step at 128 tokens per expert.** **Decided: documented as a limitation, no changes.**
    See proposed_ffn_parallelism.md.
11. **Decode attention costs 1.2–2.0× its KV read** (priced as B × kv_heads small GEMMs, not a fused
    decode kernel). **Decided: documented as a limitation, no changes.** See current_state.md.
12. **`moe_active_experts` under EP (F3).** **Decided: implement it**, off by default and timing
    only.
13. **Report.** **Decided:** no full report. Write a brief `docs/summary.md` covering the goal, how
    it was built, and the headline results.
14. **TTFT definition.** **Decided (2026-11-30): the simulator's, everywhere.**
    - Before this, the definitions disagreed:
      - `run_perf.py`: prefill + decode step 0.
      - R1: prefill only.
      - C7 pools: prefill + one request's KV handoff.
      - C7 unified: batch fill time.
    - Now:
      - **The simulator's convention:** prefill emits no token; the O decode steps make the O
        output tokens.
      - **TTFT:** counted from admission into a batch, until the first decode step the request
        takes part in.
      - **R1:** prefill + step 0. It is checked against the TTFT that `run_perf.py` prints.
      - **C7 pools:** prefill + mean KV wait over the prefill batch + one average step.
      - **C7 unified:** ⌈B / B_P⌉ · T_prefill + step 0.
    - ms per token stays decode time / O, step 0 included, since tok/s is built from it.
    - TTFT now also includes the KV handoff from a prefill GPU (decision 16).
15. **Throughput per GPU and the prefill GPU.** **Decided (2026-11-30): count decode GPUs only.**
    - The tok/s columns measure decode. Neither AFD nor the baselines are charged for prefill time,
      so charging AFD a whole prefill GPU would charge it for a GPU that idles through decode.
    - R1 and C10 label it "tok/s per decode GPU". AFD 1:1 divides by 2.
    - The prefill GPU's share is a system question. C7 and C9 count prefill GPUs for every design.
16. **AFD is prefill + attention + FFN; the KV handoff is streamed.** **Decided (2026-11-30).**
    - A prefill GPU runs prefill and sends each layer's KV for its whole batch to the attention GPU
      as soon as that layer is done, while it computes the next layer. The link carries one message
      per layer, α + B·S·(KV bytes per token per layer) / bw, one message at a time. Decode step 0
      starts when prefill has ended and the last message has landed.
    - **TTFT = T_prefill + exposed handoff + step 0.** The exposed handoff is the part prefill does
      not hide. With identical layers (time τ, message K), the last message lands at
      e + τ + (L − 1)·max(τ, K) + K, and the prefill ends at e + L·τ + h. While K ≤ τ, only the last
      message can show, and the prefill output head hides it.
    - Same link parameters as the attention↔FFN link, which is taken to be idle during prefill.
    - Used everywhere a prefill GPU hands KV to a decode GPU: the simulator (`overlap` and
      `no_overlap`, in TTFT and the total), R1, C10, and C7/C9's pools (replacing the per-request
      wait of (B_P + 1)/2 handoffs). One GPU, and C7's unified GPUs, prefill their own batches and
      have no handoff.
    - Code: `inference_timing.streamed_kv_handoff` and `kv_handoff_exposed`, and
      `afd_compose.kv_handoff_exposed` for prefill chunks. Tests: `tests/test_afd_kv_handoff.py`.

## Files this plan adds or touches

| File | Change | For |
|---|---|---|
| `inference_timing.py` | One-way `tc` in overlap, exact `no_overlap`, AFD breakdown terms, P6/P7 switches | P1, P2, P4, P6, P7 |
| `simulate_inference_graph.py` | Print the AFD breakdown line after each sampled decode step | P4 |
| `train_timing.py` | Grouped-launch and active-expert switches in the MoE expert pricing | P6 |
| `memory_estimation.py` | Per-side memory (from proposed_memory.md); later, dense split | P3, C8 |
| `afd_sweep.py` (new) | Grid runner, writes CSV rows | P5 |
| `afd_compose.py` (new) | Link sweep, A:F ratio, micro-batches, pools, from the per-layer times | C3–C7 |
| `results/` (new) | CSVs and plots | all |
| `tests/` | Neutral check and the other checks | P8 |
| `docs/current_state.md` | Update as items land | |
