# Attention/FFN disaggregation (AFD) on RAPID-LLM: summary

ECE201C Project 1, branch `straight_shot`. Every number below comes from a committed CSV under
`results/`, and the last section has the commands that rebuild them. The plans and decisions behind
the choices are in [proposed_studies.md](proposed_studies.md) and
[proposed_ffn_parallelism.md](proposed_ffn_parallelism.md).

## Goal

In MoE decode, the attention side and the FFN side want different things:

- **Attention** needs memory capacity, for a KV cache that grows with batch and context.
- **The experts** need memory bandwidth: Qwen3-30B-A3B streams 54 GiB of expert weights every
  decode step.

AFD puts each side on its own GPU and sends the B × H hidden state across a link, both ways, at
every layer. The project asked for three things on one A100 (required point: B = 32, prompt 2048,
output 128 and 256, 100 GB/s, 5 µs):
1. decode time per token without overlap and with perfect overlap;
2. the largest batch each side can hold;
3. our own case studies.

We wanted to know **when AFD actually beats the usual ways of using the same GPUs**: two
independent GPUs, TP2, PP2, and DP attention + EP, the standard MoE serving layout. We also wanted to
know how a group of FFN GPUs per attention GPU (a "pyramid", or m:n in general) changes the answer.

## How it was built

| Piece | What it does |
|---|---|
| `afd_side` timing split (`inference_timing.py`) | Prices one side, or composes both: no overlap = tA + tF + 2·tc, overlap = max(tA, tF, tc), with tc = α + B·H·2 B / bw. A free link reproduces the unsplit model exactly. |
| Per-side memory (`memory_estimation.py`) | The attention GPU keeps Q/K/V/O, the embedding, the head and the KV cache; the FFN GPU keeps the experts and router (MoE) or the MLP (dense). Gives the largest batch per side. |
| P4 breakdown line | Every per-layer term (tA, tF and their parts, tc, h), so the case studies compose designs without re-running the simulator. |
| MoE realism switches (P6, F3) | One kernel launch per grouped expert GEMM, and pricing only the experts the batch touches, now also with experts spread over several GPUs. Off by default. |
| `afd_sweep.py` | Simulator access layer: in-process terms, a fast decode-memory peak, the largest-batch search, full runs in parallel. Every CSV row records the commit and all inputs. |
| `afd_compose.py` | Every design under **one set of transfer rules**: AFD m:n with fan-out to the FFN GPUs that own a token's experts, TP2, PP2, DP attention + EP, micro-batching, mixed hardware, 8-GPU pools. |
| Tests (`tests/test_afd_*.py`) | Include the checks that matter most: the composition reproduces the simulator **exactly** at 1:1, and two hops reproduce it for every n. |

## Headline results

### 1. Required evaluation (stock simulator)

| System | Step at O = 256 (first / last) | tok/s | tok/s per decode GPU |
|---|---|---|---|
| One GPU | 152.4 / 152.9 ms | 210 | 210 |
| AFD, no overlap | 153.0 / 153.5 ms | 209 | 104 |
| AFD, overlap | 142.9 / 142.9 ms | 224 | 112 |

- **Largest batch at O = 256:** 109 on one GPU; 365 on the attention GPU (3.3×); about 486,000 on the
  FFN GPU.
- **Transfer:** tc = 6.3 µs per layer against tF = 2,970 µs, so it barely matters at B = 32.
- **TTFT:** 2.67 s on one GPU and with AFD without overlap, 2.66 s with overlap. It is prefill
  (2.52 s) + the exposed KV handoff + the first decode step, as `run_perf.py` prints it. AFD is
  three GPUs (prefill, attention, FFN): the prefill GPU streams each layer's KV to the attention GPU
  while it computes the next layer. One layer's KV for the batch (128 MiB) takes 1.35 ms at
  100 GB/s against 48.7 ms of prefill per layer, so prefill hides the whole handoff; it starts to
  show below about 2.8 GB/s. The simulator's prefill emits no token; the O decode steps make the O
  output tokens.
- **tok/s per decode GPU** leaves out the prefill GPU (decision 15): it works for 2.5 s, then idles
  through 18–37 s of decode, while the one-GPU baseline isn't charged for its own prefill either.
  The 8-GPU studies (C7, C9) count prefill GPUs for every design.
- **Prefill memory:** the one-GPU prefill peak (81.42 GiB) is over the card. 18.55 GiB of it is
  logits for every prompt token, which real engines don't keep.
- Full tables R1–R3: `python afd_sweep.py r_tables`.

### 2. The stock simulator is launch-bound; conclusions use the realism switches

| Check | Result |
|---|---|
| V1 (the instructor's numbers) | All reproduced: 480 µs of latency and 252 µs of data per step at B = 64; 61 / 3 / 58 GB of weights. |
| V2, stock | 148 ms per token, 16–21× slower than published one-A100 measurements (6.9–9.1 ms). |
| V2, realism switches on | 11–13 ms (1.5–1.6×). |
| V2, same parameters but 8× fewer kernel launches (16 × 6144 experts) | Stock drops from 148 to 50 ms, and both models meet at 11.3 ms with the switches on. So the stock gap is the launch artifact. |

Sources: [validation_sources.md](validation_sources.md).

### 3. Against two ordinary GPUs, AFD 1:1 loses to TP2 and DP attention + EP (C1)

Realism on, each design at its own largest batch, average decode step:

| Design (2 GPUs) | Batch | ms per token | tok/s per GPU |
|---|---|---|---|
| 2 independent GPUs | 109 each | 55.0 | 1,981 |
| AFD 1:1, no overlap | 365 | 99.7 | 1,830 |
| AFD 1:1, perfect-overlap bound | 365 | 64.1 | 2,849 |
| PP2 | 487 | 118.2 | 2,061 |
| TP2 (the simulator's in-pool all-to-alls swapped for one reduction, same rules as AFD) | 488 | 73.1 | 3,338 |
| DP attention + EP2 | 474 | 65.2 | 3,637 |

- **AFD's "bigger batch" advantage only holds against independent GPUs.** TP2 and DP + EP use both
  GPUs' memory for the KV cache. AFD puts all of it on the attention GPU and leaves about 26 GiB of
  the FFN GPU idle.
- **At its largest batch AFD is attention-bound:** tA = 1,272 µs against tF = 703 µs per layer, so
  the FFN GPU waits about 45% of the time.
- Stock gives the same order: AFD 1,267 with overlap, against 1,913 for TP2 and 1,982 for DP + EP2.

### 4. AFD needs several attention GPUs per FFN GPU, and it needs overlap (m:n, C5)

**Feeding one FFN GPU from more attention GPUs fixes the idle FFN.** 4 attention : 1 FFN is the best
shape: 4,558 tok/s per GPU with the overlap bound, 1.6× the 1:1 pair. Beyond that, one FFN GPU
becomes the limit.

**But the gain depends on overlap.** At B = 364 per attention GPU:

| AFD 4:1 | tok/s per GPU |
|---|---|
| No overlap | 2,760 |
| **2 micro-batches (realistic)** | **4,030** |
| Perfect-overlap bound | 4,558 |
| Best conventional design at a similar GPU count: DP attention + EP4 | 4,134 |

- **So a realistically overlapped AFD ties the best conventional design.** Only the perfect-overlap
  bound beats it, by 10%. Without overlap, every AFD shape (best 2,760) loses to every DP + EP size
  (3,637–4,134).
- **Two micro-batches recover most of the overlap at large batch,** where attention dominates.
  Four are worse than none, because every micro-batch re-reads the expert weights (MegaScale-Infer
  caps at 4 for the same reason).
- **4:1's gain over 1:1 is mostly GPU count** (`results/figures/c5_throughput.png`). At the same
  load per attention GPU the two step times are nearly equal, because the FFN reads its weights once
  either way, so 4:1 gets at most 1.6× per GPU (4 of 5 GPUs hold sequences, against 1 of 2). The
  overlap bound reaches 1.60×. No overlap (1.51×) and 2 micro-batches (1.54×) fall a little short,
  because the 4:1 FFN processes 4× the tokens.
- **The pyramid (1 attention : n FFN) buys latency, not throughput.** At B = 32 with overlap, the
  step falls from 29.6 ms (1:1) to 16.3 ms (1:2) and 11.0 ms (1:4). Without overlap, 1:1 has the
  most tok/s per GPU.

### 5. The link only matters without overlap (C3)

- Realism on, at the largest batch, the AFD pair's gain over one GPU without overlap ranges from
  0.76 to 0.94 across α = 1–100 µs and bw = 10–400 GB/s. Latency hurts more than bandwidth.
- With overlap it is a flat 1.44: tc (at most 250 µs per layer, at 10 GB/s and 100 µs) never
  approaches tA (1.27 ms).

### 6. Put the faster GPU on the attention side (C6)

| Change | AFD 4:1, overlap bound (tok/s per GPU) |
|---|---|
| Both sides on A100 | 4,558 |
| Attention on H100, FFN on A100 | **6,469** |
| FFN on H100 or a 3×-bandwidth what-if | unchanged (only no-overlap improves, 2,760 → about 3,100) |
| 2×-capacity attention GPU | 4,744 (more KV means more attention time per step) |

At AFD's operating point the bottleneck is the attention side's KV reads, so the slides' "fast
memory for the FFN" idea pays only at small batch.

### 7. Context length (C2)

Realism on, with overlap, AFD 1:1 beats one GPU per GPU at every context:

| Context | 1K | 2K | 8K | 32K |
|---|---|---|---|---|
| Gain over one GPU | 1.32 | 1.44 | 1.53 | 1.16 |

TP2 and DP attention + EP2 stay ahead at every context.

### 8. With eight GPUs, prefill is the limit, not the decode design (C7)

Steady state, no queueing, realism on. The unified GPUs run static batches: each prefills its decode
batch in chunks, then decodes it. The decode pools are modeled always full, admitting a request as
soon as its KV lands. The grid is S = 1K / 32K, O = 32 / 128, link 25 / 400 GB/s and 1 / 20 µs.
Values are system tok/s per GPU:

| S, O | 8 single (unified) | 2 prefill + 6 decode | 2 prefill + 3 AFD pairs (overlap) | Best split found |
|---|---|---|---|---|
| 1K, 32 | 772 | 244 | 244 | 733 (6 prefill + 2 single) |
| 1K, 128 | 1,776 | 977 | 977 | 2,254 (5 prefill + AFD 2:1, overlap); 1,954 without overlap (4 prefill + 2 × TP2) |
| 32K, 32 | 5.0 | 1.3 | 1.3 | 4.4 (7 prefill + 1 single) |
| 32K, 128 | 18.6 | 5.1 | 5.1 | 17.8 (7 prefill + 1 single) |

- **Prefill is the bottleneck.** The named disaggregated setups starve their decode pools (2 prefill
  GPUs make 61 requests/s at 1K, while 6 decode GPUs could take 711). The best split puts 5–7 of the
  8 GPUs on prefill.
- **The link changes nothing in throughput, and on the grid's links nothing in TTFT either.** The KV
  is 96 MiB per request at 1K and 3 GiB at 32K. The prefill GPU streams it layer by layer while it
  computes (decision 16): one layer's KV for a prefill batch takes 4.0 ms at 25 GB/s at 1K
  (48 prompts) and 2.7 ms at 32K (one prompt), against about 33 ms and 131 ms of prefill per layer,
  so the whole handoff hides behind prefill. Sent after prefill, request by request, it was a mean
  wait of 99 ms (1K) and 129 ms (32K) at 25 GB/s.
- **Unified wins on raw tok/s at short outputs; the pools win on TTFT, partly by construction.**
  - **TTFT**, mean, at 25 GB/s and 20 µs; O = 128 is within 6 ms of these:

    | S (O = 32) | 8 single (unified) | 2 prefill + 6 decode | 2 prefill + 3 AFD pairs, overlap / no overlap |
    |---|---|---|---|
    | 1K | 7.92 s | 1.64 s | 1.66 / 1.71 s |
    | 32K | 44.1 s | 6.33 s | 6.35 / 6.38 s |

  - **The unified number:** a static batch waits for its whole decode batch to be prefilled (5
    chunks of 48 at 1K) before its first decode step. 4 × TP2 waits 54–58 s at 1K.
  - **The pool numbers:** one prefill batch, plus the KV wait (0 here: the stream is hidden), plus
    one decode step.
  - **The gap is partly batching policy, not only placement.** The pools admit requests
    continuously while unified batches are static, the same assumption as in their throughput
    formulas.
  - **AFD's slower decode step** adds 22 ms (overlap) to 71 ms (no overlap) over 2 prefill + 6
    decode at 1K.
- **AFD helps only where decode matters** (1K, O = 128), and only with overlap.

### 9. AFD is an MoE technique (C8, dense Llama-3.1-8B)

- **Freeing the FFN weights gives little room:** the attention GPU holds 268 sequences against 231
  on one GPU (+16%), because the MLP is only 10.5 GiB.
- **Per-GPU throughput, even with perfect overlap:**

  | Design | tok/s per GPU |
  |---|---|
  | One GPU | 3,485 |
  | AFD 1:1 | 2,247 |
  | AFD 4:1 | 3,596 |
  | TP2 | 3,161 |

### 10. Compared with published AFD systems (V3)

The trends point the same way as the papers. Their absolute gains are larger, because they compare
against real engines at production scale, which we don't model.
- **MegaScale-Infer** reports up to 1.90× per-GPU decode throughput over TensorRT-LLM.
  - It needs at least 3 micro-batches and a custom M2N transfer library.
  - In its DBRX sweep, attention stays the bottleneck until about 8 attention replicas.
  - That matches our finding that AFD is attention-bound and needs m:1 with overlap.
- **StepFun's Step-3** scales attention instances with context ("2A2F" at 4K, "4A2F" at 8K) while
  the FFN side stays fixed, consistent with C2.
- **DistServe** finds the KV handoff negligible on NVLink/InfiniBand, as C7 does for throughput and,
  with the layer-by-layer stream, for TTFT.

### 11. Where the gain ends as transfer time or prompt length grows (C9)

The slide's grid (25 / 400 GB/s, 1 / 20 µs, S = 1K / 32K) has two points per axis and no crossover
inside it, so C9 sweeps past it and finds each end by bisection (`results/c9/*_ends.csv`). Gain is
measured three ways:
- **G_dec, decode pool:** tok/s per GPU of one AFD pair over one ordinary GPU, each at its largest
  batch. This is what 2P+3A+3F's decode pool gains over 2P+6D's, GPU for GPU.
- **G_sys, 8 GPUs:** the best split with AFD units allowed over the best split without them.
- **TTFT:** a disaggregated setup against unified.

**Transfer time (G_dec, realism on).** The pair depends on the link only through the one-way
per-layer transfer tc = α + B·H·2 B / bw:

| S, O | Gain on a free link | Overlap: tc where the gain ends | = latency at 25 GB/s | = bandwidth at 20 µs |
|---|---|---|---|---|
| 1K, 128 | 1.27 | 2.12 ms | 2.0 ms | 1.4 GB/s |
| 2K, 128 | 1.39 | 1.93 ms | 1.9 ms | 0.83 GB/s |
| 32K, 128 | 1.16 | 1.20 ms | 1.2 ms | 0.09 GB/s |

- **With overlap, the gain ends only when tc approaches tA** (1.0–1.75 ms per layer). The slide's
  slowest link gives tc ≈ 140 µs at 1K (B = 729) and 24 µs at 32K (B = 25), so the end is 15–50×
  beyond the grid.
- **Without overlap there is no gain to end** with the realism switches on: 0.75–0.93 even on a free
  link. Stock (launch-bound FFN), no overlap gains 1.27–1.49 and ends at tc ≈ 0.6–1.0 ms.
- O = 32 differs from O = 128 by 0.04 or less in gain.

**Prompt length (G_dec, realism on, overlap; the link does not matter here).**

| S | 1K | 4K | 8K | 16K | 32K | 48K | 64K | 96K | 120K |
|---|---|---|---|---|---|---|---|---|---|
| Gain (O = 128) | 1.27 | 1.52 | 1.52 | 1.34 | 1.16 | 1.03 | 1.06 | 1.00 | 0.88 |
| Attention GPU / one GPU batch | 729 / 218 | 199 / 59 | 101 / 30 | 51 / 15 | 25 / 7 | 17 / 5 | 12 / 3 | 8 / 2 | 6 / 2 |

- **The gain peaks at 4–8K and ends near S ≈ 93K** (about 95,600 tokens, interpolated; K = 1,024
  throughout). That is past Qwen3-30B-A3B's
  40,960 native positions, so inside the native context it shrinks but never ends. By 48K it is
  only 1.03.
- **Why it shrinks:** the attention GPU always holds 3–4× the sequences, but at long context
  its step is KV-read bound (tA ≈ 1.0 ms per layer against tF ≈ 0.3–0.6 ms), so the FFN GPU idles.
  The single GPU at 2–7 sequences touches few experts and gets cheaper.
- **The curve is jagged past 32K** because the batches are small integers (64K: 12 / 3).
- Without overlap (realism) it never gains at any S. Stock still gains at 120K (1.69 with overlap),
  because the launch-bound FFN is a fixed cost that the larger batch amortizes.

**On 8 GPUs (realism on).**
- **G_sys:** AFD enters the best split only at S = 1K, O = 128, with overlap (5 prefill + AFD 2:1,
  1.15× over 4 prefill + 2 × TP2). That ends at α ≈ 1.7 ms (25 GB/s) or 1.9 ms (400 GB/s), or below
  about 3.1 GB/s. At every other grid point the system is prefill-bound and AFD never helps.
- **TTFT:** disaggregation beats unified static batches by 4.7–7.0× on a free link. The KV handoff
  only erases that below about 0.6 GB/s at 1K or 0.073 GB/s at 32K, or at latencies of 50 ms or
  more per message. No realistic link ends it; the unified side's static batching is what it
  is measured against.
  - **Why 1K moved up (from 0.4 GB/s when the KV was sent after prefill):** streamed one layer at a
    time, all 48 requests of a prefill batch finish together, so on a link too slow to keep up each
    waits for the whole batch's KV. Sent request by request, the first requests left early and the
    mean wait was about half the batch. At 32K (one prompt per prefill batch) streaming only helps.
    Both ends are 40× below the slide's slowest link, where the stream is fully hidden.

**The three named splits against the prompt length (8 GPUs, realism on, O = 128, 25 GB/s / 20 µs;
`results/c9/system_prompt.csv`, S = 1K–32K).**

| S | 1K | 2K | 4K | 8K | 16K | 32K |
|---|---|---|---|---|---|---|
| Unified, tok/s per GPU | 1,776 | 906 | 410 | 167 | 60 | 18.6 |
| P/D = 3 pools, tok/s per GPU | 977 | 421 | 165 | 57 | 17.9 | 5.1 |
| Unified TTFT / P/D TTFT (s) | 7.9 / 1.6 | 9.2 / 1.9 | 11.7 / 2.4 | 16.8 / 3.4 | 26.9 / 5.4 | 44.1 / 6.3 |
| Decode capacity, 3 pools ÷ P/D (overlap) | 1.27 | 1.39 | 1.52 | 1.52 | 1.34 | 1.16 |

- **P/D and three pools deliver the same throughput at every S.** Both are limited by their 2 prefill
  GPUs, which supply 2–30× fewer requests than either decode pool can take. AFD's benefit is decode
  capacity (last row), which only reaches throughput when prefill has headroom, as in the best
  split at 1K–2K (5 prefill GPUs + AFD 2:1).
- **Unified has the highest throughput and the worst TTFT** (static batches). Three pools pays for its
  larger decode batch with TPOT: 81 ms against P/D's 61 ms at 1K (overlap), 129 ms without overlap.

**The 4-graph story for the slides** (`results/figures/story_*.png`; realism on, output 128 unless
stated). Does disaggregation increase memory capacity, improve latency, and turn that into throughput
on the same 8 GPUs?
1. `story_1_max_batch.png`: largest decode batch per worker (one GPU, or one A/F pair). An A/F pair
   holds 729 against 218 at 1K and 25 against 7 at 32K (3.3–3.6×), because the attention GPU keeps
   3.1 GB of weights instead of 61 GB. Sequences in flight: 2,187 (3 pairs) against 1,744 (unified)
   and 1,308 (P/D) at 1K.
2. `story_2_tpot.png`: TPOT on the slide's four links at one batch every worker can hold (218 at 1K,
   7 at 32K; `results/c9/tpot.csv`). Perfect overlap cuts TPOT about 45% (34.0 against 61.4 ms at
   1K); without overlap the link adds 0.3–9%. Unified and P/D decode alike.
3. `story_3_ttft.png`: modeled TTFT, excluding queueing, split into prefill, KV handoff and the first
   decode step. Disaggregation cuts TTFT 4.7–7.0× against unified's static batches; streamed layer
   by layer, the KV handoff is fully hidden even at 25 GB/s.
4. `story_4_throughput.png`: system tok/s on 8 GPUs and the speedup over unified, slow and fast link.
   P/D and three pools tie at 0.26–0.55× of unified, limited by their 2 prefill GPUs. The best split
   found beats unified only at 1K / 128 (1.27×, 5 prefill + AFD 2:1).

**Other slide figures** (`results/figures/slide_*.png`, from `results/plot.py`):
- `slide_splits_capacity.png` (**recommended**): each pool's capacity against S, and the decode-capacity
  ratio from 1K to 120K. It shows the benefit (up to 1.52×), why it does not reach throughput (the
  prefill line), and where it ends (S ≈ 93K).
- `slide_splits_vs_link.png`: TTFT and the decode-capacity ratio against bandwidth, with where each gain
  ends (0.6 GB/s for TTFT, 1.4 GB/s for AFD's decode gain) next to the slide's 25–400 GB/s range.
- `slide_splits_scorecard.png`: throughput, TTFT, TPOT and decode batch for the three splits at 1K and 32K.
- `slide_splits_vs_prompt.png`: throughput, TTFT and TPOT against S.

### 12. The 1A + 1F pair: TTFT and TPOT, with and without overlap (C10)

`results/c10/pair.csv` sweeps batch (1 up to the attention GPU's limit, with one GPU's limit on the
grid too), prompt (1K–32K), output (32, 128, 256) and 34 links (every bandwidth from 0.1 to
400 GB/s at 1, 10 and 20 µs, which includes the slide's four; the required 100 GB/s / 5 µs; and
latency alone from 0.5 to 1000 µs at 100 GB/s), stock and realism, next to one GPU at the same batch
and DP attention + EP2. DP attention + EP2 runs up to its own limit (502 at 2K): each GPU prefills
half the batch (the simulator's moe_dp=2 run, chunked like the others), then decodes as in C1. Its
all-to-all, in prefill and decode, runs on the same link as the AFD pair: the hardware's EP link is
set to the swept bandwidth and latency (`Setup.ep_bw_GBps`, `ep_latency_us`). Every batch is run at
the required 100 GB/s / 5 µs; the other links only at batch 32 and its largest batch (2K, realism on).
These figures replace the C1 figure (C1's results stay in `results/c1/frontier.csv`).
Figures: `results/figures/pair_tpot.png`, `pair_ttft.png`, `pair_throughput.png`, four panels each:
batch, prompt, link bandwidth and link latency. Color is the design and every line is solid, except
on the bandwidth panel, where line style is the latency (solid 1 µs, dashed 10 µs, dotted 20 µs);
stars mark the required link of the left panels. The latency panel holds 100 GB/s. The TPOT batch
panel labels each design's largest batch with its tok/s per GPU. Figure titles carry no study codes.
- **TPOT** = mean of the first and last decode steps (R1's decode time / O).
- **TTFT** = prefill + the exposed KV handoff + the first decode step (R1's definition), with a
  static batch. A batch above the largest prefill candidate is prefilled in chunks of the largest
  batch that fits. For the AFD pair the prefill runs on a third GPU that streams each layer's KV over
  the AFD link, chunk after chunk (`kv_handoff_exposed_s`); one GPU prefills its own batch.
- **tok/s per GPU** counts decode GPUs: 2 for the pair (decision 15).
- At the required point the CSV reproduces R1 (tests/test_afd_pair_sweep.py).

Realism on, prompt 2K, output 128, 100 GB/s / 5 µs:

| Batch | 1 | 8 | 32 | 64 | 128 | 256 | 386 (limit) |
|---|---|---|---|---|---|---|---|
| TPOT, 1 GPU (ms) | 11.4 | 22.2 | 39.3 | 47.3 | — | — | — |
| TPOT, AFD no overlap (ms) | 11.9 | 22.8 | 39.9 | 48.0 | 59.4 | 80.6 | 102.8 |
| TPOT, AFD overlap (ms) | 6.5 | 16.3 | 29.6 | 32.8 | 33.8 | 45.6 | 67.0 |
| TTFT, all three (s) | 0.13–0.14 | 0.65 | 2.44–2.45 | 5.5 | 11.0 | 20.1 | 31.1 |

- **TTFT is the same for all three designs** to within one decode step (≤ 36 ms) on links of
  10 GB/s and up: prefill dominates, and the pair's prefill GPU streams the KV while it computes.
  For batch 32 at 2K, one layer's KV takes 1.35 ms at 100 GB/s against 46 ms of prefill per layer,
  so the handoff is hidden. It shows from 2.5 GB/s (+0.21 s) and dominates at 0.1 GB/s (+62 s).
  Sent after prefill instead, it would add 0.06 s at 100 GB/s and 0.26 s at 25 GB/s. TTFT grows
  with batch (prefill chunks) and prompt.
- **TPOT: overlap is 25–43% below one GPU at the same batch; no overlap is 1–4% above it.** With
  overlap the step is the slower of attention and FFN: FFN-bound and flat (29.6 ms) from 1K to 8K at
  batch 32, attention-bound past that. The link moves only the no-overlap line (39.4–41.7 ms).
- **On a slow link, TTFT suffers first; latency barely matters** (prompt 2K, batch 32). The KV
  handoff is hidden at 10 GB/s and up and shows from 2.5 GB/s; overlap TPOT stays flat down to
  0.25 GB/s, because each layer's hidden state is about a thousand times smaller than its KV. Going
  from 1 to 20 µs adds 1.8 ms to no-overlap TPOT (2 transfers × 48 layers × 19 µs), nothing to
  overlap TPOT while the transfer is hidden (0.9 ms at 0.1 GB/s, where the link is the slowest
  stage), and at most 2.7 ms to TTFT.
- One GPU stops at its memory limit (115 sequences at 2K); the pair continues to 386.
- **What "perfect overlap" assumes** (it is the course's bound, max(tA, tF, tc) per layer):
  - **Enough independent micro-batches.** At batch 1 there are none (one token per step), so the
    6.5 ms point is not reachable; the achievable value there is the no-overlap 11.9 ms.
  - **A full-duplex link.** Each direction is its own stage, so A→F of one micro-batch and F→A of
    another run at once and only one tc counts per layer. At 0.1 GB/s and batch 32 that gives
    48 × 1.33 ms = 64 ms, against 128 ms of transfer in the no-overlap step (2 × tc). A shared
    (half-duplex) link gives 128 ms; the realistic 2-micro-batch model (C5) gives 95 ms.
  - **No pipeline fill, drain or synchronization.** The 2-micro-batch model includes the fill (one
    micro-batch's full path) and re-reads the expert weights per micro-batch; it is slower than no
    overlap at small batch (45.5 against 39.8 ms at batch 32, 100 GB/s) and only pays at large
    batch (71.6 against 102.8 ms at 386).
- **AFD's benefit is throughput per GPU at its larger batch** (`pair_throughput.png`). At each
  design's largest batch (2K): one GPU 2,068 tok/s per GPU (B = 115, 55.6 ms); AFD with overlap
  2,880 (B = 386, 67.0 ms, 1.39×); AFD without overlap 1,877 (0.91×, it loses). With overlap the
  pair stays ahead at every prompt from 1K to 32K, and the link does not change it (it hides behind
  compute); without overlap it is behind everywhere. At a batch one GPU can also hold, the pair has
  lower TPOT but uses twice the GPUs, so it has less throughput per GPU.

## Limitations (documented, not changed)

- **Decode attention is priced as many small GEMMs,** at 1.2–2.0× its KV-read time. This penalizes
  attention-bound designs, AFD at its largest batch most of all.
- **Expert GEMMs at 128–400 tokens per expert are priced 1.6–2.4× above roofline** by a tile-choice
  step. It affects only points with 2,048 or more tokens pooled into one FFN group, which are flagged.
- **Perfect overlap is a bound.** Micro-batching (C5) is the realistic version. None of the baseline
  designs is given overlap.
- **No queueing, and uniform routing** (with a Monte Carlo straggler bound for n > 1).
- **C7 batching:** static batches on the unified GPUs, always-full decode pools (continuous
  admission) in the disaggregated setups.
- **TTFT:** follows the simulator, as prefill + the exposed KV handoff + the first decode step
  (decisions 14 and 16). The handoff is streamed layer by layer on a link taken to be idle during
  prefill; contention with decode traffic is not modeled, and neither is the decode pools' wait for
  a step boundary.
- **The required run keeps stock behavior.** P7 (last-token prefill logits) and changing the
  committed YAML's batch are deferred.

## Reproduce

One script rebuilds everything: the required evaluation (R1–R3), V1, V2, every case study (C1–C9,
each with the realism switches off and on), and the figures.

```bash
uv sync --group plots                     # Python 3.12; matplotlib only for the figures
uv run python -m pytest tests/ -q         # about 15 s
uv run python run_all.py                  # everything, in order (about 10 min; C10, C9, C7 and R are most of it)
uv run python run_all.py --list           # the steps: r v1 v2 c1 c2 c3 mn c5 c6 c7 c8 c9 plots
uv run python run_all.py --only c7 c9     # a subset (always run in the order above)
uv run python run_all.py --skip plots     # everything but the figures
```

The runner prints a summary with each step's status and time, and exits non-zero if a step fails
(`--keep-going` runs the rest anyway). Without matplotlib the plots step is skipped, not failed. The
single-study commands still work: `afd_sweep.py r|v1|v2`, `afd_compose.py c1 … c9|all`,
`results/plot.py`.
