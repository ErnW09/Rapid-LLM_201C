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

| System | Step at O = 256 (first / last) | tok/s | tok/s per GPU |
|---|---|---|---|
| One GPU | 152.4 / 152.9 ms | 210 | 210 |
| AFD, no overlap | 153.0 / 153.5 ms | 209 | 104 |
| AFD, overlap | 142.9 / 142.9 ms | 224 | 112 |

- **Largest batch at O = 256:** 109 on one GPU; 365 on the attention GPU (3.3×); about 486,000 on the
  FFN GPU.
- **Transfer:** tc = 6.3 µs per layer against tF = 2,970 µs, so it barely matters at B = 32.
- **TTFT:** 2.67 s on one GPU and with AFD without overlap, 2.66 s with overlap. It is prefill
  (2.52 s, one GPU in every mode) plus the first decode step, as `run_perf.py` prints it. The
  simulator's prefill emits no token; the O decode steps make the O output tokens.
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
- **The link changes nothing in throughput.** It only adds the KV handoff to TTFT. The handoff is
  96 MiB per request at 1K and 3 GiB at 32K. A prefill batch's requests send their KV over one link,
  one after another, so the mean wait at 25 GB/s is 99 ms at 1K (48 prompts per prefill batch; the
  last request waits 194 ms) and 129 ms at 32K (one prompt). At 400 GB/s it is 6–8 ms.
- **Unified wins on raw tok/s at short outputs; the pools win on TTFT, partly by construction.**
  - **TTFT**, mean, at 25 GB/s and 20 µs; O = 128 is within 6 ms of these:

    | S (O = 32) | 8 single (unified) | 2 prefill + 6 decode | 2 prefill + 3 AFD pairs, overlap / no overlap |
    |---|---|---|---|
    | 1K | 7.92 s | 1.73 s | 1.76 / 1.81 s |
    | 32K | 44.1 s | 6.46 s | 6.47 / 6.50 s |

  - **The unified number:** a static batch waits for its whole decode batch to be prefilled (5
    chunks of 48 at 1K) before its first decode step. 4 × TP2 waits 54–58 s at 1K.
  - **The pool numbers:** one prefill batch, plus the KV wait, plus one decode step.
  - **The gap is partly batching policy, not only placement.** The pools admit requests
    continuously while unified batches are static, the same assumption as in their throughput
    formulas.
  - **AFD's slower decode step** adds 23 ms (overlap) to 71 ms (no overlap) over 2 prefill + 6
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
- **DistServe** finds the KV handoff negligible on NVLink/InfiniBand, as C7 does for throughput.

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
- **TTFT:** follows the simulator, as prefill + the first decode step (decision 14). Two things are
  not modeled: the KV transfer is never streamed during prefill, and the decode pools never wait
  for a step boundary.
- **The required run keeps stock behavior.** P7 (last-token prefill logits) and changing the
  committed YAML's batch are deferred.

## Reproduce

```bash
uv sync                                   # Python 3.12
uv run python -m pytest tests/ -q         # about 7 s
uv run python afd_sweep.py r              # R1-R3 (10 full runs, about 40 s), then v1, v2
uv run python afd_sweep.py v1 && uv run python afd_sweep.py v2
uv run python afd_compose.py all          # C1-C3, m:n, C5-C8 (C7 runs prefills, about 10 min)
uv sync --group plots && uv run --group plots python results/plot.py   # figures -> results/figures/
```
