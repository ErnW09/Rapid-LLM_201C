# V2 and V3: published numbers used for validation

Collected 2026-11-29 from the primary pages listed. Quotes are as given by the sources. **[derived]**
means our own arithmetic on a quoted value. Read the caveats: no official engine benchmark exists for
Qwen3-30B-A3B on a single A100 80GB.

## V2: Qwen3-30B-A3B decode on one GPU

| # | Source | Setup | Number |
|---|---|---|---|
| A1 | Blog, juejin.cn/post/7642172721967956018 (single author, not reviewed) | A100-SXM4-80GB, one GPU, SGLang, concurrency 2, random input 512 / output 128 | mean TPOT **9.10 ms**; output 206 tok/s; mean TTFT 70.6 ms |
| A2 | EVICT, arXiv 2605.00342v2, Table 1 | A100 SXM4 80GB, SGLang, batch 1 (single GPU implied, not stated) | vanilla decoding **144.46 tok/s** at temperature 0 [derived: ≈ 6.9 ms per token] |
| A3 | arXiv 2609.22156, Table A1 | one A100 80GB, vLLM fork, bf16 | 8.98 ms for a 2-position verification pass (not a plain decode step) |
| A5 | arXiv 2609.12923v1, Table 6 | H100 NVL 94GB, vLLM 0.16, bf16, TP 1 | 5.32 ms/token at B = 1, S = 16,384 |
| A6 | Qwen docs, qwen.readthedocs.io speed benchmark | H20 96GB, SGLang 0.4.6.post1, bf16, batch 1 | 137.18 tok/s (input length 1) [derived: ≈ 7.3 ms per token] |

Same-site multi-GPU numbers in A1 (concurrency 2): TP2+EP2 7.89 ms, TP2+DP2 5.77 ms, TP4 5.90 ms, DP4
6.67 ms TPOT.

Fallbacks (other MoE models, A100): Qwen1.5-MoE-A2.7B on one A100-80G with vLLM, 4,010 tokens/s
(qwenlm.github.io/blog/qwen-moe); Mixtral 8x7B fp16 on 2 A100s with TensorRT-LLM 0.17, max-throughput
5,541 tok/s at 128/128 (nvidia.github.io/TensorRT-LLM/0.18.2/performance/perf-overview.html).

**Gaps:** no official vLLM/SGLang/TensorRT-LLM single-A100 benchmark for this model, and no source with
the same setup at both B = 1 and B = 32.

## V3: papers

### MegaScale-Infer (arXiv 2504.02263v4, SIGCOMM 2025)

- **Gain:** "up to 1.90×" higher per-GPU decoding throughput than the best baseline. Homogeneous
  cluster: "2.56× and 1.28× higher per-GPU decoding throughput" than vLLM and TensorRT-LLM (§7.2).
  Heterogeneous (H20 attention, L40S experts): up to 3.24× / 1.86× unit-cost throughput.
- **Setup:** 8 nodes × 8 Ampere 80GB GPUs, 8 × 200 Gbps InfiniBand per node, 400 GB/s NVLink;
  Mixtral 8x22B, DBRX, Scaled-MoE; bf16; TBT limit 150 ms.
- **Choosing the attention : expert ratio (§4.2):** each side's time is linear in its batch; balance
  T_a ≈ T_e, then pick the number of attention nodes. No explicit ratios are printed. DBRX sweep (§7.4):
  latency stays constant from DP 1 to 4 ("the attention module is the bottleneck"); at DP 8 both sides
  take about the same time; past 8, latency rises.
- **Ping-pong (§4.1):** needs m ≥ 2(1 + T_c/T_f) micro-batches, i.e. "at least 3" with fast
  communication and "at least 4" otherwise. Capped at 4 because more "reduces GEMM efficiency in expert
  nodes". m = 1 → 2 improves throughput 1.9×; m = 2 → 3 another 1.10–1.38×.
- **Network:** communication per micro-batch must be shorter than the compute stages. Their M2N
  library: 68.2% lower median latency than NCCL at 256 KB, 8 × 8.

### DistServe (arXiv 2401.09670v3, OSDI 2024)

- "7.4× more requests or 12.6× tighter SLO" than vLLM / DeepSpeed-MII, at > 90% SLO attainment.
- 4 nodes × 8 A100-SXM-80GB with NVLink; 25 Gbps across nodes. KV transfer "less than 0.1% of the
  total latency" even for OPT-175B, by keeping prefill-to-decode transfers on NVLink.

### Step-3 (StepFun, arXiv 2507.19427v1): attention-FFN disaggregation in production

- "4,039 tokens per second per GPU under 50ms TPOT SLA (4K context, FP8, no MTP)" vs DeepSeek-V3's
  2,324 in the same setup.
- Ratios: "2A2F" (2 attention + 2 FFN instances, 32 GPUs) at 4K context, "4A2F" at 8K: the attention
  side grows with context while the FFN side stays fixed. Three micro-batches of 2,048 (3-stage
  pipeline, 16.6 ms per stage).
