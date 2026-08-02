# Inference Theory: Parallelism Communication & Memory Estimation

Use this reference when the 推理优化 section needs **theoretical analysis**:
estimate the communication volume / efficiency of multi-GPU parallel strategies,
and estimate memory usage across scenarios and precisions. Apply the formulas to
the specific model under analysis (params, dim, ffn, seq len, batch).

## 1. Communication volume for parallel strategies

Notation: `P` = total params, `L` = transformer layers, `H` = hidden dim,
`S` = sequence length, `B` = batch, `Hn·Dh` = num_heads × head_dim = `H`, bytes per
element `c` (bf16/fp16 → 2, fp8 → 1, fp32 → 4). `R` = number of ranks.

All figures are **per model forward pass** (inference), approximate, and assume
the dominating transfers.

| Strategy | Mechanism | Communication volume (approx) | Scales with |
|---|---|---|---|
| **DP (naive)** | replicated weights, all-reduce grads | negligible at inference | — |
| **FSDP (ZeRO-3)** | shard weights; all-gather each layer's weights before use | `≈ P·c` (summed over layers) | model size `P` |
| **TP (tensor parallel)** | split linears; 2 all-reduces per block (attn out + MLP out) | `≈ L · 2 · (R−1)/R · B·S·H·c` | activation `B·S·H` |
| **SP / Ulysses** | all-to-all Q/K/V and attn-out between ranks | `≈ L · 2 · B·S·(Hn·Dh)·c` | sequence `B·S` |
| **PP (pipeline)** | send activations at stage boundaries | `≈ (#stages−1) · B·S·H·c` (small) | micro-batches |

### Efficiency / how to choose

Compute-to-communication ratio (arithmetic intensity) decides scaling:

- **Attention** FLOPs ∝ `S²·Hn`, SP communication ∝ `S·H` → ratio ∝ `S`. **SP wins
  as sequence grows** (also cuts per-rank attention to `O((S/R)²)` and activation
  memory), which is why long-video / long-context models use Ulysses.
- **MLP** FLOPs ∝ `S·H·ffn`, TP communication ∝ `S·H` → ratio ∝ `ffn` (large). TP is
  bandwidth-friendly for the FFN and keeps weights sharded.
- **FSDP** moves `≈P·c` bytes per forward; latency-bound and best overlapped with
  compute; ideal when weights do not fit and batch is small; poor for
  latency-critical single-step workloads.

Practical rules of thumb:

- Long sequence (video / long context) → sequence parallelism (Ulysses/ring).
- Huge model, small batch → FSDP weight sharding.
- Latency-sensitive, moderate model → TP (few all-reduces, low latency).
- To quantify wall-time, divide communication volume by the interconnect bandwidth
  (NVLink ~450–900 GB/s H100 class, InfiniBand 200/400 Gb/s ≈ 25/50 GB/s) and
  compare against compute time (FLOPs / card TFLOPS); overlap improves the achieved
  speedup.

## 2. Memory estimation

### 2.1 Weights

```
weights_bytes = params × bytes_per_param
  bf16/fp16: 2 B/param;  fp8: 1 B/param;  fp32: 4 B/param
with FSDP sharding over R ranks: per rank ≈ params × c / R
```

Example (14B model): bf16 → 28 GB; fp8 → 14 GB; fp32 → 56 GB. A MoE pair of two
14B experts → 56 GB (bf16); plus a ~12B text encoder (T5-class) → +24 GB ⇒ ~80 GB
for the whole system, matching "single 80 GB GPU" deployments when loaded together.

### 2.2 Activations (inference peak per layer)

During inference layers run sequentially; the peak is the largest single-layer
footprint (not all layers summed):

- **FFN intermediate** (usually dominant): `B·S·ffn·c`
  - e.g. `S=75600, ffn=13824, bf16` → `75600·13824·2 ≈ 2.09 GB/层`
  - e.g. `S=27280, ffn=14336, bf16` → `≈ 0.78 GB/层`
- **Attention** with FlashAttention (no `O(S²)` scores materialized):
  QKV + attention out + o-proj input ≈ `4·B·S·H·c`
  - `S=75600, H=5120` → `≈ 3.1 GB`
- Residuals + norms: a few × `B·S·H·c`.
- Text/context KV (cross-attention): `B·text_len·H·c` (tiny, e.g. 512×5120×2 ≈ 5 MB).
- Latents / noise: negligible (`[16,21,90,160] fp32 ≈ 19 MB`).

Total per-GPU ≈ `weights(+FSDP share) + max_layer_activation + small buffers`.

### 2.3 Scenario × precision table (template)

| 场景 | 模型 | 精度 | 权重 | 激活峰值 | 合计参考 |
|---|---|---|---|---|---|
| 单卡无 offload | 14B | bf16 | 28 GB | ~3–5 GB | ~32 GB（仅单专家） |
| 单卡（双专家+T5 常驻） | MoE 14B×2 | bf16 | 56+24 GB | ~5 GB | ~80 GB |
| 单卡 offload（专家/T5 换出） | 14B | bf16 | 28 GB 驻留 | ~5 GB | ~33 GB |
| 单卡 offload | 5B (+T5 on CPU) | bf16 | 10 GB | ~1 GB | ~11 GB（24 GB 卡可跑） |
| 多卡 FSDP (R=8) | 14B | bf16 | 28/8 GB | ~5 GB | ~9 GB/卡 |
| 任一 | — | fp8 | 减半 | — | 减半 |

Fill the template with the analyzed model's actual numbers; cite the config and
the flags (`--offload_model`, `--t5_cpu`, `--dit_fsdp`, `--ulysses_size`) that the
numbers assume.

### 2.4 Why FlashAttention / offload / SP matter

- FlashAttention removes the `S²` score matrix: without it `S=75600` would need
  `40·75600²·2 ≈ 457 GB` per layer — impossible.
- Per-step CPU offload trades memory for H2D/D2H bandwidth so a 14B model runs on
  a single 80 GB (or even 24 GB for 5B) card.
- Sequence parallelism divides activation and per-rank attention memory by `R`.

## 3. Compute (FLOPs) & arithmetic intensity

Present this analysis as a standalone subsection at the start of 推理优化. For the
analyzed model, estimate per-forward FLOPs, break down by component, then derive
the arithmetic intensity to decide whether the workload is compute- or
memory-bound.

### 3.1 FLOPs by component (per transformer layer, `B=1`)

| Component | FLOPs formula | Notes |
|---|---|---|
| Self-attn QKV+O projections | `4 · (2·S·C²)` | 4 GEMMs over S tokens |
| Self-attn QKᵀ + ·V | `2 · (2·N·S²·D)` | O(S²), dominates at large S |
| Cross-attn (text `T` ≪ S) | `≈ 3·(2·S·C²) + 2·(2·N·S·T·D)` | k/v over text only |
| FFN (two Linear) | `2 · (2·S·C·ffn)` | |
| norms / modulation / GELU / RoPE | negligible (`~2·S·C` each) | |

Per forward = per-layer × `L`; full generation = forwards × `steps × CFG_mult`
(CFG → 2 forwards per step). Example (Wan T2V-A14B, S=75600, C=5120, ffn=13824,
N=40, D=128): ≈1.63e14 FLOPs/layer, ≈6.5 PFLOPs/forward, ≈0.52 EFLOPs per
40-step CFG generation; attention `O(S²)` ≈ 72% of per-layer FLOPs.

### 3.2 Arithmetic intensity & roofline

- Weight-reuse intensity for GEMMs: each weight element is reused across `S`
  tokens → intensity ≈ `2S / bytes_per_param` (≈ `2S` FLOPs/byte for bf16).
  With `S=75600` this is ~1.5e5 FLOPs/byte — far above typical machine balances
  (H100 ≈ 989 TFLOPs/3.35 TB/s ≈ 295; RTX 4090 ≈ 165).
- **Judgement**: if intensity ≫ machine balance, the workload is **compute-bound**
  → focus on FLOPs reduction (FP8, sparsity, step distillation, MoE single-expert
  activation, sequence parallel to shrink per-rank S² attention). If intensity ≈
  balance, memory bandwidth matters and offload / tiling / KV-cache win.
- Report only FLOPs and intensity; the user may or may not want wall-clock
  estimates (ask before adding them).

### 3.3 Module-driven FLOPs accounting & multi-stage models

Present the FLOPs breakdown **organized by the key module names used in the
architecture diagrams (§2)** — module → operator list → per-operator FLOPs → value —
rather than a flat generic component table. This ties the numbers back to the
figures and makes the dominant operator obvious.

For **multi-stage / unified-backbone models** (e.g. AR+DiT where one `model.*`
backbone is reused for autoregressive generation and diffusion denoising), account
**per stage** and sum. The same backbone layer runs with different `S`, attention
mode, forward count, and a stage-specific head:

| 维度 | AR（decode 阶段） | DiT（去噪阶段） |
|---|---|---|
| 序列长度 | prefill `L_text` + `L_cot` decode 步，每步 Q=1，KV 长度增长 | 每步固定 S（如 4097 = 1 timestep + 4096 图像） |
| 注意力 | 因果 + KV cache：每步 `4·N·S_kv·D`（Q=1，线性于 KV 长） | 双向 full-attn：`4·N·S²·D`（O(S²)） |
| 前向次数 | 1 prefill + `L_cot` 步 | `steps × CFG_mult` |
| 额外头部 | `lm_head`（`2·S·C·V`，V 为词汇表） | `final_layer`（UNetUp 等，相对小） |
| 单步/单前向 | ≈ 层数×单 token MoE+投影 + lm_head | ≈ 层数×`(6SC² + 2SC² + 4NS²D + 4SC·ffn_eff)` |

Example (HunyuanImage-3.0, C=4096, N=32, D=128, moe_inter=3072, top-8+1 shared,
DiT S=4097): per DiT layer ≈2.7e12 (MoE 专家+共享 ≈69%, 投影 ≈20%, 注意力 ≈10%)
→ 32 层 ≈8.6e13/前向 → 50 步×CFG2 ≈8.6 PFLOPs. AR ≈ 512×(32×~5.9e8 + 1.09e9
lm_head) ≈1.0e13 (0.01 PFLOPs) → **DiT 占绝对主导（≈860×）**。AR decode 每步 Q=1 时
其 GEMM 强度 ≈2C/字节，但 lm_head（V 大）是单步最大 GEMM。
