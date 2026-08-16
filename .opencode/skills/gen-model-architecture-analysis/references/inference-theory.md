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

## 4. 设备规格速查：Ascend 950DT（Atlas 650E）与理论耗时评估模板

来源：华为《2026 年 Atlas 650E 服务器技术白皮书》（转载：
<https://www.sgpjbg.com/labelsyh/ascend950dtnpusuanli.html>）。用于 §3.1 计算强度章节
的「设备理论耗时评估」——将模型的 cube/vector FLOPs 与访存量代入设备规格求耗时。

### 4.1 设备规格（Ascend 950 系列）

| 参数 | Ascend 950DT | Ascend 950PR |
|---|---|---|
| cube FP16 算力 | ≈432.6 TFLOPs | ≈445 TFLOPs（官方 FP8 1 PFLOPS 反推 ÷2） |
| vector FP16 算力 | ≈54 TFLOPs | ≈55 TFLOPs（同架构 cube:vec ≈ 8:1 假设） |
| 内存 / 带宽 | 96 GB / **4.0 TB/s**（84 GB 配置 3.5 TB/s） | 128 GB / **1.6 TB/s** |
| 互联 | 框内 FullMesh 784 GB/s 双向（7×112 GB/s） | 灵衢 2.0，最大 2 TB/s 双向 |
| 定位 | 训练/通用推理（Atlas 650E 整机 8 颗共 768 GB / 32 TB/s / FP16 3.888 PFLOPs） | LLM Prefill/推荐（Atlas 350，FP4 2 PFLOPS） |

白皮书确认 950DT HF32 拆分 **Cube 216.3 + Vector 27**（比例 ≈8:1）；FP16 486 TFLOPs
按同比例外推。950PR 官方数据：FP8 1 PFLOPS / FP4 2 PFLOPS、128 GB / 1.6 TB/s、互联
2 TB/s（来源：华为中国合作伙伴大会 2026 报道，<https://m.mydrivers.com/newsview/1110886.html>）。

### 4.2 理论耗时评估模板（模型侧输入来自 §2 FLOPs 核算 + vector 访存核算）

```
T_cube        = FLOPs_cube / P_cube            # 算力受限（主项）
T_vec(算力)   = FLOPs_vec / P_vec              # 通常 <0.3% of T_cube（cube:vec≈8:1 时）
T_vec(带宽)   = M_vec / B × (1/η_bw)           # η_bw 有效带宽系数（0.7–0.9，峰值不可达）
未融合串行     ≈ T_cube + T_vec(带宽)           # 若 cube/vector kernel 无重叠
融合充分掩盖   ≈ T_cube                          # vector 折叠进 GEMM epilogue/FA prologue
完整生成       = 单前向 × 步数 × CFG_mult
```

**M_vec 必须按算子明细核算**（粗模板 `(4·S·C + S·ffn)×3×2B` 仅是无定制调制模型的**下限**，
会显著低估——MiniMax_H3 实例低估约 2.4×）。逐算子累计（每层，遍数=读+写）：

| vector 算子（按模型实际清单） | 访问遍数 | 元素量 |
|---|---|---|
| RMSNorm ×2（attn 前 / MLP 前） | 3（统计读+归一化读+写） | 2·S·C |
| **AdaLN 调制**（含**模态专属**：3 模态 × 6 通道 scale/shift/gate，按 token 索引） | 每调制 2（读+写）；6 调制 | ≈12·S·C（+索引 gather） |
| q_norm / k_norm（head_dim 维） | 3 | S·C·(1+1/4)（GQA） |
| mRoPE / MM-RoPE（q、k 旋转） | 4 | S·C·(1+1/4) |
| **SwiGLU gate×up 逐元素乘**（fc1 合并输出 [S,2·ffn]） | fc1 写 2 + 乘读 2 写 1 + fc2 读 1 | ≈6·S·ffn（含 SiLU） |
| 门控残差 / 残差 add ×2 | 3（读 2 写 1） | 2·S·C |
| MoE（若存在）：router/gate、top-k、专家 combine | 按实现 | 专家数相关 |

每层参考合计 ≈ **32.75·S·C + 6·S·ffn 元素**（dense+AdaLN 调制模型）；`M_vec = 每层 × L × 2B`。

HiDream-O1-Image 实例（2048²，S=4198，FLOPs_cube=6.2e13、FLOPs_vec=1.7e10、M_vec≈52 GB
——SwiGLU gate×up 计入后由 34 GB 上修，约 3×权重）：

| 芯片 | T_cube | T_vec(带宽) | 未融合 | 融合 | 融合加速 | full 生成（100 前向） |
|---|---|---|---|---|---|---|
| 950DT（4 TB/s） | ≈143 ms | ≈13 ms（9%） | ≈156 ms | ≈143 ms | ≈1.09× | 15.6 → 14.3 s |
| 950PR（1.6 TB/s） | ≈139 ms | ≈32.5 ms（23%） | ≈171.5 ms | ≈139 ms | ≈1.23× | 17.2 → 13.9 s |

Dev 生成（28 前向）：950DT 4.4→4.0 s；950PR 4.8→3.9 s。显存 ≈17 GB，两芯片均单卡驻留。

**MiniMax_H3 实例（T2VA，S=63448、C=5376、ffn=14336、L=50，FLOPs_cube=8.22e15）**：
每层 32.75·S·C + 6·S·ffn ≈1.66e10 元素 → M_vec ≈1.66 TB；T_cube ≈18.5 s；T_vec(带宽)
≈1.04 s（η=1.0，≈5.6%）/ ≈1.3 s（η=0.8，≈7%）；未融合 ≈19.5–19.8 s；融合 ≈18.5 s；
融合加速 ≈1.06×–1.07×。粗模板（≈682 GB）低估 2.4×——低估来源：模态专属 AdaLN 18 通道
调制（≈410 GB）与 SwiGLU gate×up（≈180 GB）完全未计入、注意力支路逐元素算子（RMSNorm+
AdaLN+q/k norm+mRoPE+gate+残差 ≈21·S·C vs 模板 4·S·C）严重偏低、有效带宽 < 峰值。

### 4.3 注意

- 白皮书/官方算力为「稳定提供的峰值稠密算力」（实测误差 ≈1%）；报告 §4 不要与
  per-GPU TFLOPS 算力比表混淆——本节是§3.1 理论耗时评估，§4 仍只放实测性能数据。
- **带宽-融合收益关系**：950DT（4 TB/s）vector 带宽占比 ≈6% → 融合收益 ≈1.06×；
  950PR（1.6 TB/s）占比 ≈15% → 收益 ≈1.15×；H100（3.35 TB/s）≈17% → ≈1.17×。
  带宽越高融合收益越小；算力相近时高带宽芯片融合后总耗时更优。
- 理论耗时不含 kernel 启动、调度器、tokenizer/IO、条件任务首步视觉编码，实际部署
  通常为理论的 1.2–1.5×。
- 950PR 的 FP16 cube/vector 拆分是按 FP8 反推 + 同架构 8:1 假设，非白皮书直接确认；
  若拿到 950PR 白皮书可替换为确认值。
