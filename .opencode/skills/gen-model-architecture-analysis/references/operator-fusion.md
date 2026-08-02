# Operator Fusion for the Core Transformer Block

Use this reference when the 推理优化 section needs a **operator-fusion analysis** of
the core generative backbone block (e.g. the DiT attention block). For every
operator: classify it as a **matrix op** (GEMM / batched-GEMM / FlashAttention) or a
**vector/elementwise op** (norm, activation, modulation, residual, gate, RoPE),
give its **input/output shapes**, and give **fusion suggestions**.

## Why fuse

- **Matrix ops are compute-bound**: they dominate FLOPs (>99% for a transformer layer)
  and benefit from staying in high-throughput GEMM kernels.
- **Vector/elementwise ops are memory-bound**: each is a separate kernel launch that
  reads/writes the whole activation tensor to/from HBM. On a layer with
  `S=75600, H=5120` (bf16), one elementwise pass over the activation is
  `2×75600×5120×2B ≈ 1.5 GB` of HBM traffic — many such passes add up.
- Folding vector ops into a GEMM **epilogue** (via cuBLASLt / CUTLASS / oneDNN /
  Torch Inductor) removes kernel launches and HBM round-trips, turning
  memory-bound steps into the compute-bound kernel.

## Operator taxonomy (template)

Fill this table for the analyzed block:

| 算子 | 类型 | 输入 shape | 输出 shape | 瓶颈 |
|---|---|---|---|---|
| LayerNorm / RMSNorm | 向量（逐行归约+缩放） | `[B,L,C]` | `[B,L,C]` | 带宽 |
| AdaLN 调制（scale/shift） | 向量（逐元素） | `[B,L,C]` + `e[B,L,6,C]` | `[B,L,C]` | 带宽 |
| Q/K/V 投影 | 矩阵 GEMM | `[B,L,C] × [C,C]` | `[B,L,C]` | 算力 |
| QK-Norm (RMSNorm) | 向量 | `[B,L,C]` | `[B,L,C]` | 带宽 |
| RoPE-3D（旋转） | 向量（逐元素复数乘） | `[B,L,Hn,Dh]` | 同左 | 带宽 |
| FlashAttention | 已融合矩阵（QKᵀ+softmax+·V） | q,k,v `[B,L,Hn,Dh]` | `[B,L,Hn,Dh]` | 算力/带宽 |
| O 投影 | 矩阵 GEMM | `[B,L,C] × [C,C]` | `[B,L,C]` | 算力 |
| 残差 + 门控（*e） | 向量 | `[B,L,C]` | `[B,L,C]` | 带宽 |
| FFN 上投影 | 矩阵 GEMM | `[B,L,C] × [C,ffn]` | `[B,L,ffn]` | 算力 |
| 激活（GELU 等） | 向量 | `[B,L,ffn]` | `[B,L,ffn]` | 带宽 |
| FFN 下投影 | 矩阵 GEMM | `[B,L,ffn] × [ffn,C]` | `[B,L,C]` | 算力 |
| 交叉注意力 k/v（文本） | 矩阵 GEMM | `[B,T,C] × [C,C]` | `[B,T,C]` | 算力（可缓存） |

Typical counts per DiT layer: ~10 GEMMs (self q/k/v/o, cross q/k/v/o, FFN×2) vs
~15 vector ops (3 LayerNorm, 2 QK-Norm, 6 modulation channels, 2 gates, GELU,
residuals, RoPE).

## Fusion recipes

1. **QKV projection fusion**: concatenate `q/k/v` weight matrices into one
   `[C, 3C]` GEMM → one kernel instead of three (also applies to cross-attn).
2. **GEMM + elementwise epilogue**: fold a vector op into the preceding GEMM's
   epilogue, e.g. `Linear + GELU` for the FFN up-projection, or `Linear + residual
   + gate` for the O projection.
3. **Vector-chain fusion**: merge consecutive elementwise ops into a single kernel —
   e.g. `LayerNorm → AdaLN scale/shift → (RoPE for q/k)`; also
   `residual + gate(e) → next norm` across layer boundaries.
4. **FlashAttention** already fuses `QKᵀ + softmax + ·V`; treat it as a single op
   and fuse its prologue (QK-Norm, RoPE) into the attention kernel if the kernel
   supports it, or keep them as one fused elementwise pass.
5. **Cross-attention text K/V caching**: the text encoder output is fixed across
   denoising steps; cache `k_text, v_text` (and their projections) to avoid
   recomputing them every step.
6. **Mixed precision**: vector chains are computed in fp32 and convert between
   bf16 GEMM stages; when fusing, keep the fp32 accumulation point and minimize
   fp32↔bf16 conversions (they themselves are extra HBM passes).

## Presenting the analysis

- Table 1: operator × type × input/output × bottleneck.
- Table 2: fusion suggestion × what it saves (kernel launches / HBM traffic / FLOPs).
- A short conclusion: which fusion opportunities the target framework/runtime
  already provides (FlashAttention), which need a custom kernel (QKV single GEMM,
  epilogue fusion via CUTLASS / cuBLASLt / oneDNN / Inductor), and the expected
  effect on the memory-bound portion.
