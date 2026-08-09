# Fusion Operator Reference（已实现融合算子引用 · 严格全匹配）

报告第 3 章与第 7.1 节的融合建议需引用现有开源仓库中**已实现**的算子接口。
**判定规则（严格全匹配）**：**只有单个已实现算子能覆盖整组算子序列才标注「已实现」，
其余一律「未实现」**（需自定义 / 待新版本）。不允许用"部分已实现"或 compile 兜底虚标。

## 刷新策略（重要）

**每次进行分析前必须刷新本文件**（重新核对三个仓库的官方算子清单与接口名）：
- 距上次写入时间 **< 1 周** 可跳过刷新（沿用上次结论，但交付前仍复核接口名）。
- **≥ 1 周** 必须重新抓取官方文档核验，避免算子清单/接口名漂移。
- 核验来源：op-plugin 26.1.0 custom_APIs 清单、ops-transformer Ascend 950 op_list、
  MindIE-SD docs/zh/features（core_layers / compilation / parallelism / fa_power_cap）。

## 仓库（官方清单，2026-08 核验）

- **op-plugin**（TorchNPU 算子插件，暴露 `torch_npu.npu_*`）：26.1.0 custom_APIs。
  `https://gitcode.com/Ascend/op-plugin`。相关融合算子：`npu_ffn`(fc1+激活+fc2)、
  `npu_fusion_attention(_v3)`、`npu_fused_infer_attention_score`、`npu_swiglu`、
  `npu_gelu_mul`(元素级)、`npu_quant_matmul_gelu`(量化)、`npu_add_rms_norm`(Add+RmsNorm)、
  `npu_all_gather_base_mm`、`npu_mm_all_reduce_base`、`npu_mm_reduce_scatter_base` 等。
- **ops-transformer**（CANN transformer 进阶算子库）：master / 按 CANN 版本分支（如 9.0.0），
  Ascend 950 支持列表 `docs/zh/ascend950_op_list.md`。
  `https://github.com/hicann/ops-transformer`。相关融合算子：`all_gather_matmul(_v2)`、
  `allto_all_matmul`、`matmul_allto_all`、`matmul_all_reduce`、`matmul_reduce_scatter`、
  `norm_rope_concat`(RmsNorm+RoPE+Concat)、`grouped_matmul_swiglu_quant_v2`、
  `flash_attention_score`、`fused_infer_attention_score`、`flash_attn` 等。
- **MindIE-SD**（昇腾视图/图像生成推理套件）：dev 分支 docs/zh/features。
  `https://github.com/Ascend/MindIE-SD`。核心 API：`attention_forward(_varlen)`、
  `sparse_attention`、`rotary_position_embedding`、`RMSNorm`、`fast_layernorm`、
  `layernorm_scale_shift`(AdaLayerNorm)、`get_activation_layer`、`Linear`、`CacheAgent`、
  `FA_Power_Cap`。**torch.compile 的 fusion_patterns 仅 5 类**：
  `enable_rms_norm / enable_rope / enable_adalayernorm / enable_fast_gelu / enable_mul_add`，
  **不得**作为 mask 链 / Addcmul / Concat/SelectV2 / 重排等未列出的适配兜底。

## 融合建议表（按 DiT block 执行序 · 严格全匹配判定）

| # | 融合组（执行序） | 覆盖算子序列 | 判定 | 已实现算子（需整组覆盖） |
|---|---|---|---|---|
| 1 | mask 链 | Addcmul+Equal+SelectV2 | **未实现** | 无（两库均无；compile pattern 不含 mask 链） |
| 2 | 调制 | AdaLayerNormV2+MatMulV3 | **未实现** | 无（layernorm_scale_shift 仅 AdaLayerNorm；npu_add_rms_norm=Add+RmsNorm 不对应） |
| 3 | 注意力前置 | MatMulV3+Gelu | **未实现** | 无（npu_gelu_mul 元素级；npu_quant_matmul_gelu 量化） |
| 4 | FFN(GELU) | MatMulV3+Gelu+MatMulV3 | **已实现** | op-plugin `npu_ffn` |
| 5 | FFN(SiLU) | MatMulV3+Swish+MatMulV3 | **已实现** | op-plugin `npu_ffn` |
| 6 | 归一化+RoPE | RmsNorm+RoPE+Concat | **未实现** | 无（执行序为 RmsNorm→(Cast,RoPE)×4→ConcatD，穿插 Cast 且 RoPE 重复；norm_rope_concat 单次无法覆盖） |
| 7 | 注意力重排+FA | ConcatD+Transpose+FlashAttentionScore | **未实现** | 无（FA 可换 npu_fusion_attention_v3，但 ConcatD/Transpose 重排不在其范围） |

**通信侧（block 外，第 7.2 章）**——均为真实算子，属"已实现"：
- AG+MM：ops-transformer `all_gather_matmul(_v2)`；op-plugin `npu_all_gather_base_mm`
- AT+MM：ops-transformer `allto_all_matmul` / `matmul_allto_all`
- MM+AR / MM+RS：ops-transformer `matmul_all_reduce` / `matmul_reduce_scatter`
- AT+FA 重排：MindIE-SD `FA_Power_Cap`

## 覆盖判定方法

- **已实现（推荐替换）**：对应仓库**单个**算子可覆盖该融合组的**全部**算子序列。
- **未实现**：不满足整组覆盖即一律"未实现"，同样列建议并注明"需自定义 / 待新版本"，
  不虚标"部分已实现"。
- MindIE-SD torch.compile：仅当 pattern 明确支持（5 类）才引用，其余场景不写。

## 收益评估口径（与 metrics-and-methods.md 一致）

- 带宽受限元素算子融合：`T_saved ≈ 2×中间张量字节 / HBM带宽`，以 DiT 主序列中间张量
  （S×hidden bf16）估算单次省时，各算子按自身输出张量线性折算。
- 通信+计算融合/重排：以实测通信带宽与通信未重叠时间为基线，考虑 FA 计算可隐藏通信。
- **双口径**：短期 = 仅已实现组；长期 = 全部组（含未实现潜在收益）。
  **save 百分比以 block 周期为基准**；融合前后统一 span 口径（gap=total_save_short）。
- 收益为**理论上限/量级估算**，实际受 tiling、缓存、CFG/SP 并行交互影响，需实测。
