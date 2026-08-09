# Metrics and Methods（指标计算与判定方法）

本文档给出报告里所有定量指标的定义、公式和判定规则。读 `SKILL.md` 工作流第 3 步时
按需加载。聚合脚本已实现这些逻辑，本文用于解释口径、核对数值、处理边界。

## 目录

1. MFU / MBU / 计算强度(AI) / 亲和性
2. Bound 判定（算力/带宽/标量受限）
3. 通信数据量 / 有效带宽 / 波动（快慢卡）
4. 融合收益模型（严格全匹配 + 双口径短期/长期）
5. 单 block 统计口径（均值±方差、占比）与 DiT 对账 / stage间空泡
6. 峰值与带宽默认值

## 1. MFU / MBU / 计算强度(AI)

**MFU（Model FLOPs Utilization）**：算力利用率
```
MFU = 估算 FLOPs / (峰值 TFLOPS × 1e12 × 耗时秒) × 100
```
- Cube 类（MM/FA/Conv）分母用 **Cube 峰值**（950PR 默认 378T）；VEC 类用 **Vec 峰值**
  （默认 47T）。整卡 FP16 总峰值 425T 仅供参考。
- FLOPs 估算（按输入 shape）：
  - **MM/Addmm**：`2·M·N·K`。Addmm 输入是 `(M,K) ; (N,K) ; (bias)`，**N 取第二个
    输入的第 0 维**（`ish[1][0]`），K 取第一个输入的最后一维。曾因把 N 当 `ish[1][-1]`
    导致 MFU 偏小一个数量级。
  - **FA**：`4·S²·H·D`。FA 输入常为 `[B,S,H,D]`，S/H/D 取倒数第 3/2/1 维；也可能是
    `[S,H,D]` 或 `[S,D]`（H=1）。**务必乘 head 数**。
  - **Conv**：`2·spatial·Cin·Cout·K³`（spatial=输入空间元素数，K³=卷积核体积）。
  - **VEC**：元素级近似 `2·numel`（输出元素数×2）。
- **×实例数**：shape 级 FLOPs 是按单个实例算的，聚合到总耗时时要 `×count`；
  分子分母时间才对应。

**MBU（Memory Bandwidth Utilization）**：HBM 带宽利用率
```
MBU = 数据字节 / (HBM带宽 × 耗时秒) × 100
```
- 数据字节 = Σ（每个输入的 shape 元素数 × dtype 字节）+ Σ（每个输出…）。
  dtype 字节：BF16/FP16=2、FP32/INT32=4、INT64=8。**×count**（总字节/总时间）。
- HBM 带宽默认 **1400 GB/s（1.4 T/s）**，CLI `--hbm-bw` 可覆盖。

**AI（计算强度）**：`FLOPs / 字节`（flop/byte）。高 AI（如 FA≈4000、大 MM≈1100）→
算力受限；低 AI（VEC≈0.5）→ 带宽受限。

**亲和性（算子 vs 芯片 AI）**：芯片 AI 阈值 = 峰值算力 / HBM 带宽——
- Cube 类（MM/FA/Conv）：`AI_chip_Cube = 峰值Cube / HBM`（950PR：378T/1400G ≈ **270 flop/byte**）
- VEC 类：`AI_chip_Vec = 峰值Vec / HBM`（950PR：47T/1400G ≈ **33.6 flop/byte**）
- 判据：**算子 AI > 芯片 AI → 算力亲和**（可饱和计算单元，MFU 有潜力）；**AI < 芯片 AI → 带宽亲和**
  （受限于 HBM 读写）。阈值存入 `meta.ai_chip_cube_flop_byte` / `meta.ai_chip_vec_flop_byte`，
  报告 1.2/1.3/2.3/3.3/5.1 均带 AI + 亲和性列。

**读法**：MFU 高 + MBU 低 = 算力受限；MFU 低 + MBU 高 = 带宽受限；两者都低 = 等待/空泡。
亲和性与 Bound 相互印证（算力亲和≈Compute-bound，带宽亲和≈Bandwidth-bound）。

## 2. Bound 判定（算子受限类型）

按 `Accelerator Core` 分两类：

- **AI_CORE / MIX_AIC**（cube 算子）：
  - `aic_mac_ratio ≥ 0.6` → **算力受限**（MAC 矩阵乘管饱和）
  - `mac < 0.6 且 max(aic_mte1, aic_mte2, aic_mte3) ≥ 0.6` → **带宽受限**（加载/搬运管饱和）
  - scalar 主导 → 标量受限；否则 均衡（利用率低）
- **AI_VECTOR_CORE**（向量算子）：
  - `aiv_vec_ratio ≥ 0.5` → **算力受限**
  - `max(aiv_mte2, aiv_mte3) ≥ 0.6` → **带宽受限**
  - 否则均衡

**为何这样判**：Ascend 每类核有独立的 MAC（算力）与 MTE（搬运）pipe，二者可重叠。
瓶颈是哪条 pipe 饱和，耗时就由谁决定。元素级算子（Silu/Gelu/RoPE/AdaNorm/RmsNorm/
Addcmul）实测几乎全是带宽受限（mte2 0.85-0.97、vec 0.0-0.3），是融合的首要目标；
大 Addmm/FA 是算力受限（mac 0.9-0.98）。

## 3. 通信数据量 / 有效带宽 / 波动（快慢卡）

**数据量**：msprof SQLite `COMMUNICATION_OP` 的 `count`（元素数）× dtype 字节。
`communication.json` 在 data_simplification 时常全为 0，不要用它。

**有效带宽**：`数据字节 / 耗时秒`（GB/s）。分规格（单次通信大小）统计。

**波动 / 快慢卡判定**：
- 同规格（同 size）耗时做 **max/min 比**：`≥3` → 高波动（链路拥塞 / 对端慢卡迹象），
  `≥2` 中等，`<2` 稳定。
- 辅助：per-op 有效带宽分布（mean/std/min/max）、耗时直方图（p50/p90/p99/max）。
- 报告注明"单 rank 数据，建议多 rank 交叉验证"。

例：AlltoAll 12.9MB×480，max/min=6.0 → 高波动；带宽 7.4~44.5 GB/s（6 倍差）。

## 4. 融合收益模型

**带宽受限元素算子融合**：对 MTE 饱和、MAC/Vec 利用率低的算子（Bound=带宽受限），
耗时受限于 HBM 读写。融合消除中间张量一次写 + 一次读：
```
T_saved ≈ 中间张量字节 × 2 / HBM峰值带宽
```
以 DiT 主序列中间张量（S×hidden bf16）估算单次省时，各算子按自身输出张量线性折算。

**融合组**：按 block 执行序的**连续区间**对齐（不是跨段拼凑）。每组：
- `cur_ms`：组内算子实测耗时和
- `vec_part_ms`：组内带宽受限元素算子耗时和
- `save_ms = min(vec_part×0.4 + 0.05, cur×0.7)`（保守估算：消除 vec 的中间张量读写 +
  1 次启动，上限不超组耗时的 70%）
- **`save_pct = save_ms / block周期 × 100`**（**百分比以 block 周期为基准**，不是
  以组内耗时——曾因用组内耗时导致百分比虚高到 70% 而不可比）
- `state`：**只有「已实现」/「未实现」两档**。已实现 = 单个算子能覆盖整组算子序列；
  未实现 = 不满足整组覆盖，需自定义 / 待新版本。**不标「部分已实现」**。
- `counted_short`：1 = 该组计入短期收益（已实现）；0 = 仅计入长期收益（未实现潜在）。

**覆盖判定（严格全匹配）**：只有单个已实现算子能覆盖整组算子序列才标「已实现」，
其余一律「未实现」。判定依据 `references/fusion-op-reference.md`（判定前刷新，上次
写入 <1 周可跳过）。MindIE-SD torch.compile 的 fusion_patterns 仅 5 类
（rms_norm/rope/adalayernorm/fast_gelu/mul_add），不当作通用兜底。

**双口径收益（短期/长期）**：
```
total_save_short_ms = Σ save_ms (counted_short=1)      # 短期：仅已实现组
total_save_long_ms  = Σ save_ms (全部组)                 # 长期：含未实现潜在收益
```
**融合前后一致口径（关键）**：统一以 block 周期 span 为基准——
```
block_before = span
block_after_short = span − total_save_short_ms     speedup_short = before / after_short
block_after_long  = span − total_save_long_ms      speedup_long  = before / after_long
```
`gap = total_save_short_ms`（曾出现 before=8.352 / after=5.22（=computing−save）但
save 仅 0.48 的矛盾——因为前后混用了 span 与 computing 两种口径）。报告中说明
"融合主要作用于计算部分，通信未重叠保留"，并给出短期/长期两档加速比。

**已实现算子引用**：见 `references/fusion-op-reference.md`。

## 5. 单 block 统计口径（均值±方差、占比）与 DiT 对账 / stage间空泡

- **block 周期（span）** = 相邻 FA 边界间隔的均值±std；所有"占 block 周期 %"以
  span 均值为分母。
- **compute/comm/free**：用 Overlap Analysis（pid 547207104）事件，按 block 时间窗
  聚合 Computing / Communication(Not Overlapped) / Communication / Free，取均值±std。
- **per-op 统计**：跨全部 block 聚合每个算子耗时，给 count / mean±std / min / max /
  mean×每block次数 / 占 block 周期 %。**算子名用 profiling kernel 名 `_` 分割的尾部**
  （MatMulV3/FlashAttentionScore/AdaLayerNormV2/RotaryPositionEmbedding/Swish/ConcatD/
  SelectV2/Equal/Cast/Transpose…），不再用归一化的 Addmm/FA/RoPE/AdaNorm 短名。
- **执行序**：取中间稳定 block（`bi = len(fa_ts)//2`），给出 op / 输入 shape / dtype /
  类型(MM/FA/VEC/Comm) / 核心 Bound / AI / 亲和性 / 耗时 / 占 block 周期 %。
  同一算子连续多次可合并累加耗时，shape 取该 op 在该 block 内最常见的规格。
- **DiT 对账与 stage间空泡（block 数 × 周期 ≠ DiT 总耗时）**：DiT 区间 =
  stage间空泡(首 block 前准备 `pre_ms`) + block 覆盖(`covered_ms`，全部 FA→FA 周期之和)
  + stage间空泡(末 block 后收尾 `post_ms`)。首 block 前准备分解
  pre_computing / pre_comm_not_overlap / pre_comm_total / pre_free，末 block 后收尾分解
  post_computing / post_comm_not_overlap / post_comm_total / post_free
  （实测前置常含大量 Free 空泡与条件融合通信）。`segments` 同步给出
  `stage_gap1_ms/stage_gap2_ms` 及各自分解。block 周期 × block 数只覆盖循环主体，
  报告 0 章必须给出该对账说明，避免读者误以为两者应相等。

## 6. 峰值与带宽默认值

| 参数 | 默认 | 说明 |
|---|---|---|
| `--peak-fp16` | 425 T | 950PR 整卡 FP16 总峰值（仅供参考） |
| `--peak-cube` | 378 T | 950PR Cube 峰值（MM/FA/Conv 的 MFU 分母） |
| `--peak-vec` | 47 T | 950PR Vector 峰值（VEC 的 MFU 分母） |
| `--hbm-bw` | **1400 GB/s** | HBM 带宽（MBU 分母、融合收益分母） |

设备实测（device info.json）：950PR 级，28 AI_CORE @1650MHz、56 AIV。不同设备通过
CLI 覆盖，不要在脚本里写死。
