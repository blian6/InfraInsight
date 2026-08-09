---
name: diffusion-profiling-analysis
description: >
  分析昇腾(Ascend/CANN/msprof/torch_npu, Atlas/910B/950PR/910 等 NPU) profiling 数据并生成中文性能分析及优化建议报告。
  Use this skill whenever the user provides or points to a profiling directory — containing
  ASCEND_PROFILER_OUTPUT/ (op_statistic.csv, kernel_details.csv, operator_details.csv,
  api_statistic.csv, memory_record.csv, step_trace_time.csv, communication.json,
  trace_view.json), a msprof_*.db SQLite database, PROF_*/msprof, FRAMEWORK/ torch files,
  and/or a profiling_meta.txt — OR asks to analyze 昇腾/NPU profiling, msprof 数据,
  profiling/e2e/case0/rank0 之类的目录, 算子耗时, MFU/MBU, kernel 融合建议, 通信优化,
  VAE/DiT 划分, 快慢卡/通信波动排查, profiling 瓶颈, or "生成性能分析 html 报告".
  Trigger even if the user doesn't explicitly ask for a report but mentions Ascend/NPU
  profiling of a diffusion / DiT / image / video generative model and wants analysis of
  performance, communication, fusion, memory, or bottlenecks. Produces a single-file
  self-contained Chinese HTML report ({模型名}_Performance_Analysis.html) with a fixed 0–7
  section structure, per-block statistics (mean±variance), MFU/MBU/compute-intensity,
  fusion-operator analysis aligned to the block execution order, communication
  data-volume/bandwidth/fluctuation (slow-card) analysis, VAE & Host analysis, and
  DiT/communication/VAE optimization recommendations with short-term / long-term
  speedup assessment, plus inter-stage bubble (stage间空泡) breakdown in the step
  segmentation and strict full-match fusion-op coverage (op-plugin / ops-transformer /
  MindIE-SD, refreshed from official op lists before each run unless <1 week old).
  Do NOT use for: general code review; explaining a model's architecture/dataflow without
  profiling data (use gen-model-architecture-analysis instead, especially when the user
  asks for 架构图/diagrams or 模型架构); or generic "model inference is slow / 显存不够"
  without an actual profiling directory.
  Note: 主流程仅面向昇腾/Ascend profiling。仓库内另带 NVIDIA H20 适配脚本
  （aggregate_h20_trace.py / generate_report_h20.py / generate_compare_report.py），
  仅当用户显式提供 H20 torch-profiler/nsys chrome-trace 并要求做跨平台（Ascend vs H20）
  对比时使用，详见「H20/NVIDIA 对比变体」一节；普通 CUDA 日志分析不属于本 skill。
compatibility:
  python: ">=3.10"  # scripts/aggregate_profiling.py, scripts/generate_report.py, scripts/aggregate_h20_trace.py, scripts/generate_report_h20.py, scripts/generate_compare_report.py (stdlib + sqlite3 only)
  node: ">=18"      # scripts/validate_report.js
metadata:
  version: "1.2"
  distilled-from: "Qwen-Image DiT Ascend e2e profiling analysis (CFG x2 + Ulysses SP x2, rank0, CANN 9.0.0)"
---

# Diffusion-Profiling-Analysis

将一个昇腾（Ascend / CANN / torch_npu）**profiling 目录**转换为一份中文、自包含、
单文件 HTML 的性能分析及优化建议报告。报告聚焦**扩散/DiT 类生成模型**的推理 Profiling
（VAE encode → DiT 去噪 → VAE decode），以**单 block 统计**为分析单位，用均值±方差
体现差异，并给出 MFU/MBU/计算强度、算子 Bound、融合算子建议、通信数据量/带宽/波动
（快慢卡）、VAE 与 Host 分析，以及分节优化建议。

产出文件固定命名 `{模型名}_Performance_Analysis.html`，章节结构固定为 0–7。

动手前先读：
- `references/data-sources.md` —— 每个数据源长什么样、怎么解析、单位换算。
- `references/metrics-and-methods.md` —— MFU/MBU/AI、Bound 判定、通信波动、融合收益模型。
- `references/report-structure.md` —— 固定 0–7 章节模板、输出规范与交付校验清单。
- `references/fusion-op-reference.md` —— 已实现融合算子的仓库/接口引用
  （ops-transformer / op-plugin / MindIE-SD）。

## When to use

- 用户给你一个昇腾 profiling 目录（含 `ASCEND_PROFILER_OUTPUT/`、`msprof_*.db`、
  `rank0`、`profiling_meta.txt` 等），并想要性能分析、算子耗时、MFU/MBU、kernel 融合建议、
  通信优化、VAE/DiT 划分、快慢卡排查，或"生成 html 报告"。
- 用户提到 profiling 分析且目标是扩散/DiT 类生成模型（图生图、文生图、视频生成）。

**不触发**：一般代码 review、与 profiling 无关的模型架构讲解（用
`gen-model-architecture-analysis`）、非 profiling 输出的目录。

## Workflow

### 1. 输入识别与路径处理

- 定位 profiling 根目录。典型结构：
  `.../profiling/e2e/case0/rank0/<timestamp>_ascend_pt/`，内含 `ASCEND_PROFILER_OUTPUT/`
  、`FRAMEWORK/`、`PROF_000001_.../msprof_*.db`、`profiler_info_0.json`。
  可能被重命名为 `rank0/1` 之类，用 `os.listdir` 探测真实目录名，勿盲信路径常量。
- **中文路径处理（Windows）**：PowerShell → Python 的 stdin 会把中文路径乱码。把路径经
  base64 环境变量传入 Python：
  `$env:PF_ROOT_B64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($root))`，
  Python 内 `root = base64.b64decode(os.environ["PF_ROOT_B64"]).decode("utf-8")`。
  控制台把中文显示成乱码 ≠ 文件损坏；用 Read 工具或 raw bytes 验证真实内容。
- 读取 `profiling_meta.txt`（并行策略/CFG度/SP度/step 数）、`profiler_info_0.json`
  （CANN 版本、配置、峰值说明）。

### 2. 解析数据（用 `scripts/aggregate_profiling.py`）

聚合脚本已封装全部解析逻辑，CLI 用法：
```
python scripts/aggregate_profiling.py <profiling_dir> \
  --peak-fp16 425 --peak-cube 378 --peak-vec 47 --hbm-bw 1400 \
  -o profiling_data.json
```
默认峰值即 950PR（FP16 425T / Cube 378T / Vec 47T），**HBM 带宽默认 1400 GB/s**
（1.4 T/s）——它们是 MFU/MBU 的分母，可在 CLI 覆盖。

聚合脚本完成：
- **Step 相位**：computing / comm(未重叠/重叠/总) / free / wait / preparing。
- **三段划分**：主 stream（trace pid=547206560，tid=54）上两个 >20ms 大 FA 为
  VAE encode/decode 边界，中间为 DiT 区间；据此把算子标 owner=DiT/VAE。
- **DiT block**：DiT 区间内 FA>0.8ms 为 block 边界，得到 block 数与
  compute/comm/free 均值±方差（用 Overlap Analysis pid=547207104 的
  Computing / Communication(Not Overlapped) / Free 事件）。
- **DiT 对账**：DiT 总耗时 = stage间空泡(首 block 前准备, pre_ms) + block 覆盖(covered_ms，
  全部 FA→FA 周期之和) + stage间空泡(收尾, post_ms)，存入 `dit_block.recon`（含 pre/post
  窗口的 computing/comm/free 分解），保证 block 数×周期与概览 DiT 耗时自洽；
  `segments` 同步给出 `stage_gap1_ms/stage_gap2_ms` 及分解。
- **单 block 执行序**：取中间稳定 block，用 SQLite `COMPUTE_TASK_INFO` 全名取
  kernel 名 `_` 分割的**尾部**作算子名（如 MatMulV3/FlashAttentionScore/AdaLayerNormV2），
  输出 op/shape/dtype/类型/bound/AI/亲和性/耗时/占 block %。
- **per-op 统计**：跨 block 聚合各算子 count/mean/std/min/max/占 block 周期 %，
  算子名同上为尾部名，含 AI(flop/byte) 与亲和性。
- **通信**：msprof SQLite `COMMUNICATION_OP` 的 `count × dtype字节` = 真实数据量；
  各规格（size）的 mean/std/min/max/p50/p90/有效带宽/max-min 比；**每类通信只给
  「同规格下的耗时分布」直方图**（`specs[].hist`，横=耗时(ms)分箱、纵=次数，带坐标轴
  刻度），AlltoAll/AllGather/未来其他通信统一此口径——不重复 4.2 表格、不单独出与耗时
  分布强相关的带宽分布图。`TASK.startNs = trace.ts × 1000`。
- **MFU/MBU/AI/亲和性**：按类别（MM/FA/Conv/VEC）与 Top 规格计算。芯片 AI 阈值
  Cube=峰值Cube/HBM、Vec=峰值Vec/HBM（950PR=270/33.6 flop/byte）；算子 AI > 芯片 AI →
  算力亲和，否则带宽亲和。
- **融合组**：按 block 执行序的连续区间对齐（融合组定义用尾部算子名）；save 百分比以
  block 周期为基准。**判定前刷新 `references/fusion-op-reference.md`**（上次写入
  <1 周可跳过）；严格全匹配，双口径短期/长期收益。

细节与单位换算见 `references/data-sources.md`。

### 3. 计算指标（见 `references/metrics-and-methods.md`）

- **MFU** = FLOPs / (峰值TFLOPS×1e12×秒)。FLOPs：MM=2·M·N·K（N 取第二个输入的
  第 0 维）、FA=4·S²·H·D（注意 FA 输入可能是 [B,S,H,D]）、Conv=2·sp·Cin·Cout·K³、
  VEC≈2·numel。**按实例算再×count**。
- **MBU** = 数据字节 / (HBM带宽×秒)。字节=Σ输入+输出 shape×dtype 字节，×count。
- **AI(计算强度)** = FLOPs/字节。
- **Bound 判定**：AI_CORE/MIX_AIC 看 `aic_mac_ratio≥0.6`→算力受限，
  `max(aic_mte1..3)≥0.6`→带宽受限；AI_VECTOR_CORE 看 `aiv_vec_ratio≥0.5`→算力受限，
  `max(aiv_mte2,3)≥0.6`→带宽受限；否则均衡/标量受限。
- **通信波动**：同规格耗时 max/min 比 ≥3 → 高波动（快慢卡迹象）；配 per-op 带宽
  分布与直方图。
- **融合收益**：带宽受限元素算子融合 `T_saved≈2×中间张量字节/HBM带宽`；每组合并
  消除启动与中间张量 HBM 读写；**百分比以 block 周期为基准**；融合前后统一用
  span 口径（before = span，after = span−total_save_short，保证 gap=total_save_short）。
- **融合判定（严格全匹配）**：只有单个已实现算子能覆盖整组算子序列才标「已实现」，
  其余一律「未实现」。判定前**必须刷新 `references/fusion-op-reference.md`**
  （距上次写入 <1 周可跳过）；引用以 op-plugin(26.1.0) / ops-transformer(950) /
  MindIE-SD 官方清单为准，MindIE-SD compile 的 fusion_patterns 仅 5 类
  （rms_norm/rope/adalayernorm/fast_gelu/mul_add），不当作通用兜底。
- **双口径收益**：`total_save_short_ms`=仅已实现组；`total_save_long_ms`=全部组（含
  未实现潜在收益）；第 7 章给出短期（现有算子落地）与长期（含潜在+空泡+VAE）优化结果
  与各自加速评估。

### 4. 生成报告（用 `scripts/generate_report.py`）

```
python scripts/generate_report.py profiling_data.json -o "{模型名}_Performance_Analysis.html"
```

固定章节（详见 `references/report-structure.md`）：
- **0 概览与配置**：环境、并行策略、Step 相位条、**五段分段**(VAE encode | stage间空泡 |
  DiT block 主体 | stage间空泡 | VAE decode)、step/block 数、单 block 耗时±方差、
  VAE encode/decode、内容规格（图像分辨率、序列长度、latent、hidden）。
  含 DiT 对账（stage间空泡 = 前置/收尾过渡窗口，带 Free/Comm/Computing 分解）。
- **1 DiT 核心结构（单 block）**：1.1 compute/comm/free 表格(均值±方差+占比)；
  1.2 算子耗时统计(均值±方差+占 block %)；1.3 执行序(shape/dtype/类型/bound/耗时/占比)。
- **2 算子分析（DiT block 内）**：2.1 单 block 类别耗时占比；2.2 MFU/MBU/AI；
  2.3 Top 算子（**仅 DiT 主导**，VAE 移第 5 章）。
- **3 融合算子分析（DiT block 内）**：3.1 执行序与利用率；3.2 融合组(严格全匹配判定、
  双口径短期/长期 KPI、save 以 block 为基准、前后 span 口径一致)；3.3 Top shape 规格。
- **4 通信分析**：4.1 规格统计；4.2 各规格耗时分布(mean±std/分位/min/max/max-min/带宽)；
  4.3 不可掩盖通信与波动（**每类通信同规格耗时分布直方图**，带坐标轴刻度值）；4.4 快慢卡判定。
- **5 VAE 与 Host 分析**：5.1 VAE 算子表；5.2 VAE Conv shape；5.3 VAE 并行性分析；
  5.4 Host API/CPU栈/H2D 同步。
- **6 内存分析**：PTA/APP 峰值 + 时间线。
- **7 瓶颈结论与优化建议**：7.1 DiT 融合算子建议（严格全匹配）、7.2 通信优化建议、
  7.3 VAE 优化建议、**短期/长期优化结果与加速评估**（短期=已实现算子；长期=含未实现
  潜在收益 + stage间空泡回收 + VAE 优化，均给理论加速估算）。

报告为自包含单文件 HTML（内联 CSS + JS 生成 SVG 图表），中文标题，无外部依赖。

### 5. 校验（用 `scripts/validate_report.js`）

```
node scripts/validate_report.js <report.html>
```
校验：内嵌 `<script>` 的 JS 语法 + mock-DOM 执行（无浏览器也能跑）、HTML 标签平衡、
章节锚点连续、内嵌 DATA JSON 可解析、关键 div 存在。改完必跑。

### 6. H20 / NVIDIA 对比变体（跨平台对比专用）

仓库 `scripts/` 附带 NVIDIA H20 适配版（非昇腾主流程，仅显式跨平台对比时用）：
- **`scripts/aggregate_h20_trace.py`**：NVIDIA H20 torch-profiler/nsys chrome-trace
  聚合。CLI：
  ```
  python scripts/aggregate_h20_trace.py <chrome_trace.json> \
      [--peak 148] [--hbm-bw 4000] [-o profiling_data_h20.json]
  ```
  默认峰值 H20 BF16 dense 148T / HBM 4.0 TB/s（CLI 可覆盖，芯片 AI 阈值 = 148/4000
  = 37 flop/byte）。DiT block 边界 = 主 stream(tid=7) `FlashAttnFwdSm90`(dur>800us)；
  VAE 边界 = 两个 `fmha_cutlassF_f32`(dur>20000us) 大 FA；computing/comm/free 从
  kernel 与 NCCL kernel 判定；MFU/MBU/AI 的 FLOPs/字节来自 cpu_op(aten) shape；
  **通信数据量按模型规格估算（非实测），报告标注「估算」**。
- **`scripts/generate_report_h20.py`**：读 H20 聚合 JSON → 同 0–7 章节自包含 HTML
  （`{模型名}_Performance_Analysis.html`），口径与 `generate_report.py` 一致。
- **`scripts/generate_compare_report.py`**：双平台 block 内算子对比（Ascend vs H20）：
  ```
  python scripts/generate_compare_report.py <ascend.json> <h20.json> \
      [-o Qwen-Image_BlockPerf_Comparison.html] [--name Qwen-Image]
  ```
  输出 `{模型名}_BlockPerf_Comparison.html`，聚焦单 block 算子/类别/执行序对比；
  **口径差异**：两平台峰值/并行/序列长度不同，绝对值不可直接比，对比以「占 block
  周期 %」与「单算子归一化耗时」为主；H20 报告 AI/亲和性为类别代表值或缺失
  （NVIDIA trace 无 per-kernel shape），Ascend 为 per-op 实测，报告中注明。

## 常见陷阱（历次生成的教训）

- **中文路径通过 stdin 会乱码**：一律走 base64 环境变量传给 Python；不要直接
  `$s | python -` 传含中文的路径字符串。
- **控制台乱码 ≠ 文件损坏**：PowerShell 输出中文会显示乱码，但文件字节正确
  （UTF-8）。用 Read 工具或 `open(p,'rb')` 验证，不要据此重写。
- **tile 单位换算**：`TASK.startNs = trace_view.ts × 1000`；`COMMUNICATION_OP`
  的 `count` 是元素数，数据量 = count × dtype 字节。
- **Addmm 的 N 是第二个输入的第 0 维**（B 为 (N,K) 布局）；FA 若输入是
  `[B,S,H,D]` 则 S、H、D 取倒数第 3、2、1 维。FLOPs 务必 ×实例数。
- **算子名一律用 kernel 名 `_` 分割的尾部**（MatMulV3/FlashAttentionScore/Swish/
  ConcatD/SelectV2/Equal…），不要显示归一化的 Addmm/FA/RoPE/AdaNorm 短名；尾部名从
  SQLite `COMPUTE_TASK_INFO` 全名取（trace 名截断到 60 字符不可靠）。
- **block 数 × 周期 ≠ DiT 总耗时是正常的**：DiT 区间含首 block 前准备（条件融合/
  embedding 前置，常数百 ms）与收尾；报告 0 章必须给出 DiT 对账（recon 的
  pre/covered/post 分解），不要直接断言两者应相等。
- **AI/亲和性**：AI=FLOPs/字节；芯片 AI 阈值 Cube=峰值Cube/HBM、Vec=峰值Vec/HBM；
  算子 AI > 芯片 AI → 算力亲和，否则带宽亲和；报告 1.2/1.3/2.3/3.3/5.1 均带该列。
- **Python f-string 里写 JS**：`{`/`}` 要写成 `{{`/`}}`；JS 对象简写不能是表达式
  （`{x, y+...}` 非法，要 `y: y+...`）；模板串 `` `...${x}...` `` 在 f-string 里
  要写成 `` `...${{x}}...` ``。
- **mock DOM 校验 JS**：`appendChild` 要返回子元素（`.textContent=` 链式依赖）；
  mock 元素要有 `style` 对象（`cap.style.cssText=` 会用到）。
- **融合前后口径必须一致**：都基于 block 周期 span；否则 before/after 的 gap 与
  total_save 对不上（曾出现 8.352→5.22 但 save 仅 0.48 的矛盾）。
- **算子归属**：Top 算子表只放 DiT 主导（owner=DiT），VAE 算子（Conv/Resize/Pad/
  LpNorm/RealDiv 及 DiT 占比小的 Mul/Add/Swish）移入第 5 章。
- **融合组定义要匹配实际执行序**：`InplaceCopy_*` 展开为其真实内层算子（Cast/Transpose/
  BroadcastTo），归一化名改为尾部名后融合组定义需同步更新（如
  RmsNorm+Cast+RotaryPositionEmbedding、ConcatD+Transpose+FlashAttentionScore），
  否则匹配不上、组数会变少。
- **融合判定是严格全匹配**：只有单个已实现算子覆盖整组才算「已实现」，其余一律
  「未实现」，不虚标"部分已实现"。**动手前必须刷新 `fusion-op-reference.md`**
  （上次写入 <1 周可跳过）；compile 不兜底（MindIE-SD 仅 5 类 pattern）。
- **双口径收益**：短期=仅已实现组（total_save_short_ms），长期=全部组含未实现潜在
  收益（total_save_long_ms）；validate 的 fusion gap 检查基于
  `block_before − block_after = total_save_ms(=short)`，保持口径一致。
- **stage间空泡**：0 章为五段分段（VAE encode | stage间空泡 | DiT block 主体 |
  stage间空泡 | VAE decode），`segments` 含 `stage_gap1_ms/stage_gap2_ms` 及其
  Free/Comm/Computing 分解；对账说明用该术语。
- **通信图表只给同规格耗时分布**：4.3 每类通信（AlltoAll/AllGather/未来其他）只画
  `specs[].hist` 直方图（横=耗时ms分箱、纵=次数，带坐标轴刻度值），不重复 4.2 表格、
  不单独出与耗时分布强相关的带宽分布图（曾用 A2A 带宽分布 + AllGather 各规格误差棒图，
  冗余且 A2A 带宽与耗时相关）。
- **写中文文件用 Write/Edit 工具**：不要用 PowerShell `Set-Content`（会按 ANSI 误读
  UTF-8 并把中文写坏）。
- **skill 版本漂移**：动手编辑前重新 Read 磁盘上的当前 SKILL.md/references，不要依赖
  会话开始时加载的旧内容。

## Report structure (fixed)

ALWAYS use this exact top-level structure (details in `references/report-structure.md`):

```
0. 概览与配置
1. DiT 核心结构（单 Block 分析）
2. 算子分析（DiT Block 内 · MFU/MBU/计算强度）
3. 融合算子分析（DiT Block 内）
4. 通信分析（规格/波动/快慢卡）
5. VAE 与 Host 分析
6. 内存分析
7. 瓶颈结论与优化建议（DiT/通信/VAE）
```

不要改章节顺序或合并章节。

## Example (distilled from the Qwen-Image analysis)

Qwen-Image DiT 图生图，4 卡（CFG×2 + Ulysses SP×2），rank0，CANN 9.0.0：
- 内容规格：图像 1024×1024×3；DiT 主序列 S=8414（FA 1×8414×12×128）、hidden=3072；
  VAE latent 128×128。
- **五段分段**：VAE encode 218.7ms | stage间空泡(VAE→DiT) 576.1ms | DiT(block 主体) 994.4ms |
  stage间空泡(DiT→VAE) 9.6ms | VAE decode 239.2ms。**DiT 对账**：DiT 区间 1580.1ms =
  stage间空泡 576.1ms（Free 331.3 / 通信 193.6 / Computing 101.4）+ 119 个 FA→FA 周期
  994.4ms + stage间空泡 9.6ms。
- 单 block：span 8.356±0.823ms；computing 5.70±0.11ms、comm 未重叠 2.64±0.68ms；
  执行序含 MatMulV3(线性层)/FlashAttentionScore/RotaryPositionEmbedding/AdaLayerNormV2/
  RmsNorm/Gelu/Swish/Addcmul/ConcatD/SelectV2/Equal/Cast/Transpose。
- 指标：MM MFU 76%、FA 77.7%、VEC MFU 1%/MBU 26%（带宽受限）；大 MM 算力受限
  (MFU 91-96%、MBU 6-8%)。AI/亲和性：大 MatMul AI≈1100-1540、FA≈4080 → 算力亲和
  (>Cube 270)；VEC AI≈0.2-1.0 → 带宽亲和(<Vec 33.6)。
- 通信：AllGather 244次/27.5GB/33.1GB/s、AlltoAll 480次/6.2GB/19.9GB/s；
  AlltoAll max/min=6.0（高波动，快慢卡迹象）。
- 融合（严格全匹配）：仅 FFN(GELU)/FFN(SiLU) 两组（MatMulV3+Gelu+MatMulV3 /
  MatMulV3+Swish+MatMulV3）为「已实现」，用 op-plugin `npu_ffn`；其余 5 组（mask链/
  调制/注意力前置/归一化+RoPE/注意力重排+FA）「未实现」。**双口径**：短期（已实现）
  save 0.16ms/block → 8.356→8.20ms ×1.02；长期（含未实现潜在）save 0.72ms/block →
  8.356→7.64ms ×1.09。通信侧 `all_gather_matmul`/`allto_all_matmul` 已实现（第 7.2 章）。
- Host：with_stack=0（无 CPU 栈开销）；`aten::copy_`(422ms)+`item`(103ms) 为
  H2D/D2H 同步源。

以这个为模板，保持 shape/dtype 精度、指标口径、章节布局和优化建议的深度；融合判定必须
严格全匹配，并给出短期/长期双口径加速评估。

## References (bundled)

Read only as needed：

- `references/data-sources.md` —— 各数据源 schema、解析方法、单位换算、子代理兜底。
- `references/metrics-and-methods.md` —— MFU/MBU/AI/Bound/通信波动/融合收益的公式与判定。
- `references/report-structure.md` —— 固定 0–7 模板、输出规范、交付校验清单。
- `references/fusion-op-reference.md` —— 已实现融合算子仓库/接口引用
  （ops-transformer / op-plugin / MindIE-SD）与覆盖判定方法。
- `scripts/aggregate_profiling.py` —— 数据聚合（CLI 参数化，含 950PR 默认峰值与
  HBM 1400 GB/s 默认带宽）。
- `scripts/generate_report.py` —— HTML 生成（读聚合 JSON → 自包含 HTML）。
- `scripts/validate_report.js` —— Node 校验（JS 语法 + mock-DOM 执行 + HTML 结构）。
- `scripts/aggregate_h20_trace.py` —— NVIDIA H20 chrome-trace 聚合（跨平台对比变体）。
- `scripts/generate_report_h20.py` —— H20 报告生成（跨平台对比变体）。
- `scripts/generate_compare_report.py` —— Ascend vs H20 双平台 block 对比报告。
- `evals/evals.json` —— 测试提示词（含 expected_output）。
- `evals/trigger-evals.json` —— description 触发判定集（should/should-not）。
