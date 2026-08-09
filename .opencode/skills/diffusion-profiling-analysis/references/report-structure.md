# Report Structure（报告章节模板与输出规范）

本文档是 `diffusion-profiling-analysis` 技能产出的 HTML 报告模板。报告为**中文、
自包含单文件**，标题与 `<h1>` 需包含模型/场景、并行配置与核心规格。

## 输出规范

- **文件名**：`{模型名}_Performance_Analysis.html`（如 `Qwen-Image_Performance_Analysis.html`）。
- **单文件自包含**：`<meta charset="UTF-8">`、内联 CSS、JS 动态生成 SVG 图表；无外部
  CDN/依赖（离线可开）。
- **标题 / 目录**：`<title>` 与 `<h1>` 用中文（`{模型名}-性能分析及优化建议`）；页面需有
  目录（ToC）锚点 `#s0…#s7`。
- **图表**：用内联 JS 画 SVG（柱状/直方图带横纵坐标标签），数据以 `<script>const DATA=...`
  内嵌 JSON。
- 报告结尾注明：数据来源（ASCEND_PROFILER_OUTPUT + msprof SQLite）、峰值参数
  （FP16/Cube/Vec/HBM）、"收益为理论估算"。

## 固定章节（0–7）

不要改顺序或合并章节。

### 0. 概览与配置
- KPI 卡片：Step 总时长（profiled 1 step）、**DiT Block 数**、**单 block 耗时均值±方差**、
  VAE encode/decode 耗时、Computing/通信未重叠/Free、PTA 峰值分配。
- 配置表：CANN/torch_npu 版本、rank/卡数、并行策略（CFG×N + Ulysses SP×N）、场景、
  推理配置（step 数、warmup）、采样（Level / e2e / data_simplification）、设备、
  峰值算力、HBM 带宽、**生成内容规格**（图像分辨率、DiT 序列长度、VAE latent、hidden）。
- Step 相位构成（横向堆叠条 + 表）：Computing/Comm(未重叠)/Comm(重叠)/Free/Wait/Preparing。
- 整 Step 分段：**五段条 + 表**：`VAE encode | stage间空泡(VAE→DiT) | DiT(block 主体) |
  stage间空泡(DiT→VAE) | VAE decode`。stage间空泡行给出 Free/Comm(未重叠)/Computing 分解。
- **DiT 对账与 stage间空泡**：DiT 区间 = stage间空泡(VAE→DiT)(pre_ms，含 Free 空泡
  pre_free_ms) + DiT block 主体(covered_ms，FA→FA 周期和) + stage间空泡(DiT→VAE)(post_ms)；
  注明 block 周期×block 数仅覆盖循环主体（用 `dit_block.recon` 与 `segments.stage_gap*`）。
- 注明分段方法（两个 >20ms 大 FA 为界）与 block 识别方法（FA>0.8ms 边界）。

### 1. DiT 核心结构（单 Block 分析）
- Block KPI：block 数、span 均值±std、computing/comm 未重叠/comm 总/free 均值±std。
- **1.1** Block 内 compute/comm/free 分解 **表格**：阶段/均值/标准差/占 block 周期 %。
  附**计算强度(AI)与亲和性说明**：芯片 AI 阈值 Cube=峰值Cube/HBM、Vec=峰值Vec/HBM
  （950PR：Cube 270 / Vec 33.6 flop/byte）；算子 AI > 芯片 AI → 算力亲和，否则带宽亲和。
- **1.2** 单 block 算子耗时统计（跨 block 聚合）：算子(**kernel 名 `_` 分割的尾部**，如
  MatMulV3/FlashAttentionScore/AdaLayerNormV2/RotaryPositionEmbedding)/次数/均值/标准差/
  min/max/单 block 次数/**AI(flop/byte)**/**亲和性**/占 block 周期 %。
- **1.3** 单 block 算子执行序（中间稳定 block）：#/算子(尾部名)/输入 Shape/dtype/**类型**/
  **核心 Bound**/**AI(flop/byte)**/**亲和性**/耗时(ms)/占 block 周期 %。

### 2. 算子分析（DiT Block 内 · MFU/MBU/计算强度）
- **2.1** DiT Block 内类别耗时与占比（以单 block 平均为基准：MM=Σ(MatMul 均值×次数)、
  FA、VEC；占比=类别耗时/block 周期）。注明**不含 VAE**（VAE 见第 5 章）。
- **2.2** DiT 类别 MFU/MBU/AI（DiT 区间聚合，与单 block 同构）。
- **2.3** Top 算子（**仅 DiT 主导**，owner=DiT；含 **AI(flop/byte)** 与 **亲和性**；VAE 算子
  如 Conv/Resize/Pad/LpNorm/RealDiv/及 DiT 占比小的 Mul/Add/Swish 移第 5 章）。

### 3. 融合算子分析（DiT Block 内）
- **3.1** Block 内算子执行序与各计算单元利用率 / Bound 判定规则说明。
- **3.2** 融合组与收益评估：**严格按执行序连续区间**对齐（融合组定义用 kernel 尾部算子名）；
  **严格全匹配判定**：只有单个已实现算子覆盖整组才算「已实现」，其余一律「未实现」。
  **双口径 KPI**：短期 = 仅已实现组（`total_save_short_ms` / `block_after_short_ms` /
  `block_speedup_short`）；长期 = 全部组含未实现潜在收益（`total_save_long_ms` /
  `block_after_long_ms` / `block_speedup_long`）。每行给出组内耗时/组内 vec(带宽受限)/
  预估节省(以 block 周期为基准的 %)/已实现算子引用/覆盖判定/收益口径(计入短期/仅计入长期)。
  **融合前后统一 span 口径**（before=span, after=span−total_save_short, gap=total_save_short）。
- **3.3** Top 算子 Shape 规格分布（DiT Block 内）：类别/输入 Shape/次数/总耗时/均值/
  MFU/MBU/**AI(flop/byte)**/**亲和性**/最大利用率单元。

### 4. 通信分析（规格/波动/快慢卡）
- **4.1** 通信规格统计：类型/次数/总数据量/总耗时/有效带宽/**耗时 max/min 比**/波动判定。
- **4.2** 各通信规格耗时分布：规格/次数/均值±std/p50/min/max/max-min 比/有效带宽。
- **4.3** 不可掩盖通信与波动：**每类通信（AlltoAll / AllGather / 未来其他）只给出
  「同规格下的耗时分布」直方图**（横=耗时(ms)分箱、纵=次数，**带坐标轴刻度值**；
  按 `specs[].hist` 每规格一张）。**不重复 4.2 表格、不单独出与耗时分布强相关的带宽
  分布图**（有效带宽列已在 4.2 表中）。
- **4.4** 快慢卡判定：max/min≥3 高波动；注明单 rank 数据建议多 rank 交叉验证。

### 5. VAE 与 Host 分析
- **5.1** VAE 算子分析（VAE encode+decode 区间）：算子(尾部名)/次数/总耗时/均值±std/
  **AI(flop/byte)**/**亲和性**/占 VAE 耗时 %。
- **5.2** VAE Conv shape 规格：输入 Shape/次数/总耗时/MFU/MBU/MAC%/MTE%。
- **5.3** VAE 并行性分析：VAE 单卡串行、未参与 Ulysses/CFG 并行；流水重叠空间。
- **5.4** Host API 与同步分析：Free/空泡成因、CPU 调用栈评估（with_stack=0→无栈开销，
  建议保持关闭）、H2D/D2H 拷贝与同步问题（copy_/item/Event::synchronize/aclrtMemcpy）、
  Top ACL 调用表。

### 6. 内存分析
- PTA/APP 峰值分配/保留 + 200ms 分桶时间线。

### 7. 瓶颈结论与优化建议
- 核心瓶颈（Top 3）：通信主导 / 设备空泡 / 通信波动快慢卡。
- **7.1** DiT 融合算子建议（基于单 block 执行序；**严格全匹配**判定，已实现算子覆盖整组才标
  「已实现」，其余「未实现」需自定义；编译不兜底）。
- **7.2** 通信优化建议（Ulysses AT/AG 融合、FA_Power_Cap 重排、波动治理/EPLB、通信计算重叠）。
- **7.3** VAE 优化建议（Conv3D 带宽受限优化、VAE FA 寻优、dtype、vae_tiled、VAE/DiT 流水）。
- **短期/长期优化结果与加速评估**：短期=现有已实现算子（npu_ffn、AG+MM/AT+MM 通信融合）；
  长期=全部融合组潜在收益 + stage间空泡 Free 回收 + VAE 优化。给出各自理论加速估算
  （block 级与 step 级），注明"收益为理论估算需实测"。

## 交付校验清单

- 文件名 `{模型名}_Performance_Analysis.html`；`<meta charset="UTF-8">`；无 BOM。
- `<title>`/`<h1>` 中文且含规格；ToC 锚点 `#s0…#s7` 连续。
- 章节编号连续、顺序固定；关键表格存在（1.1、1.2、1.3、2.1-2.3、3.2、3.3、4.x、5.x）。
- 每张 SVG 图表有横纵坐标标签。
- **算子名一律用 profiling kernel 名 `_` 分割的尾部**（MatMulV3/FlashAttentionScore/
  AdaLayerNormV2/RotaryPositionEmbedding/Swish/ConcatD/SelectV2/Equal…），不显示归一化的
  Addmm/FA/RoPE/AdaNorm/Silu 等短名。
- **AI(flop/byte) 与亲和性**：1.2/1.3/2.3/3.3/5.1 均含 AI 与亲和性列；芯片 AI 阈值
  Cube=峰值Cube/HBM、Vec=峰值Vec/HBM（950PR=270/33.6）；算子 AI > 芯片 AI → 算力亲和，否则带宽亲和。
- **block 数与耗时自洽 + stage间空泡**：第 0 章为五段分段，含 DiT 对账说明
  （DiT = stage间空泡 pre + block 覆盖 covered + stage间空泡 post），1.2/1.3 基于尾部算子名聚合。
- 融合组按执行序连续对齐、用尾部算子名定义、**严格全匹配**判定；save 百分比以 block 周期
  为基准；融合前后 gap=total_save_short；**双口径**（短期/长期）KPI 齐备。
- 第 7 章含短期/长期优化结果与各自加速评估。
- Top 算子表只含 DiT 主导（owner=DiT）。
- 数据字段存在：`segments`(含 `stage_gap1_ms/stage_gap2_ms` 及 Free/Comm/Computing 分解、
  `dit_block_ms`)、`dit_block(span/computing/comm_not_overlap/comm_total/free/order_block/recon)`
  、`op_dit_stats`、`block_cls`、`cls_metric`、`shape_stats`、`fusion`(含 `total_save_short_ms/
  total_save_long_ms/block_after_short_ms/block_after_long_ms/block_speedup_short/
  block_speedup_long/count_short/count_long`、groups 含 `counted_short`)、`comm`(含
  `specs[].hist` 同规格耗时分布)、`api`、
  `mem`、`host_sync`、`vae_ops`、`vae_shape_stats`、`op_stats.owner`、
  `op_stats.ai_flop_byte`、`meta.ai_chip_cube_flop_byte`、`meta.ai_chip_vec_flop_byte`。
- 图表容器 `at_hist`/`ag_hist`/`mem_timeline` 存在；4.3 只含同规格耗时分布直方图（带坐标轴刻度值）。
- 用 `scripts/validate_report.js` 校验 JS 语法 + mock-DOM 执行 + HTML 结构。
- 报告注明数据来源与"收益为理论估算"。
