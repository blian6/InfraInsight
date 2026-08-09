# Data Sources（数据源与解析方法）

本文档说明昇腾 profiling 目录里每个数据源的结构、解析要点和单位换算。读 `SKILL.md`
工作流第 2 步时按需加载。解析逻辑已封装在 `scripts/aggregate_profiling.py`，这里的
要点用于核对脚本输出、处理新变体、或在脚本缺失时手工兜底。

## 目录布局

```
<profiling_dir>/
├── ASCEND_PROFILER_OUTPUT/          # 分析后的 CSV/JSON（主要数据源）
│   ├── op_statistic.csv             # 按算子类型聚合的设备耗时
│   ├── kernel_details.csv           # 每个 kernel 的耗时/利用率/pipe 指标
│   ├── operator_details.csv         # 框架层算子（含 host/device self）
│   ├── api_statistic.csv            # host ACL 调用统计
│   ├── memory_record.csv            # 内存分配/保留/活跃
│   ├── step_trace_time.csv          # step 级相位（computing/comm/free）
│   ├── communication.json           # 通信统计（数据简化时常为空值）
│   └── trace_view.json              # Chrome trace 格式（设备+host 事件，可能数百 MB）
├── FRAMEWORK/                       # torch 侧二进制（op_range/op_mark/memory_usage）
├── PROF_000001_.../msprof_*.db      # SQLite：通信/算子/task 详情（最可靠的数据量来源）
├── profiler_info_0.json             # 配置（CANN 版本、采样、with_stack 等）
└── profiler_metadata.json
```

父目录常有 `profiling_meta.txt`：并行策略（CFG 度 / Ulysses SP 度 / Ring SP 度）、
step 数、warmup、设备说明、采样配置。

## 中文路径（Windows）

PowerShell → Python 的 stdin 会把中文路径按 ANSI 编码破坏。一律走环境变量 + base64：

```powershell
$root = "D:\性能分析\...\rank0\1"
$env:PF_ROOT_B64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($root))
```

```python
import os, base64
root = base64.b64decode(os.environ["PF_ROOT_B64"]).decode("utf-8")
```

不要 `$s | python -` 传含中文的路径字符串。另外目录名可能与预期不同（曾被重命名为
`rank0/1`），先用 `os.listdir` 探测。

## op_statistic.csv

列：`Device_id, OP Type, Core Type, Count, Total Time(us), Min/ Avg/ Max Time(us), Ratio(%)`

- 这是"算子类型 → 设备总耗时"的最直接来源（Top 算子表用）。
- `OP Type` 与 `kernel_details` 的 kernel 名（`aclnnXxx_...`）不一一对应，需映射：
  `MatMulV3→MM`、`FlashAttentionScore→FA`、`Conv3DV2/Conv2DV2→Conv`、其余向量算子→VEC。
- 一个算子可能出现在两个 Core Type（如 MatMulV3 在 AI_CORE 与 MIX_AIC），保留两行。

## kernel_details.csv（核心表）

列：`Step Id, Device_id, ..., Name, Type, OP State, Accelerator Core, Start Time(us),
Duration(us), Wait Time(us), Block Num, Mix Block Num, HF32 Eligible, Input Shapes,
Input Data Types, Input Formats, Output Shapes, Output Data Types, Output Formats,
Context ID, aicore_time(us), aic_total_cycles, aic_mac_time(us), aic_mac_ratio,
aic_scalar_time(us), aic_scalar_ratio, aic_mte1_time(us), aic_mte1_ratio,
aic_mte2_time(us), aic_mte2_ratio, aic_mte3_time(us), aic_mte3_ratio,
aic_fixpipe_time(us), aic_fixpipe_ratio, aic_icache_miss_rate, aiv_time(us),
aiv_total_cycles, aiv_vec_time(us), aiv_vec_ratio, aiv_scalar_time(us),
aiv_scalar_ratio, aiv_mte2_time(us), aiv_mte2_ratio, aiv_mte3_time(us),
aiv_mte3_ratio, aiv_icache_miss_rate, cube_utilization(%)`

用途：
- 分类（FA/MM/VEC/Conv/Comm/Other）：按 `Accelerator Core` + `Name` 前缀。
- **Bound 判定**：AI_CORE/MIX_AIC 看 `aic_mac_ratio` 与 `max(aic_mte1..3)`；
  AI_VECTOR_CORE 看 `aiv_vec_ratio` 与 `max(aiv_mte2,3)`（见 metrics-and-methods.md）。
- **FLOPs/字节**：从 `Input Shapes` / `Output Shapes` / `Input Data Types` 解析。
- `Duration(us)` 是设备耗时；`Start Time(us)` 用于与 trace 对齐。

注意：kernel 名可能被截断/带 `aclnnXxx_Kernel_Op` 结构，分类时用 `Name.split("_")[0]`
取基础名再匹配。

## trace_view.json（Chrome trace）

JSON 数组，每元素：`{ph, name, pid, tid, ts, dur, cat, args}`。`ts` 单位是纳秒级
（数值 ≈ 1.78e15），`dur` 微秒。

关键 pid：
- **pid=547206560「Ascend Hardware」**：设备侧 kernel 事件；`tid` 即 stream 号。
  主 stream 通常 `tid=54`。device kernel 的时间边界（VAE/DiT 划分、block 划分）都在这里。
- **pid=547207104「Overlap Analysis」**：`Computing` / `Communication(Not Overlapped)`
  / `Communication` / `Free` 相位事件。单 block 内 compute/comm/free 分解的数据源。
- **pid=547206624「Communication」**：`hcom_allGather` / `hcom_alltoall` 通信事件。
- **pid=547206399「CANN」**：host 侧 acl 调用（`AscendCL@aclrt...`、`Node@launch`）。
- **pid=534381**：Python 进程（`aten::xxx` cpu_op、`c10d::alltoall_base_`）。

**三段划分**：主 stream 上两个 `dur>20000`（20ms）的 `FlashAttentionScore` kernel 是
VAE 编码/解码注意力——第一个之前 = VAE encode，第一个结束到第二个开始 = DiT 区间，
第二个之后 = VAE decode。

**block 识别**：DiT 区间内主 stream 上 `FlashAttentionScore && dur>800`（0.8ms）作为
block 边界；FA 数量 = block 数。

**单位**：把 device 事件按 `ts` 排序后，`ts` 可直接做时间窗判断；与 SQLite `TASK`
表对齐时 `TASK.startNs = trace.ts × 1000`。

**算子命名（v2）**：报告一律显示 profiling kernel 名 `_` 分割的**尾部**（最后一个段），
如 `aclnnAddmm_MatMulV3Common_MatMulV3`→`MatMulV3`、`aclnnFlashAttentionScoreV4_...`→
`FlashAttentionScore`、`aclnnSilu_SiluAiCore_Swish`→`Swish`、`aclnnCat_ConcatD_ConcatD`→`ConcatD`、
`aclnnSWhere_SelectV2AiCore_SelectV2`→`SelectV2`、`aclnnEqScalar_EqualAiCore_Equal`→`Equal`、
`aclnnAdaLayerNormV2_...`→`AdaLayerNormV2`、`aclnnRotaryPositionEmbeddingV2_...`→
`RotaryPositionEmbedding`。trace 里的名字被截断到 60 字符（尾部不可靠），因此
**per-op 统计与单 block 执行序一律从 SQLite `COMPUTE_TASK_INFO` 全名取尾部**，
不要从 trace_view 截断名取。`InplaceCopy_*` 展开为其真实内层算子（Cast/Transpose/BroadcastTo/
ViewCopy），融合组定义需按实际出现的尾部序列对齐。

**DiT 对账与 stage间空泡（block 覆盖）**：DiT 区间 ≠ block 周期×block 数。首个 block 前常有
条件融合/embedding 前置（实测 576ms 量级，其中 Free 空泡大），末 block 后也有收尾。
聚合脚本产出 `dit_block.recon = {covered_ms, pre_ms, post_ms, pre_computing_ms,
pre_comm_not_overlap_ms, pre_comm_total_ms, pre_free_ms, post_computing_ms,
post_comm_not_overlap_ms, post_comm_total_ms, post_free_ms}`，保证 `pre+covered+post≈dit_ms`。
`segments` 同步给出五段分段字段：`stage_gap1_ms`(VAE→DiT 前置)、`stage_gap2_ms`(DiT→VAE
收尾)、`dit_block_ms`(covered)，以及各自的 `stage_gap*_free_ms / _comm_ms /
_comm_notov_ms / _computing_ms` 分解，供 0 章五段条与对账说明使用。

## msprof_*.db（SQLite，最可靠的数据量来源）

表：`COMMUNICATION_OP`（每项 count）、`COMMUNICATION_TASK_INFO`（含 size/bandwidth）、
`COMPUTE_TASK_INFO`（inputShapes/inputDataTypes/outputShapes/outputDataTypes，值是
`STRING_IDS` 的 id）、`TASK`（startNs/endNs/streamId/globalTaskId）、`STRING_IDS`
（id→字符串）、`HBM`/`QOS`/`LLC`/`NPU_MEM`（带宽/缓存/内存硬件计数）。

- **通信数据量**：`COMMUNICATION_OP.count` 是元素数，数据量 = count × dtype 字节
  （`dataType` 枚举：BFP16/FP16=2、FP32/INT32=4、INT64=8…）。`communication.json`
  在 `data_simplification=True` 时 Transit Size 全是 0，必须用 SQLite 算真实数据量。
- **算子 shape/dtype**：`COMPUTE_TASK_INFO` 的列值多为 `STRING_IDS` id，需 join 解出
  字符串；`inputShapes` 形如 `"1,8414,12,128;1,8414,12,128;..."`（`;` 分隔多个输入）。
- **per-op 执行序 shape 注入**：`TASK`(ts) JOIN `COMPUTE_TASK_INFO`(shape) 按
  globalTaskId 关联，取某 block 时间窗（`bA*1000 <= TASK.startNs < bB*1000`）内的
  每个算子规格。
- **通信带宽**：`COMMUNICATION_TASK_INFO.bandwidth`（B/s）或自己算
  数据量/耗时。

`COMMUNICATION_OP` 的 `startNs/endNs` 单位与 `TASK.startNs` 一致（ns）。

## FRAMEWORK/*.op_range / op_mark / memory_usage（二进制）

含可读 ASCII 子串（`aten::xxx`、`aclnnXxx`、shape 串）。用正则抓取可读串做框架层
调用链分析（如 `aten::copy_`/`aten::_local_scalar_dense`=item 同步、`Event::synchronize`）。
二进制为 protobuf 风格，不必完整解析；抓串 + Counter 足够定位 host 同步热点。

## api_statistic.csv（host ACL）

列：`Device_id, Level, API Name, Time(us), Count, Avg(us), Min(us), Max(us), Variance`。
用于 Host 分析：`aclrtSynchronizeStream`/`SynchronizeEvent`（同步开销）、
`aclrtLaunchKernelWithHostArgs`（启动）、`aclrtMemcpy`（拷贝）、
`aclrtStreamGetId`/`aclrtQueryEventStatus`（高频低耗时调用次数异常）。

## memory_record.csv

列：`Component, Timestamp(us), Total Allocated(MB), Total Reserved(MB), Total Active(MB),
Stream Ptr, Device Type`。`Component` 为 `PTA`（torch 侧）/`APP`。峰值分配/保留 +
200ms 分桶时间线。

## profiler_info_0.json

`config.common_config`（with_stack/with_flops/record_shapes/schedule）、
`experimental_config`（_profiler_level/_aic_metrics）、`cann_version`/`torch_npu_version`。
**with_stack=False** 表示未采集 CPU 调用栈（报告中要说明"无栈开销，建议保持关闭"）。

## 子代理兜底

- 大目录/大 trace（trace_view.json 可达数百 MB）可让 explore 子代理并行梳理，但
  关键数据（时间边界、block 划分、通信量）务必用脚本直接核验，不要盲信子代理输出。
- 子代理空返回 → 立即回退直接 Read/Grep/脚本，并注明来源（文件:行号）。
