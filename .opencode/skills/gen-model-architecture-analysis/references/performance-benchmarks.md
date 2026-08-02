# Performance & Acceleration Data

Use this reference when writing the **4. 性能与加速数据** section (placed right
before 参考文献). It presents: (1) real-world performance data from official /
community sources, (2) the measured effect of acceleration techniques.

## Rule 1: Always cite and label

Every number must carry its source (official README / model card / paper, or a
trusted community benchmark) and the **configuration** it assumes (resolution,
frames, sampling steps, `--offload_model`, `--t5_cpu`, `--dit_fsdp`,
`--ulysses_size`, FP8, etc.). Numbers without a configuration are not comparable.

## Rule 2: Do NOT include a per-GPU compute-power table

Unless the user explicitly asks, do NOT present a GPU TFLOPS / bandwidth /
relative-compute-ratio table. Report only measured time / memory per configuration.
If a compute/intensity analysis is wanted, it belongs in §3.1 计算量与计算强度
(see `inference-theory.md` §3), not in the performance section.

## Rule 3: Performance data table (official / community)

Template — for each model × card:

| 模型 | 卡 | 分辨率/帧数 | 步数 | 配置 | 总时间 | 峰值显存 | 来源 |
|---|---|---|---|---|---|---|---|
| ... | ... | ... | ... | `--offload_model ...` | s | GB | [n] |

Include multi-GPU rows (e.g. 4/8× FSDP + Ulysses) and note the interconnect used
(NVLink / InfiniBand).

## Rule 4: Acceleration-effect table

Template — technique vs measured effect (report before/after and the ratio):

| 加速手段 | 前 → 后（时间 / 显存） | 加速比 | 适用 | 来源 |
|---|---|---|---|---|
| 逐步 offload | 不可跑 → 单卡可跑 | — | 大模型单卡 | [n] |
| `--t5_cpu` | 降显存 | — | 文本编码器太大 | [n] |
| FSDP + Ulysses | 多卡 | ~1/卡数（通信受限） | 长序列 | [n] |
| 序列并行 | 长序列显存/算力 | ∝S 增长 | 视频/长上下文 | [n] |
| FP8 | 显存减半、带宽减半 | 1.5–2×（社区） | bf16 仅官方 | [n] |
| 步蒸馏 | 少步 | 2–4×（社区） | 社区模型 | [n] |
| 注意力缓存 | 少重复计算 | 1.5–3×（社区） | 推理时缓存 | [n] |

Mark clearly which techniques are **official** (shipped in the repo) vs **community**.

## Workflow for this section

1. Collect official efficiency data (README performance tables / model card /
   paper); if only an image is available and it cannot be read, fall back to the
   verified textual claims and mark the rest as "见官方图表".
2. Fill the two tables above (performance data, acceleration effect), each row with
   a source and configuration.
3. Add a short analysis: memory-bound vs compute-bound phases, and what the official
   measurements imply for consumer vs datacenter GPUs.
