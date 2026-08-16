---
name: gen-model-architecture-analysis
description: >
  Use when the user asks to analyze the architecture or inference pipeline of a
  generative model (diffusion / DiT / VAE / video / image / speech / text generative
  models) from its source repository, or to produce an architecture analysis report
  with diagrams. Triggers on phrases like "分析模型架构", "推理分析总结", "架构解析",
  "模型数据流", "解析这个模型", "architecture analysis", "model structure breakdown",
  "explain the model architecture", "how does this generative model work". Produces a
  structured report (0. 模型介绍 / 1. 整体架构 / 2. 关键模块（含 RoPE 专项分析，仅当被专门提及时深挖） / 3. 推理优化（含并行通信量 /
  显存估算、计算量与计算强度、算子融合等理论分析） / 4. 性能与加速数据 / 5. 参考文献（以官方技术报告为一级来源）)
  with top-down English Mermaid diagrams: nodes = operator/module names (×N for repeats),
  edges = tensor [shape] only, three-color highlighting (red = DiT block ATTN/FFN/MoE/MLP,
  blue = other key modules, gray = non-key), and per-figure spec tables carrying variables
  + dtype. Output is a single-file HTML named {模型名}_Architecture_Report.html with a table of
  contents and a title stating the model's detail specs and core changes. Use ONLY when
  analyzing a generative/diffusion model codebase and the user wants an
  architecture/inference breakdown report; do NOT use for general code review,
  unrelated repos, or non-report questions about a single function.
compatibility:
  node: ">=18"  # scripts/validate_mermaid.mjs, scripts/check_diagrams.mjs
  mermaid: "CDN (mermaid@11, htmlLabels mode) for diagrams"
  validator-deps: "npm i mermaid jsdom  (see scripts/package.json); resolved from cwd or scripts/"
metadata:
  version: "2.4"
  spec-rev: "diagram-conventions-v5"
  distilled-from: "Wan2.2 inference architecture analysis (Wan-Video/Wan2.2); LTX-2 audio-video analysis (Lightricks/LTX-2); HunyuanImage-3.0 AR+DiT unified-backbone analysis + image-aware 2D-RoPE deep-dive (Tencent-Hunyuan/HunyuanImage-3.0)"
---

# Gen-Model Architecture Analysis

Produce a rigorous, code-verified architecture / inference analysis report for a
generative model given its source repository. The report is written in Chinese,
follows a fixed 0–5 section structure, has a table of contents and a title stating
the model's detail specs and core changes, and is saved as
`{模型名}_Architecture_Report.html`. Every architecture diagram uses English operator/module
nodes (×N for repeats), `name: [dims] (values)` edge labels, three-color
highlighting, and a per-figure spec table carrying variables + dtype.

Read `references/report-structure.md` for the exact section template, and
`references/mermaid-conventions.md` for the diagram rules, before writing any
report. Read `references/data-flow-workflow.md` for how to derive shapes from code,
`references/rope-analysis.md` for the RoPE analysis depth (standard vs deep-dive
when specifically mentioned), `references/inference-theory.md` for the
parallelism-communication, memory-estimation
and compute (FLOPs/intensity) theory, and `references/performance-benchmarks.md` for
how to present performance and acceleration data.

## When to use

- The user gives you a repo (or a path to one) of a diffusion / DiT / VAE / video /
  image / speech generative model and wants an "architecture analysis", "推理分析总结",
  a report with diagrams, or an explanation of how the model works end to end.
- The user wants a break-down of the model into encoders, the generative backbone,
  decoders, and its inference-time optimizations.

Do NOT trigger for: general code review, a single-function question, or a repo that
is not a generative model codebase.

## Workflow

Follow these steps in order. Do not skip verification.

### 1. Repo reconnaissance

- Map the repo: configs, module definitions, pipeline/entry scripts, tests, README.
- Identify the **model family** (how many variants/tasks), the **shared components**
  (e.g. text encoder, VAE, transformer backbone), and the **entry points**
  (`generate.py`, pipelines, CLI).
- Note each variant's config: hidden dim, FFN dim, heads, layers, patch size,
  in/out channels, VAE stride, sampling steps / CFG / shift / MoE boundary.
- **Subagent guidance**: for a large repo, dispatch an `explore` subagent to map
  modules/pipelines in parallel; if it returns empty or partial output, fall back to
  direct `Read`/`Grep` of the source (see 常见陷阱) rather than trusting gaps.

### 2. Code-level data-flow computation

Trace one concrete example (e.g. a 720P 81-frame video for T2V) through the code
and derive the exact tensor shapes and dtypes at every stage:

- Latent space: `(F-1)//t_stride + 1`, `H//s_stride`, `W//s_stride` (from VAE stride).
- Patchify: 3D conv with `patch_size` → `[B, C, F', H'/ph, W'/pw]` → flatten → `[B, L, C]`.
- Sequence length formula (e.g. `L = (H'/ph)*(W'/pw)*F'`); verify against the code's
  `seq_len` computation.
- Attention: `num_heads`, `head_dim`, RoPE (variant, frequency split, base θ,
  rotate mode), window size. Check whether the model **specifically mentions** a
  custom RoPE (custom module like `build_2d_rope`/`image_rope2d_emb`/`rope3d`,
  `rope_type`/`rope_theta`/`base_rescale_factor` config, or a described design in
  the tech report) — that decides the analysis depth. See
  `references/rope-analysis.md`.
- Conditioning: text embedding projection, per-token time embedding, channel
  concatenation (e.g. I2V noise+ref+mask), MoE routing threshold.
- Precision: bf16 main compute vs fp32 critical paths (modulation, time embedding,
  VAE I/O, norm statistics, noise init).

See `references/data-flow-workflow.md` for detailed heuristics.

### 3. Research official sources

- Fetch the official **tech report first** (arXiv / repo-bundled PDF), then the
  paper / model card / blog, to enrich with claimed capabilities: total/active
  parameter counts, VAE compression ratios, supported resolutions/fps, benchmark
  results, and the model's "宣传特性" (promotional features). Verify claims
  against the code where possible. The **tech report is a first-class source**:
  architecture details (e.g. custom RoPE design, frequency split) usually live
  there and must be cited in §0 模型介绍 and §5 参考文献.
- Gather **official efficiency data** (time / peak memory per GPU, multi-GPU
  scaling) for the 性能与加速数据 section. Do NOT collect per-GPU compute-power
  (TFLOPS/bandwidth) unless the user explicitly asks for a compute comparison.
- Clearly distinguish **official repo features** from **community ecosystem**
  optimizations (do not attribute community work to the official repo).

### 4. Write the report

Follow the fixed template in `references/report-structure.md` exactly. Key rules:

- **Output file**: MUST be named `{模型名}_Architecture_Report.html` (e.g. `Wan2.2_Architecture_Report.html`);
  single-file self-contained HTML, `<meta charset="UTF-8">`, no BOM.
- **Title / ToC**: `<title>` and `<h1>` + subtitle must state the model's detail specs
  (dim/heads/layers, MoE total/active params, VAE compression, resolution/fps) and core
  change points; the page must have a table of contents (ToC) with anchors `#sec0…#sec5`.
- §0 模型介绍 ≤ 500 chars (Chinese), based on online info: capabilities + key
  changes vs predecessor. Keep it short.
- §1 整体架构: one overall diagram + 1.1 统一命名规格 + global spec tables + a
  shape-accounting table.
- §2 关键模块: **DiT/backbone first**, then other modules by importance
  (text encoder → VAE encoder → VAE decoder). If the model family has variants,
  explain the differences inside the relevant section ("系列差异"). **Include a
  RoPE analysis in the attention internals** at the depth the model warrants: if
  the model **specifically mentions** RoPE (custom module / config, or described
  in the tech report), give it a dedicated deep-dive subsection (variant, freq
  split, position grid, application, resolution generalization) with its own
  figure + spec table + comparison, cited to the tech report; otherwise the
  standard treatment (side node `RoPE_1D/2D/3D` + spec-table row) is enough. See
  `references/rope-analysis.md`.
- §3 推理优化: numbered subsections — 计算量与计算强度 / 多卡并行 / 低精量化 /
  显存优化 / FA稀疏 / 少步蒸馏 / 融合算子 / 其他 (extensible with more numbers). Put
  model-specific promotional features under 其他. **Add theoretical analysis**: for
  计算量与计算强度, estimate per-forward FLOPs **organized by the key module names
  from §2** (module → operator list → per-operator FLOPs → value) and the arithmetic
  intensity (compute-bound vs memory-bound); for **multi-stage / unified-backbone
  models** (e.g. AR+DiT sharing one backbone), account **per stage** (S, attention
  mode, forward count, stage-specific head like `lm_head` vs `final_layer`) and sum.
  See `references/inference-theory.md` §3.3. For 多卡并行, estimate the communication
  volume and efficiency of the different parallel strategies (FSDP / TP / SP / PP);
  for 显存优化, estimate memory usage across scenarios and precisions; for 融合算子,
  classify the core block's operators as matrix vs vector/elementwise, give each
  operator's input/output shapes, and give fusion suggestions (QKV single GEMM,
  GEMM+epilogue, vector-chain, FA already fused, text K/V caching). See
  `references/inference-theory.md` and `references/operator-fusion.md`.
  **计算强度（§3.1）必须给出昇腾 950 系列性能预估**：以 **Ascend 950PR** 为主（FP16
  cube ≈445 / vector ≈55 TFLOPs，cube:vector ≈ 8:1，128 GB @ 1.6 TB/s），可选 950DT
  （≈432.6 / ≈54 TFLOPs，96 GB @ 4.0 TB/s）对照。按 `inference-theory.md` §4 模板输出：
  T_cube = FLOPs_forward / P_cube、T_vec(带宽) = M_vec / B、未融合串行 ≈ T_cube +
  T_vec(带宽)、融合掩盖 ≈ T_cube、融合加速 ≈ 1 + T_vec/T_cube、完整生成 = 单前向 ×
  步数 × CFG_mult，并注明理论口径（不含 kernel 启动/调度器/IO，实际 1.2–1.5×）。
- §4 性能与加速数据: real-world performance data for different GPUs (official /
  community) and the acceleration effect after applying techniques. Do NOT include a
  per-GPU compute-power (TFLOPS) / relative-ratio table unless explicitly asked. See
  `references/performance-benchmarks.md`.
- §5 参考文献: categorized (official materials / underlying-technique papers /
  components), with anchored citation links used in the body.

### 5. Draw the diagrams

Every diagram must follow `references/mermaid-conventions.md` (v5):

- Mermaid `flowchart TD`, top-down, main data flow as the prominent vertical spine.
- **Nodes**: line 1 = operator or repo minimal module name only (single English
  identifier, no Chinese); append `×N` for repeats (e.g. `WanAttentionBlock ×40`,
  `Down_ResidualBlock ×2`). No inline variables by default (at most 1 core var).
- **Edges**: `name: [dims] (values)` — the tensor's symbolic dims plus concrete
  values, e.g. `x: [B,L,C] (1,75600,5120)`, `q: [B,N,S,D] (1,40,75600,128)`.
  **No dtype**, no cryptic "A→B" numeric transitions. Use identical names/shapes in
  the overall diagram and the module diagrams.
- **Three-color highlighting** via `classDef`:
  - `core` (red) = DiT block compute: attention, FFN/MLP, MoE experts;
  - `key` (blue) = other key modules (encoders, embeddings, head, VAE, solvers);
  - `aux` (gray) = non-key (norms, modulation, residuals, data tensors, conditions).
  - In the **overall** diagram, color only modules that get a later analysis section.
- **Central axis + side connections**: main data flow on the vertical spine; keep
  self-contained modules (e.g. AdaLN) as one side node, expression in the spec table.
- **Multi-stage / unified-backbone**: draw each stage as a structural `subgraph` in
  series with its key modules inside (§1.1); use the container module name in the
  overall figure, and merge the container-overview + per-layer decomposition into
  one figure in the key-module section; side-condition nodes are plain side
  nodes with `-.->` edges, never wrapped in a detached subgraph (§1.2).
- **Attention-mask focus**: the attention internals figure must be accompanied by a
  dedicated 注意力掩码 subsection (construction + mask variants + KV-truncation
  interaction) — the mask is the highest-variance part (§1.3).
- **Operator name over thin wrapper**: nodes that are just a fixed operator
  sequence behind a class name use the operator name (`RMSNorm`, `Conv3d`,
  `Linear→GELU→Linear`); keep repo module names only for genuine composites (§2.1).
- **core = DiT block compute only**: attention/FFN/MoE experts red; token/control
  flow and routing stay aux; avoid all-red figures (§4.1).
- **English only** inside the diagram (names match code identifiers); Chinese goes
  to the caption / spec table / body.
- **§0 input-spec table** (not counted in the 500-char prose limit) and **§1 unified
  naming spec** must use the same `name: [dims] (values)` and shapes as the diagrams.
- **Spec table after each figure**: operator variables `(var) value` (incl. in→out
  transitions; AdaLN-style modules carry their expression) + tensor dtype rows.
- Use `<br/>` for line breaks — **never `\n`** (mermaid 11 renders `\n` literally;
  it reads the diagram source via innerHTML so `<br/>` works).

### 6. Validate

Run the bundled validators against the report file:

```bash
node .opencode/skills/gen-model-architecture-analysis/scripts/validate_mermaid.mjs <report.html>
node .opencode/skills/gen-model-architecture-analysis/scripts/check_diagrams.mjs <report.html>
```

`validate_mermaid.mjs` checks that every `div.mermaid` block parses and renders,
line breaks use `<br>` in the output SVG, and no literal `\n` remains.
`check_diagrams.mjs` asserts the conventions: English-only nodes, node first line is a
single identifier (×N allowed), edges use `name: [dims] (values)` with no dtype words,
three-color `classDef` applied, and a spec table (算子变量 + 张量 dtype) follows each
figure. Also sanity-check: citation anchors resolve to defined references, HTML
structure is well-formed, section numbering is continuous, §0 stays within the length
limit, and the file is named `{模型名}_Architecture_Report.html`.

## 常见陷阱（历次生成的教训）

- **子代理空返回**：`explore` / `general` 子代理可能返回空结果或残缺内容。对关键子系统
  （文本编码器、VAE、vocoder、多卡实现）不要盲信子代理输出；空结果立即改为直接 Read
  源码兜底，并用文件:行号核对。
- **不要用 shell 文本 cmdlet 回写 UTF-8 文件**：Windows PowerShell 5.1 的
  `Get-Content` / `Set-Content` 默认按 ANSI 读取无 BOM 的 UTF-8，会把中文写坏并误加
  BOM（曾导致整个报告乱码需重写）。中文 HTML / 报告文件一律用 Read / Edit / Write 工具。
- **改完必跑校验**：任何编辑（尤其 mermaid 或大段替换）后重跑
  `validate_mermaid.mjs` 与 `check_diagrams.mjs`；编码损坏、引用断裂与图规范违规都会被暴露。
- **多源抓取失败自动换源**：HuggingFace 模型卡等抓取可能 Transport error，立即回退到
  arXiv HTML / 官方博客 / 模型卡镜像，避免卡住。
- **shape 逐项对照代码常量**：如 VAE 解码 `feature_channels = base_channels × 2³`、
  音频 token/秒 = sr / hop / downsample、`F' = (F−1)//t_stride + 1` 等，交付前逐行复核
  自己写的 shape 核算表。
- **skill 版本漂移**：长会话中 skill 文件可能被并行更新（结构升级、新 reference）。
  动手编辑前重新 Read 磁盘上的当前版本，不要依赖会话开始时加载的旧内容，避免重复或冲突。
- **多阶段/统一主干模型要画结构子图**：AR+DiT（同一 model.* 主干两用）、两阶段等多
  stage 模型，整体架构图必须把每个 stage 画成**结构性子图**垂直串联，子图内放关键模块
  （如 AR: `embed_tokens → DecoderLayer ×32 → lm_head`；DiT: `patch_embed →
  DecoderLayer ×32 → final_layer`）；关键模块名要与 §2 章节标题、规格表逐一对上
  （§2 标题要含模块名）。详见 `mermaid-conventions.md` §1.1。
- **旁路条件节点不能塞进脱离主脊的 subgraph**：把 RoPE、KV 管理、tiling 等条件/注入
  节点包进 `attn_side`/`pos_kv`/`Injection` 这类旁路子图，mermaid 会把子图渲染成悬浮盒，
  到主脊的边视觉上丢失。应把它们画成主脊旁独立节点、用 `-.->` 虚线直连所作用算子
  （LTX-2 的 AdaLN 式）。唯一允许的 subgraph 是数据流自身的结构性分组。见
  `mermaid-conventions.md` §1.2。
- **core（红）只给 DiT 块计算，避免过度标红**：token/控制流节点（AR 轨迹的 think/
  recaption/answer/img_ratio）、MoE 路由 gate/router 一律 aux（灰）；只有注意力/FFN/MoE
  专家 GEMM 才是 core。若一张图几乎全红，说明着色过度——非计算节点一律降级。见
  `mermaid-conventions.md` §4.1。
- **薄封装模块优先用算子名**：repo 模块只是固定算子序列的薄封装（`LightProjector`=
  Linear→GELU→Linear、`QK_Norm`/`ln_f`=RMSNorm、`conv_in`/`conv_out`=Conv3d、
  `DiagonalGaussian`=gauss_sample、`image_rope2d_emb`=RoPE_2D）→ 图节点直接用算子名，
  代码名放规格表括号里；真复合模块（DecoderLayer ×32、Attention、MoE、SigLIP2、
  VAE Encoder/Decoder、ImageKVCacheManager）保留 repo 模块名。见
  `mermaid-conventions.md` §2.1。
- **FLOPs 核算要按关键模块名组织、多阶段模型分阶段核算**：计算量与计算强度（§3.1）
  的 FLOPs 表不要用笼统的「分量」行，要按 §2 关键模块名组织（模块→算子清单→单算子
  FLOPs→值），才能与架构图对应、定位主导算子。对 AR+DiT 这类多阶段/统一主干模型，
  必须**分阶段核算**（AR decode Q=1 因果+KV cache+`lm_head` vs DiT 固定 S 双向
  O(S²)×steps×CFG+`final_layer`，前向次数不同）再求和并说明哪个阶段主导，避免只算
  DiT 误导读者。见 `inference-theory.md` §3.3。
- **整体图用容器模块名、关键模块节合并子图**：整体架构图若展示容器主干（如
  `HunyuanImage3Model` = embed_tokens + 32×DecoderLayer + norm），图节点直接用该
  容器名（`embed_tokens → HunyuanImage3Model → lm_head`），不要提前展开成内层
  DecoderLayer；对应 §2 章节把「容器总览 + 单层分解」合并为**一张图**（展开一层
  DecoderLayer、标 ×32、分解到 Attention/MoE），避免「总览图 + 层图」两张近乎重复
  的图。见 `mermaid-conventions.md` §1.1。
- **注意力分析必须展开掩码特点**：注意力内部图别只画 QKV→RoPE→QK-Norm→FA 数据流；
  掩码是变数最多的部分，要设独立「注意力掩码」小节——4D bool 掩码 `[B,1,S,S]`（
  tril 文本因果 + 图像 span 置 True 双向 full + `full_attn_spans`）、掩码变体（AR
  全因果 / DiT 前缀-LM / CFG cond-uncond 拆分）、与 KV 复用的截断联动
  （`_truncate_reused_prefix`、`_shift_full_attn_spans`）。见
  `mermaid-conventions.md` §1.3。
- **RoPE 只在「被专门提及」时深挖，否则标准处理即可**：只有 tech report/论文/模型卡
  显式描述了定制 RoPE 设计，或代码含非标准 RoPE 模块（`build_2d_rope`/`CachedRoPE`/
  `image_rope2d_emb`/`rope3d`、`rope_type`/`rope_theta`/`base_rescale_factor` 配置）时，
  才给 RoPE 独立小节深挖（变体/频率切分/位置网格/应用/分辨率泛化 + 独立图 + 规格表 +
  与 RoFormer/LLaMA 对比，引用 tech report）；否则只在注意力图里放 `RoPE_1D/2D/3D`
  旁路侧节点 + 规格表一行即可，不要为了凑深度硬写一大段。判定清单见
  `rope-analysis.md` §1。
- **tech report 是一级来源，优先抓取并引用**：抓取顺序 tech report → 论文 → 模型卡
  → 博客；§0 模型介绍的能力/核心变化与 §5 参考文献都以 tech report 为第一来源，
  架构细节（尤其定制 RoPE、频率切分）通常只在 tech report 里。抓取失败立即换源
  （arXiv HTML / 仓库内 PDF / 镜像），引用 ID 交付前核实，不预填未验证的 URL。
- **图内节点名只用 `[A-Za-z0-9_.']`，禁连字符/逗号**：`check_diagrams.mjs` 的 node-first-line
  断言只放行该字符集（×N 可选）。`Qwen35-27B`（连字符）会 FAIL，写成 `Qwen35_27B`
  （MAGI-2 图 1 实证）。
- **边标签带冒号就必须带 `[dims]`**：`check_diagrams.mjs` 对含 `:` 的边标签要求同时含 `[`；
  `"chunks: first3 step5"` 会 FAIL，去掉冒号改成 `"chunks first3 step5"`（MAGI-2 图 10 实证）。
- **图后规格表必须出现字面 `<table>`**：checker 用 `/<table>/` 在「图+caption+5000 字符」窗口内
  匹配，`<table class="spec-table">` 不被命中（有空格/属性）→ 图后表格直接用 `<table>`，
  样式 class 放在 `<tr>`/行内（MAGI-2 全部 11 图实证）。
- **坐标式 Fourier RoPE 的旋转维 ≠ head_dim**：`ElementWiseFourierEmbed` 输出
  `轴数×2×频带数`（MAGI-2 = 3×2×16 = 96 < head_dim 128），只旋转前 96/128 维；按代码逐项算，
  勿假设整 head_dim 都被旋转。
- **单流统一主干把 batch 折叠进序列维**：CFG 的 cond/uncond 样本 varlen 打包成一条 2D `[S,C]`
  序列（`cu_seqlens` 切分），shape/FLOPs 核算要 ×CFG 倍数（MAGI-2：S = 2×(57344+250+500) = 116188）。
- **罕见/自研机制（如 mHC）找不到外部出处时如实标注**：mHC 无 arXiv 论文、grep.app 与
  DuckDuckGo 搜 `MHCHandler`/`MultiHeadConsensus` 均 0 命中、GitHub API 常被限流；从代码推导
  机制并在报告标注「代码来源/技术博客仅提及」，不臆断归属某论文。
- **§0 ≤500 字按去掉 `<sup>` 引用后的正文计，仍可能超限**：MAGI-2 初稿 584 字 → 裁到 497；
  交付前用脚本数（剥离 `<sup>…</sup>` 与标签后的 length）。
- **章节结构可用户定制（如技术亮点置顶 → 0–6）**：`check_diagrams.mjs` 不硬编码章节数，
  ToC 锚点/编号连续即可通过；默认仍用固定 0–5，用户明确要求时才改（见
  `report-structure.md`「可选变体」）。

## Report structure (fixed)

ALWAYS use this exact top-level structure:

```
0. 模型介绍        — ≤500 字，能力 + 关键变化（线上资料），来源标注
1. 整体架构        — 整体架构图 + 全局规格表（各模型/主干）+ shape 核算表
2. 关键模块        — DiT/主干优先；子模块架构图；其他模块按重要性；系列差异就地阐述
3. 推理优化        — 计算量与计算强度 / 多卡并行 / 低精量化 / 显存优化 / FA稀疏 / 少步蒸馏 / 融合算子 / 其他（可扩展）
                    ＋理论分析（计算量/计算强度、并行通信量/效率、显存估算、DiT Block 算子融合）
                    ＋昇腾 950 系列性能预估（950PR 为主，模板见 inference-theory.md §4，必填）
4. 性能与加速数据  — 不同卡的性能数据 + 加速效果（不含 GPU 算力/相对算力比表，除非用户要求）
5. 参考文献        — 分类列出 + 正文角标引用
```

Do not change the section order or merge sections. Full details:
`references/report-structure.md`.

## Example (distilled from the Wan2.2 analysis)

For a MoE video-diffusion model (Wan2.2-T2V-A14B, 1280×720, 81 frames):

- Latent noise `z_T: [C,F',H',W'] (16,21,90,160) fp32` (VAE stride 4×8×8) → patch
  conv (1,2,2) → tokens `x: [B,L,C] (1,75600,5120) bf16`
  → 40-layer MoE blocks (high-noise expert when t≥875, else low-noise, CFG 4.0/3.0)
  → Head → einsum unpatchify → `epsilon: [C,F',H',W'] (16,21,90,160) fp32`
  → VAE decode → `video: [C,F,H,W] (3,81,720,1280) fp32` (clamp [-1,1]).
- The DiT diagram uses English op-name nodes: `z_t → patch_embedding → x →
  WanAttentionBlock ×40 → head → unpatchify → epsilon` on the central axis as the red
  core spine, text/time conditioning connected from the side with dashed edges, edges
  annotated `name: [dims] (values)` (e.g. `x: [B,L,C] (1,75600,5120)`, `q: [B,N,S,D]
  (1,40,75600,128)`), and a spec table after the figure listing `(dim) 5120,
  (num_heads) 40, ...` plus tensor dtypes (`x` bf16, `e` fp32). AdaLN is a single
  side node whose expression sits in the spec table.
- The §0 input-spec table and the §1 unified-naming spec (dimension symbols
  `B/T/C/L/N/S/D/F/H/W`) use the exact same `name: [dims] (values)` and shapes as
  the diagrams.
- The 推理优化 section adds theory: FLOPs ≈1.63e14/层 (attention O(S²) ≈72%) and
  intensity ≈2S ≈1.5e5 FLOPs/byte → compute-bound; FSDP moves ≈28 GB/step (14B bf16)
  vs Ulysses all-to-all ∝ S; memory ≈ 28 GB weights + ~2.1 GB/层 FFN activation for
  S=75600; the DiT block has ~10 GEMMs (compute-bound) + ~15 vector ops
  (memory-bound) — fusion folds vector ops into GEMM epilogues (QKV single GEMM, FFN
  Linear+GELU, residual+gate); the 性能与加速数据 section tables measured time/memory
  and acceleration effects (no per-GPU TFLOPS/ratio table).

Use this as a template for the level of shape/dtype precision, diagram layout,
and theory/benchmark depth.

## References (bundled)

Read only as needed:

- `references/report-structure.md` — the fixed 0–5 template, output-file/title/ToC rules,
  output-file tech spec, spec summary, and deliverable checklist.
- `references/mermaid-conventions.md` — diagram rules (v5): English op-name nodes ×N,
  edges `name: [dims] (values)` (no dtype), three-color classDef (red DiT core / blue
  key / gray aux), central-axis layout, `<br/>`, per-figure spec tables.
- `references/data-flow-workflow.md` — how to derive shapes from code (strides,
  patchify, seq_len, channel concat, MoE routing, precision).
- `references/rope-analysis.md` — RoPE analysis depth (standard side-node vs
  deep-dive when specifically mentioned): variant/freq split/position grid/
  application/caching/resolution generalization, with a HunyuanImage-3.0
  image-aware 2D-RoPE worked example.
- `references/inference-theory.md` — compute (FLOPs/intensity), parallelism
  communication volume/efficiency, and memory estimation across scenarios & precisions.
- `references/operator-fusion.md` — core block operator taxonomy (matrix vs
  vector/elementwise), per-operator input/output, and fusion recipes.
- `references/performance-benchmarks.md` — performance/acceleration tables (no per-GPU
  compute-power/ratio table unless asked).
- `references/schemas.md` — JSON schemas for evals.json / trigger-evals.json / grading etc.
- `scripts/validate_mermaid.mjs` — Node validator: parse + render + `<br/>` + no literal `\n`.
- `scripts/check_diagrams.mjs` — Node convention checker: English-only, node identifiers,
  `name: [dims] (values)` edges, three-color, per-figure spec tables.
- `evals/evals.json` — test prompts (with assertions).
- `evals/trigger-evals.json` — description trigger eval set (should/should-not).
