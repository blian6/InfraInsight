# Report Structure (fixed)

The report is written in Chinese and follows this exact top-level structure.
Do not change the section order or merge sections.

```
0. 模型介绍        — ≤500 字正文（输入规格表不计），能力+核心变化
1. 整体架构        — 图1 + 1.1 统一命名规格 + 全局规格表 + shape 核算表
2. 关键模块        — DiT/主干优先，其他按重要性，系列差异就地阐述；每图后规格表
3. 推理优化        — 计算量与计算强度 / 多卡并行 / 低精量化 / 显存优化 / FA稀疏 / 少步蒸馏 / 融合算子 / 其他（可扩展）
4. 性能与加速数据  — 性能数据表 + 加速效果表（不含 GPU 算力/相对算力比表）
5. 参考文献        — 分类列出 + 正文角标引用
```

### 可选变体：技术亮点置顶（仅当用户明确要求）

用户可要求把「技术亮点」（综合官方技术报告/论文与代码核实提炼的能力点，每条 ≤200 字、
带引用角标）作为 §1，其余内容顺延为 0–6 结构：

```
0. 模型介绍       — ≤500 字，能力 + 关键变化
1. 技术亮点       — 新增；每条 ≤200 字，来源标注（tech report 为一级来源）
2. 整体架构       — 原 §1
3. 关键模块       — 原 §2（每图后附代码路径行）
4. 推理优化       — 原 §3
5. 性能与加速数据 — 原 §4
6. 参考文献       — 原 §5
```

- `check_diagrams.mjs` 不硬编码章节数；ToC 锚点与编号保持连续（`#sec0…#sec6`）即可通过。
- 默认仍用固定 0–5 结构；仅当用户明确提出「技术亮点置顶/作为第 1 章节」等要求时才切换，
  且不合并、不互换其他章节。

## 输出文件与标题/目录

- **输出文件**：必须命名为 `{模型名}_Architecture_Report.html`（如 `Wan2.2_Architecture_Report.html`）。
- **标题**：`<title>` 与 `<h1>` + 副标题行，明确该模型的**细节规格**（隐藏维/头数/层数、MoE 总参/激活参、VAE 压缩比、分辨率/fps）与**核心变化点**（相对前代）。推荐副标题格式：
  `MoE 27B/14B 激活 · dim 5120/40头/40层 · Wan2.2-VAE 4×16×16 · 720P@24fps · 核心变化：MoE 双专家 / 高压缩 VAE / 数据美学`。
- **目录（ToC）**：报告顶部必须有 `目录`，列出 0–5 各章节并带锚点链接（`#sec0…#sec5`）。

## 输出文件技术规范

- 单文件自包含 HTML；`<meta charset="UTF-8">`；无 BOM（避免 Windows 中文乱码）。
- 架构图用 Mermaid（CDN 加载 `cdn.jsdelivr.net`），初始化 `securityLevel:'loose'` + `htmlLabels:true`；**离线打开时图不渲染**（正文/表格仍可读），页内需有提示。
- 双击本地打开即可，无构建步骤。

## 规格要求一览（Spec Summary）

- **报告结构**：0–5 固定（见上）；顶部 ToC；标题含规格+核心变化点；文件 `{模型名}_Architecture_Report.html`。
- **架构图**：节点首行=英文算子/模块名（×N）；边=`name: [dims] (values)`（无 dtype）；三色 core/key/aux（图1 仅展开模块上色）；中轴+侧连；AdaLN 单节点；全英文；`<br/>`（禁 `\n`）；每图后规格表（算子变量+张量 dtype）；输入一致性（§0/§1/§2）；§3 每图后附代码路径行（相对仓根、含仓根目录名）。
- **理论分析**：§3.1 FLOPs+计算强度、§3.2 并行通信量、§3.4 显存估算、§3.7 算子融合。
- **§4**：性能数据 + 加速效果，不含 GPU 算力/相对算力比表（除非用户要求）。
- **验证**：`scripts/validate_mermaid.mjs`（语法/渲染）+ `scripts/check_diagrams.mjs`（规范断言）+ 引用锚点 + HTML 结构 + 编号连续性。

## 交付前 Checklist

- [ ] 文件命名为 `{模型名}_Architecture_Report.html`
- [ ] `<title>` / `<h1>` + 副标题含细节规格与核心变化点
- [ ] 顶部有 ToC（0–5，锚点）
- [ ] §0 正文 ≤500 字，含输入规格与序列长度表（不计入）
- [ ] §1 含图1 + 1.1 统一命名规格 + 全局规格表 + shape 核算表
- [ ] §2 各模块图 + 每图后规格表；系列差异就地阐述
- [ ] §3 每张架构图后附代码路径行（相对仓根、含仓根目录名、无本地绝对路径、行号与仓库符号对齐）
- [ ] §3 编号 3.1–3.8（含理论分析）
- [ ] §4 性能数据 + 加速效果（无 GPU 算力比表）
- [ ] §5 参考文献分类 + 锚点
- [ ] 全部 mermaid 图通过 `validate_mermaid.mjs` + `check_diagrams.mjs`
- [ ] 引用锚点无缺失；HTML 结构正常；UTF-8 无 BOM

## 0. 模型介绍 (Model introduction)

- ≤ 500 Chinese characters (including punctuation) for the prose. The input-spec
  table below does NOT count toward the 500-character limit.
- Based on **online information**, with the official **tech report as the primary
  source** (tech report → paper → model card → blog), with source markers.
- Content: what the model is, its capabilities, and the **key changes vs its
  predecessor** (e.g. MoE architecture, data scale, new VAE).
- Keep it tight; put technical detail in later sections.
- **输入规格与序列长度**: add a table listing the main inputs with
  `name: [dims] (values)` (e.g. `x: [B,L,C] (1,75600,5120)`) and their sequence
  lengths (e.g. `L = 21×45×80 = 75600`). These must be **identical** to the shapes
  used in the overall architecture diagram (§1) and the module diagrams (§2).

## 1. 整体架构 (Overall architecture)

- One overall data-flow diagram (top-down, `name: [dims] (values)` on edges; details
  may be deferred to the key-module diagrams). **In this diagram, color only the
  modules that get a dedicated analysis later** (DiT backbone → red; text encoder /
  VAE → blue); leave prompt/noise/timestep/solver/output uncolored.
- **Multi-stage / unified-backbone models**: if the model has several stages or one
  backbone reused across roles (e.g. AR+DiT, two-pass pipelines), draw each stage
  as a **structural subgraph** in series and put its key modules inside (e.g. AR
  subgraph `embed_tokens → DecoderLayer ×32 → lm_head`, DiT subgraph `patch_embed →
  DecoderLayer ×32 → final_layer`). Module names inside these subgraphs must match
  the §2 section titles and spec-table rows exactly. Side-condition nodes (RoPE,
  KV cache, tiling) must NOT be wrapped in detached subgraphs — see
  `references/mermaid-conventions.md` §1.1/§1.2.
- **统一命名规格** (unified naming spec): immediately after the overall diagram,
  present the dimension symbols (`B,T,C,L,N,S,D,F/H/W`) and the `name: [dims]
  (values)` edge convention, so every later diagram uses the same notation.
- **Global spec table**: for every model variant — parameter scale, generation
  paradigm, text encoder, VAE (z_dim / compression ratio), resolutions, fps,
  frames, sampling steps, CFG, shift, MoE boundary.
- A **shape-accounting table** for the main example(s): latent noise shape,
  post-patchify shape, token sequence `[B, L, C]`, head output, decoded output.
- Note the token-count formula and the mixed-precision policy (bf16 main compute,
  fp32 critical paths) as a pointer to §3.

## 2. 关键模块 (Key modules)

Present in this priority order:

1. **The generative backbone first** (e.g. the DiT transformer / WanModel):
   - Backbone overall diagram (patchify → blocks → head → unpatchify).
   - Sub-module diagrams, each with its own figure:
     - The core transformer block (e.g. attention + cross-attention + FFN + modulation).
     - Attention internals (QKV projection, QK-Norm, **RoPE（位置编码）**, FlashAttention).
       RoPE gets a dedicated analysis at the depth the model warrants: if it is
       **specifically mentioned** (custom module/config or described in the tech
       report), add a dedicated RoPE deep-dive subsection (variant, frequency
       split, position grid, application/caching, resolution generalization) with
       its own figure + spec table + comparison, cited to the tech report;
       otherwise the standard side-node + spec-table row treatment is enough. See
       `references/rope-analysis.md`.
     - The Head / patchify-unpatchify.
     - Condition embeddings (text, time) and modulation.
     - Routing (e.g. MoE expert selection by noise level / SNR threshold).
   - **Section titles carry the module name**: each §2 subsection title should
     include the module name being analyzed (e.g. `2.2 核心解码层
     （HunyuanImage3DecoderLayer）`), so the key modules shown in the overall
     diagram (§1) map one-to-one to these sections and to the spec-table rows.
   - **Use the container module name in the overall diagram, decompose in §2**: if
     the overall diagram shows a container module (e.g. `HunyuanImage3Model`),
     the corresponding §2 section merges the container overview and the per-layer
     decomposition into **one figure** (one expanded DecoderLayer with `×32`)
     that breaks down to Attention / MoE level — avoid two near-duplicate
     "overview + layer" figures.
   - **Attention mask deserves its own subsection**: for the attention internals,
     add a dedicated "注意力掩码" subsection (mask construction `[B,1,S,S]` =
     text-causal tril + image spans full + `full_attn_spans`; mask variants: AR
     causal / DiT prefix-LM / CFG split; KV-reuse truncation), since the mask is
     the highest-variance part. See `references/mermaid-conventions.md` §1.3.
   - **Variants**: if the model family has variants (e.g. I2V, TI2V, S2V, Animate),
     explain the structural differences **inside the relevant section** under a
     "系列差异" note (e.g. input channel concat, extra condition encoders,
     adapter layers), with a small diagram where it helps.
2. **Text / condition encoder** (e.g. T5/umt5): config table + diagram.
3. **VAE encoder** (and any input-image encoding paths, masking).
4. **VAE decoder** + streaming / chunked decode (feat_cache) details.
- **代码路径（§3 每个模块图必附）**：§3 关键模块的每一张架构图之后（diag-cap 之后、规格表之前）必须附一行代码路径，
  `<p class="code-path">代码路径：<code>&lt;仓根目录名&gt;/仓库内相对路径:行号</code>（模块名）· …</p>`。
  路径**相对代码仓根、并带上仓根目录名**（如 `MAGI-2-preview/inference/model/magi2_preview.py:1942`（MHCHandler）），
  **绝不使用本地绝对路径**（`D:\…`、`/home/…`）；行号须与仓库实际符号（class/def）逐一核对。

- **稀疏注意力须重点分析**：当模型存在窗口/块/range 稀疏注意力（如 refiner 的
  flex/window attention）时，在关键模块中给独立小节：①掩码/范围计算方式（4D bool
  掩码或 `q_ranges/k_ranges` 区间掩码的构造步骤 + 掩码变体表）；②**稀疏度量化**——
  QK 覆盖比、相对稠密的注意力 FLOPs 削减倍数、边界/负载非均匀性；③代码路径行。

Rules: the main structural spine of each diagram must stay visually dominant;
condition/modulation/embedding detail goes to side subgraphs or tables.

## 3. 推理优化 (Inference optimization)

Numbered subsections (extensible — add more numbers as needed):

1. **计算量与计算强度** — estimate the backbone's per-forward FLOPs by component
   (attention `2·N·S²·D`, projections `4·2SC²`, FFN `2·2SC·ffn`, cross-attn) and
   derive the arithmetic intensity (`≈2S` FLOPs/byte weight-reuse) vs the machine
   balance, to conclude compute-bound vs memory-bound. **Organize the FLOPs table by
   the key module names from §2** (module → operator list → per-operator FLOPs →
   value), so the numbers map back to the architecture figures and the dominant
   operator is visible. For **multi-stage / unified-backbone models** (e.g. AR+DiT
   sharing one `model.*` backbone), account **per stage** — `S`, attention mode
   (causal+KV cache vs bidirectional O(S²)), forward count, and the stage-specific
   head (`lm_head` vs `final_layer`) differ — then sum the stages and state which
   dominates. See `references/inference-theory.md` §3.
   **必填：昇腾 950 系列性能预估** — 本小节末尾必须给出 **Ascend 950PR**（主，FP16
   cube ≈445 / vector ≈55 TFLOPs、128 GB @ 1.6 TB/s）与可选 950DT 对照的理论耗时：
   T_cube = FLOPs_forward / P_cube、T_vec(带宽) = M_vec / B（M_vec = Σ(读+写遍数)×
   元素数×2B(bf16)，模板公式见 `inference-theory.md` §4）、未融合 ≈ T_cube +
   T_vec(带宽)、融合掩盖 ≈ T_cube、融合加速 ≈ 1 + T_vec/T_cube、完整生成 = 单前向 ×
   步数 × CFG_mult；注明理论口径（不含 kernel 启动/调度器/IO，实际 1.2–1.5×）。
2. **多卡并行** — weight sharding (FSDP), sequence parallelism (e.g. DeepSpeed
   Ulysses all-to-all head↔sequence), multi-GPU launch config, sync.
   **Include theoretical analysis**: estimate the communication volume and
   efficiency of the different parallel strategies (FSDP / TP / SP / PP) using the
   formulas in `references/inference-theory.md`, and state when each wins
   (long sequence → SP, huge model → FSDP/TP, latency-sensitive → TP).
3. **低精量化** — bf16 main compute, fp32 critical paths, attention precision,
   whether the repo ships fp8/int8 (often only bf16; note community FP8).
4. **显存优化** — CPU offload per step, keeping the big text encoder on CPU,
   init-on-cpu, cache/gc, streaming VAE decode, memory profiles per model.
   **Include theoretical analysis**: estimate memory usage per scenario and
   precision (weights = params × bytes/param; per-layer activation peak, usually
   the FFN intermediate; FlashAttention removes the O(S²) scores; effect of
   offload / FSDP sharding / sequence parallel). See `references/inference-theory.md`.
5. **FA稀疏** — FlashAttention varlen, window/sparse-attention capability
   (default global window), sequence-parallel sparsity, community sparse kernels.
6. **少步蒸馏** — official multi-step solvers (UniPC / DPM++ / EDM etc.), whether
   the repo ships distilled weights, community step-distillation / caching.
7. **融合算子** — analyze the core transformer block's operator-fusion potential:
   classify each operator as a **matrix op** (GEMM / FlashAttention) or a
   **vector/elementwise op** (norm, activation, modulation, residual, gate, RoPE),
   give each operator's **input/output shapes**, and give **fusion suggestions**
   (QKV single GEMM, GEMM+epilogue fusion, vector-chain fusion, FlashAttention
   already fused, cross-attention text K/V caching). See
   `references/operator-fusion.md`.
8. **其他** — model-specific **promotional features** (MoE activation sparsity,
   high-compression VAE cutting token count, consumer-GPU runnability, resolution
   adaptation, prompt extension, official efficiency measurements).

Always label whether a technique is **official** (in the repo) vs **community**.

## 4. 性能与加速数据 (Performance & acceleration)

Placed right before 参考文献. Follow `references/performance-benchmarks.md`:

- **性能数据表**: real-world performance per model × card (total time, peak memory,
  steps, resolution, flags), from official README / model card / paper or trusted
  community benchmarks; each row cites its source and configuration.
- **加速效果表**: acceleration technique → before/after time & memory → speedup,
  clearly marking official vs community.
- Do NOT include a per-GPU compute-power (TFLOPS) / relative-ratio table unless the
  user explicitly asks for it.

## 5. 参考文献 (References)

- Categorized, with the official **tech report as the first-class source**:
  官方资料（技术报告 → 论文 → 模型卡 → 博客）、底层技术论文 (underlying-technique
  papers)、开源组件与文档 (components & docs).
- Each entry: id, full citation, clickable URL. Tech-report entries come first
  under 官方资料; architecture details (e.g. custom RoPE design) are cited to the
  tech report specifically.
- Body text uses superscript anchors like `[1]` linking to the reference ids.
- Keep numbering stable after the first official list (use `start=` on later lists
  if needed) and ensure every cited id exists.
