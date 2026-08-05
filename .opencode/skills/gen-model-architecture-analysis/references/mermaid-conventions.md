# Mermaid Diagram Conventions (v5)

Every architecture diagram must follow these rules so the data flow (shapes) is
readable, the main compute is highlighted, and details live in a spec table.

## 1. Layout

- Use `flowchart TD` (top-down). Put the **main data flow on the central vertical
  axis** (the spine); connect less-important content (conditions, context, AdaLN,
  embeddings) from the sides with dashed edges.
- **Input consistency**: the tensor names and `name: [dims] (values)` used in the
  overall diagram must be identical to those used in the later module diagrams
  (e.g. `z_t`, `x`, `context`, `e`, `epsilon`, `video`).
- **Do not split** a self-contained module (e.g. AdaLN modulation) into sub-nodes;
  keep it as one side node and write its expression in the spec table.

### 1.1 Structural subgraphs for multi-stage / unified-backbone models

For models with **multiple stages or a unified backbone reused across roles**
(e.g. AR+DiT where the same `model.*` weights are used for both autoregressive
generation and diffusion denoising, or multi-pass / two-stage pipelines):

- The **overall diagram** should render each stage as its own **structural
  `subgraph`** placed vertically in series (AR subgraph → bridge → DiT subgraph),
  so the stage cascade is visible at a glance.
- Inside each structural subgraph, show the **key modules** at the granularity of
  the sections that will analyze them later (e.g. `embed_tokens →
  HunyuanImage3DecoderLayer ×32 → lm_head` inside the AR subgraph; `patch_embed →
  HunyuanImage3DecoderLayer ×32 → final_layer` inside the DiT subgraph). Do not
  flatten further — leave that to the dedicated module figures.
- The module names used inside the overall diagram must match the §2 section titles
  **and** the spec-table rows (the section titles should carry the module name,
  e.g. `2.2 核心解码层（HunyuanImage3DecoderLayer）`), so every key module in
  the overall figure has a clear one-to-one mapping to a later section.
- **Use the overall module name in the overall diagram**: if the backbone is a
  container module (e.g. `HunyuanImage3Model` = embed_tokens + 32×DecoderLayer +
  norm), the overall diagram should show that **container name** (`embed_tokens →
  HunyuanImage3Model → lm_head`), not its inner DecoderLayer — the decomposition to
  Attention/MoE belongs in the key-module section.
- **Merge per-layer sub-figures when the section decomposes one module**: a single
  key-module section should combine the container overview and the per-layer
  decomposition into **one diagram** (patchify → one expanded DecoderLayer with
  `×32` annotation → head), not two near-duplicate figures (an "overview" figure
  plus a separate "layer" figure). One figure + one spec table is enough.
- Subgraph titles must be single English identifiers (e.g. `AR_Stage0`,
  `DiT_Stage1`) — a title with spaces or a colon is flagged as a multi-word node
  label by `check_diagrams.mjs`.

### 1.3 Attention-mask focus (mask variants are the highest-variance part)

When the attention internals are analyzed, do **not** stop at the QKV→RoPE→
QK-Norm→FlashAttention data flow. The **attention mask** is usually where the
model varies most across stages (text causal vs image bidirectional, prefix-LM,
CFG branches, KV-reuse truncation). Give it a dedicated subsection with its own
construction diagram and a mask-variant table:

- **Mask construction**: 4D bool mask `[B,1,S,S]` = `tril` (text causal) then set
  image spans (`gen_image_slices` + `joint_image_slices`) to True (bidirectional
  full-attention), recording `full_attn_spans` for the attention backend.
- **Mask variants** to enumerate: ① pure-text/AR fully causal; ② prefix-LM (text
  causal + image spans full, often gated by an `is_mm_prefix_lm`-style flag);
  ③ CFG cond/uncond split + negative-prompt prefill sharing the common prefix.
- **KV-reuse interaction**: after the first step caches the prompt KV, later steps
  truncate the mask / `full_attn_spans` (e.g. `_truncate_reused_prefix`,
  `_shift_full_attn_spans`). Show this in the caption/spec table.

A mask-construction figure (nodes `tril` → `set_image_span` → `full_attn_spans` →
`image_attn`) + a spec table of mask variants satisfies the per-figure spec-table
rule while making the highest-variance part explicit.

**Range / block-window masks (flex / sparse attention)**: when the model uses a
sparse window (e.g. a refiner stage with `flex_flash_attn`, MAGI-2), the "mask"
is NOT a 4D bool tensor but **index ranges** `q_ranges/k_ranges [N,2]`. Give it a
dedicated subsection documenting the construction pipeline (token grid → block
partition → block token ranges via cumsum → block reorder → per-query-block K
union inside a 3D grid radius → dense tail for text/audio), the kernel knobs
(`auto_range_merge` / `sparse_load` / `full_attn_layers`), and **quantify the
sparsity** in the spec table (QK coverage ratio, attention FLOPs reduction vs
dense, boundary/load non-uniformity). Always attach the code-path line.

### 1.2 Side/condition nodes: never wrap in a detached subgraph

Condition / injection / auxiliary nodes (RoPE, KV-cache manager, tiling,
modulation) must be drawn as **plain side nodes directly connected to the operator
they feed**, using dashed edges (`-.->`). Do **not** wrap them in a `subgraph`
that sits apart from the spine (e.g. `subgraph attn_side`, `subgraph pos_kv`,
`subgraph Injection`): mermaid renders such detached subgraphs as floating boxes
and the edges to the spine are visually lost.

```mermaid
flowchart TD
    classDef core fill:#fce8e6,stroke:#d93025,stroke-width:2px,color:#8c1d18;
    classDef aux fill:#f3f4f6,stroke:#9aa0a6,stroke-width:1px,color:#5f6368;
    X["x"] -->|"x: [B,L,C] (1,75600,5120)"| SA["self_attn"]
    ROT["RoPE"] -.->|"cos_sin"| SA
    KV["ImageKVCacheManager"] -.->|"kv"| SA
    class SA core;
    class X,ROT,KV aux;
```

The only subgraphs allowed are **structural** groupings that are themselves part
of the data flow (stages, parallel streams) — never side-condition clusters.

When the model **specifically mentions** a custom RoPE and gets a dedicated RoPE
deep-dive figure (`references/rope-analysis.md` §3.6), keep the same rules: the
freq/position computation (`freqs`, `cos`, `sin`, `pos_ids`, `rope_image_info`,
`beta_y`/`beta_x`) are plain side nodes with `-.->` dashed edges into `RoPE_2D`,
which dashes into `q`/`k`; every node `aux` (gray); all labels English with
`name: [dims] (values)`; details in the spec table.

## 2. Node labels: operator / module name only (English)

- **Line 1** must be the operator or the repo's minimal module name — a single
  English identifier as it appears in the code (e.g. `norm1`, `self_attn`,
  `cross_attn`, `ffn`, `head`, `patch_embedding`, `CausalConv3d`,
  `Down_ResidualBlock`, `T5SelfAttention`, `flash_attention`, `unpatchify`,
  `add`, `mul`). No spaces/phrases, no Chinese.
- **Repeated structures**: append `×N` after the name (e.g. `WanAttentionBlock ×40`,
  `T5SelfAttention ×24`, `Down_ResidualBlock ×2`, `ResidualBlock ×2`).
- **No inline variables by default.** Optionally at most **one** core variable may
  be shown inline as `(var) value` (e.g. `(num_heads) 40`); if there are more than
  one, show none and put them all in the spec table.
- Subgraph titles are short English group names (`Conditions`, `Time`, `Text`,
  `AdaLN`, `self_attn`, `cross_attn`).

### 2.1 Operator name preferred over thin wrapper module names

When a repo module is a **thin wrapper around a fixed operator sequence** — its
body is exactly a small, deterministic chain of operators — use the **operator
names** directly in the diagram instead of the wrapper class name. Put the code
name in parentheses in the spec table.

Examples:

| 模块（repo 名） | 实际构成 | 图节点（推荐） |
|---|---|---|
| `LightProjector` (mlp_gelu) | Linear → GELU → Linear | `Linear` / `GELU` / `Linear` |
| `QK_Norm` / query/key layernorm | RMSNorm | `RMSNorm` |
| `DiagonalGaussian` | sample + scale | `gauss_sample` |
| `conv_in` / `conv_out` | Conv3d | `Conv3d` |
| `norm` / `ln_f` | RMSNorm | `RMSNorm` |
| `image_rope2d_emb` (Rotary2D wrapper) | RoPE application | `RoPE_2D` |
| `build_2d_rope` / `CachedRoPE` / `rope3d` (custom RoPE) | RoPE construction/application | `RoPE_2D` / `RoPE_3D` |

**Keep the repo module name** only when the module is a genuine composite (several
distinct sub-modules) that is either expanded in a dedicated later figure or has
its internal structure documented in the spec table — e.g. `HunyuanImage3DecoderLayer ×32`,
`HunYuanAttention`, `HunYuanSparseMoeBlock`, `Siglip2VisionTransformer`, VAE
`Encoder`/`Decoder`, `ImageKVCacheManager`, `patch_embedding` (patchify semantics).
If a node is just one Linear/RMSNorm/Conv3d behind a class name, use the operator
name.

## 3. Edges: `name: [dims] (values)` (no dtype)

- Each data-flow edge carries the tensor flowing between nodes in the form
  `name: [symbolic-dims] (concrete-values)`, e.g.
  `x: [B,L,C] (1,75600,5120)`, `q: [B,N,S,D] (1,40,75600,128)`,
  `context: [B,T,C] (1,512,5120)`, `z_T: [C,F',H',W'] (16,21,90,160)`.
- Use `name:` only when the key variable has a name; for unnamed intermediates,
  write `[dims] (values)`.
- **No dtype** on edges or nodes; dtype lives in the spec table.
- **No cryptic numeric-only "A→B" lines** on nodes or edges; put channel transitions
  into the spec table.
- Unified dimension symbols (state them in a spec after the overall diagram):
  `B`=batch, `T`=text len, `C`=hidden dim/channel, `L`=video token seq len,
  `N`=num heads, `S`=attention seq len, `D`=head dim, `F/F'`=pixel/latent frames,
  `H,W / H',W'`=pixel/latent height/width.

## 4. Colors: three tiers via `classDef`

```mermaid
flowchart TD
    classDef core fill:#fce8e6,stroke:#d93025,stroke-width:2px,color:#8c1d18;
    classDef key fill:#e8f0fe,stroke:#1668dc,stroke-width:1.5px,color:#0b2b52;
    classDef aux fill:#f3f4f6,stroke:#9aa0a6,stroke-width:1px,color:#5f6368;

    X["x"] -->|"x: [B,L,C] (1,75600,5120)"| SA["self_attn"]
    class SA core;
    class X aux;
```

- **core (red)** — ONLY the DiT block's compute core: attention (`self_attn`,
  `cross_attn`, `flash_attention`, q/k/v/o), FFN / MLP (`ffn`, `Linear`, `GELU`),
  MoE experts and the block itself (`WanAttentionBlock ×40`, variants).
- **key (blue)** — other key modules: text encoder, embeddings, patchify, head,
  VAE encoder/decoder ops, conditioning encoders, solvers.
- **aux (gray)** — non-key structures: norms, QK-Norm, AdaLN modulation,
  residual/gate `add`, RoPE, data tensors, side conditions, routing.
- Use dashed edges (`-.->`) for condition / injection flows.
- **In the overall diagram only**: color ONLY the modules that are expanded with a
  dedicated analysis section later (DiT backbone → red; text encoder / VAE → blue);
  leave everything else (prompt, noise, timestep, solver, output) uncolored.

### 4.1 Core-coloring discipline (avoid over-highlighting)

`core` (red) must stay reserved for **actual DiT block compute** — attention,
FFN/MLP, and MoE expert GEMMs. Do **not** mark as `core`:

- token / control-flow nodes (e.g. an AR trajectory's `think`, `recaption`,
  `<answer>`, `<img_size>`, `<img_ratio>` — these are token-sequence / stage
  transitions, not compute);
- routing: the MoE `gate` / `router` (softmax+top-k) is `aux`; only the expert
  GEMMs (`FusedMoE`) are `core`;
- norms, RoPE, embeddings, residuals, data tensors.

If a figure ends up mostly red, that is a sign the coloring is over-applied —
re-classify every non-compute node to `aux` (or `key` when it is a head/encoder
module). A diagram where "almost everything is core" is a review failure: readers
can no longer tell what the actual compute core is.

## 5. Line breaks: `<br/>`, never `\n`

- Mermaid 11 (with `htmlLabels: true` + `securityLevel: 'loose'`) renders the two
  characters `\n` **literally** — it does not create a line break. `<br/>` does,
  and mermaid reads the diagram source via `innerHTML`, so write `<br/>` directly.
- With op-name-only labels most nodes are single-line; use `<br/>` only when a node
  needs a second line (e.g. `WanModel<br/>WanAttentionBlock ×40`).

## 6. English only inside the diagram

All node names, edge labels, and subgraph titles are English and match the code
identifiers. Chinese explanations belong in the **figure caption**, the **spec
table**, or the body text — never in the diagram itself.

## 7. Spec table after each figure

After each diagram, add a spec table (two sections) carrying the details that were
removed from the figure:

```html
<table>
  <tr><th colspan="3">算子变量</th></tr>
  <tr><td>self_attn</td><td>(num_heads) 40, (head_dim) 128, (window) (-1,-1)</td><td>RoPE-3D + FlashAttention</td></tr>
  <tr><td>ffn</td><td>(in) 5120, (out) 13824, (act) GELU(tanh)</td><td>两层 Linear</td></tr>
  <tr><th colspan="3">张量 dtype</th></tr>
  <tr><td>x</td><td>[1,75600,5120]</td><td>bf16</td></tr>
  <tr><td>e（AdaLN）</td><td>[1,75600,6,5120]</td><td>fp32（关键路径）</td></tr>
</table>
```

- Section 1 **算子变量**: row = operator → `(var) value, ...` → 说明. Include
  in→out channel transitions here (e.g. `(in_dim) 96 → (out_dim) 192`).
- For self-contained modulation modules (AdaLN etc.), put the actual expression
  here, e.g. `AdaLN: e=(modulation+e).chunk(6); norm(x)*(1+e1)+e0; x+y*e2; norm(x)*(1+e4)+e3; x+y*e5`.
- Section 2 **张量 dtype**: row = tensor → shape → dtype (bf16 main compute, fp32
  critical paths, int64 indices).
- Reuse/merge with an existing module table when one already follows the figure.

### 7.1 图后代码路径行（§3 关键模块必附）

For every figure in the **关键模块** section, insert a code-path line after the
`diag-cap` and before the spec table:

```html
<p class="code-path">代码路径：<code>MAGI-2-preview/inference/model/magi2_preview.py:1942</code>（MHCHandler）· <code>…</code></p>
```

- Format: `<仓根目录名>/<仓库内相对路径>:<行号>`（模块名），相对代码仓根、**包含仓根目录名**；
  禁止本地绝对路径（`D:\…`、`/home/…`）。
- The line number must point at the actual symbol (class/def) in the repo; verify with Grep
  before delivery.
- The `.code-path` line sits between caption and spec table, so it does not disturb the
  per-figure spec-table assertion in `check_diagrams.mjs`.

## 8. Escape rules & HTML embedding

- Quote every label containing brackets/parens: `id["text [1,2,3]"]`.
- In edge labels avoid raw `<`, `>`, `|`; use `>=` / `<=` and words instead.
- Wrap each diagram in `<div class="mermaid">...</div>` followed by a
  `<div class="diag-cap">图 N：...（shape 标注；dtype 见规格表）</div>` caption.
- Initialize mermaid with `securityLevel: 'loose'` and `htmlLabels: true`.

## 9. Validation

Run the bundled validators:

```bash
node scripts/validate_mermaid.mjs <report.html>   # parse + render + <br/> + no literal \n
node scripts/check_diagrams.mjs   <report.html>   # conventions: English-only, node ids,
                                                  # name:[dims] edges (no dtype), three colors,
                                                  # per-figure spec tables
```

Also check manually: node first lines are single English identifiers (×N allowed),
edges carry `name: [dims] (values)` without dtype, no Chinese in diagrams, a spec table
follows each figure, and shapes are consistent with the code.
