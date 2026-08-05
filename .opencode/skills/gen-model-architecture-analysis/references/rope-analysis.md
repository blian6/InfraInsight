# RoPE Analysis for the Key-Module Section

Use this reference when writing the RoPE analysis inside **2. 关键模块** (attention
internals). RoPE is treated at **two depths**, decided by whether the model
**specifically mentions** it in its official materials (tech report / paper /
model card) or ships a **non-standard RoPE implementation** in code:

- **标准处理** — RoPE is just the standard rotary embedding; it gets a side node in
  the attention figure and a spec-table row. No dedicated deep-dive.
- **重点展开（深挖）** — RoPE is a specifically-mentioned / custom design; give it a
  dedicated figure + spec table + comparison, cited to the tech report.

The worked example throughout is **HunyuanImage-3.0** (`Tencent-Hunyuan/
HunyuanImage-3.0`, `hunyuan_image_3/modeling_hunyuan_image_3.py`), which ships a
custom **image-aware 2D RoPE** (`rope_type="2d"`, `build_2d_rope` / `CachedRoPE`)
— a canonical case of "RoPE 被专门提及 → 深挖".

## 1. Decide the depth: "specifically mentioned" checklist

Run this before writing the section. If **any** item is true, do the deep-dive;
otherwise use the standard treatment only.

1. The **tech report / paper / model card** explicitly describes the RoPE design:
   a named variant (interleaved 3D-RoPE, axial/image-aware 2D-RoPE, rope_type
   config), a non-default base `θ`, a per-axis frequency split, or position
   interpolation/extrapolation for resolution/fps generalization.
2. The **code** contains a dedicated, non-standard RoPE module — e.g. a
   `build_2d_rope` / `build_batch_2d_rope` / `CachedRoPE` /
   `image_rope2d_emb` / `rope3d` — rather than only the standard
   `rotary_position_embeddings` helper inside attention.
3. The **repo config** exposes RoPE knobs beyond `theta`/`rope_type` default
   (e.g. `rope_theta`, `rope_type`, `base_rescale_factor`, per-axis `freqs`
   parameters), signalling a deliberate design.

For HunyuanImage-3.0: item 2 is true (`build_2d_rope`, `CachedRoPE`,
`config.rope_type in ["2d", "default"]`), item 3 is true (`rope_theta`,
`base_rescale_factor`), so it gets the deep-dive. RoPE details there live in the
code and the official tech report (`assets/HunyuanImage_3_0.pdf` in the repo), not
in the `Hunyuan-Image3.md` prompt guide.

MAGI-2 Preview (Sand.ai, `ElementWiseFourierEmbed` / `get_coords` /
`coords_mapping [L,9]`) is another **code-only** deep-dive case: the tech blog
never mentions RoPE, but the dedicated non-standard module (per-token 3D
coordinate element-wise Fourier embedding with `(ref−1)/(size−1)` rescale)
satisfies item 2 → deep-dive warranted. Note the rotary dim may be **smaller than
`head_dim`**: compute it as `axes × 2 × num_bands` (MAGI-2: 3×2×16 = 96 of
head_dim 128, only the first 96 dims rotate).

## 2. Standard treatment (RoPE not specifically mentioned)

For a plain 1D/2D/3D RoPE with nothing custom, do **not** add a dedicated
subsection. In the attention-internals figure:

- Add a side node `RoPE_1D` / `RoPE_2D` / `RoPE_3D` connected to the q/k it
  rotates with a dashed `-.->` edge (never wrap it in a detached subgraph — see
  `mermaid-conventions.md` §1.2).
- Color it `aux` (gray) — RoPE is not DiT compute core (`mermaid-conventions.md`
  §4.1).
- In the figure's spec table, give one row:

| 算子 | 变量 | 说明 |
|---|---|---|
| RoPE-3D | (base θ) 10000, (dim split) `[d-2·(d//3), d//3, d//3]` (e.g. 44/42/42 for d=128), (rotate) half-split | 仅作用 q/k；fp32 计算；FA prologue |

- Apply only to **q and k** (never v); rotation runs in fp32; the `cos/sin` for
  long `S` can be precomputed and cached.
- If the figure already has a spec table, merge this row into it (per
  `mermaid-conventions.md` §7 "reuse/merge with an existing module table").

## 3. Deep-dive (RoPE specifically mentioned)

Give RoPE its own numbered subsection inside the backbone (§2), titled with the
module name — e.g. `2.x 位置编码（image-aware 2D RoPE，rope_type="2d"）` — so it
maps to the overall figure and spec-table rows. Structure:

### 3.1 Variant identification

State the variant and rotation mode, grounded in config/code:

| 维度 | 取值（HunyuanImage-3.0 范例） |
|---|---|
| 变体 | 1D（`rope_type="default"`，文本/纯序列）vs 2D（`rope_type="2d"`，图像 token 2D 网格） |
| 旋转模式 | `idx_theta=(pos·θ).reshape(·, n_elem//2).repeat(1, 2)` → **copy 式**（kexue.fm 轴向设计），非 LLaMA interleave、非纯 half-split |
| 维度约束 | `n_elem % 4 == 0`；`n_elem = attention_head_dim` |
| 作用对象 | 仅 q、k（`apply_rotary_pos_emb`），v 不旋转 |

### 3.2 Frequency computation

From code (`build_2d_rope`), not a generic formula:

- `θ = 1 / base^(arange(0, n_elem, 2) / n_elem)`, reshaped to `[1, n_elem//4, 2]`
  (half the dims per axis, then two axes interleaved as adjacent pairs).
- `base = config.rope_theta` (default 10000); optional
  `base *= base_rescale_factor ** (n_elem/(n_elem-2))` (NTK-style rescale hook —
  often the hook for resolution generalization).
- `cos, sin` shapes: `[seq_len, n_elem]`, computed in fp32.
- Derive the exact `n_elem` and per-axis `n_elem//4` pairs from the config
  (`attention_head_dim`) and verify against the `build_2d_rope` assert.
- **Rotary dim may be < head_dim**: for coordinate / element-wise Fourier RoPE
  the per-token embedding is `axes × 2 × num_bands` (MAGI-2: 3×2×16 = 96 for
  head_dim 128); only the first 96 dims rotate. Read the band count (`dim//8`)
  and the axis count directly from the module — never assume the full head_dim.

### 3.3 Position grid (image-aware)

This is the highest-variance part of a custom RoPE — where the image token
positions differ from plain sequential ids:

- Text tokens: sequential positions (`torch.arange`).
- Image tokens (2D): a meshgrid offset so the image block is centered relative to
  the preceding text, per slice `(h, w)` at text length `L`:
  `beta_y = L + (w·h − h)/2`, `beta_x = L + (w·h − w)/2`;
  grid = `get_meshgrid_nd((beta_y,beta_x), (beta_y+h, beta_x+w))` → `[2, h·w]`
  (y, x), concatenated per image → `all_pos [seq_len, 1, 2]`.
- `rope_image_info` = list of `(slice, (h, w))` per image, built per batch
  (`build_batch_rope_image_info`); interleaved/noisy-image samples can produce
  overlapped positions that get truncated to `seq_len`.
- Inference / KV-cache decode: `position_ids` (`[bsz, seq_len]`) are passed to
  `CachedRoPE`, which `torch.gather`s the cached `cos/sin` — so the SAME RoPE
  table serves prefill and each decode step.

### 3.4 Application & caching

- `q/k [B,N,S,D]` → reshape for `head_dim = D`; optional **QK-Norm**
  (`HunyuanRMSNorm` on `head_dim`) runs before RoPE; RoPE before FlashAttention /
  SDPA; `unsqueeze_dim=1` broadcast; `q_embed = q·cos + rotate_half(q)·sin`,
  `rotate_half(x) = cat(-x[..., d//2:], x[..., :d//2])`.
- Caching: `CachedRoPE` stores `cos/sin` keyed by `(seq_len, rope_image_info)`;
  precompute once for the whole diffusion trajectory / prefill. State this in the
  spec table (also relevant to §3.7 融合算子: RoPE fuses into the FA prologue).

### 3.5 Resolution / context generalization

Only if the tech report or code mentions it (common "宣传特性"):
- `base_rescale_factor` (NTK-style) rescaling; position interpolation /
  extrapolation for out-of-distribution resolution/aspect; whether the model
  supports arbitrary resolutions with the 2D grid (`HunyuanImage-3.0` supports
  auto + specified resolution modes).
- Compare to the underlying-technique references (RoFormer, LLaMA rotary, and the
  kexue.fm axial design the code cites) — see §4.

### 3.6 Diagram + spec table

- **Dedicated figure** (one mermaid block): side nodes `freqs` / `cos` / `sin` →
  `RoPE_2D` → dashed to `q`,`k`; text `pos_ids` and image `rope_image_info`
  (2D grid `beta_y/beta_x`) as plain side nodes with `-.->` edges; `rotate_half`
  if worth showing. Keep `q/k [B,N,S,D]` and `cos/sin [S,n_elem]` edge labels
  `name: [dims] (values)`.
- **Spec table** after it:

| 算子 | 变量 | 说明 |
|---|---|---|
| RoPE_2D | (rope_type) "2d", (base θ) 10000, (n_elem) attention_head_dim, (dim/axis) n_elem//4 对, (rotate) copy-式 repeat(1,2), (rescale) base_rescale_factor | 仅 q/k；fp32；CachedRoPE 预计算 |
| 位置网格 | beta_y = L+(w·h−h)/2, beta_x = L+(w·h−w)/2 | 图像 token 2D 网格，文本顺序 pos |

| 张量 dtype |
|---|
| q / k `[B,N,S,D]` bf16；cos / sin `[S,n_elem]` fp32；position_ids int64 |

## 4. Comparison & references

- Compare the model's RoPE against standard variants in one short table:
  RoFormer (half-split, base 10000), LLaMA (interleaved), HunyuanImage-3.0
  (copy-式 2D, `[1, n_elem//4, 2]`, image grid offset).
- Cite: the official **tech report** (first), the code file + line, and the
  underlying-technique papers (RoFormer; the kexue.fm axial-design reference the
  code links). Keep citation anchors consistent with §5 参考文献 (tech report as
  the primary source for the design).
- Fetch-order reminder (SKILL.md step 3): tech report → paper → model card →
  blog; verify the tech report citation before adding it (multi-source fallback if
  the fetch fails).

## 5. Shape/dtype summary

- `q / k`: `[B, N, S, D]` (bf16 main compute), `cos / sin`: `[S, n_elem]` (fp32,
  per-axis `n_elem//4` frequency pairs), `position_ids`: `[bsz, seq_len]` int64.
- RoPE is a **vector/elementwise op** (see `operator-fusion.md`): memory-bound,
  negligible FLOPs (`~2·S·C`), fusable into the FlashAttention prologue with
  QK-Norm.
