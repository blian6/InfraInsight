# Deriving Shapes and Dtypes from Code

This is the how-to for step 2 of the workflow: read the repo and compute the exact
tensor shapes / dtypes for one representative example. Precision matters — do not
guess; follow the code line by line.

## 1. Trace one concrete example end to end

Pick one real configuration (e.g. a video diffusion model at 1280×720, 81 frames)
and trace it through the pipeline entry point (e.g. `generate.py` → pipeline
class → model forward → VAE decode). Record the shape at each op.

## 2. Latent space from VAE stride

The noise/latent tensor is created with the VAE's compression in mind:

```
F' = (F - 1) // t_stride + 1
H' = H // s_stride
W' = W // s_stride
latent = [in_dim, F', H', W']
```

- `vae_stride = (4, 8, 8)` → `F'=(81-1)//4+1=21`, `H'=720//8=90`, `W'=1280//8=160`.
- A high-compression VAE (`(4,16,16)`, 48 latent channels) changes `in_dim` and the
  spatial factors accordingly. Check the config `vae_stride` and the VAE `z_dim`.

## 3. Patchify

The backbone embeds the latent with a 3D conv:

```
patch_size = (t_patch, h_patch, w_patch)   e.g. (1, 2, 2)
patch_embedding = Conv3d(in_dim, dim, kernel=patch_size, stride=patch_size)
→ [B, dim, F', H'/h_patch, W'/w_patch]     e.g. [1, 5120, 21, 45, 80]
→ flatten(2).transpose(1, 2) → [B, L, C]   e.g. [1, 75600, 5120]
```

## 4. Sequence length formula

Usually `L = (H'/h_patch) * (W'/w_patch) * F'` for the video example above
(`45*80*21 = 75600`). Verify against the pipeline's `seq_len` computation, which may
also align to a sequence-parallel size: `ceil(L / sp_size) * sp_size`.

## 4.1 Single-stream unified backbone: batch folded into the sequence

Unified audio-video / multi-modality backbones (e.g. MAGI-2) often fold the
batch into the sequence: CFG cond/uncond samples are packed into ONE long
sequence split by `cu_seqlens` (varlen), so the model input is a **2D
`[S, C]`** (not `[B, S, C]`) and `S = 2 × single-sample-tokens` when CFG=2.
Apply the `×CFG` factor consistently in the §0 input-spec table, the overall
diagram, and every FLOPs / memory estimate.

## 5. Channel concatenation (conditional variants)

Image-to-video variants often concatenate extra channels before patchify:

- e.g. `in_dim = 16` (noise) `+ 16` (reference latent) `+ 1` (mask) `= 33`.
- Some models add conditions *after* patchify instead (pose latents added to
  patched features). Check the model forward code.

## 6. Attention geometry

- `num_heads`, `head_dim = dim // num_heads`.
- RoPE-3D frequency split: for `head_dim = d`, the precomputed freqs split into
  `[d - 2*(d//3), d//3, d//3]` for temporal / height / width (e.g. 44/42/42 for
  d=128). Verify the `rope_params` / `freqs` code.
- **RoPE variant & depth** (see `references/rope-analysis.md`): note the variant
  (1D/2D/3D), base `θ` (`rope_theta`, default 10000), the per-axis `n_elem//4`
  frequency pairs, and the rotate mode (interleaved vs half-split vs copy-式
  `repeat(1,2)`). Custom RoPE modules (`build_2d_rope`, `CachedRoPE`,
  `image_rope2d_emb`, `rope3d`) or `rope_type`/`base_rescale_factor` config mean
  the model **specifically mentions** RoPE → do a deep-dive; otherwise standard
  side-node + spec-table treatment.
- **Coordinate / element-wise Fourier RoPE** (`ElementWiseFourierEmbed`,
  MAGI-2): `cos/sin` are derived per token from an `[L,9]` coordinate tensor
  (t,h,w + sizes + ref sizes, scale `(ref−1)/(size−1)`), not a cached table.
  The rotary dim is `axes × 2 × num_bands` (MAGI-2: 3×2×16 = 96) and may be
  **less than** `head_dim` (128) — only the first 96/128 dims rotate. Verify
  per-axis from the code, never assume the whole head_dim rotates.
- **Image-aware positions**: for 2D RoPE the image tokens use a meshgrid offset
  `beta_y = L + (w*h − h)/2`, `beta_x = L + (w*h − w)/2` (text seq at position `L`,
  image slice `(h, w)`), concatenated into `all_pos [seq_len, 1, 2]`; text tokens
  keep sequential positions. Inference decode gathers `cos/sin` by `position_ids`
  (`[bsz, seq_len]`) from the cached RoPE table.
- RoPE applies to **q and k only**, in fp32, before FlashAttention; QK-Norm
  (head-dim RMSNorm) usually runs before it.
- Attention window: default global `(-1,-1)`; some models use local windows.

## 7. Conditioning & modulation

- Text: output of the text encoder (e.g. `[1, 512, 4096] bf16`) → projection MLP
  → `[1, 512, dim]`, padded to `text_len`.
- Time: `sinusoidal_embedding(freq_dim)` → MLP → projection → `[1, 6, dim]`,
  expanded per token to `[B, L, 6, dim]`, computed in fp32.
- AdaLN: 6 modulation channels (shift/scale/gate for self-attn and for
  cross-attn+FFN). Map each to where it is applied.

## 8. MoE / expert routing

- Find the noise-level threshold: `boundary = config.boundary * num_train_timesteps`
  (e.g. `0.875 * 1000 = 875`); `t ≥ boundary` → high-noise expert, else low-noise.
- Note per-expert CFG scales, and that only one expert runs per step (active params
  = one expert).

## 9. Precision map

- Main compute: `bf16` (`param_dtype`, autocast).
- fp32 critical paths: noise init (randn), time embedding + modulation, VAE
  encode/decode I/O, LayerNorm / RMSNorm internal statistics, final clamp.
- Note where the model converts precision (`.float()`, `.type_as()`).

## 10. Head / unpatchify

- Head maps `[B, L, dim] → [B, L, out_dim * prod(patch_size)]`
  (e.g. `16 * 4 = 64`).
- Unpatchify reshapes to `(F', H', W', t_patch, h_patch, w_patch, out_dim)` and
  einsums back to `[out_dim, F', H'*h_patch, W'*w_patch]`.

## 11. Decoder / streaming

- VAE decoder mirrors the encoder; note temporal/spatial upsampling factors and any
  chunked/streaming decode (`feat_cache`, `1 + 4 + 4 + ...` frame chunks) that avoids
  materializing the whole video.
- Final output: `[3, F, H, W]` clamped to `[-1, 1]` (fp32).

## 12. Sanity checks

- Token counts multiply out to the pipeline's `seq_len`.
- Latent spatial dims divide cleanly by `patch_size` (2 for (1,2,2)).
- Sum of concatenated channels equals the model's `in_dim`.
- VAE output resolution matches the configured `size`.
