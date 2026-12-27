# Out-of-Left-Field Research — 2026-12-27

Operator request: look at signals we have, find something we have not tried, use HuggingFace/GitHub for overhead-image→3D work, consider unwinding DXT1 structured pixel data, check Titi's PM4 repo, and plan it so nothing learned is lost.

## 1. Titi PM4 upstream check (binding)

Fetched `T1ti/wowdecomp@t1ti_main/docs/PM4.md`: **1,131 → 1,271 lines (+469 / −329)**. Delta recorded in [`titi-upstream-delta-2026-12-27.md`](../../279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-27.md). Key new facts: bit-exact float32 placement addition order (48,999/48,999 tilted M2 corners), Cataclysm `_obj0` scale bake `floor(round(s·9/16)·16/9)`, MSCN merged-polygon dual summation orders + `MIN_CROSS = 0.001`, WMO liquid floor faces (bit 0x02, `0x1C = MODF height + MLIQ vertex height`), walkable normal z ≥ cos 53° = 0.601815. **Relevance:** PM4 object Z and walkable-surface Z can now be reconstructed to float32 precision for ghost tiles with no ADT/WDL.

## 2. HuggingFace / GitHub survey (public APIs, 2026-12-27)

| Source | What it is | Relevance to our problem |
|---|---|---|
| [`Elenairene/RDAH-Net`](https://github.com/Elenairene/RDAH-Net) (2026, Remote Sensing 18(7):1024) | **Relative Depth–Absolute Height Prediction Network**: "monocular depth provides structurally stable cues of local geometry but lacks the global scale and vertical reference required for absolute height recovery... exploits relative depth as a geometry-aware prior while learning terrain-dependent height mappings from image appearance to absolute height" | **Exact formal statement of our measured split.** Our Stage 2 shade/normal = relative geometry (height shape r=0.5659); WDL/PM4 = absolute vertical reference; trestle residual = the fusion that gave MAE 4.14 yd. Checkpoints + datasets on Figshare `10.6084/m9.figshare.31986864`. |
| [`zhu-xlab/HTC-DC-Net`](https://github.com/zhu-xlab/HTC-DC-Net) (IEEE TGRS) | Monocular nDSM height estimation from single remote-sensing image with height-transformer + depth constraint | Confirms depth-constrained height regression as the remote-sensing SOTA framing; requires optical + nDSM pairs (we have 1,241). |
| `saulleyva/Sat2DEM` | U-Net / Pix2Pix / DRPAN DEM from satellite imagery | Baseline architecture family for minimap→WDL17. |
| `songtaowhu/HeightCLIP` | CLIP-based monocular height estimation | Possible appearance→absolute-height prior; untested here. |
| `depth-anything/Depth-Anything-V2-*` (HF, 1.48M downloads for Small) | Monocular depth | Already tried via ComfyUI in Spec 317 (WDL MAE 33.24 yd) — weak alone, but viable as the **relative-depth prior** in an RDAH-Net-style fusion. |
| `onnx-community/metric3d-vit-*`, `fastforks/geocalib` (HF) | Metric monocular depth + geometric calibration | Candidate relative-depth priors if Stage 2 shade is insufficient. |
| `nlightcho/ddpm-ema-heightmap-512-10m`, `Millennium-Nova/terrafusion-heightmap-vae` (HF) | Diffusion / VAE heightmap generation | Generative prior for ghost tiles; high risk of hallucinated relief. |

**Conclusion from survey:** no off-the-shelf model solves overhead-minimap→WoW ADT height directly, but the **RDAH-Net decomposition (relative geometry prior + sparse absolute anchors + appearance-conditioned fusion)** is exactly the structure our measurements independently converged on. That validates the trestle-residual direction and gives a principled design for no-WDL tiles.

## 3. The out-of-left-field idea: DXT1 endpoint unwinding

Operator's intuition: "the texture compression causes the minimap image to literally be structured pixel data, which sorta needs unwinding."

DXT1/BC1 is not random noise: each 4×4 block is **two RGB565 endpoint colours + 16 two-bit indices**. On a 256×256 minimap that is a **64×64 grid of endpoint pairs** (12 scalar channels) plus an index field — a lossless, 4× downsampled, quantised representation of the authored bake. Our C# [`Dxt1TileCodec.ExtractRawDxt1Blocks`](../../../../src/core/WowViewer.Core.IO/Blp/Dxt1TileCodec.cs:335) already extracts the raw mip-0 DXT1 blocks from BLP2 containers, and `dxt1_parity.py` reproduces the encode/decode cycle.

**Untested hypothesis:** the endpoint *contrast* (c0 − c1 per block) and index entropy are a cleaner shading/albedo separator than decoded RGB, because DXT1 endpoints are fitted to the block's extremal colours — i.e. they preserve the local dynamic range that the baker's lighting produced, while the 2-bit indices encode sub-block structure. Feeding the 64×64 endpoint field (or endpoint luma contrast) as structured input to a minimap→WDL17 prior model is something we have **never tried**. It is cheap to test: extract endpoints for the 1,241 paired tiles, correlate endpoint contrast with WDL17, and compare against grayscale luma17 (|r| = 0.3866 baseline).

## 4. Other unexploited signals

- **PM4 MSCN walkable-surface Z** (new Titi delta): bit-exact polygon point/normal rules give walkable surface Z samples for ghost tiles, beyond the 70 WMO `BoundsMinZ` anchors (r = +0.6334 vs terrain mean Z).
- **Donor archive / lineage**: `development_synthesized_wdl.npz` (2,035 tiles) is unusable as a height prior (r = −0.0079, MAE 280.97 yd), but the **minimap-similarity ledger** behind it (similarity ≥ 0.85) is still a valid *visual* match to 3.0.1 Northrend tiles — those donors' real ADT heights (from MPQs) could be used as a **candidate trestle library**, ranked by minimap match, instead of the broken transferred WDL. Untested.
- **Zone-local colour↔height calibration** (Spec 121 research): neighbouring tiles share a colour↔height mapping; a 3×3 tile-context model can learn the sign inversion we measured (26.4% r < −0.5 vs 6.5% r > 0.5).

## 5. Proof boundary

Public API survey + local code inspection + binding Titi delta check. No new model trained, no GPU job, no viewer proof.
