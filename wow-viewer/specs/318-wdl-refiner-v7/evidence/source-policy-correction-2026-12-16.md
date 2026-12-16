# Correction — source policy for the development-map regeneration (2026-12-16)

**Operator correction (verbatim):**

> "stop trying to use the fucking development map for anything in any build, as it does not
> fucking exist. the whole point of the tooling in this project is to literally regenerate from
> what exists in the game's data, the data we do not have, to literally fill in the gaps from the
> original_development data, with what we have on hand."

> "335-dev is just a converted-to-LK version of the original_development maps, and the Museum is a
> fan-made recreation from 2021. do not use these as sources."

## What was wrong

The `fresh-route-2026-12-16.md` note said the converter would be "applied to the 3.3.5 development
minimaps" and that "the Museum is the evaluation reference." Both are wrong:

- The **development map does not exist in any game build**. There is no 3.3.5 development map to
  harvest or apply to. The development map is the **target** to regenerate, not a source.
- `test_data/WoWMuseum/335-dev` is a converted-to-LK copy of `original_development`; the Museum is a
  fan-made 2021 recreation. Neither is a source or a reference.

## Correct source policy

| Role | Path | Use |
|---|---|---|
| **Target** | the development map (the full, correct map) | regenerate it; it does not exist in any game build |
| **Base (on hand)** | `wow-viewer/test_data/original_development/` | the authentic original development data: 466 root ADTs, 352 with WDL, 271 real terrain, 1,144 blanks; 2,252 minimaps in `World/Textures/Minimap`; 616 PM4; 70 WL* |
| **Gap-fill source** | `wow-viewer/output/zarr/donor-archive` (game data: `0_5_3_3368`, `3_0_1_8303`/`8334`, `2_0_0_5610`, `3_3_5`) | real game tiles that fill the gaps in `original_development` |
| **NOT a source** | `wow-viewer/test_data/WoWMuseum/335-dev/` | converted-to-LK copy of `original_development` |
| **NOT a source** | `wow-viewer/test_data/WoWMuseum/` (Museum) | fan-made 2021 recreation |
| **NOT a source** | the development map fixtures as a source | they are the target, not an input |

## Corrected route

1. **Base** = `original_development` (the authentic original development data we have on hand).
2. **Gaps** = the 1,144 blank tiles and the missing terrain/texture/object signals in
   `original_development`.
3. **Fill mechanism** = the learned universal converter (minimap + WDL → 257×257 height), trained on
   the **0.5.3 paired supervision** in the zarr archive (1,758 tiles with minimap + height; the only
   paired supervision). The 3.0.1 revisions are a donor-residual source (height + normals), not
   paired supervision.
4. **Inputs for the development map** = `original_development/World/Textures/Minimap` (2,252
   minimaps) + `original_development/World/Maps/development/development.wdl` (1,496 tiles). These
   are on hand; no game build is needed for the target's inputs.
5. **Evaluation reference** = the 271 real-terrain tiles in `original_development` and the WDL
   anchors — **not** the Museum.

## What this changes in the code/evidence

- `fresh-route-2026-12-16.md`: the "applied to the 3.3.5 development minimaps" and "Museum is the
  evaluation reference" lines are corrected by this note.
- No code change is required for the source policy itself; the corpus builder already reads the
  zarr archive (game data) and the `present_*` flags. The next operator-owned step is unchanged:
  build the 0.5.3 paired corpus and retrain the 30M ONNX universal converter (T043).
