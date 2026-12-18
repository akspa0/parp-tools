# Minimap → height correlation model, one shot: image in, ADT out (2026-12-18)

**Purpose**: a single model that correlates a minimap image to a heightmap and a one-shot CLI
that writes an ADT. No WDL, no donors, no pastes, no Museum.

## The correlation

The minimap is `albedo × hillshade`: its luminance encodes the terrain normal — the height
gradient along the sun direction. A single light leaves the perpendicular gradient unobservable,
so the model learns the prior from the 0.5.3 paired supervision (`minimap_rgb` + `height_257`,
1,758 tiles — the only paired revision in the archive).

- Input: minimap RGB 256×256×3 in [0, 1].
- Output: height 257×257 in world yards (the network predicts `height / 100` at 256×256; the
  257th row/column is edge-padded at inference).
- Loss: L1 + gradient L1 + Laplacian L1. The gradient term is the correlation loss — the shading
  encodes the height gradient, so matching the gradient is what ties the image to the surface.

## Files

| File | Role |
|---|---|
| `data-harvester/src/harvester/v318/minimap_to_height.py` | `MinimapHeightUNet` (3→1, base 48, 4 levels), `build_minimap_input`, `height_loss`, `predict_height` |
| `data-harvester/scripts/v318_minimap_to_height_train.py` | operator-owned training on the 0.5.3 paired tiles; checkpoint + ONNX |
| `data-harvester/scripts/minimap_to_adt.py` | one-shot CLI: PNG → model → height NPZ → C# writer |
| `tools/inspect/WowViewer.Tool.Inspect/MinimapToAdtSupport.cs` | `inspect minimap-to-adt`: blank LK ADT + terrain patch + MCCV bake + validate |
| `data-harvester/tests/v318/test_minimap_to_height.py` | 4 tests |

## Operator training command (GPU, not run by the agent)

```powershell
cd I:/parp/parp-tools/wow-viewer/data-harvester
uv run python scripts/v318_minimap_to_height_train.py `
  --archive ../output/zarr/donor-archive `
  --out ../models/v318-minimap-to-height `
  --epochs 200 --batch-size 8 --device auto `
  --onnx-out ../models/v318-minimap-to-height/model.onnx
```

## One-shot inference

```powershell
cd I:/parp/parp-tools/wow-viewer/data-harvester
uv run python scripts/minimap_to_adt.py `
  --minimap ../test_data/original_development/World/Textures/Minimap/development_13_50.png `
  --model ../models/v318-minimap-to-height/model.pt `
  --tile-x 13 --tile-y 50 `
  --out ../output/tmp/minimap-to-adt/development_13_50.adt
```

## Smoke (untrained checkpoint — pipeline proof only)

| Step | Result |
|---|---|
| `v318_minimap_to_height_train.py --max-tiles 8 --epochs 1 --device cpu` | `paired tiles: 8 (train 6, val 2)`, `epoch 1/1 train=2.7548 val=0.3598`, checkpoint written |
| `minimap_to_adt.py --minimap development_13_50.png --model <smoke> --tile-x 13 --tile-y 50` | `{"verb":"minimap-to-adt","tile":"13_50","bytes":465091,"mccv":true,"valid":true,"issues":[],"warnings":[]}` |
| `pytest tests/v318/test_minimap_to_height.py` | 4 passed |
| `ruff check` on the new files | All checks passed |

**Honest limit**: the smoke checkpoint is 1 epoch on 8 tiles — the ADT is structurally valid and
MCCV-baked, but the height is not meaningful until the operator trains on the full 1,758-tile
paired set. No accuracy claim is made.
