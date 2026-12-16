# Receipt — Deterministic photometric inversion smoke (2026-12-15)

**Status**: proof of concept only. The inversion converges photometrically but the recovered height is still rough; this is NOT an accepted terrain output.

## What landed

- `src/harvester/v318/inversion.py` — `clean_minimap_luma` (object footprints replaced by surrounding median, MCSH shadow applied), `invert_shading` (WDL fan initial condition, differentiable hillshade forward model from v50, affine gain/ambient refit each step, 545 WDL anchors restored every step, TV smoothness prior).
- `scripts/v318_invert.py` — CLI (`--minimap`, `--tile-inventory`, `--tile`, `--object-mask`, `--iterations`, `--azimuth`, `--elevation`, `--device`, `--apply`).
- `tests/v318/test_inversion.py` — 2 tests (object masking, convergence + anchor exactness).

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `uv run pytest tests/v318 -q` | 0 | `16 passed` |
| `uv run ruff check src/harvester/v318 tests/v318 scripts/v318_*` | 0 | `All checks passed!` |
| `v318_invert.py --tile 0_2 --iterations 20 --device cpu --apply` | 0 | photometric MAE 0.293, `converged: false` |
| `v318_invert.py --tile 0_2 --iterations 300 --device cpu --apply` | 0 | photometric MAE **0.083**, `converged: true` |

## Honest result on tile 0_2

| Metric | Value |
|---|---:|
| Photometric MAE (rendered shade vs clean minimap luma) | 0.083 (converged) |
| Height MAE vs Museum | 3.82 yd |
| Height RMS vs Museum | 5.20 yd |
| Height range | −30.2…76.5 yd (Museum −24.5…69.8) |
| Mean abs Laplacian | 6.50 (Museum 0.42) |
| Max Laplacian | 59.27 |

**The inversion matches the shading but does not yet produce a sane height field.** The inverse problem is underdetermined: many height fields share the same hillshade. The TV prior at `tv_weight=0.002` is too weak, and the fixed 45°/45° lighting is a guess, not the tile's actual LIT/Light DBC lighting. This is exactly why the amendment proposed lighting inference first and the learned model as a bounded refiner.

## Next bounded steps (per amendment)

1. Wire `MinimapShadingMatch` / `MinimapLightingProvenance` to supply per-tile azimuth/elevation instead of the fixed 45°/45°.
2. Raise TV weight and add a WDL-fan attraction term; measure whether height MAE vs Museum drops below 2 yd while photometric MAE stays < 0.12.
3. Use the v316 object masks from MDDF/MODF footprints on real tiles (the smoke run had no object mask).
4. Only if inversion still diverges, train the 30M ONNX model as a bounded residual refiner on the clean light variant.

No training was run. No depth maps were regenerated. No viewer proof.
