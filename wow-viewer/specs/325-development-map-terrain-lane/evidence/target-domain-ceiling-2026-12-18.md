# Target-Domain Ceiling Receipt (Spec 325 T008)

Measured 2026-12-26 (receipt filename retains the Spec 325 task date). Read-only measurement over the development map's own 352 non-empty root ADTs + paired minimaps; no datastore, no MPQ, no ADT written, no training.

**Command**: `cd wow-viewer/data-harvester && uv run python -u scripts/v325_development_minimap_ceiling.py --progress --out-json ../output/tmp/v325-ceiling-2026-12-26.json` — exit 0.
**Focused tests**: `uv run pytest tests/v60/test_development_tile_loader.py tests/v60/test_development_minimap_ceiling.py -q` → `7 passed`; `uv run ruff check` on all four new files → `All checks passed!`.

## Protocol

- 352 paired root ADTs; 79 flat (`height.std() < 1e-3`) skipped; **273 non-flat tiles measured**, 0 load failures.
- Raw luma `0.299R + 0.587G + 0.114B`; alpha-decoupled shadow via `MinimapShadowStripper(inpaint_scales=3, iterations=50).strip_and_inpaint(..., normalize_albedo=True, alpha_mask=...)`; mean object-energy attenuation `0.8848`.
- Deterministic 20% calibration (55 tiles, every 5th in sorted tile order) / 80% held-out (218 tiles). Best light direction selected on calibration raw luma vs true hillshade: **azimuth 225°, elevation 45°**, calibration r = `0.3018`.
- True hillshade from `render_hillshade_torch` + `sun_vector_torch`; high-pass = `x - box_blur(x, k=9, replicate)`; Pearson per tile, then mean/median/fraction ≥ 0.7.

## Held-out correlations (218 tiles)

| Signal vs target | Raw mean | Raw median | Raw frac ≥ 0.7 | High-pass mean | High-pass median | High-pass frac ≥ 0.7 |
|---|---:|---:|---:|---:|---:|---:|
| raw luma vs hillshade | 0.2895 | 0.2304 | 0.1239 | 0.2292 | 0.2059 | 0.0092 |
| **shadow signal vs hillshade** | **0.3259** | **0.3329** | **0.0917** | 0.2195 | 0.1958 | 0.0046 |
| raw luma vs height | −0.1294 | −0.1044 | 0.0321 | −0.1243 | −0.0596 | 0.0000 |
| shadow signal vs height | −0.1253 | −0.0802 | 0.0046 | −0.0972 | −0.0769 | 0.0000 |

Full-set (273 tiles) agrees: shadow vs hillshade raw mean `0.3350` (median `0.3504`), raw luma vs hillshade raw mean `0.2920`, shadow vs height raw mean `−0.1138`.

Subsets: with `_tex0` alpha (57 non-flat tiles) shadow vs hillshade raw mean `0.3171`; without alpha (216) `0.3398`.

## Controls (held-out)

| Control | Mean Pearson |
|---|---:|
| shuffled tile pairs (shadow vs hillshade) | −0.0090 |
| wrong-tile pairs (shadow vs hillshade) | +0.0091 |

The measured `0.3259` is genuine target-domain signal (controls ≈ 0), but far below the `r ≥ 0.7` gate.

## Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| US2 AC1 — raw luma and shadow signal vs hillshade and height, raw and high-pass | table above; `per_tile` in `output/tmp/v325-ceiling-2026-12-26.json` | PASS |
| US2 AC2 — mean, median, fraction above gate, shuffled and wrong-tile controls | table above + controls | PASS |
| US2 AC3 — receipt written, no datastore, no training | this file; only `output/tmp/v325-ceiling-2026-12-26.json` written; no zarr/v60 store, no checkpoint | PASS |
| FR-004 / SC-001 | 273 measured tiles, 8 metric columns, controls | PASS |

Proof boundary: read-only measurement + focused tests. No training, no GPU job, no viewer proof.
