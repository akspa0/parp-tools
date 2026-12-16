# Receipt — Phase C: clean-signal corpus extension + operator-owned training command (2026-12-16)

**Status**: Phase C source/evidence level landed. The `v318` corpus builder now stores the
`clean_light_variant` and per-tile lighting parameters; the spec is amended with the measured
Phase B failure and the bounded-residual refiner scope; the operator-owned GPU training command
is prepared in the quickstart. **No training was run** (operator-owned).

## Changes

- `specs/318-wdl-refiner-v7/spec.md` — **Amendment A1**: records the Phase B failure (mean
  Laplacian 2.57 vs Museum 0.20; mean height MAE 1.24 yd on 6 real-terrain tiles) and the
  refiner scope (input = clean light variant + lighting params + WDL lattice; output = bounded
  residual on the WDL fan / deterministic height, anchors exact, Laplacian spike gate).
- `data-harvester/src/harvester/v318/corpus.py`:
  - `compute_clean_light_variant(signals, mccv_rgb)` — `divide_albedo(clean_minimap_luma(minimap),
    mccv_luma)` at `(256,256)`; `None` when the tile has no MCCV albedo.
  - `attach_lighting(lighting_dir, map_name, tile_x, tile_y)` — reads
    `lighting_<x>_<y>.json` / `<map>_<x>_<y>.json` via `load_lighting_match`; returns
    `(azimuth, elevation, source)` or `(None, None, "absent")`.
  - `build_corpus(..., lighting_dir=None)`; manifest columns `clean_light_status`,
    `lighting_azimuth_deg`, `lighting_elevation_deg`, `lighting_source`; payload gains
    `clean_light_variant` when present.
- `data-harvester/scripts/v318_build_corpus.py` — `--lighting-dir` flag.
- `data-harvester/tests/v318/test_corpus.py` — 2 new tests (clean light + lighting attached;
  absent statuses recorded, never fabricated).
- `specs/318-wdl-refiner-v7/contracts/corpus-sample.md` — documents the new fields (Amendment A1).
- `specs/318-wdl-refiner-v7/quickstart.md` — §1 `--lighting-dir`, §1a C# `lighting-match`
  command, §2 Phase C operator-owned retrain command.

## Verification

| Command | Exit | Result |
|---|---:|---|
| `uv run pytest tests/v318 -q` | 0 | 21 passed |
| `uv run ruff check src/harvester/v318 tests/v318 scripts/v318_build_corpus.py scripts/v318_invert.py` | 0 | All checks passed |

## Operator-owned next step (not run by the agent)

```powershell
cd I:/parp/parp-tools/wow-viewer/data-harvester
uv run python scripts/v318_build_corpus.py --archive ../output/zarr/donor-archive --out ../output/tmp/v318/corpus --depth-dir ../output/tmp/v318/depth --lighting-dir ../output/tmp/v318/lighting --apply
uv run python scripts/v318_train.py --corpus ../output/tmp/v318/corpus --out ../models/v318 --epochs 500 --batch-size 4 --device auto --onnx-out ../models/v318/model.onnx
```

The lighting JSONs are produced per tile by `inspect adt lighting-match` (quickstart §1a). The
corpus builder records `lighting_source: absent` / `clean_light_status: absent` for tiles without
a usable record; nothing is fabricated.

## Honest limits

- No training was run; no real model was retrained; no inference/rebuild/validate proof on the
  Phase C model; no viewer verdict.
- The corpus builder reads `mccv_rgb` from the donor archive when present; the development map's
  authored MCCV lives in the Museum ADTs, not the donor archive, so the clean light variant is
  only populated for archive tiles that carry `mccv_rgb`.
- The lighting JSONs are per-tile files; the operator must generate them for the corpus tiles
  before the corpus build.
- No depth maps were regenerated.
