# Canvas-swath assembly — first `northrend_prealpha` map from alpha brush matches (2026-12-16)

**Operator**: "the outputs are all maybe's... let's push and see where this takes us."

## Pipeline

1. `v319_canvas_swath_match.py --window 2` over 466 dev tiles vs 20 native 3.0.1 donor dumps:
   419,400 windows scanned, 10,661 informative, **649 candidates**.
2. `v319_canvas_swath_plan.py` → `canvas-swath-plan-w2.json`: best candidate per chunk
   (score, then MAE); uncovered chunks = `no_candidate` holes. **16 tiles, 429 sourced chunks**.
3. `development-chunk-stitch --plan ... --archive ... --chunkdump-dir ...` →
   `output/exports/northrend-prealpha-canvas/`: 16 ADTs (chunk-stitch mode), WDT, WDL,
   `manifest.parquet`.

## Verification

| Command | Exit | Result |
|---|---:|---|
| `v319_canvas_swath_match.py --window 2` | 0 | 649 candidates |
| `v319_canvas_swath_plan.py` | 0 | 16 tiles, 429 sourced chunks |
| `development-chunk-stitch` | 0 | 16/16 written, validation_failures=0 |
| `adt validate --input-dir .../northrend-prealpha-canvas` | 0 | passed, FAILED=0 |
| two-run SHA-256 | 0 | 16/16 identical |

## Honest limits

- 429 of 4,096 chunks sourced (10.5%); the rest are flat holes. This is a first "maybe" map for
  the operator's eye, not a finished reconstruction.
- Donor coverage is 20 native 3.0.1 tiles; widening the donor dump set will raise yield.
- No minimap export; no placements on chunk-stitch tiles (zarr mddf/modf gap).
- Viewer verdict is operator-owned.
