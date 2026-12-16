# Amendment A5 — canvas-based alpha brush pattern matching (2026-12-16)

**Operator**: "it's literally blank and black tiles with no data. what the fuck use is this?!"

A2–A4 grouped chunks with **identical** alpha signatures, which can only find repeated flat
blankets (all-zero / all-255) — the blank/black contact sheet. A5 assembles a window of chunks
into a native-resolution alpha canvas per layer and matches the **canvas shape** at a constant
chunk offset. Uniform layers carry no shape and are excluded. No resizing, no minimap gate, no
texture-ID comparison.

## Files changed

- `data-harvester/src/harvester/v319/canvas_swaths.py` (new) — `assemble_layer_canvas`,
  `canvas_is_informative`, `canvas_signature`, `canvas_mae`, `canvas_mask_iou`, `canvas_phash`,
  `discover_canvas_windows`, `build_donor_canvas_index`, `query_canvas_window`. Reuses the
  PAINT1 parser and `NativePaint`/`NativeLayer` types from `native_swaths.py` (unmodified).
- `data-harvester/scripts/v319_canvas_swath_match.py` (new) — ledger + summary CLI.
- `data-harvester/scripts/v319_canvas_swath_contact.py` (new) — dev-vs-donor canvas contact sheet.
- `data-harvester/tests/v319/test_canvas_swaths.py` (new) — 9 tests including the A4
  uniform-blanket regression.
- `data-harvester/scripts/v319_alpha_informativeness_probe.py` — trailing newline only (ruff).

## Verification (exit codes)

| Command | Exit | Result |
|---|---|---|
| `cd wow-viewer/data-harvester && uv run pytest tests/v319 -q` | 0 | **85 passed** |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v319 tests/v319 scripts/v319_*.py` | 0 | **All checks passed** |
| `uv run python scripts/v319_canvas_swath_match.py --dev-paint-dir ../output/tmp/v319/dev-native-paint --donor-paint-dir ../output/tmp/v319/donor-301-native-wide --out ../output/tmp/v319/canvas-swath-ledger` | 0 | 11 candidates |
| `uv run python scripts/v319_canvas_swath_contact.py --ledger ../output/tmp/v319/canvas-swath-ledger/canvas-swath-ledger.parquet --dev-paint-dir ../output/tmp/v319/dev-native-paint --donor-paint-dir ../output/tmp/v319/donor-301-native-wide --out ../output/tmp/v319/canvas-swath-contact.png --top 12` | 0 | 11 rows |

## Bounded real run (466 dev tiles vs 20 wide donor tiles)

| Metric | Value |
|---|---|
| Windows scanned (position × layer) | 315,016 |
| Informative windows discovered | 9,752 (3.1%) |
| Candidates after shape gates | 11 |
| Top donor maps | `Northrend_36_28` (3), `Northrend_44_32` (3), `Northrend_36_16`, `Northrend_36_20`, `Northrend_40_16`, `Northrend_40_20`, `Northrend_40_32` (1 each) |

Top candidate: dev `development_48_24` window (9,8) layer 2 → `Northrend_40_20` window (8,6),
offset (+1,+2), canvas MAE **0.00166**, score 0.998, graded fraction 0.0173.

## Contact sheet — visual check

`wow-viewer/output/tmp/v319/canvas-swath-contact.png` (11 rows, 256×256 canvases per side).
Inspected directly: the canvases show **visible, textured brush shapes** (soft-edged blobs,
feathered patches, ring fragments) at matching relative positions on dev and donor sides —
not the uniform black/white blankets of A4. Raw MCAL alpha is faint (graded bytes typically
1–35), so the contact script applies a per-canvas 99th-percentile contrast stretch (labelled
on each panel) to make the shapes legible; the canvas bytes themselves are untouched and the
geometry is exactly 256×256 with no resizing.

## Why extra shape gates were needed

MAE over a mostly-transparent canvas is dominated by shared zeros: a large faint blob and a
small opaque speck can score MAE ≈ 0.004 while being completely different shapes. Without
gates the run produced 621 candidates whose contact sheet showed mismatched dev/donor shapes.
Two gates were added to `query_canvas_window` (both configurable, defaults in parentheses):

- `max_mass_delta` (0.25) — relative total-alpha-mass agreement.
- `min_mask_iou` (0.3) — IoU of the painted (`alpha > 0`) footprints.

With these gates the 621 candidates reduce to 11 whose footprints align. A regression test
(`test_shape_gates_reject_sparse_mae_false_positives`) locks in the failure mode.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| 4×4 chunks → 256×256, no resize | `test_assemble_layer_canvas_4x4_no_resize`; canvas length 65,536 and per-chunk 64×64 blocks verbatim |
| Uniform rejected, graded accepted | `test_canvas_is_informative_rejects_uniform_accepts_graded` |
| Synthetic brush spanning chunks | `test_discover_canvas_windows_synthetic_brush` |
| Constant-offset query | `test_constant_offset_query` (offset −3,−5, MAE 0) |
| A4 uniform blanket not returned | `test_a4_uniform_blanket_not_returned` |
| Contact sheet shows brush shapes | Direct visual inspection of `canvas-swath-contact.png` (see above) |

## Residual uncertainty / next bounded step

Yield is low (11 candidates from 315k windows) because a 4×4 canvas requires all 16 chunks to
agree; A4's byte-exact hits were single chunks. A bounded follow-up should re-run with
`--window 2` (128×128 canvases) to measure whether smaller windows recover more of the
A4 chunk-level hits, and have the operator eye-review the 11 current rows before any stitch
plan consumes them. No map, ADT or C# writer was touched.
