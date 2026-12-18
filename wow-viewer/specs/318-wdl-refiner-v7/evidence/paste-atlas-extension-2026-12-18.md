# Paste atlas extension — all 4 donor revisions, all maps, MCVT + alpha (2026-12-18)

**Purpose**: extend the Spec 316 A6 / Spec 318 T047–T056 paste atlas to the remaining donor maps
and revisions. The previous atlases covered only 0.5.3 Azeroth and 3.0.1.8303 Northrend; the
2.0.0.5610 and 3.0.1.8334 revisions had none.

**Command family** (`cd wow-viewer/data-harvester`):

```powershell
uv run python scripts/v316_dataset.py pastes --archive ..\output\zarr\donor-archive `
  --rev-id <rev> --maps all --signal mcvt  --out ..\output\zarr\donor-archive\revisions\<rev>\pastes --apply
uv run python scripts/v316_dataset.py pastes --archive ..\output\zarr\donor-archive `
  --rev-id <rev> --maps all --signal alpha --out ..\output\zarr\donor-archive\pastes-alpha-<label> --apply
uv run python scripts/v316_dataset.py pastes-merge --archive ..\output\zarr\donor-archive `
  --atlas-dirs <rev atlases> --out ..\output\zarr\donor-archive\pastes --apply
uv run python scripts/v316_dataset.py pastes-merge --archive ..\output\zarr\donor-archive `
  --atlas-dirs <alpha atlases> --out ..\output\zarr\donor-archive\pastes-alpha --apply
```

## Code change — `_tiles_in_revision` scan

`catalog.parquet` is 424 MB / 21.6 M rows. `_tiles_in_revision` did
`pq.read_table(catalog).to_pylist()` (minutes and GBs of RAM per call), which would have made 8
atlas builds impractical. `harvester/v316/correlate.py` now projects only
`rev_id/map/tile_x/tile_y/present`, pushes the `rev_id` and `present` filters into the scan, and
dedupes with a vectorized `group_by` instead of Python dicts.

- Before: one inventory call did not finish in >4 minutes.
- After: `_tiles_in_revision(archive, 0.5.3 rev, None)` → **1,872 tiles in 0.15 s**.
- `uv run pytest tests/v316/test_pastes.py tests/v316/test_correlate.py -q` → **17 passed**.
- `uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py` → **All checks passed**.

## Per-revision atlases (all maps)

| Revision | Build | Maps | Tiles | Signal | Patterns | Instances | Blocks | Macro | Largest |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| `01M9Q6PN…` | 0_5_3_3368 | 9 | 1,872 | mcvt | 4,630 | 203,127 | 3,795 | 2,772 | 256 |
| `01M9Q6PN…` | 0_5_3_3368 | 9 | 1,872 | alpha | 22,116 | 56,317 | 2,162 | 1,737 | 256 |
| `01M9QB94…` | 2_0_0_5610 | 29 | 3,384 | mcvt | 25,181 | 424,538 | 4,792 | 3,581 | 256 |
| `01M9QB94…` | 2_0_0_5610 | 29 | 3,384 | alpha | 63,271 | 176,438 | 3,657 | 2,944 | 256 |
| `01M9QRGX…` | 3_0_1_8303 | 49 | 4,745 | mcvt | 23,810 | 650,630 | 10,477 | 6,822 | 256 |
| `01M9QRGX…` | 3_0_1_8303 | 49 | 4,745 | alpha | 72,898 | 276,659 | 9,076 | 6,190 | 256 |
| `01M9RAY7…` | 3_0_1_8334 | 49 | 4,745 | mcvt | 23,810 | 650,393 | 10,481 | 6,826 | 256 |
| `01M9RAY7…` | 3_0_1_8334 | 49 | 4,745 | alpha | 72,777 | 275,886 | 9,089 | 6,184 | 256 |

Per-tile signal availability (catalog, distinct tiles with the kind present):
0.5.3 `height_257` 1,863 / `normal_xyz` 1,872 / `alpha_256` 1,214;
2.0.0 `mcvt` 3,384 / `mcnr` 3,384 / `alpha_256` 2,292;
3.0.1 8303 and 8334 `mcvt` 4,745 / `mcnr` 4,745 / `alpha_256` 3,218.

## Cross-era merged rosetta atlases

| Atlas | Before | After |
|---|---|---|
| `pastes/` (MCVT+MCNR+MCLY) | 4,474 patterns / 156,415 instances / 5,739 blocks | **38,397 patterns / 1,928,688 instances / 15,408 blocks / 10,382 macro** |
| `pastes-alpha/` (alpha masks) | 11,514 patterns / 115,062 instances / 5,752 blocks | **96,993 patterns / 785,300 instances / 10,583 blocks / 7,269 macro** |

Block-size distribution in the merged atlases (the ≥4×4 donor-patch unit):

| Atlas | Blocks | ≥4×4 | exact 4×4 | area ≥16 chunks |
|---|---:|---:|---:|---:|
| `pastes/` | 15,408 | 4,715 | 82 | 5,172 |
| `pastes-alpha/` | 10,583 | 4,174 | 44 | 4,204 |

## Caveats

- `build_paste_atlas`'s default `--out` is `<archive>/pastes` (the shared merged dir), **not**
  `revisions/<rev>/pastes`. The first MCVT pass omitted `--out` and overwrote the shared dir; it was
  re-run with explicit `--out` to write the four per-revision atlases, then merged. Always pass
  `--out` for per-revision builds.
- Two 1-tile 3.3.5/smoke revisions were skipped: `01M9Q0BSYRZZEDFR3TRGDYAH49` (Kalimdor, 1 tile),
  `01MA17KATNKV94W58BAE6S4ZMQ` (Northrend, 1 tile). `01M9Q4QPBMWB3B8M2GBFDV16TZ` exists as a dir
  but is not registered in `revisions.parquet`.
- No matching, donation, ADT or writer change in this pass — atlas build only.

## Next

Query the extended `pastes/` + `pastes-alpha/` rosetta atlases for the development map's 4×4
chunk paste blocks (the match/donate step).
