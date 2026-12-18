# Chunk ledger + stitch plan over the extended paste atlas (2026-12-18)

**Purpose**: match the development map's chunk paste signatures against the extended cross-era
rosetta atlases (`pastes/` 38,397 patterns / 1,928,688 instances; `pastes-alpha/` 96,993 / 785,300)
and build the Spec 319 stitch plan.

## Dev dumps (re-generated; `output/tmp` was cleaned on 2026-12-17)

| Command | Result |
|---|---|
| `inspect adt chunk-dump --input-dir .../original_development/World/Maps/development --output-dir wow-viewer/output/tmp/v319/dev-chunkdump` | `written=466 skipped=0` |
| `inspect adt alpha-dump --input-dir ... --output-dir wow-viewer/output/tmp/v319/dev-alpha` | `written=57 skipped=276` |

## Ledger performance fix (`harvester/v319/chunkledger.py`)

The first bounded ledger run (>15 min, killed) was dominated by materializing whole instance lists
and whole-table `to_pylist()`:

- `load_atlas`: column-wise Arrow read + per-pattern sort instead of `pq.read_table().to_pylist()`
  over ~2.7 M instance rows.
- `merge_atlases`: no per-pattern `set()` when a pattern id is not in both atlases.
- `query_chunk_channel`: only the per-pattern smallest `shortlist_cap` addresses are added to the
  candidate set. This is behaviour-preserving: `ranked = sorted(candidates)[:shortlist_cap]`, and an
  address outside its own pattern's smallest `K` cannot be in the global smallest `K`.

After the fix: 4-tile bounded run → **42.7 s** (3,072 rows, 1,537 scored). Tests:
`pytest tests/v319/test_chunkledger.py` 35 passed; `ruff check` clean.

## Full ledger — 466 tiles, 256 chunks, 3 channels

```powershell
cd wow-viewer/data-harvester
uv run python scripts/v319_chunk_ledger.py `
  --archive ..\output\zarr\donor-archive `
  --dev-chunkdump-dir ..\output\tmp\v319\dev-chunkdump `
  --dev-alpha-dir ..\output\tmp\v319\dev-alpha `
  --atlas ..\output\zarr\donor-archive\pastes `
  --alpha-atlas ..\output\zarr\donor-archive\pastes-alpha `
  --out ..\output\tmp\v319\chunk-ledger.parquet `
  --verdicts-out ..\output\tmp\v319\chunk-verdicts.parquet
```

| Metric | Value |
|---|---:|
| Tiles | 466 |
| Rows (466 × 256 × 3) | 357,888 |
| Scored (all exact) | 16,993 |
| `mcvt` scored | 15,627 |
| `alpha` scored | 1,366 |
| `mcnr` scored | 0 (`absent_signal:mcnr` 119,296) |
| Rejected | `absent_signal:alpha` 104,704 · `absent_signal:mcnr` 119,296 · `below_gate` 48,436 · `degenerate` 68,459 |
| Verdicts | `sourced` 15,581 · `contested` 706 · `hole` 103,009 |
| `inconsistent_region` | 16,776 |

Top donor maps (scored rows): Azeroth 16,246 · Kalimdor 459 · EmeraldDream 101 · Expansion01 95 ·
Nexus80 79 · Northrend 13. Donor builds: `0_5_3_3368`, `2_0_0_5610`, `3_0_1_8303`, `3_0_1_8334`.

## Stitch plan

```powershell
uv run python scripts/v319_stitch_plan.py `
  --ledger ..\output\tmp\v319\chunk-ledger.parquet `
  --verdicts ..\output\tmp\v319\chunk-verdicts.parquet `
  --out ..\output\tmp\v319\stitch-plan.json --map-name development
```

| Metric | Value |
|---|---:|
| Tiles placed | 215 |
| — `byte-copy` | 168 |
| — `chunk-stitch` | 47 |
| Tiles skipped | 251 |
| Chunks sourced | 16,287 |
| Chunks hole | 38,753 |

## Problems found before donation

1. **Donor dominance.** All 168 `byte-copy` tiles point at the single donor tile
   `0_5_3_3368 / Azeroth / 25_56` (the same generic repeating chunk signatures noted in the
   `chunk-ledger-bounded-2026-12-16.md` limit). Exact-hash identity alone is not provenance; the
   byte-copy decision needs an offset/consensus or rarity gate.
2. **`byte-copy` cannot read an Alpha donor.** `WriteByteCopyTile` resolves a loose
   `World\Maps\<map>\<map>_<x>_<y>.adt` from the client MPQs; the 0.5.3.3368 donor is an Alpha
   monolithic WDT, not a loose LK ADT. Those 168 tiles would fail at assembly.
3. The **47 `chunk-stitch` tiles (16,287 sourced chunks)** are the real paste donation — each
   chunk is a `(rev, map, tile, chunk)` source or a named hole, consumed by
   `inspect development-chunk-stitch --archive ... --chunkdump-dir ...`.

No ADT/map was written in this pass.

## Donation — 47 chunk-stitch tiles written (2026-12-18)

The 168 `byte-copy` tiles were dropped (Alpha donor has no loose LK ADT); the plan was filtered to
the 47 `chunk-stitch` tiles (`stitch-plan-chunk-stitch.json`) and assembled:

```powershell
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll `
  development-chunk-stitch `
  --plan wow-viewer/output/tmp/v319/stitch-plan-chunk-stitch.json `
  --out wow-viewer/output/tmp/v319/remix-chunk-stitch-2026-12-18 `
  --archive wow-viewer/output/zarr/donor-archive `
  --chunkdump-dir wow-viewer/output/tmp/v319/dev-chunkdump
```

```json
{"plan_tiles":47,"tiles_written":47,"by_status":{"written":47},"by_mode":{"chunk-stitch":47},
 "chunks_sourced":4515,"chunks_hole":7517,"validation_failures":0,"failures":[]}
```

Three C# fixes were needed in `DevelopmentChunkStitchSupport.cs`:

1. **Build id → revision id.** The plan records the donor `build_id` (`0_5_3_3368`), the archive is
   addressed by revision id (`01M9Q6PN…`). `DonorTileSignals.Read` now resolves through
   `revisions/<rev>/zarr.json` `attributes.build_id`, picking the matching revision with the most
   tiles (a 1-tile `01M9Q4QP…` dir shares `0_5_3_3368`).
2. **Dense `height_257` fallback.** 0.5.3 has no per-chunk `mcvt`; `ReadChunkMcvt` now samples the
   145 packed chunk vertices from `height_257` and returns them relative to the chunk's base height.
3. All tile-level signal reads use the resolved revision id (not the raw build id).

Validation: `adt validate` on the output dir → `files=47 passed=47 FAILED=0`; `map inspect` on
`development_1_0.adt` → `textures=10 mcly=25 mcal=1 totalLayers=27 maxLayers=3 hasMh2o=True
hasMtxf=True mcvt=256 mcnr=256`; manifest 12,079 rows (12,032 chunk + 47 tile).

## Artifacts

- Dev dumps: `wow-viewer/output/tmp/v319/dev-chunkdump/` (466), `dev-alpha/` (57)
- Ledger: `wow-viewer/output/tmp/v319/chunk-ledger.parquet`, `chunk-verdicts.parquet`
- Stitch plan: `wow-viewer/output/tmp/v319/stitch-plan.json`, `stitch-plan-chunk-stitch.json`
- Donated map: `wow-viewer/output/tmp/v319/remix-chunk-stitch-2026-12-18/` (47 ADTs + WDT/WDL + manifest)
- Atlas: `wow-viewer/specs/318-wdl-refiner-v7/evidence/paste-atlas-extension-2026-12-18.md`
