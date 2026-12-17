# PAINT1 review and early-era development restoration

## Restoration target and donor order

Use the surviving `original_development` map as the target and fill an evidenced tile, region,
or missing signal with matching `0.5.3` or exact `2.0.1` terrain. Existing authored tiles supply
controls and boundary context. A later 3.0.1 match can test mechanics or support a comparison.
A development-to-3.0.1 comparison would apply selected restored development pieces to a
separate overlay at their matched 3.0.1 coordinates.

The checked TBC library contains 2.0.0.5610, 2.0.0.5665, and 2.4.3.8606. The archive has
`2_0_0_5610` and no `2_0_1_*` revision. Use the available 0.5.3.3368 client and its complete
archive revision `01M9Q6PN7KG4SZ52Q2EQY2XEXE` first. An exact 2.0.1 root needs its own build
identity and evidence before comparison. [Public client build table](https://warcraft.wiki.gg/wiki/Public_client_builds)

## The surviving snapshot

The original directory has 466 root ADTs, 333 `_tex0` companions, 426 `_obj0` companions, and
616 PM4 files. Each family contains the same **114 zero-byte coordinates**. Comparison of the
coordinate sets found zero differences and C# `WdtTileIndexReader` found **0 of 114** indexed by
the original WDT. Whole file families were withheld at these coordinates. That pattern supports
filtering or packaging as an explanation. The missing bytes cannot identify the terrain or
establish who removed it and when.

`Format-Hex -LiteralPath development_13_29.pm4 -Count 12` read
`52 45 56 4D 04 00 00 00 10 30 00 00`. The earlier census measured `12304` (`0x3010`)
in all 502 nonempty PM4s. Titi places it between public 3.3.5 builds `12213` and `12340` and
identifies the surviving Cataclysm split ADTs as newer than the PM4 bake. The pathing and terrain
containers document different stages of the snapshot. The terrain lineage still needs local
evidence for each recovery. An accidental level-designer build shipment remains an operator
hypothesis. [Titi's current PM4 reference](https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md) ·
[Census](../../279-decode-pm4-format/evidence/phase-1-raw-04-2026-10-20.md#headerchunk-census) ·
[Logged upstream diff](../../279-decode-pm4-format/evidence/2026-12-17-development-provenance-pm4-upstream.diff)

## What PAINT1 can establish

- Keep the terrain and minimap matchers, contiguous swath matches, and the native paint shape
  checks as evidence for selecting a source and its transform. PAINT1 stores decoded masks.
  Donor layer texture paths and the final encoded MCAL come from the source format and the C#
  transfer path. Alpha PAINT1 can use an upsampled fallback, so record whether the full-resolution
  field was present on each source.
- The six native PAINT1 leads in the T011 rerun all have authored development roots. Their
  provenance can qualify the matcher, for example `development 2_0` from 0.5.3 Azeroth `2_0`.
  The lookalike `31_49` scored 0.92980 against the correct source's 0.94992. A C# comparison
  found zero byte-identical decoded layer masks among 717 comparisons for the correct source.
  Paint similarity supports lineage. A write needs a missing target channel and its exact
  accepted footprint. [Native results](native-match.md)
- The current matcher sorts revision names and retains the last one per build. The one-tile
  3.0.1 smoke revision `01MA17KATNKV94W58BAE6S4ZMQ` displaced complete revision
  `01M9QRGXMW9T126DWCSXC910ZB`. The selected Northrend index had just `40_16` of 736 donor
  tiles. All 736 PAINT1 files were present, so the previous result cannot establish Northrend-wide
  absence. The latest preservation run needs no new donor harvest for this diagnosis.
  [Revision selector](../../../data-harvester/src/harvester/v319/paint_regions.py#L346) ·
  [Smoke revision receipt](../../323-epic-harvest-path-consolidation/evidence/single-path.md)
- Pin a complete revision per build and key native dumps by build, map, and coordinates. The
  current native lookup uses only map and coordinates. For 0.5.3 the complete revision has 1,872
  native dumps and 1,214 catalog-present `alpha_256` tiles. Of those, 1,213 have physical alpha
  chunks and one has a catalog-verified all-zero fill. Use catalog presence and verified
  readback, since a sparse absent read can also return zeros. The existing C# readers accept
  explicit revisions and parse PAINT1. A read-only search command that pairs them remains open.

## First early-era candidate

**Development `62_2` from 0.5.3.3368 Azeroth `29_52`.** The original development WDT indexes
this slot. Its root ADT and split companions are absent. Existing C# readers rechecked the
matching 256×256 minimaps and 545 WDL samples at the exact archived address.

| Check | Observed result |
|---|---|
| Development `62_2` ↔ Azeroth `29_52` | Full RGB correlation `0.97575`, WDL range 28–123 yards on both sides, relative elevation offset `−0.031` yards, residual MAE `0.061` yards |
| Authored neighbor `62_1` ↔ Azeroth `29_51` | Same `(+33, −50)` tile offset, full RGB correlation `0.98760`, residual WDL MAE `0.565` yards |
| Alternative `20_29` ↔ Kalimdor `29_22` | Poor height corroboration despite a strong minimap. Residual WDL MAE `32.986` yards |
| Read Azeroth `29_52` through `MpqArchiveCatalog.ReadFile` and `AlphaWdtReader.TryReadTile` | Original 0.5.3 Alpha WDT resolves. 257×257 height grid, native 1024×1024 alpha pack, 9 textures, 663 doodad placements and 10 WMOs |
| Convert the source in memory with `AlphaToLkConverter.ConvertTile(tile, 29, 52)` and compare to source PAINT1 | 256 converted chunks, 126 layer-count differences, 220 texture-stack differences, and 576 of 576 comparable overlay masks differ |
| Scan original placement IDs with `AdtPlacementReader.Read` | All 664 nonempty root and object files checked, 673 unique donor IDs, zero collisions |

The tracked lineage report recovers all 30 earlier 0.5.3 blank candidates from the prior run
(9 Azeroth, 19 Kalimdor, 2 Kalidar). The missing historical transfer JSON does not prevent
individual rechecks. The first candidate above passed both signals. [Lineage report](../../318-wdl-refiner-v7/evidence/minimap-donor-full-report-2026-12-16.md) ·
[Initial withheld cohort](../../318-wdl-refiner-v7/evidence/t061-donor-tile-transfer-2026-12-16.md)

The Alpha WDT reader exposes native paint in the correct chunk order. The existing converter
reads the transposed layer arrays and the coarse pack. It also needs a transfer entry point
with distinct target and donor coordinates. For T013 reuse the native masks exposed by
`AlphaTileData.ToTileLoadResult`, encode LK paint with correct layer flags and offsets, and
preserve placement references while converting in source coordinates before rebasing. Verify
native paint, terrain position, object position and bounds, structural validity, and unchanged
base files on the one selected target. For partial swaths, reuse the selected-footprint work
in Spec 315 before any real write. [Native conversion surface](../../../src/core/WowViewer.Core/Maps/AlphaTileData.cs#L249) ·
[Current Alpha converter](../../../src/core/WowViewer.Core.IO/Maps/AlphaToLkConverter.cs#L221) ·
[Selected-footprint tasks](../../315-donor-brush-matcher/tasks.md)

## Later-donor engineering control and agent execution

The agent ran the one-tile original MPQ read and file checks through the existing C# tooling.
The new draft earlier-era criteria supersede this candidate for historical restoration.
The retained control is under `output/tmp/v319/development-34_44-t013-2026-12-17/later-donor-diagnostic`.

| Command or API | Result |
|---|---|
| `dotnet $inspect development-chunk-stitch --plan $work/stitch-plan.json --client-root $client301 --out $work/staged` with `map_name=development` and Northrend `27_25` → `34_44`, `byte-copy` | Exit 0, one tile, 256 MCNKs, zero position or raw MCAL/MCLY differences against the MPQ donor. Staged hash `D48E6BA1BE1A475937323C33FCC97BA4DE791166ED6F128AEF030B167FF307EE`. |
| C# `PhaseCompositionPolicy.TileOffsetToWorldTranslation(7,19,1600/3)` and `AdtPlacementEditor.Apply` | 744 MDDF and 15 MODF moved, including WMO bounds. Only placement position and bound fields changed. Layout and the other 265 top-level payloads matched exactly. All 759 donor IDs were absent from the original placement IDs. |
| `dotnet $inspect adt validate --input $work/with-placements/development_34_44.adt` and SHA-256 comparison of the copied base | Exit 0, `files=1 passed=1 FAILED=0`, 4,165 original World files identical and one diagnostic ADT added. Diagnostic ADT SHA-256 `AFFC19922F3DEE24F8FC5C42FB4B3A9FF91A76830F79C75DD2A181921D87832D`. |

The agent connected to mShip at `http://localhost:8095/mcp` and ran two `vlm_chat` reviews
using `qwen4-35b-a3b-deckard-q4-k-m` on `qwen4-local`. Receipts
`ac8ee64fe87943edb8190e4a3c31107b` and `0f82680f24764bf58d48d391d8d3bc35` returned HTTP 200.
The model's advice exposed useful paint and footprint checks. Its proposals also confused
the 0.969 minimap observation with a paint threshold and confused donor coverage with a write
set. The measured findings above determine the plan. The two other focused reviews used the
inherited Codex model because the prescribed OpenRouter model was unavailable.

Bounded MPQ reads, comparisons, staging, and structural checks are agent work. The live viewer
verdict remains open.
