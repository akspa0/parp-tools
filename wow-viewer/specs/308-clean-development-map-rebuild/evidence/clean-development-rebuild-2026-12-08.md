# Clean development map rebuild — 2026-12-08

**Type:** §9.2 receipt. **Owning spec:** 308 (`T010`–`T034`, `T040`).
**Code:** `src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs`
(`MergeWithDevelopmentTerrain`, `PatchTerrainFromDevelopment`, `ReadDevelopmentAdtHeights`,
`CountWdtTiles`, interleaved `McvtToDense`/`EncodeNormals` fix),
`tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs`
(`clean-development-map`), `tests/WowViewer.Core.Tests/CleanDevelopmentMapTests.cs`.
**Probes:** `data-harvester/scripts/map_source_audit_probe.py`,
`verify_clean_development.py`, `diff_adt_bytes.py`, `debug_mcvt_order.py`.

## Operator instruction

> "you may have been patching a bad, fake wowmuseum development map. I need you to build a clean
> new map folder with all the patches applied to fix the bad tiles and patch them properly as you
> did in the last major pm4 work."

Scope confirmed as option A: Museum base (1,496 WDT tiles), replace MCVT/MCNR from the real
development ADTs on all 352 overlapping tiles, then ghost-tile + MH2O + trim, byte-level patch,
everything else preserved.

## Premise audit (T001)

`map_source_audit_probe.py` (exit 0): 352 tiles, 13,066,240 chunk-vertex comparisons, 98.13%
within 0.1 yd, 330/352 faithful, 9 bad tiles. The Museum is **not** fake terrain. Receipt:
[`premise-audit-2026-12-08.md`](premise-audit-2026-12-08.md).

## Format correction found during the build

The development root ADT uses reversed fourCC tags (`REVM`/`RDHM`/`KNCM`/`TVCM`/`RNCM`) but its
MCVT is the **same interleaved order as LK** and is stored **relative** to the MCNK base height at
`+0x70`. It is not the grouped/absolute alpha layout. Measured on tile `0_0`:
`devRaw + devBase == museumAbsolute` exactly; a grouped reorder scrambles it (MAE 2.8M yd).
The MCNK `ofsHeight`/`ofsNormal` fields are relative to the MCNK payload and already point at the
data (no `+8`). The earlier `Pm4StretchedSurfaceVerticalExtentProbe` alpha detection
(`REVM`/`RDHM`) is too broad for this corpus; it is not used by the builder.

## Commands and exit status

```
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
  -> 0 Error(s)

dotnet run --project tools/inspect/WowViewer.Tool.Inspect -c Debug -- \
  pm4-investigation clean-development-map \
  --museum test_data/WoWMuseum/335-dev/World/Maps/development \
  --dev-adt test_data/development/World/Maps/development \
  --pm4-src test_data/development/World/Maps/development \
  --out output/exports/clean_development --map development
  -> exit 0

dotnet run --project tools/inspect/WowViewer.Tool.Inspect -c Debug --no-build -- \
  adt validate --input output/exports/clean_development
  -> exit 0

uv run python scripts/verify_clean_development.py
  -> exit 0

dotnet test ... --filter "FullyQualifiedName~Pm4|~Mprr|~HybridTerrain|~CleanDevelopmentMap"
  -> Passed! Failed: 0, Passed: 71, Total: 71
```

## Build output

```
output: output/exports/clean_development
  museum tiles: 2303
  development ADTs: 466
  tiles patched from development terrain: 405
  museum-only tiles copied verbatim: 1898
  chunks terrain replaced: 1992
  chunks kept: 88120
  ghost tiles rebuilt from PM4 links: 37
  ghost tiles without link geometry: 22
  PM4 files copied: 616
  WDT tiles: 2297
```

53 development ADTs are zero-byte placeholders (`development_10_18.adt`, `32_58..35_61`,
`51_43..58_46`, etc.); those tiles keep the Museum terrain and are reported as warnings.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| SC-001 100% validate | `files=2303 passed=2303 FAILED=0` |
| SC-002 non-mesh byte identity | `non-mesh byte identity: 2302/2303 tiles clean`; the one difference is `61_2` (3 bytes in `MHDR.ofsMH2O`, the pointer for the appended MH2O chunk) |
| SC-003 9 bad tiles exact | `within 0.01 yd: 13066240/13066240 (1.0000)`, `mean |dZ| 0.000000`, `max 0.000061`; all 9 bad tiles `mean |dZ| = 0.000000` |
| SC-004 reproducible | two runs, 2,994 files each, `differing=0 missing=0` (SHA-256) |
| SC-005 ghost tiles | 37 rebuilt, 22 without link geometry; non-mesh bytes preserved on all of them |
| T011 unit test | `CleanDevelopmentMapTests` passes: dev absolute 25 yd written as `25 - 10 = 15` relative, MCNK header and MTEX byte-identical, trailing zeros stripped |

## What this settles

- **Settles:** the clean folder's terrain is the real development terrain on all 352 overlapping
  tiles, bit-exact (max 0.000061 yd), including the 9 previously-bad tiles.
- **Settles:** every non-mesh byte is preserved except the one required `MHDR.ofsMH2O` pointer.
- **Settles:** the output validates 100% and is byte-reproducible.
- **Settles:** the Museum is a faithful base, not fake terrain; the defect was 9 tiles plus the
  missing dev-only tiles (out of scope).
- **Does not settle:** runtime/visual behaviour. No viewer, GPU or client proof is claimed.
- **Does not settle:** the 61 dev ADTs outside the WDT (`13..24 x 53..57`, `63_59`).

## Residual gaps

- The 53 zero-byte development ADTs keep Museum terrain; they need a real source.
- The 22 geometry-less ghost tiles keep Museum terrain.
- The `Pm4StretchedSurfaceVerticalExtentProbe` alpha detection should be revisited (it treats any
  `REVM` file as grouped/absolute, which is wrong for this corpus).
