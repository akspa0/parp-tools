# T013 — Alpha donor transfer: 0.5.3.3368 Azeroth `29_52` → development `62_2`

**Date**: 2026-12-17
**Spec**: 321 Epic — Native Client Signal Path, US3 T013
**Donor**: 0.5.3.3368 Azeroth `29_52` (monolithic Alpha WDT, read through `MpqArchiveCatalog` + `AlphaWdtReader`)
**Target**: development `62_2` (evidenced missing whole tile)
**Tile offset**: target − donor = `(+33, −50)`
**World translation**: `PhaseCompositionPolicy.TileOffsetToWorldTranslation(33, −50, 1600/3)` = `(−17600, +26666.666)`

## What changed

- `wow-viewer/src/core/WowViewer.Core.IO/Maps/AlphaToLkConverter.cs`
  - Prefers the native `McalAlphaPackFull` (1024×1024×4, 64 px/chunk) over the 256×256 downsample.
  - Reads `MclyLayerMask` / `MclyTextureIds` as `[cx, cy, l]` (was transposed `[cy, cx, l]`).
  - Reads `HoleMask` as `[cx, cy]` (was transposed `[cy, cx]`).
  - Encodes overlay layers with MCLY flag `0x100` (uncompressed 4096-byte alpha) and sequential offsets `0, 4096, 8192, …`.
  - Fixes MCRF doodad/WMO chunk assignment to the chunk's world bounds.
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentAlphaDonorTransferSupport.cs` (new)
  - `development-alpha-donor-transfer` command: reads the Alpha WDT tile, converts in donor coordinates, relocates MCNK positions to the target tile, translates MDDF/MODF positions and WMO bounds with `AdtPlacementEditor.Apply`, writes the staged ADT.
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Program.cs` — command registration + usage line.
- `wow-viewer/tests/WowViewer.Core.Tests/AlphaToLkConverterTests.cs` (new) — 3 native-paint encoding tests.

## Build and focused tests

```powershell
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
```

```
    594 Warning(s)
    0 Error(s)
```

```powershell
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~AlphaToLk|FullyQualifiedName~DevelopmentChunkStitch|FullyQualifiedName~AdtWriterByteEquality"
```

```
Passed!  - Failed:     0, Passed:    26, Skipped:     0, Total:    26, Duration: 1 s - WowViewer.Core.Tests.dll (net10.0)
```

```powershell
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~AlphaToLkConverterTests"
```

```
Passed!  - Failed:     0, Passed:     3, Skipped:     0, Total:     3, Duration: 40 ms - WowViewer.Core.Tests.dll (net10.0)
```

## Staged transfer (bounded, one tile)

```powershell
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll `
  development-alpha-donor-transfer `
  --client-root "H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft" `
  --map Azeroth --donor-tile 29_52 --target-tile 62_2 `
  --out wow-viewer/output/tmp/development-62_2-alpha-2026-12-17
```

```json
{
  "Verb": "development-alpha-donor-transfer",
  "DonorMap": "Azeroth",
  "DonorTileX": 29,
  "DonorTileY": 52,
  "TargetTileX": 62,
  "TargetTileY": 2,
  "OffsetX": 33,
  "OffsetY": -50,
  "TranslationX": -17600,
  "TranslationY": 26666.666,
  "Output": "wow-viewer/output/tmp/development-62_2-alpha-2026-12-17\\World\\Maps\\development\\development_62_2.adt",
  "Bytes": 4036166,
  "Sha256": "ae4b5633c96d5fb130238898c1c38b367e4fab8b5598842784bf46fef8949886",
  "Chunks": 256,
  "Mddf": 663,
  "Modf": 10,
  "Valid": true,
  "Issues": []
}
```

Staged ADT SHA-256: `ae4b5633c96d5fb130238898c1c38b367e4fab8b5598842784bf46fef8949886`.

## Structural validation

```powershell
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll `
  adt validate --input "wow-viewer/output/tmp/development-62_2-alpha-2026-12-17/World/Maps/development/development_62_2.adt"
```

```
WowViewer.Tool.Inspect ADT structural validation
Input: wow-viewer/output/tmp/development-62_2-alpha-2026-12-17/World/Maps/development/development_62_2.adt
  files=1   passed=1   FAILED=0

Walked strictly as offset + 8 + size, no padding assumed and no recovery attempted -
the contract a client relies on. Real ADTs have no odd-sized chunks at all.

  ok    development_62_2.adt               chunks= 268 odd=  0 mcnk= 256  ok, 10 world-model placements
        top-level chunks: MVER MHDR MCIN MTEX MMDX MMID MWMO MWID MDDF MODF MH2O MTXF
```

## PAINT1 readback vs source PAINT1

The staged ADT was dumped with `adt native-paint-dump` twice: once under its target stem
(`staged_62_2_paint.bin`, header `62_2`) and once as a donor-stem copy
(`Azeroth_29_52.adt` → `staged_as_29_52_paint.bin`, header `29_52`) so the header matches the
source dump.

```powershell
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll `
  adt native-paint-dump `
  --input "wow-viewer/output/tmp/development-62_2-alpha-2026-12-17/World/Maps/development/development_62_2.adt" `
  --output "wow-viewer/output/tmp/development-62_2-alpha-2026-12-17/staged_62_2_paint.bin"
```

```
native-paint-dump: wow-viewer/output/tmp/development-62_2-alpha-2026-12-17/staged_62_2_paint.bin (3681282 bytes) chunks=256 layers=9
```

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File "wow-viewer/output/tmp/development-62_2-alpha-2026-12-17/compare-paint.ps1" `
  -Source "wow-viewer/output/tmp/v319/donor-053-native/Azeroth_29_52_paint.bin" `
  -Staged "wow-viewer/output/tmp/development-62_2-alpha-2026-12-17/staged_as_29_52_paint.bin"
```

```
source: magic=PAINT1 tile=29_52 chunks=256
staged: magic=PAINT1 tile=29_52 chunks=256
layer_count_diffs=0 texture_id_diffs=0 comparable_layers=895 mask_diffs=0 flag_diffs=639 offset_diffs=383
source_mask_hash=30d1fa44bef7ec2e542b05b433c9e55c59b4bf2d081342aac94d880d4936fd70
staged_mask_hash=30d1fa44bef7ec2e542b05b433c9e55c59b4bf2d081342aac94d880d4936fd70
mask_hash_equal=True
```

- Layer counts: 0 differences across 256 chunks.
- Texture IDs: 0 differences across 895 layers.
- Decoded 64×64 masks: 0 differences across 895 comparable layers; mask-only SHA-256 identical.
- `flag_diffs=639` and `offset_diffs=383` are the expected LK encoding: the source PAINT1
  records `flags=0, alphaOffset=0` (AlphaTileData does not expose MCLY flags/offsets), while the
  LK output writes `0x100` on every overlay layer (639 = 895 − 256 base layers) and sequential
  offsets `0, 4096, 8192, …` (383 = 639 − 256 first-overlay layers at offset 0).

Full-file PAINT1 hashes differ by design (header tile coordinates and the MCLY flag/offset
fields): source `24c74e01572761151d32d55a812044fd7ab08a9bb83dd06e8c00a2e4bdc2bf3a`,
staged-as-29_52 `e05565616c04e1761eb1928dea0d7549001c9d3efc29da1f828279119356dd3e`.

## Terrain position check

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File "wow-viewer/output/tmp/development-62_2-alpha-2026-12-17/verify-transfer.ps1" `
  -Staged "wow-viewer/output/tmp/development-62_2-alpha-2026-12-17/World/Maps/development/development_62_2.adt" `
  -ClientRoot "H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft"
```

```
mcnk=256 off_target=0
donor_read=True
donor_mddf=663 donor_modf=10
mddf=663 mddf_mismatch=0 mddf_max_err=0.001953125
modf=10 modf_mismatch=0 modf_bounds_mismatch=0 modf_max_err=0.00358072916787933
translation=(-17600,26666.6666666667) expected=(-17600,26666.6666666667) translation_ok=True
```

- All 256 MCNK headers match the target `62_2` formula
  `PosX = (32 − 2)·533.333 − IndexY·33.333`, `PosY = (32 − 62)·533.333 − IndexX·33.333`
  (0 off-target).
- All 663 MDDF positions equal the donor position + `(−17600, +26666.666)` (max error 0.002).
- All 10 MODF positions and bounds equal the donor position/bounds + `(−17600, +26666.666)`
  (max error 0.0036).
- The applied translation equals `TileOffsetToWorldTranslation(33, −50, 1600/3)`.

## Base files unchanged

Combined SHA-256 over the sorted `name:sha256` list of every file in
`wow-viewer/test_data/original_development/World/Maps/development`:

```
before: files=1913 combined=c936668a6e403401a6d94c2be1ec683bbed1756f84b80b3cdbdd71edbfe264d6
after:  files=1913 combined=c936668a6e403401a6d94c2be1ec683bbed1756f84b80b3cdbdd71edbfe264d6
unchanged=True
```

The transfer wrote only under `wow-viewer/output/tmp/development-62_2-alpha-2026-12-17/`.

## Artifacts

- Staged ADT: `wow-viewer/output/tmp/development-62_2-alpha-2026-12-17/World/Maps/development/development_62_2.adt`
- PAINT1 readback: `wow-viewer/output/tmp/development-62_2-alpha-2026-12-17/staged_62_2_paint.bin`
- Donor-stem PAINT1 readback: `wow-viewer/output/tmp/development-62_2-alpha-2026-12-17/staged_as_29_52_paint.bin`
- Verification scripts: `compare-paint.ps1`, `verify-transfer.ps1` in the same work directory.

## Remaining

- T014 (live viewer acceptance) remains operator-owned.
- The staged tile is not integrated into `original_development`; it is a single staged ADT under
  `output/tmp/`.
