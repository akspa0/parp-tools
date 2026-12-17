# Evidence: full-map multi-tile direct remix (2026-12-17)

**Historical donor self-copy.** The 2026-12-17 review found altered alpha in the generated ADTs.
Development restoration uses the original Northrend MPQs as donor input.
[Target and paint diagnosis](development-target-correction-2026-12-17.md)

Multi-tile `development-direct-remix` built the complete 3.0.1.8303 Northrend map in one run from
client MPQ donor ADTs plus native PAINT1 dumps. No zarr, no coarse index, no `NativeMpqService`.

## Inputs

- Plan generator: `wow-viewer/output/tmp/v319/make-northrend-plan.py` (gitignored temp)
- Plan: `wow-viewer/output/tmp/v319/northrend-full-plan.json`
- Client root: `H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8303\World of Warcraft`
- Native paint: `wow-viewer/output/tmp/v319/donor-301-native-northrend/` (736 `Northrend_<x>_<y>_paint.bin`)
- Build label: `3_0_1_8303`; donor map `Northrend`; output map `northrend_prealpha`
- Tile grid: x 15..46, y 12..34 (736 tiles); 256 sourced chunks per tile, 0 holes

## Plan generation

```
$ python wow-viewer/output/tmp/v319/make-northrend-plan.py
wrote I:\parp\parp-tools\wow-viewer\output\tmp\v319\northrend-full-plan.json tiles=736 chunks=188416
```

## Build command and real output

```
$ dotnet run --project I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- development-direct-remix --plan I:/parp/parp-tools/wow-viewer/output/tmp/v319/northrend-full-plan.json --out I:/parp/parp-tools/wow-viewer/output/exports/northrend-direct
{"verb":"development-direct-remix","map_name":"northrend_prealpha","plan_tiles":736,"tiles_written":736,"skips":[],"donor_build":"3_0_1_8303","fine_source":"client-mpq\u002Bnative-paint","coarse_index_reads":0,"chunks_sourced":188416,"chunks_hole":0,"wdt_tiles":736,"adt_valid":true,"validation_failures":0,"wdt":"northrend_prealpha.wdt","wdl":"northrend_prealpha.wdl","manifest":"I:/parp/parp-tools/wow-viewer/output/exports/northrend-direct\\manifest.parquet"}
```

Exit code 0. `tiles_written=736`, `skips=[]`, `adt_valid=true`, `validation_failures=0`.

## ADT validation (real output)

```
$ dotnet run --project I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- adt validate --input I:/parp/parp-tools/wow-viewer/output/exports/northrend-direct/World/Maps/northrend_prealpha
WowViewer.Tool.Inspect ADT structural validation
Input: I:/parp/parp-tools/wow-viewer/output/exports/northrend-direct/World/Maps/northrend_prealpha
  files=736   passed=736   FAILED=0

Walked strictly as offset + 8 + size, no padding assumed and no recovery attempted -
the contract a client relies on. Real ADTs have no odd-sized chunks at all.

  ok    northrend_prealpha_15_12.adt       chunks= 267 odd= 79 mcnk= 256  ok, 0 world-model placements
        top-level chunks: MVER MHDR MCIN MTEX MMDX MMID MWMO MWID MDDF MODF MTXF
        ... and 735 more passing (--verbose to list)
```

Exit code 0, `FAILED=0`.

## WDT and manifest counts (real output)

WDT MAIN flags (row-major `[tileY * 64 + tileX]`, bit 0 = HasAdt):

```
$ python -c "import struct; d=open(r'...\northrend-direct\northrend_prealpha.wdt','rb').read(); m=d[60:60+64*64*8]; f=[struct.unpack_from('<I',m,i*8)[0] for i in range(64*64)]; print('main_tag='+str(d[52:56])); print('wdt_hasadt='+str(sum(1 for x in f if x&1)))"
main_tag=b'NIAM'
wdt_hasadt=736
```

Manifest rows (Parquet, read through the data-harvester `uv` environment):

```
$ cd /d I:\parp\parp-tools\wow-viewer\data-harvester && uv run python -c "import pyarrow.parquet as pq; ..."
manifest_rows=189152
expected=189152
```

`189152 = 736 * 257` = 736 tile rows + 736*256 chunk rows.

## Two-run determinism (real output)

A second identical run wrote `output/exports/northrend-direct-2` with the same summary
(`tiles_written=736`, `skips=[]`, `adt_valid=true`). Per-file SHA-256 comparison of every file in
both output trees:

```
$ powershell -NoProfile -Command "... Get-ChildItem -Recurse -File ... Get-FileHash ..."
files_a=739 files_b=739
mismatches=0
```

739 files per run = 736 ADTs + WDT + WDL + manifest. All byte-identical.

## Result

- Output path: `wow-viewer/output/exports/northrend-direct/`
- 736 valid LK ADTs, one WDT declaring 736 tiles, one WDL, one manifest with 189,152 rows.
- Two runs byte-identical. No operator-owned or real-client proof is claimed beyond the
  authorized MPQ reads and file outputs recorded above.
