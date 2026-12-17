# Epic 321 — Implementation slice (T001–T003, T007–T010) — 2026-12-17

## Files changed

### C# dump (T002, T003)
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/AdtNativePaintDumpSupport.cs`:
  - `--client` mode no longer requires `--tiles`; `--tiles` remains optional and keeps the bounded
    token behavior.
  - `--map` accepts a comma-separated list and processes each map in order.
  - Whole-map enumeration prefers the map WDT (`World\Maps\<map>\<map>.wdt`) via
    `WdtTileIndexReader.ReadOccupiedTiles`; if the WDT is absent or unreadable it probes all 64×64
    slots through `catalog.ReadFile` (absent slots are empty map space, not skips).
  - Named skip tally: `missing-adt`, `bad-tile-token`, `parse-error`, each with a per-skip stderr
    line; summary is `native-paint-dump: written=W skipped=S (missing-adt=... bad-tile-token=...
    parse-error=...) out=<dir>`.
  - Usage string updated; `--input`/`--output`, `--input-dir`/`--output-dir`, `DumpOne` and the
    PAINT1 bytes are unchanged.
- `wow-viewer/tests/WowViewer.Core.Tests/AdtNativePaintDumpTests.cs` (new): 5 tests — single-file
  determinism, `--input-dir` determinism, `--client` whole-map WDT enumeration determinism (with a
  WDT-listed missing ADT exercising the named skip), `--client` comma-separated map list, and
  bounded `--tiles` behavior.
- `wow-viewer/tests/WowViewer.Core.Tests/MpqArchiveCatalogTests.cs`: only visibility changed
  (`CreateTempDirectory`, both `CreateMpqArchive` overloads, nested `MpqEntry` → `internal`) so the
  new test can reuse the synthetic MPQ helper. No existing test changed.

### Python matcher (T007–T010)
- `wow-viewer/data-harvester/src/harvester/v319/paint_regions.py`:
  - `donor_region_field` accepts `donor_paint_dir` (and an internal `native_cache`), loads
    `<map>_<x>_<y>_paint.bin` via `load_native_paint` when present, places native 64×64
    `chunk_paint_field` per region member, and returns `(field, mask, donor_source)` with `"native"`
    or the unchanged `"alpha_256"` fallback.
  - `PaintRegionCandidate` gained `donor_source: str = "alpha_256"`; `match_region` accepts
    `donor_paint_dir` and sets `donor_source` on candidates.
- `wow-viewer/data-harvester/scripts/v319_paint_region_match.py`: added `--donor-paint-dir`, passed
  it to `match_region`, added `("donor_source", pa.string())` to `LEDGER_SCHEMA`, wrote
  `candidate.donor_source` per row, and added `donor_sources` counts + `donor_paint_dir` config to
  the summary.
- `wow-viewer/data-harvester/scripts/v319_paint_region_contact.py`: added `--donor-paint-dir`,
  passed it through to `donor_region_field`, and labelled `donor_source` in the band header and
  donor panel label.
- `wow-viewer/data-harvester/tests/v319/test_paint_regions.py`: added `_sharp_stack`, `_write_paint`,
  and `test_donor_region_field_native_vs_native` (synthetic PAINT1 donor tile; asserts the native
  64×64 pixel pattern survives and `donor_source == "native"`, plus the `"alpha_256"` fallback when
  the file is absent).

## Verification (real output)

| Check | Command | Result |
|---|---|---|
| Build | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | **Build succeeded**, 0 errors, 18 warnings (pre-existing) |
| Dump tests | `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~AdtNativePaintDump"` | **Passed! Failed: 0, Passed: 5, Skipped: 0, Total: 5** |
| Archive tests | `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~Archive"` | **Passed! Failed: 0, Passed: 122, Skipped: 0, Total: 122** |
| Matcher tests | `cd wow-viewer/data-harvester && uv run pytest tests/v319 -q` | **97 passed** |
| Lint | `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v319 tests/v319 scripts/v319_paint_region_match.py scripts/v319_paint_region_contact.py` | **All checks passed!** |

## Honest limits / remaining (operator-owned)

- **T004/T005** whole-corpus native paint dump runs (3.0.1 Northrend 736 tiles; 0.5.3 all maps
  1,214 tiles) are operator-owned MPQ reads; the command is now ready:
  `inspect adt native-paint-dump --client <client-root> --map Northrend --output-dir <out-dir>`
  (and `--map <map1,map2,...>` for 0.5.3).
- **T006** parse verification of the dumped PAINT1 files depends on T004/T005.
- **T011** native-vs-native matcher re-run depends on T004/T005; pass `--donor-paint-dir <dump-dir>`
  to `v319_paint_region_match.py` and `v319_paint_region_contact.py`.
- **T012–T014** US3 direct client → output path + viewer smoke remain.
- No viewer change; no map/ADT written; no training/GPU.
