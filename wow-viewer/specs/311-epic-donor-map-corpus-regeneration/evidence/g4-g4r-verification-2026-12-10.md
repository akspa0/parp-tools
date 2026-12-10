# Receipt — Epic 311 T035: G4/G4r verification gate

**Slice**: T035 — verify G4/G4r in `wow-viewer/output/exports/reports/gates.md` (closes US3 at the
source/evidence level).
**Date**: 2026-12-10
**Model**: `~deepseek/deepseek-v4-flash-latest` (fallback). The requested
`openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort could not be pinned; the
fallback is noted here per AGENTS.md §2. This matches the fallback already recorded for the T030–T034
report-set slice.

## 1. Files changed

**Source (new `verify-g4` CLI, read-only on artifacts):**
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/G4VerificationSupport.cs` (new) — `verify-g4`
  read-only verifier following the `G3VerificationSupport.cs` pattern. Reuses the existing
  `WdtTileIndexReader.ReadOccupiedTiles` (WDT tile count), `AdtValidateSupport.Validate` (466/466),
  SHA-256 (WDL byte-identity vs base and vs manifest), and `UnifiedFields.All` (28 fields). No new
  format is forked; no source default or machine-local root is embedded.
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Program.cs` — added `case "verify-g4"` dispatch
  next to `case "verify-g3"` (4 lines).

**Docs / proof:**
- `wow-viewer/output/exports/reports/gates.md` — G4 and G4r sections annotated with the T035
  re-verification output and the T035 receipt link; G5 remains explicitly **PENDING**.
- `wow-viewer/output/exports/reports/verify-g4-report.json` — JSON verdict emitted by the CLI.
- This receipt.

**Not modified** (verification is read-only on artifacts): `output/exports/cohesive-311-t028/**`,
`output/exports/lineage-311-t029/lineage.json`, `lineage.json.atlas.json`, and the base/test_data
files. The four spec-305 `a2-output` manifests and `imgui.ini` dirty work were left untouched.

## 2. Exact commands + exit codes

```powershell
# Build the inspect tool (0 errors)
dotnet build I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug
# exit 0 (82 pre-existing warnings, 0 errors)

# Run the read-only G4/G4r verifier against the real artifacts
I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.exe `
  verify-g4 `
  --cohesive I:/parp/parp-tools/wow-viewer/output/exports/cohesive-311-t028 `
  --lineage I:/parp/parp-tools/wow-viewer/output/exports/lineage-311-t029/lineage.json `
  --manifest I:/parp/parp-tools/wow-viewer/output/exports/cohesive-311-t028/cohesive-folder-manifest.json `
  --base-wdl I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Maps/development/development.wdl `
  --map development `
  --out I:/parp/parp-tools/wow-viewer/output/exports/reports/verify-g4-report.json
# exit 0, VERDICT: PASS (g4=True g4r=True)
```

The CLI emits (abridged real output, full run in §3):

```
[G4-presence] wdtPresent=True wdlPresent=True
[G4-counts] wdtTiles=466 adtFiles=466 agree=True
[G4-wdl] cohesiveSha=1161bc93895c63813d3afd91a8dc750205dca4a16ad079f2c486f64286e70b1b baseSha=1161bc93895c63813d3afd91a8dc750205dca4a16ad079f2c486f64286e70b1b byteIdentical=True manifestMatch=True
[G4-validate] files=466 passed=466 FAILED=0
[G4r-lineage] rows=13048 tiles=466 rowsWithAllKeys=13048 silentDrops=0 fieldsPerTile=28 tilesMissingFields=0
G4/G4r VERDICT: PASS (g4=True g4r=True)
```

**Read-only spot-checks** (python, in `wow-viewer/data-harvester` with its `uv` env) — every command
reads `lineage.json` / `cohesive-folder-manifest.json` / the cohesive folder and prints counts only:

```powershell
python -c "import json,collections; d=json.load(open('wow-viewer/output/exports/lineage-311-t029/lineage.json')); print('rows',len(d)); print('sources',collections.Counter(r['source'] for r in d)); print('decisions',collections.Counter(r['decision'] for r in d)); print('gates',collections.Counter(r['gate'] for r in d)); print('tiles',len(set(r['tile'] for r in d))); print('fields',len(set(r['field'] for r in d))); print('nonbase',sum(r['source']!='base' for r in d))"
# exit 0
# rows 13048
# sources {'base': 13030, 'original_development': 14, 'minimap': 2, 'donor:...Expansion01_48_15.adt': 2}
# decisions {'kept-base': 13010, 'deferred': 34, 'filled-missing': 4}
# gates {'G3s': 13035, 'GQ': 2, 'G0': 2, 'G2': 7, 'G1': 2}
# tiles 466
# fields 28
# nonbase 18

python -c "import json,os; m=json.load(open('wow-viewer/output/exports/cohesive-311-t028/cohesive-folder-manifest.json')); print('manifest',m['adtFiles'],m['wdtTileCount'],m['wdlCopied'],m['wdlSha256'][:12]); print('tiles',len(m['tiles'])); adt=os.listdir('wow-viewer/output/exports/cohesive-311-t028/World/Maps/development'); print('disk adt',sum(f.endswith('.adt') for f in adt),'wdt',any(f.endswith('.wdt') for f in adt),'wdl',any(f.endswith('.wdl') for f in adt))"
# exit 0
# manifest 466 466 True 1161bc93895c
# tiles 466
# disk adt 466 wdt True wdl True
```

No unit-test or full-solution run was required for this read-only verification slice; the only build
was the `WowViewer.Tool.Inspect` project so the new CLI exists.

## 3. Criterion → evidence (real output)

| Criterion (gate) | Evidence (real output) |
|---|---|
| **(a) G4 — WDT + WDL both present, tile counts agree (466 == 466)** | `[G4-presence] wdtPresent=True wdlPresent=True`; `[G4-counts] wdtTiles=466 adtFiles=466 agree=True`. WDT occupied tiles read via the existing `WdtTileIndexReader.ReadOccupiedTiles`; ADT files counted on disk. Manifest cross-check: `[G4-manifest] manifestAdt=466 manifestWdt=466`; independent python `manifest 466 466 True` and `disk adt 466 wdt True wdl True`. |
| **(a) G4 — WDL byte-identical to base, and matches manifest** | `[G4-wdl] cohesiveSha=1161bc93895c… baseSha=1161bc93895c… byteIdentical=True manifestMatch=True`. Both 64-char SHA-256 equal the manifest `wdlSha256` `1161bc93…`. |
| **(a) G4 — adt validate 466/466** | `[G4-validate] files=466 passed=466 FAILED=0` (via the existing `AdtValidateSupport`). |
| **(b) G4r — lineage covers every tile/field contributor (13,048 rows, no silent drops)** | `[G4r-lineage] rows=13048 tiles=466 rowsWithAllKeys=13048 silentDrops=0 fieldsPerTile=28 tilesMissingFields=0`. Every row carries identity fields `tile, field, source, decision, evidence, gate`; 466 tiles × 28 fields (`UnifiedFields.All`) = 13,048 rows with no missing field. Independent python: `rows 13048`, `tiles 466`, `fields 28`, sources `base=13030, original_development=14, minimap=2, donor=2`, decisions `kept-base=13010, deferred=34, filled-missing=4`, gates `G3s=13035, G2=7, GQ=2, G0=2, G1=2`, `nonbase 18`. |
| **(c) G4r — every number in the report set traces to a manifest or receipt (spot-check ≥ 5)** | Spot-checked numbers with their traced source: **13,048 rows** / **466 tiles** / **28 fields** (lineage.json); **466 == 466** WDT vs ADT (manifest + disk + CLI); **466/466 validate** (CLI); **wdlSha256 1161bc93…** (manifest + CLI + base); **18 non-base rows**, **13030 base rows**, **deferred 34 / filled-missing 4 / kept-base 13010**, **gates G0=2 G1=2 G2=7 G3s=13035 GQ=2** (lineage.json). All traced; no number is fabricated. |
| **G4/G4r verdict** | `G4/G4r VERDICT: PASS (g4=True g4r=True)`; CLI exit **0**; JSON verdict written to `output/exports/reports/verify-g4-report.json`. |
| **G5 remains pending** | `gates.md` §G5 unchanged: **PENDING (operator-owned)** — not provable by builds or tests. |
| **Write containment / no god-class / no frozen files / line limit** | New source `G4VerificationSupport.cs` ≈ 260 lines (well under 2,000); no `WorldScene`/`ViewerApp` members; no frozen file touched; all outputs under `wow-viewer/output/exports/reports/` and the evidence receipt. |

## 4. Explicit proof boundary

Builds and unit tests prove compilation and synthetic cases only. They do **not** prove runtime,
visual, FPS, audio or real-client behaviour. `adt validate` proves chunk structure parses; byte-level
SHA-256 proves exact bytes; the read-only checks above prove WDT/WDL presence and agreed counts,
full per-field lineage coverage, and that every spot-checked report number traces to a manifest or
receipt. None of this is a visual/runtime claim. **Operator live-viewer confirmation (G5, T036)
remains owed** — open `output/exports/cohesive-311-t028/` in the viewer and confirm terrain/textures/
objects/liquid render.

## 5. Outputs

- Report set updated: `wow-viewer/output/exports/reports/gates.md`
- JSON verdict: `wow-viewer/output/exports/reports/verify-g4-report.json`
- Source: `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/G4VerificationSupport.cs`, dispatch in
  `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Program.cs`
- This receipt: `wow-viewer/specs/311-epic-donor-map-corpus-regeneration/evidence/g4-g4r-verification-2026-12-10.md`

## 6. Open / next

- T035 marked `[x]` in `tasks.md` (this receipt).
- T036 — G5 operator live-viewer proof, operator-owned (still PENDING).
- T037–T040 — memory-bank/STATUS update, final build+test sweep, named-artifact commit (Polish phase).