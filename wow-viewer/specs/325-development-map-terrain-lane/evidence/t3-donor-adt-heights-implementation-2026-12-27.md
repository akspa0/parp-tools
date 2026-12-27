# Wayfinder T3 — Donor Real ADT Heights vs Lineage Match (2026-12-27)

**Question:** The lineage ledger matched development minimaps to 3.0.1 Northrend tiles at
similarity ≥ 0.85, but the transferred WDL was uncorrelated (r = −0.0079). Read the *matched
donors' real ADT heights* from the 3.0.1 MPQs via `MpqArchiveCatalog` and measure their correlation
with real `h_wdl_257` on the paired tiles. Is the match visually valid but the WDL transfer buggy,
or is the match itself wrong?

**Status:** IMPLEMENTED + authentic-ADT interop verified. **The real-corpus answer is pending the
operator-owned 3.0.1 MPQ read** (AGENTS.md §2 / Wayfinder map: operator owns MPQ harvests). No
real-corpus correlation claim is made here.

## Implementation

- [`DonorAdtHeightProbe.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/DonorAdtHeightProbe.cs):
  `inspect donor-adt-height-probe` reads [`development_to_northrend_matches.json`](../../../output/development_to_northrend_matches.json)
  (2,117 entries; 2,035 at similarity ≥ 0.85), resolves each unique `Northrend_{x}_{y}.adt` from
  client MPQs via `MpqArchiveCatalog` + `Md5TranslateResolver`, parses through the proven
  `LkAdtReader`, assembles the canonical 257×257 absolute-Z lattice via
  `TerrainVertexLattice.ResolveDenseCoordinates` (same fill as `DonorClientIndex.AssembleDenseLkHeight257`),
  and writes `<out-dir>/<dev_x>_<dev_y>.npy` (`<f4`, 257×257) plus `probe.json`. `--adt-dir`
  allows synthetic verification without MPQs.
- [`donor_height_probe.py`](../../../data-harvester/src/harvester/v60/donor_height_probe.py) +
  [`v325_t3_donor_height_probe.py`](../../../data-harvester/scripts/v325_t3_donor_height_probe.py):
  per-tile Pearson r, 3×3 high-pass shape r, affine Z-fit MAE, raw MAE, Z offset, similarity bins
  (≥0.95 / 0.90–0.95 / 0.85–0.90), shuffled and wrong-donor controls, and an explicit `answer`
  block (`match_visually_valid_but_wdl_transfer_buggy`, `match_itself_wrong`).

## Exact operator commands (PowerShell 7)

`$clientRoot` is the approved 3.0.1.8303 client library (runtime config, never hardcoded into
source). Step 1 is the operator-owned bounded MPQ read; step 2 is read-only measurement.

```powershell
$clientRoot = 'H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8303\World of Warcraft'
$bench = 'I:/parp/parp-tools/wow-viewer/output/minimap-lab/benchmarks/no-wdl-v1'
$donors = "$bench/donor-heights"

dotnet run --project I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  donor-adt-height-probe --client-root $clientRoot --map Northrend `
  --ledger I:/parp/parp-tools/wow-viewer/output/development_to_northrend_matches.json `
  --out-dir $donors

Push-Location I:/parp/parp-tools/wow-viewer/data-harvester
uv run python scripts/v325_t3_donor_height_probe.py --donor-dir $donors `
  --out-json ../output/tmp/t3-donor-heights-2026-12-27.json
Pop-Location
```

Expected step 1 output: `Donor ADT heights: entries=2035 donors=<n> written=<m> skipped=<2035-m> out=.../donor-heights`.

## Commands and exit status (§9.2 — agent-owned gates)

| Command | Exit | Real output |
|---|---:|---|
| `dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --nologo -v q` | 0 | `Build succeeded. 0 Error(s)` |
| `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | 0 | `38 Warning(s), 0 Error(s)` |
| `cd wow-viewer/data-harvester && uv run pytest tests/v60 -q` | 0 | `357 passed, 1 skipped in 38.64s` |
| `cd wow-viewer/data-harvester && uv run pytest tests/v60/test_v325_donor_height_probe.py -q` | 0 | `1 passed in 1.84s` |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v60/donor_height_probe.py tests/v60/test_v325_donor_height_probe.py` | 0 | `All checks passed!` |
| Authentic-ADT interop: `dotnet run ... donor-adt-height-probe --adt-dir wow-viewer/test_data/original_development/World/Maps/development --map development --ledger output/tmp/t3-synthetic-verify/ledger.json --out-dir output/tmp/t3-synthetic-verify/donors` → `uv run python scripts/v325_t3_donor_height_probe.py --donor-dir ... --ledger ...` | 0 | `entries=4 donors=3 written=3 skipped=1`; Python `measured=3`, `mean_r=0.99985`, `mean_shape_r=0.99916`, `mean_affine_mae=0.185 yd`, `wrong_donor mean=0.055` |

| Criterion | Evidence | Result |
|---|---|---|
| Read donor real ADT heights via `MpqArchiveCatalog` + `LkAdtReader` | `DonorAdtHeightProbe.cs` + Inspect build 0 errors | PASS |
| Canonical 257×257 absolute-Z assembly | authentic-ADT self-match r = 0.99985 vs `h_wdl_257.npy` | PASS |
| Correlation + controls + similarity bins + explicit answer | `test_measure_donor_heights_valid_match` + synthetic interop | PASS |
| Real-corpus answer (T3 question) | pending operator 3.0.1 MPQ extraction + measurement | PENDING |

Proof boundary: source, focused Python test, and authentic loose-ADT interop only. No client MPQ
read, real-corpus correlation, GPU training, viewer, or real-client proof is claimed.
