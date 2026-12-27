# Wayfinder T3 — Donor Real ADT Heights vs Lineage Match (2026-12-27)

**Question:** The lineage ledger matched development minimaps to 3.0.1 Northrend tiles at
similarity ≥ 0.85, but the transferred WDL was uncorrelated (r = −0.0079). Read the *matched
donors' real ADT heights* from the 3.0.1 MPQs via `MpqArchiveCatalog` and measure their correlation
with real `h_wdl_257` on the paired tiles. Is the match visually valid but the WDL transfer buggy,
or is the match itself wrong?

**Status:** RESOLVED 2026-12-27 — **the match itself is wrong** (for terrain height). Full per-tile
output: [`output/tmp/t3-donor-heights-2026-12-27.json`](../../../output/tmp/t3-donor-heights-2026-12-27.json).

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

## Real-corpus result (2026-12-27)

Operator run: `Donor ADT heights: entries=2035 donors=160 written=2035 skipped=0` — all 2,035
ledger entries resolved to 160 unique 3.0.1.8303 Northrend ADTs. Measurement over the frozen
`no-wdl-v1` paired tiles: 997 ledger-matched paired tiles considered, **853 measured**, 144 skipped
(`flat_or_invalid_grid`).

| Metric | Value |
|---|---:|
| mean r (donor real ADT17 vs real WDL17) | **−0.0023** |
| median r | −0.0080 |
| mean \|r\| | 0.1371 |
| frac r > 0.7 / frac r < −0.5 / frac \|r\| > 0.5 | 0.6% / 2.2% / 4.6% |
| mean 3×3 high-pass shape r | **0.0006** |
| mean raw MAE / affine Z-fit MAE (yd) | 533.39 / **48.38** |
| mean Z offset (yd) | +369.81 |

Similarity bins: ≥0.95 (n=385) mean r +0.0119, mean \|r\| 0.0975, affine MAE 40.29 yd;
0.90–0.95 (n=327) mean r −0.0271, mean \|r\| 0.1587, affine MAE 57.94 yd;
0.85–0.90 (n=141) mean r +0.0165, mean \|r\| 0.1951, affine MAE 48.32 yd. Higher minimap
similarity does **not** improve terrain correlation.

Controls (mean r): `shuffled` −0.0130, `wrong_donor` −0.0116 — the real donor match is
indistinguishable from random. This reproduces the earlier `development_synthesized_wdl.npz`
result (r = −0.0079) with the *real donor ADT heights*, ruling out a WDL-transfer bug.

**Answer to T3:** **The match itself is wrong** for terrain height (`match_itself_wrong=true`,
`match_visually_valid_but_wdl_transfer_buggy=false`). The minimap-similarity ledger selects
visually similar minimaps from the wrong terrain/Z frame; donor real ADT heights cannot serve as a
trestle library for the no-WDL tiles. T4 is now unblocked with T1=NO, T2=calibration tier only,
T3=NO.

## Commands and exit status (§9.2 — agent-owned gates)

| Command | Exit | Real output |
|---|---:|---|
| `dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --nologo -v q` | 0 | `Build succeeded. 0 Error(s)` |
| `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | 0 | `38 Warning(s), 0 Error(s)` |
| `cd wow-viewer/data-harvester && uv run pytest tests/v60 -q` | 0 | `357 passed, 1 skipped in 38.64s` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_t3_donor_height_probe.py --out-json ../output/tmp/t3-donor-heights-2026-12-27.json` | 0 | `measured=853`, `skipped=144`, `mean_r=-0.00227`, `match_itself_wrong=true` |
| `cd wow-viewer/data-harvester && uv run pytest tests/v60/test_v325_donor_height_probe.py -q` | 0 | `1 passed in 1.84s` |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v60/donor_height_probe.py tests/v60/test_v325_donor_height_probe.py` | 0 | `All checks passed!` |
| Authentic-ADT interop: `dotnet run ... donor-adt-height-probe --adt-dir wow-viewer/test_data/original_development/World/Maps/development --map development --ledger output/tmp/t3-synthetic-verify/ledger.json --out-dir output/tmp/t3-synthetic-verify/donors` → `uv run python scripts/v325_t3_donor_height_probe.py --donor-dir ... --ledger ...` | 0 | `entries=4 donors=3 written=3 skipped=1`; Python `measured=3`, `mean_r=0.99985`, `mean_shape_r=0.99916`, `mean_affine_mae=0.185 yd`, `wrong_donor mean=0.055` |

| Criterion | Evidence | Result |
|---|---|---|
| Read donor real ADT heights via `MpqArchiveCatalog` + `LkAdtReader` | `DonorAdtHeightProbe.cs` + Inspect build 0 errors | PASS |
| Canonical 257×257 absolute-Z assembly | authentic-ADT self-match r = 0.99985 vs `h_wdl_257.npy` | PASS |
| Correlation + controls + similarity bins + explicit answer | `test_measure_donor_heights_valid_match` + synthetic interop | PASS |
| Real-corpus answer (T3 question) | [Real-corpus result](#real-corpus-result-2026-12-27); `output/tmp/t3-donor-heights-2026-12-27.json` | PASS (answer: match itself wrong) |

Proof boundary: operator-owned bounded 3.0.1 MPQ read (2,035 donor ADT heights) + agent-owned
read-only correlation measurement + focused Python test + authentic loose-ADT interop. No GPU
training, viewer, or real-client proof is claimed.
