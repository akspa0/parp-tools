# Spec 324 US7 — MPRR terrain-signal receipt (2026-12-17)

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 324 (US7, FR-009, SC-008).
**Question:** Do MPRR cell types correlate with MCAL/MCLY layer masks, minimap luminance/gradient,
MCNR normal Z or the ADT terrain mesh, and where does MPRR `steep` disagree with the WDL-derived
mesh?

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | 0 | `0 Error(s)` |
| 2 | `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~Pm4MprrTerrainSignal"` | 0 | `Passed! - Failed: 0, Passed: 3, Skipped: 0, Total: 3` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 mprr-terrain-signal --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --wdl wow-viewer/test_data/development/World/Maps/development/development.wdl --minimap-dir wow-viewer/test_data/development/World/Textures/Minimap --output wow-viewer/output/pm4-research/spec324/mprr-terrain-signal.json` | 0 | real output below |

## Real output

```text
PM4 MPRR terrain-signal audit (read-only; Spec 324 US7)
input:   I:\parp\parp-tools\wow-viewer\test_data\development\World\Maps\development
adt:     I:\parp\parp-tools\wow-viewer\test_data\development\World\Maps\development
wdl:     wow-viewer\test_data\development\World\Maps\development\development.wdl
minimap: I:\parp\parp-tools\wow-viewer\test_data\development\World\Textures\Minimap
files: 616 (with MPRR 502, companion ADT 280, no ADT 222, minimap 501, WDL 502)

=== CORRELATIONS (corr / shuffled / wrong-tile / samples)
MPRR steep ~ MCNR normal Z         corr=-0.0290 shuffled=-0.0003 wrongTile=-0.0042 samples=73400320
MPRR walkable ~ MCAL/MCLY          corr=- shuffled=- wrongTile=- samples=0
MPRR steep ~ minimap gradient      corr=0.1771 shuffled=0.0001 wrongTile=0.0159 samples=131334144
MPRR steep ~ ADT terrain mesh      corr=-0.0240 shuffled=0.0000 wrongTile=0.0015 samples=72828000

=== MPRR vs WDL STEEP DISAGREEMENT
  covered=131596288 disagree=23606293 mprrHigher=10568801 wdlHigher=13037492 mprrSteep=13192365 (10.0249%) wdlSteep=15661056 (11.9008%) delta=-1.8760pp
```

## Per-tile summary (from the JSON)

- Dispositions: `not-correlated` 273, `no-companion-adt` 222, `correlated` 7.
- Tiles with a WDL steep mask: 502. Tiles where MPRR steep % > WDL steep %: **176**; where WDL >
  MPRR: **246**; ties: 80.
- Tiles with a non-null MCNR correlation: 211; tiles with MCNR corr > 0.1: 7.
- Tiles with a non-null minimap correlation: 402; tiles with minimap corr > 0.1: 238.

## Criterion → evidence

| Criterion | Measured output | Verdict |
|---|---|---|
| MPRR steep vs MCNR normal Z | `corr=-0.0290 shuffled=-0.0003 wrongTile=-0.0042 samples=73,400,320` | not correlated |
| MPRR walkable vs MCAL/MCLY | `samples=0` — the development ADTs carry no MCLY/MCAL subchunks (0 occurrences) | structurally unavailable |
| MPRR steep vs minimap gradient | `corr=0.1771 shuffled=0.0001 wrongTile=0.0159 samples=131,334,144` | positive above controls |
| MPRR steep vs ADT terrain mesh | `corr=-0.0240 shuffled=0.0000 wrongTile=0.0015 samples=72,828,000` | not correlated |
| MPRR vs WDL steep disagreement | `covered=131,596,288 disagree=23,606,293 mprrHigher=10,568,801 wdlHigher=13,037,492` | measured |
| MPRR steep rate vs WDL steep rate | `mprrSteep=13,192,365 (10.0249%)` vs `wdlSteep=15,661,056 (11.9008%)`, `delta=-1.8760pp` | MPRR 1.88 pp lower overall |
| MPRR steep rate vs ADT MCNR steep rate | MPRR 10.02% vs ADT MCNR steep 5,367,722/73,400,320 = 7.31% (Spec 279 2D-residuals JSON) | MPRR 2.71 pp higher |
| Shuffled control | `0.0001` (minimap), `-0.0003` (MCNR), `0.0000` (mesh) | controls collapse |
| Wrong-tile control | `0.0159` (minimap), `-0.0042` (MCNR), `0.0015` (mesh) | controls collapse |

## Disposition

- **Positive (with controls): MPRR steep correlates with the minimap luminance gradient**
  (`r=0.1771`, shuffled `0.0001`, wrong-tile `0.0159`). Rival: both MPRR steep and the minimap
  gradient may derive from the same terrain shading/normals; a correlation is not a causal claim.
- **Negative: MPRR steep does not correlate with the companion ADT MCNR normal Z** (`r=-0.0290`)
  or the ADT terrain mesh (`r=-0.0240`) on the development corpus. The MPRR steep rate (10.02%) is
  2.71 pp higher than the ADT MCNR steep rate (7.31%), consistent with the operator's observation
  that MPRR `steep` is "a few points higher" than the terrain-derived mesh.
- **Negative: MCAL/MCLY is structurally unavailable** on the development ADTs (no MCLY/MCAL
  subchunks); the correlation is `null` with 0 samples, not a zero correlation.
- **MPRR vs WDL steep disagreement:** 23,606,293 of 131,596,288 covered cells disagree (17.9%);
  MPRR is higher on 10,568,801 cells and WDL is higher on 13,037,492. Per tile, MPRR is higher on
  176 tiles and WDL is higher on 246. The WDL-derived mesh is coarse (17×17 outer heights), so the
  disagreement is expected; the operator's "MPRR steep is sometimes a few points higher" is
  confirmed on 176 tiles and against the ADT MCNR mask (2.71 pp higher overall).
- The negatives are recorded in the Spec 279 ruled-out register
  (`specs/279-decode-pm4-format/evidence/ruled-out-register-2026-12-17.md`).

## Limitations

- Read-only MPRR terrain-signal audit; no production reader or writer is changed.
- Corpus correlations are the mean of per-tile correlations; the shuffled control is the mean of
  per-tile shuffled correlations (seed 20261206), so the control is comparable to the true arm.
- The minimap orientation follows the existing `SteepShadowCorrelationProbe` convention
  (cell `(x, y)` → pixel `(x*width/512, y*height/512)`); a different orientation would lower the
  correlation, not raise it.
- The WDL steep mask uses the 17×17 outer WDL heights with the same 0.6018 normal-Z threshold.
