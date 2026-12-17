# Automated verification gate — `verify-all.ps1` (2026-12-17)

**Script:** [`wow-viewer/scripts/verify-all.ps1`](../../../scripts/verify-all.ps1)
**Operator-owned runs script:** [`wow-viewer/scripts/run-operator-runs.ps1`](../../../scripts/run-operator-runs.ps1)

The agent runs `verify-all.ps1` after every slice. It runs the gates the agent owns
(solution build, focused C# guard/contract tests, Python pytest v316 + v319, ruff) and
prints a pass/fail summary. It does NOT run operator-owned client MPQ reads or viewer
smoke.

## Command

```powershell
pwsh -NoProfile -File wow-viewer/scripts/verify-all.ps1
```

## Result (2026-12-17, exit 0)

| Gate | Result |
|---|---|
| build | PASS — `dotnet build WowViewer.slnx -c Debug` exit 0 (0 errors, 591 warnings) |
| csharp-gates | PASS — `dotnet test WowViewer.Core.Tests --filter "Archive\|AdtNativePaintDump\|AdtWriterByteEquality\|AdtWriterAdapter\|DonorArchiveContract\|MpqReaderConsolidation\|DevelopmentChunkStitch"` → Failed 0, Passed 159, Skipped 0 |
| pytest | PASS — `uv run pytest tests/v316 tests/v319 -q` → 258 passed in 59.66s |
| ruff | PASS — `uv run ruff check src/harvester/v316 src/harvester/v319 tests/v316 tests/v319 scripts/v316_dataset.py scripts/v319_paint_region_match.py scripts/v319_paint_region_contact.py` → All checks passed |

Summary output:

```text
=== Summary ===
build            PASS  dotnet build exit 0
csharp-gates     PASS  dotnet test exit 0
pytest           PASS  pytest exit 0
ruff             PASS  ruff exit 0
ALL GATES PASSED
```

## Operator-owned runs (not run by the agent)

`run-operator-runs.ps1` runs the client MPQ reads and the bounded D316 → zarr run, and
writes the raw output of each step into the owning spec's `evidence/` file:

| Step | Task | Evidence file |
|---|---|---|
| 321T004 | Epic 321 T004 — 3.0.1 Northrend native paint dump | `specs/321-epic-native-client-signal-path/evidence/dump-301-northrend.md` |
| 321T005 | Epic 321 T005 — 0.5.3 all maps native paint dump | `specs/321-epic-native-client-signal-path/evidence/dump-053.md` |
| 321T011 | Epic 321 T011 — native-vs-native matcher re-run | `specs/321-epic-native-client-signal-path/evidence/native-match.md` |
| 323T006 | Epic 323 T006 — bounded D316 → zarr end-to-end run | `specs/323-epic-harvest-path-consolidation/evidence/single-path.md` |
| 322T013 | Epic 322 T013 — `adt validate` on the bounded real development ADT set | `specs/322-epic-adt-writer-consolidation/evidence/validate.md` |

Viewer smoke (Epic 320 T013, 321 T014, 322 T014) stays a human verdict and is not run
by either script.

## Notes

- `run-operator-runs.ps1` regenerates the dev native paint dump from
  `test_data/original_development/World/Maps/development` before the T011 matcher re-run
  (the earlier `output/tmp/v319/dev-native-paint` was removed by the 2026-12-17 disk
  cleanup).
- Both scripts were syntax-checked with the PowerShell parser (`ParseFile` → 0 errors).
- No runtime/visual/FPS/audio/client proof is claimed from these gates.
