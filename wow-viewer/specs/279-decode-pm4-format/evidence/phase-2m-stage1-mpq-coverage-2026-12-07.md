# Phase 2M — stage-1 reconstruction with MPQ WMO source coverage (2026-12-07)

**Type:** §9.2-style research receipt. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Disposition:** **Coverage blocker resolved; claim not established.** All 251 ring-level models now
resolve to a WMO source through MPQ virtual paths (phase 2L: 0/251). A bounded-sample real run
reconstructed 78,139 rings and compared them to PM4 model-space rings. The primary near-match rate
is **0.94%** (737/78,139), the unmerged-triangle baseline is **0.49%** (379/78,139), and the
positive-self control **failed** (89.23%, not 100%). The falsifiable question is therefore still
unanswered: the metric is not clean enough to claim shared stage-1 geometry, and the sampled
geometry is not a whole-geometry census. No weak result is inflated into a verdict.

**Model pinning:** AGENTS.md §2 default `openrouter/deepseek/deepseek-v4.1-flash-1017` is **not
available in this harness**; the fallback used is `tencent/hy4-flash` (current mode model). No
sub-agent delegation was available; the slice was bounded to one probe, one test file, one CLI
support file, one help line and this receipt.

## Question and authority

Falsifiable question (unchanged from phase 2L): for WMO models where source files ARE available, do
stage-1 reconstructed model-space rings match PM4 rings mapped back to model coordinates at a rate
materially above a shuffled/negative control?

Authority is Titi's PM4.md L313–355, fetched 2026-12-07 to
`output/tmp/titi-pm4-upstream-2026-12-07.md` and diffed in
[`titi-upstream-delta-2026-12-07.md`](titi-upstream-delta-2026-12-07.md). The load-bearing claim is
that stage 1 merges/cuts walkable WMO triangles **once per model, in model coordinates, shared by
every placement**; stage 2 fans from vertex 0, places in float32, cuts under other objects, clips to
tile and merges. That text is an external claim, not a local receipt. Phase 2L could not test it
because 0/251 models had a source file; this phase removes that blocker.

## Files changed

| File | Change |
|---|---|
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionProbe.cs` | **modified** — optional `Pm4WmoArchiveSource` adapter (delegates, so PM4 does not reference IO), `ResolveMpqVirtualPath` (exact → `.vNN`-stripped → basename), nested `WmoSourceResolver` (loose first, then MPQ), per-model source method, source-method counts, optional `--max-triangles-per-group` bounded sample, and two latent reader fixes (chunk data offset off-by-8; byte-reversed chunk tags). 1,313 lines. |
| `tests/WowViewer.Core.PM4.Tests/Pm4Stage1ReconstructionProbeTests.cs` | **modified** — 7 new focused tests (path variants, version stripping, MPQ group bytes via in-memory fake `IArchiveCatalog`, reversed tags, missing, loose-first, report counts). 464 lines. |
| `tools/inspect/WowViewer.Tool.Inspect/Pm4Stage1ReconstructionSupport.cs` | **modified** — `--mpq-dir` bootstraps `MpqArchiveCatalog` via `ArchiveCatalogBootstrapper`, stops with an exact error if no known files, prints resolution counts; `--max-triangles-per-group` added. |
| `tools/inspect/WowViewer.Tool.Inspect/Program.cs` | help line only (added `--mpq-dir`, `--max-triangles-per-group`). |
| `specs/279-decode-pm4-format/evidence/phase-2m-stage1-mpq-coverage-2026-12-07.md` | this receipt. |

No PM4/ADT/WMO/M2 source data was written. `H:\CLIENTS` was read-only and passed as CLI arguments;
no client path is baked into source. Frozen readers, `MpqArchiveCatalog.cs`, `IArchiveReader.cs` and
`AlphaWdtWriter.cs` were untouched. No new `WorldScene`/`ViewerApp` member; no source file above
~2,000 lines (largest 1,313). Core libraries remain UI-free. No UI, About-box, Special-Thanks, menu
or viewer-service change of any kind. No production rendering or matching behavior changed. Nothing
was staged or committed.

## Commands and exit status

All commands run from `i:/parp/parp-tools` with `cmd.exe` (the real run via PowerShell 7 wrapper to
capture output to a repo file).

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `Build succeeded.` / `564 Warning(s)` / `0 Error(s)` (pre-existing NU1902/CS8604/CS0649/UI-reference warnings in unrelated files) |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Stage1Reconstruction"` | 0 | `Passed! - Failed: 0, Passed: 20, Skipped: 0, Total: 20, Duration: 555 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 stage1-reconstruct --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --wmo-dir "H:\CLIENTS\WoW335" --mpq-dir "H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft\Data" --max-triangles-per-group 150` | 0 | corpus report below; full output `wow-viewer/output/tmp/pm4-stage1-mpq-run.txt` (287 lines) |
| 4 | `git status --short -- <named files>` | 0 | only the four code files above plus the pre-existing phase-2L manifest row and untracked phase-2L receipt; `MpqArchiveCatalog.cs`, `IArchiveReader.cs`, `AlphaWdtWriter.cs`, `WorldScene.cs`, `ViewerApp.cs` absent |

Two earlier runs are recorded for auditability, not used as evidence: (a) the same command without
the cap, before the reader fixes, returned exit 0 with `sources: loose=0 mpq=251 missing=0` but
`triangles-in=0` — coverage proven, group reader still broken; (b) the same command with no cap and
then with `--max-triangles-per-group 800` did not finish within 26 and 20 minutes respectively and
were stopped by the operator-side agent (no numbers claimed from either). The cap of 150 completed
in ~15 minutes.

## Real corpus output (command 3)

```
mpq: root=H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft\Data; internal listfile entries=179318; known files=177796
files: 616 (with MSUR 309); MSUR polygons: 518092
models: distinct=251 source-available=251 missing-source=0
sources: loose=0 mpq=251 missing=0
stage1: triangles-in=142010 groups-in=1053 after-merge=82479 after-cut=79562 step-groups-removed=0
rings: reconstructed=78139 pm4-compared=256242 exact=553 near=737 unmerged-baseline=379
controls: shuffle seed=20261208; near tolerance=+/-0.05 yd; exact tolerance=+/-0.001 yd
```

Notes from the same run:

```
WMO source root: H:\CLIENTS\WoW335; loose root models indexed=1; loose group files indexed=146; MPQ .wmo virtual paths indexed=11340.
PM4 distinct models=251; models with a resolved source file=251; models missing source=0; models entering reconstruction=251.
Source resolution method counts: loose=0; mpq=251; missing=0. Loose files are always tried before MPQ virtual paths.
Bounded sample: max triangles per group=150 (0=unlimited); groups truncated=848. A positive cap samples the first N triangles of each group; it is not a whole-geometry census.
```

## Criterion → evidence

| Criterion | Denominator | Matches | Rate | Real output / verdict |
|---|---:|---:|---:|---|
| `reconstructed-near-0.05` | 78,139 | 737 | **0.0094** | 251 models with source and PM4 rings; `partially-answered` |
| `reconstructed-exact-0.001` | 78,139 | 553 | 0.0071 | same denominator, ±0.001 yd; `descriptive` |
| `control-unmerged-triangle-baseline` | 78,139 | 379 | 0.0049 | reconstructed 3-corner rings only; `descriptive` |
| `control-shuffled-model` | 78,139 | 0 | 0.0000 | seeded cyclic relabel (seed 20261208); `control-separates` |
| `control-positive-self` | 78,139 | 69,726 | 0.8923 | same ring vs itself at zero tolerance; **`control-failed`** |

The primary rate (0.94%) is above the shuffled control (0%) but only about twice the unmerged
triangle baseline (0.49%). The positive-self control failed: 8,413 reconstructed rings do not match
themselves at zero tolerance, so the ring identity metric is not clean on this corpus. No
Supported/Refuted verdict is claimed.

## WMO source coverage (explicit)

- The MPQ catalog read the archives successfully: 179,318 internal `(listfile)` entries, 177,796
  known files, 11,340 `.wmo` virtual paths. No missing-listfile error occurred.
- **251/251** ring-level models resolved to an MPQ virtual path; **0** via loose files, **0** missing.
  Loose-file resolution was tried first for every model, as required.
- The 147 loose WMOs under `H:\CLIENTS\WoW335` are all `wmo_parp\ironforge` v17 and match none of
  the WotLK `World\wmo\...` corpus paths, so the loose count stays 0 — consistent with phase 2L.
- Resolution used exact normalized path first, then `.vNN`-stripped full path, then basename. The
  per-model `SourceMethod` field and the three report counts make this auditable.

## Interpretation

- **Coverage blocker from phase 2L is resolved.** Real WMO source bytes were read from MPQ archives
  for every comparable model, and the merge/cut/step-group pipeline ran on real geometry for the
  first time (142,010 triangles in, 78,139 rings out).
- **The claim is not established.** A 0.94% near-match rate is far below 1.0 and close to the
  unmerged baseline. The failed positive-self control means even identity matching is unreliable on
  a subset of reconstructed rings. This is consistent with stage-2 alteration, with the bounded
  sample, and with metric defects; the probe cannot separate them.
- **Disposition:** coverage resolved, question **partially answered at best**, with a failed
  positive control. No weak result is inflated into a Supported verdict.

## Limitations (explicit)

1. **Bounded sample.** `--max-triangles-per-group 150` truncated 848 groups. Each group contributed
   only its first 150 triangles; this is not a whole-geometry census. The uncapped run was
   intractable in this harness (O(n²) merge/cut on ~5k triangles per group; >26 min without
   finishing). The default remains 0 (unlimited), so the pipeline itself is unchanged.
2. **Positive-self control failed** (0.8923). 8,413 rings do not self-match at zero tolerance,
   likely degenerate or duplicate-corner rings produced by the cut/merge approximation. Until this
   is fixed, the primary rate's denominator includes rings the matcher cannot score reliably.
3. **Two latent reader bugs were fixed in this slice.** `ScanChunks` already returns the chunk data
   offset, but `TryReadGroupTriangles` added 8 again (buffer overrun once a source resolved); and
   this client stores chunk tags byte-reversed (`REVM`/`PGOM`/`YPOM`/`IVOM`/`TVOM`) in both loose and
   packed WMOs, which the subchunk reader did not accept. Both are probe-local; no frozen reader was
   touched. The synthetic tests now cover the reversed-tag case.
4. **Per-model stage-1 columns display 0.** `Analyze` carries aggregate stage-1 counts but the
   per-model rows are built through the pre-built-ring path, which does not populate
   `TrianglesIn`/`PolygonsAfterMerge`/`PolygonsAfterCut`. Only the aggregate line is authoritative.
5. **Cut is a bounded approximation.** For a convex cutter, the floor is clipped by each cutter edge
   half-plane that excludes the cutter interior and the largest-area convex remainder is kept;
   multi-piece remainders are reported as one ring.
6. **Placement matching is indirect.** A polygon is assigned to the smallest-area MODF bounds box
   containing its centroid; ambiguous multi-candidate assignments are not flagged in this adapter.
7. **No runtime, visual, FPS, GPU, audio or real-client proof is claimed.** Builds and synthetic unit
   tests prove arithmetic and wiring only (§9.2).

## Register and manifest

- `research-manifest.json`: **not changed by this slice.** It already contains the
  `stage1-reconstruct` row added in phase 2L (visible as a pre-existing dirty diff at session start).
  This phase extends the same probe with an optional source; it is not a new probe, so no new row is
  warranted.
- `coverage-gap-register-2026-12-06.md`: **not changed**. No criterion resolved a registered Q-row.

## Next bounded step (operator-owned)

Re-run command 3 with `--max-triangles-per-group 0` on a machine where the uncapped merge/cut
completes, after fixing the positive-self control. The existing probe will report full-geometry
coverage and the five criteria without further source changes. No operator-owned run was executed
here.
