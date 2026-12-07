# Phase 2U — MSPV/MSPI path-kind discriminating probe — 2026-12-07

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Question:** Q09 — `MSPV`/`MSPI` path kinds: vertical wall quads, portal-centre reconstruction, and drops/jumps/portals/traversability roles.
**Model pin:** `tencent/hy4-flash` (fallback; `openrouter/deepseek/deepseek-v4.1-flash-1017` unavailable).
**Rank:** Q09 in [`coverage-gap-register-2026-12-06.md:32`](coverage-gap-register-2026-12-06.md:32) §3; priority Med.

## Authority and premise check

- **Authority:** Titi's PM4 document, upstream <https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md>, sections `MSPV, MSPI` (L134) and `MSLK` (L107), fetched 2026-12-06 and diffed in [`titi-upstream-delta-2026-12-06.md:33`](titi-upstream-delta-2026-12-06.md:33). The local reference is [`pm4-format-reference.md:112`](../../../docs/research/pm4-format-reference.md:112) §3.4/§3.5 and [`:351`](../../../docs/research/pm4-format-reference.md:351) §4.4/§4.5.
- **Reader verification (material):** `MSPV` is a `C3Vector` stream (12-byte stride), `MSPI` is a `uint32` index list into `MSPV`, and `MSLK` is a 20-byte record whose `0x08` i24 `MspiFirstIndex` + `0x0B` u8 `MspiIndexCount` select the window. Verified against [`Pm4ResearchReader.ParseMslk`](../../../src/core/WowViewer.Core.PM4/Services/Pm4ResearchReader.cs:175), `ParseVectors`, and `ParseUInt32List` before relying on it. The task brief's "MSPV is a vertex stream; MSPI is u32 indices" is correct; the reader is the authority.
- **Premise correction (material):** the register's "4-index 587,229 (99.86% coplanar), 5-index 629 (63.8%), 6-index 11,024 (83.8%)" is not the portal quad's own planarity; the closest receipted definition is phase-2a's source-edge vertical-plane test (`536,142/598,882`). This probe measures the quad's own planarity (99.98–100%) and the strict bottom/top contact (0.01%) separately. The metrics are not interchangeable.
- **Portal-centre definition (material):** the receipted 54.32% is the phase-0 definition: group `MSLK` by `GroupObjectId`, deduplicate the `MSPV` vertices across every link sharing that id, and compare the centre with `MSCN[len(MSUR) + id]` within 0.01 yd XY. The denominator counts every distinct connection id with a valid `MSCN` index, including ids whose links carry no path window. Reproducing this definition is what makes the numerator and denominator match exactly.

## Question and rivals

- **Q:** What are the `MSPV`/`MSPI` path kinds, and do the portal quads bridge the source and target polygons?
- **(a)** vertical wall quads — the register's leading reading.
- **(b)** portal-centre reconstruction — `MSCN[len(MSUR)+id]` is the portal quad centre.
- **(c)** drops/jumps/portals/traversability roles — the kinds carry distinct traversal semantics.

## Method

New read-only core probe [`Pm4MspvMspiPathKindProbe.cs`](../../../src/core/WowViewer.Core.PM4/Research/Pm4MspvMspiPathKindProbe.cs) loads every `*.pm4`, resolves each non-empty `MSLK` MSPI window to `MSPV` vertices, groups by window length (4/5/6/other), and measures:

1. **Verticality** — the portal polygon's Newell normal is horizontal (`|normal.Z| <= 0.1`).
2. **Addressed-target contact** — the portal's bottom edge (lowest midpoint Z) has both endpoints within 0.1 yd of the source polygon edge selected by `MSLK.Subtype`, and its top edge (highest midpoint Z) has both endpoints within 0.1 yd of the addressed target polygon boundary.
3. **Plane test** — every portal vertex lies within 0.1 yd of the Newell plane through the portal centroid.
4. **Portal-centre reconstruction** — the phase-0 per-connection-id definition above, with the 45.68% complement reported by subtraction.

Secondary contact context (clearly separate from the strict test): `srcAny` = any portal edge on the source edge; `tgtAny` = any portal edge on the target boundary; `bridged` = both. These distinguish a wrong bottom/top orientation from no contact at all.

Thin CLI [`Pm4MspvMspiPathKindSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MspvMspiPathKindSupport.cs) exposes `pm4 q09-mspv-mspi-path-kinds`; focused tests [`Pm4MspvMspiPathKindProbeTests.cs`](../../../tests/WowViewer.Core.PM4.Tests/Pm4MspvMspiPathKindProbeTests.cs) cover each metric and the controls with synthetic MSPV/MSPI/MSLK fixtures. `Program.cs` received one dispatch case and one help line; `Pm4ResearchHarnessSupport.InvokeSupportClass` received one case so `pm4 research drive` can run the probe in-process. All permutations use seed `20261206`; no per-link data is exported; no client roots, GPU, viewer runtime or production reader/writer is touched.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug --nologo` | 0 | `Build succeeded. 0 Error(s)` (pre-existing warnings only) |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~MspvMspiPathKind" --nologo` | 0 | `Passed! - Failed: 0, Passed: 11, Skipped: 0, Total: 11, Duration: 65 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 q09-mspv-mspi-path-kinds --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development` | 0 | 502 files read; per-kind numbers below |
| 4 | `dotnet ... pm4 q09-mspv-mspi-path-kinds ... --output wow-viewer/specs/279-decode-pm4-format/evidence/mspv-mspi-path-kinds-2026-12-07.json` | 0 | JSON written |
| 5 | `dotnet ... pm4 research drive --dry-run --max-iterations 2` | 0 | `[1] Q09 run-probe` (not `emit-spec`); `[2] Q18 emit-spec` |

## Criterion → evidence (real output)

| Criterion | Measured output | Verdict |
|---|---|---|
| Corpus loaded, zero-byte files retained | `files: 502 (zero-byte 114, with portal geometry 289)`; companion ADT census `1225` files, `342` zero-byte (no ADT bytes read) | PASS |
| Path-bearing census matches the register | `MSLK records: 1,273,335; path-bearing 598,882; valid windows 598,882, invalid 0; resolved targets 598,311, unresolved 571; invalid source ordinals 0` | PASS |
| Kind populations match the register | `4-index 587,229; 5-index 629; 6-index 11,024` | PASS |
| Verticality — all kinds are vertical wall quads | 4-index `587,134/587,229 = 0.9998`; 5-index `629/629 = 1.0000`; 6-index `11,024/11,024 = 1.0000`; mean `|normal.Z|` `0.0001/0.0002/0.0002` | PASS (rival (a) confirmed) |
| Plane test — portal quad is planar within 0.1 yd | 4-index `587,137/587,229 = 0.9998`; 5-index `629/629 = 1.0000`; 6-index `11,024/11,024 = 1.0000` | PASS |
| Strict addressed-target contact (bottom on source, top on target) | 4-index `31/586,696 = 0.0001`; 5-index `0/629 = 0.0000`; 6-index `7/10,986 = 0.0006` | **NEGATIVE** (rival (c) not supported under this definition) |
| Secondary contact context (any edge) | 4-index `srcAny 0.7184`, `tgtAny 0.6925`, `bridged 0.4961`; 5-index `0.9380/0.9237/0.8919`; 6-index `0.8876/0.8475/0.8252` | PASS (portal quads do touch both boundaries, but not via the bottom/top edges) |
| Portal-centre reconstruction reproduces 54.32% | `447,759/824,318 = 0.5432`; complement `0.4568`; per-link view `524,599/598,882 = 0.8760` | PASS (rival (b) reproduced exactly) |
| Positive control — portal-centre population | `447,759/824,318 = 0.5432`, `delta=-0.0000`, `pass=True` | PASS |
| Negative control — shuffled portal-to-link labels (seed 20261206) | `1/598,882 = 0.0000`, `delta=0.5432`, `pass=True` | PASS (separation 0.5432) |
| Negative control — wrong-target links | `0/598,311 = 0.0000`, `pass=True` | PASS |
| Fixture — zero-byte/missing chunks and companion ADT | `388/502 = 0.7729`, `pass=True`; probe completed with 114 zero-byte PM4 files and a 342-zero-byte ADT census | PASS |
| Deterministic synthetic coverage | 11/11 focused tests pass, including verticality, planarity, strict contact, portal-centre complement, shuffle separation, wrong-target collapse, cross-tile resolution, per-kind grouping and the zero-byte/missing-chunk fixture | PASS |

Full per-kind definitions, controls and notes are in [`mspv-mspi-path-kinds-2026-12-07.json`](mspv-mspi-path-kinds-2026-12-07.json).

## Controls

- **Positive:** the phase-0 portal-centre population reproduces `447,759/824,318 = 0.5432` exactly (complement `0.4568`).
- **Negative:** fixed-seed shuffled portal-to-link labels collapse the match rate to `1/598,882 = 0.0000` (separation `0.5432`); wrong-target links give `0/598,311 = 0.0000` strict contact.
- **Fixture:** 114 zero-byte PM4 files and a 342-zero-byte companion-ADT census do not crash the probe; no ADT bytes are read.
- **Secondary context:** `srcAny`/`tgtAny`/`bridged` are reported separately and are not used as a pass criterion for the strict contact test.

## Limitations

1. The strict contact test assumes the source edge is the lower horizontal edge and the portal quad is oriented bottom-to-top. The near-zero rate (`0.0001`) does **not** mean the portal quads are unrelated to the source edge: the secondary `srcAny`/`tgtAny`/`bridged` rates (`0.7184/0.6925/0.4961` for 4-index) show the quads do have edges on both boundaries in about half the cases. The strict test is a definition, not a decoded semantic.
2. The register's "coplanar" figures (99.86% / 63.8% / 83.8%) are not the portal quad's own planarity; phase-2a's source-edge vertical-plane test is the closest receipted definition. This probe's plane test is the quad's own plane and is 99.98–100%; the two metrics are not interchangeable.
3. The portal-centre numerator and denominator reproduce the phase-0 definition exactly, but the per-link view (`0.8760`) is higher because most links share a connection centre. The per-kind portal-centre rates (`0.8741/0.9666/0.9691`) are the per-link view, not the phase-0 per-connection-id rate.
4. The 571 unresolved targets are cross-tile links whose addressed file or `RefIndex` is absent; they are excluded from the contact denominator and retained in the census.
5. The drops/jumps/portals/traversability roles remain unlabeled. The verticality and portal-centre results confirm/reproduce existing readings; they do not name a traversal semantic.
6. No companion ADT bytes, client roots, GPU, training, viewer runtime, screenshots, FPS, audio or real-client proof were used. Compilation and synthetic unit tests prove arithmetic and wiring only; the real-file numbers above come from commands 3–4, not from the tests.
7. This receipt changes no status in the coverage-gap register, `tasks.md`, `spec.md`, the PM4 reference or any memory-bank file. The primary agent owns that integration.

## Disposition

**Partially answered, unchanged.** The verticality rival is confirmed: 99.98–100% of 4/5/6-index portal quads have a horizontal dominant normal, i.e. they are vertical wall quads. The portal-centre rival is reproduced exactly: `447,759/824,318 = 54.32%` with a `45.68%` complement. The strict addressed-target contact rival is **not supported** under the bottom-on-source/top-on-target definition (`0.0001` for 4-index), although the secondary any-edge metrics show the quads do touch both boundaries in about half the cases. The drops/jumps/portals/traversability roles remain unlabeled, so Q09 stays **Partially answered**; no status promotion is claimed.

**Why the register/reference are not edited:** the result confirms two existing readings and adds a negative strict-contact measurement, but it does not close the role question. The register row and reference §7 Q09 remain accurate as written; a status change would overstate the result.

## Write containment

Created: this receipt, [`mspv-mspi-path-kinds-2026-12-07.json`](mspv-mspi-path-kinds-2026-12-07.json), the core probe, the CLI support class and the focused test file. Modified: `Program.cs` (one dispatch case, one help line), `Pm4ResearchHarnessSupport.cs` (one in-process dispatch case) and `research-manifest.json` (one `registeredProbes` entry and the Q09 `probeCommand`). No frozen reader, `MpqArchiveCatalog.cs`, `IArchiveReader.cs`, `AlphaWdtWriter.cs`, `WorldScene`, `ViewerApp`, UI, About-box, Special-Thanks, menu or viewer-service file was edited. Nothing was staged or committed.
