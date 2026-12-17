# Spec 324 US4 — MSUR window-layout receipt (2026-12-17)

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 324 (US4, FR-004, SC-004).
**Question:** Are the MSUR → MSVI / MSLK / MSVT windows contiguous and back-to-back across the
object corpus, and is MSVT in first-use order?

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | 0 | `0 Error(s)` |
| 2 | `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~Pm4MsurWindow"` | 0 | `Passed! - Failed: 0, Passed: 4, Skipped: 0, Total: 4` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 msur-window --input wow-viewer/test_data/original_development/World/Maps/development --output wow-viewer/output/pm4-research/spec324/msur-window.json` | 0 | real output below (re-run on `original_development`; identical numbers) |

## Real output

```text
PM4 MSUR window-layout audit (read-only; Spec 324 US4)
input: I:\parp\parp-tools\wow-viewer\test_data\original_development\World\Maps\development
files: 616 (with objects 309, contiguous 309, gap 0)
MSUR total: 518092
MSVI pairs: 517783/517783 back-to-back
MSLK pairs: 517783/517783 back-to-back
MSVT first-use order files: 309/309
```

## Criterion → evidence

| Criterion | Measured output | Verdict |
|---|---|---|
| All 309 object files covered | `with objects 309, contiguous 309, gap 0` | PASS |
| MSUR count | `MSUR total: 518,092` | PASS |
| MSVI windows back-to-back | `517,783/517,783` consecutive pairs satisfy `MsviFirstIndex[n] + IndexCount[n] == MsviFirstIndex[n+1]` | PASS |
| MSLK windows back-to-back | `517,783/517,783` consecutive pairs satisfy `_0x18[n] + AttributeMask[n] == _0x18[n+1]` | PASS |
| Exact MSVI/MSLK coverage | no `msvi-coverage` / `mslk-coverage` gap rows; every stream entry covered once | PASS |
| MSVT first-use order | `309/309` files | PASS |
| Synthetic gap detection | test `MsviGapIsReportedWithIndexAndRange` → `msur[0] msvi-gap start=3 end=4` | PASS |
| Synthetic non-first-use detection | test `NonFirstUseVertexOrderIsReported` → `msvtFirstUseOrder=false` | PASS |

## Disposition

- **Confirmed: the MSUR → MSVI / MSLK / MSVT window layout is contiguous and back-to-back on all
  309 object files.** The operator's "windows of data" observation is real and now confirmed on our
  corpus with numbers: 517,783/517,783 MSVI pairs and 517,783/517,783 MSLK pairs are back-to-back,
  and MSVT is in first-use order on 309/309 files.
- This matches Titi's 2026-12-17 statement ("MSVI and MSLK windows are back to back in MSUR order;
  MSVT holds every vertex once, in order of first use in MSVI").
- No negative to record; the positive is recorded in the Spec 279 claim ledger.

## Limitations

- Read-only window-layout audit; no production reader or writer is changed.
- The command `pm4 msur-window` now runs this Spec 324 layout audit; the earlier Spec 279 chain
  analyzer remains available as `pm4 msur-window-chain`.
- Contiguity is a structural fact; it does not by itself prove the semantic meaning of each window.
