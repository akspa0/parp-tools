# Spec 324 US2 — chunk-coverage receipt (2026-12-17)

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 324 (US2, FR-002, SC-002).
**Question:** Are there any bytes in a PM4 file not covered by a chunk or a record (inter-chunk
padding, gaps, or chunk-size-vs-record-sum slack)?

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | 0 | `0 Error(s)` |
| 2 | `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~Pm4ChunkCoverage"` | 0 | `Passed! - Failed: 0, Passed: 4, Skipped: 0, Total: 4` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 chunk-coverage --input wow-viewer/test_data/original_development/World/Maps/development --output wow-viewer/output/pm4-research/spec324/chunk-coverage.json` | 0 | real output below (re-run on `original_development`; identical numbers) |

## Real output

```text
PM4 chunk-coverage audit (read-only; Spec 324 US2)
input: I:\parp\parp-tools\wow-viewer\test_data\original_development\World\Maps\development
files: 616 (stub 114, covered 502, gap 0)
bytes: file=177290071 chunkCovered=177290071 uncovered=0
```

## Criterion → evidence

| Criterion | Measured output | Verdict |
|---|---|---|
| All 616 files covered | `files: 616 (stub 114, covered 502, gap 0)` | PASS |
| File size vs chunk-covered bytes | `file=177,290,071` = `chunkCovered=177,290,071` | PASS (exact) |
| Uncovered byte ranges | `uncovered=0`; no `GAP` lines printed | PASS (none) |
| Chunk size vs record sum | no `mismatch` lines printed; every fixed-stride chunk payload is a whole multiple of its stride | PASS (none) |
| Synthetic gap detection | test `TrailingBytesAreReportedAsAnUncoveredRange` → `off=clean.Length len=5 hex=DEADBEEF01` | PASS |
| Synthetic mismatch detection | test `ChunkSizeNotAMultipleOfRecordStrideIsReportedAsMismatch` → `MSLK declared=21 recordSum=20 remainder=1` | PASS |

## Disposition

- **Negative: there is no inter-chunk padding, no uncovered byte range, and no chunk-size-vs-record
  slack in the 616-file corpus.** Every byte of the 177,290,071-byte corpus is covered by a chunk
  header or payload, and every fixed-stride chunk payload is a whole multiple of its record stride.
- Recorded in the Spec 279 ruled-out register
  (`specs/279-decode-pm4-format/evidence/ruled-out-register-2026-12-17.md`).

## Limitations

- Read-only coverage audit; no production reader or writer is changed.
- The 114 stub files are zero-byte and contribute no bytes; they are reported as `stub`, not
  silently dropped.
- A zero uncovered-byte count rules out hidden bytes *between* chunks; it does not rule out hidden
  meaning inside a known field (US1 covers the constant fields).
