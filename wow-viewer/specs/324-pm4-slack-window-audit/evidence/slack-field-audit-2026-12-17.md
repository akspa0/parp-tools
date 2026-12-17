# Spec 324 US1 — slack-field audit receipt (2026-12-17)

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 324 (US1, FR-001, SC-001).
**Question:** Is any constant/reserved PM4 field actually carrying signal across the 616-file corpus?

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | 0 | `0 Error(s)` |
| 2 | `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~Pm4SlackFieldAudit"` | 0 | `Passed! - Failed: 0, Passed: 4, Skipped: 0, Total: 4` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 slack-field-audit --input wow-viewer/test_data/original_development/World/Maps/development --output wow-viewer/output/pm4-research/spec324/slack-field-audit.json` | 0 | real output below (re-run on `original_development`; identical numbers) |

## Real output

```text
PM4 slack-field audit (read-only; Spec 324 US1)
input: I:\parp\parp-tools\wow-viewer\test_data\original_development\World\Maps\development
files: 616 (non-zero 502, stub 114)

=== FIELDS (chunk.field offset width expected distinct disposition)
MSHD.zero0         off=0x0C w=4 expected=0        distinct=     1 disposition=constant
    counts: 0x0:502
MSHD.zero1         off=0x10 w=4 expected=0        distinct=     1 disposition=constant
    counts: 0x0:502
MSHD.zero2         off=0x14 w=4 expected=0        distinct=     1 disposition=constant
    counts: 0x0:502
MSHD.zero3         off=0x18 w=4 expected=0        distinct=     1 disposition=constant
    counts: 0x0:502
MSHD.zero4         off=0x1C w=4 expected=0        distinct=     1 disposition=constant
    counts: 0x0:502
MSHD.a             off=0x00 w=4 expected=varies   distinct=   155 disposition=signal
    counts: 0x216:289, 0xD1:5, 0x1A:4, 0x1C0:4, 0x2:3, 0x2A:3
    rival: multi-tile rectangle overlap (Spec 279 Q02) or per-tile coordinate
MSHD.b             off=0x04 w=4 expected=varies   distinct=   227 disposition=signal
    counts: 0x1:140, 0x3CE:13, 0xCBE:13, 0x17A:8, 0xCD5:8, 0xF9:5
    rival: constant over a neighbouring-tile group (Spec 279 Q02) or region id
MSHD.c             off=0x08 w=4 expected=varies   distinct=   152 disposition=signal
    counts: 0x216:292, 0x1:6, 0x178:5, 0x194:4, 0x1DD:4, 0x4F:3
    rival: multi-tile rectangle overlap (Spec 279 Q02) or per-tile coordinate
MSLK.0x02          off=0x02 w=2 expected=0        distinct=     1 disposition=constant
    counts: 0x0:1273335
MPRL.0x02          off=0x02 w=2 expected=-1       distinct=     1 disposition=constant
    counts: -1:178588
MPRL.0x06          off=0x06 w=2 expected=0x8000   distinct=     1 disposition=constant
    counts: 0x8000:178588
MSUR.0x03          off=0x03 w=1 expected=0        distinct=     1 disposition=constant
    counts: 0x0:518092
MPRR.leaf.0x06     off=0x06 w=2 expected=0        distinct=     1 disposition=constant
    counts: 0x0:3247873
```

## Criterion → evidence

| Criterion | Measured output | Verdict |
|---|---|---|
| Corpus loaded | `files: 616 (non-zero 502, stub 114)` | PASS |
| MSHD five zero `u32`s | `MSHD.zero0..zero4` each `distinct=1`, `0x0:502`, `constant` | PASS (constant) |
| MSLK `0x02` | `distinct=1`, `0x0:1,273,335`, `constant` | PASS (constant) |
| MPRL `0x02` | `distinct=1`, `-1:178,588`, `constant` | PASS (constant) |
| MPRL `0x06` | `distinct=1`, `0x8000:178,588`, `constant` | PASS (constant) |
| MSUR `0x03` | `distinct=1`, `0x0:518,092`, `constant` | PASS (constant) |
| MPRR leaf `0x06` | `distinct=1`, `0x0:3,247,873`, `constant` | PASS (constant; re-confirms Spec 306 T007–T009) |
| MSHD `a`/`b`/`c` | `a` 155 distinct, `b` 227 distinct, `c` 152 distinct, `signal` with rival | PASS (signal, rival named) |
| Outlier handling | synthetic test `OneOutlierIsReportedAndNotAveragedAway` → outlier `development_00_02.pm4=0x7` | PASS |

## Disposition

- **Every constant/reserved field is constant across all 502 non-empty files.** No hidden signal in
  the slack fields. The negatives are recorded in the Spec 279 ruled-out register
  (`specs/279-decode-pm4-format/evidence/ruled-out-register-2026-12-17.md`).
- **MSHD `a`/`b`/`c` vary** (155/227/152 distinct values); they are the known multi-tile rectangle
  fields (Spec 279 Q02), not slack. The rival is named; no new meaning is claimed here.
- MPRR leaf `+0x06` was already closed by Spec 306 T007–T009 (constant zero across 4,287,660
  blocks); this audit re-confirms it in the same pass and does not re-run that probe.

## Limitations

- Read-only variance audit; no production reader or writer is changed.
- A constant field is not proof of "no meaning"; it is proof that the field carries no per-record
  variance on this corpus.
