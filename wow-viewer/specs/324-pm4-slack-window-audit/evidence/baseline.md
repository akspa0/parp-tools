# Spec 324 baseline — corpus and inputs (2026-12-17)

**Type:** setup receipt (T001). **Scope:** read-only. **Owning spec:** 324.

## Corpus

| Item | Path | Count / value |
|---|---|---|
| PM4 corpus | `wow-viewer/test_data/development/World/Maps/development` | **616** `.pm4` files |
| Non-empty PM4 | same | **502** |
| Stub PM4 (zero-byte) | same | **114** |
| Companion root ADTs | same | **1,225** `.adt` files (root + `_tex0` + `_obj0`) |
| WDL | `wow-viewer/test_data/development/World/Maps/development/development.wdl` | present |
| Minimaps | `wow-viewer/test_data/development/World/Textures/Minimap` | **2,252** `.png` files |

## Naming and path notes

- PM4 files are zero-padded (`development_00_00.pm4`); ADTs and minimaps are **not**
  (`development_0_0.adt`, `development_0_0.png`). The probes resolve the unpadded name first and
  fall back to the padded name.
- The task context named the minimap directory as `wow-viewer/test_data/minimaps/development`; that
  path does **not** exist on disk. The actual minimap directory is
  `wow-viewer/test_data/development/World/Textures/Minimap` (2,252 PNGs). The US7 run used the
  actual path.
- The development ADTs are the older reversed-fourCC format (`REVM`/`RDHM`/`KNCM`/`TVCM`/`RNCM`)
  and carry **no MCLY/MCAL** subchunks (0 occurrences in `development_31_38.adt`). They carry MCNR
  and MCVT.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dir /b wow-viewer\test_data\development\World\Maps\development\*.pm4 \| find /c /v ""` | 0 | `616` |
| 2 | `dir /b wow-viewer\test_data\development\World\Maps\development\*.adt \| find /c /v ""` | 0 | `1225` |
| 3 | `dir /b wow-viewer\test_data\development\World\Maps\development\*.wdl` | 0 | `development.wdl` |
| 4 | `dir /b wow-viewer\test_data\development\World\Textures\Minimap\*.png \| find /c /v ""` | 0 | `2252` |
| 5 | `dir /b wow-viewer\test_data\minimaps\development` | 1 | path does not exist (see note above) |
| 6 | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | 0 | `0 Error(s)` |
| 7 | `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --nologo` | 0 | `Passed! - Failed: 0, Passed: 473, Skipped: 0, Total: 473` |

## Criterion → evidence

| Criterion | Evidence | Verdict |
|---|---|---|
| 616 PM4 files | command 1 → `616` | PASS |
| 502 non-empty / 114 stub | `pm4 slack-field-audit` → `files: 616 (non-zero 502, stub 114)` | PASS |
| Companion ADTs present | command 2 → `1225` | PASS |
| WDL present | command 3 → `development.wdl` | PASS |
| Minimaps present | command 4 → `2252`; actual path differs from the task context | PASS (path corrected) |
| Build clean | command 6 → `0 Error(s)` | PASS |
| Existing PM4 suite green | command 7 → `473/473` | PASS |

## Limitations

- This is a read-only corpus/input baseline. It is not runtime, visual, FPS, audio or client proof.
- The minimap path in the task context was wrong; the actual path is recorded above and used by the
  US7 probe.
