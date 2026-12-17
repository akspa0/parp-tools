# Spec 324 baseline — corpus and inputs (2026-12-17)

**Type:** setup receipt (T001). **Scope:** read-only. **Owning spec:** 324.

## Corpus

| Item | Path | Count / value |
|---|---|---|
| PM4 corpus | `wow-viewer/test_data/original_development/World/Maps/development` | **616** `.pm4` files |
| Non-empty PM4 | same | **502** |
| Stub PM4 (zero-byte) | same | **114** |
| Companion ADTs | same | **466** root + **333** `_tex0.adt` + **426** `_obj0.adt` |
| WDL | `wow-viewer/test_data/original_development/World/Maps/development/development.wdl` | present |
| Minimaps | `wow-viewer/test_data/original_development/World/Textures/Minimap` | **2,252** `.png` files |

## Naming and path notes

- PM4 files are zero-padded (`development_00_00.pm4`); ADTs and minimaps are **not**
  (`development_0_0.adt`, `development_0_0.png`). The probes resolve the unpadded name first and
  fall back to the padded name.
- The task context named the minimap directory as `wow-viewer/test_data/minimaps/development`; that
  path does **not** exist on disk. The actual minimap directory is
  `wow-viewer/test_data/original_development/World/Textures/Minimap` (2,252 PNGs). The US7 run used
  the actual path.
- **Corpus path correction (2026-12-17):** T001's original command listing used the derived copy
  `wow-viewer/test_data/development/World/Maps/development`. The authentic development corpus is
  `wow-viewer/test_data/original_development/World/Maps/development`; the US3/US7 re-runs use it
  (root + `_tex0` + `_obj0` companions, the WDL and the minimaps above).
- The development map is a **Cataclysm split family** with reversed on-disk FourCCs
  (`REVM`/`RDHM`/`KNCM`/`YLCM`/`LACM`): the root ADT carries `MCVT`/`MCNR` only; `_tex0.adt`
  carries `MTEX`/`MCLY`/`MCAL`/`MCSH` in **headerless** MCNK chunks (sub-chunks start at offset 0);
  `_obj0.adt` carries `MDDF`/`MODF`. **Correction:** the earlier baseline inspected only the root
  and wrongly concluded the ADTs carry no MCLY/MCAL; `development_0_0_tex0.adt` has 256 `MCLY` and
  203 `MCAL` chunks, and `development_0_0_obj0.adt` has 1 `MDDF` and 1 `MODF` chunk.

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
