# Receipt — Spec 317 T040 frozen-file and boundary check

**Date**: 2026-12-14
**Task**: T040 — frozen-file and boundary check
**Status**: pass. No frozen reader/writer diff, no `WorldScene`/`ViewerApp` change, no file above ~2,000 lines, no machine-local path in the v317 source/tests.

## Checks

| Check | Command | Result |
|---|---|---|
| Frozen reader/writer diff | `git diff --stat -- wow-viewer/src/core/WowViewer.Core.IO/Lk wow-viewer/src/core/WowViewer.Core.IO/Alpha wow-viewer/src/core/WowViewer.Core.IO/Archive` | **empty** — no `LkAdtReader`/`LkAdtWriter`/`AlphaWdtWriter`/`MpqArchiveCatalog` change |
| `WorldScene`/`ViewerApp` members | `git status --short` | no `WorldScene.cs` / `ViewerApp.cs` entry |
| Source file size | `Get-ChildItem .../v317/*.py \| Measure-Object -Line` | max `regions.py` **501** lines; every file < 2,000 |
| Machine-local paths | `Select-String -Pattern 'H:\CLIENTS','J:\fresh','I:\parp'` over `v317/*.py` + `tests/v317/*.py` | **no matches** |

## Line counts (v317 package)

| File | Lines |
|---|---|
| `regions.py` | 501 |
| `cli.py` | 266 |
| `curation.py` | 235 |
| `evaluate.py` | 207 |
| `detail.py` | 206 |
| `pairing.py` | 178 |
| `manifest.py` | 176 |
| `estimate.py` | 175 |
| `comfy.py` | 164 |
| `wdl_helper.py` | 158 |
| `heightio.py` | 142 |
| `__init__.py` | 142 |
| `depth_model.py` | 122 |
| `model_identity.py` | 101 |
| `inpaint.py` | 91 |
| `calibration.py` | 89 |
| `objects.py` | 82 |
| `prior.py` | 76 |

## Notes

- `comfy.py`, `depth_model.py` and `test_comfy.py` show as modified in `git status`; those are
  pre-existing uncommitted changes from the prior session (T013/T016/T017), not this session.
- `imgui.ini` is a viewer UI state file, not source.
- The new C# files (`ContiguousRegionWriter.cs`, `DevelopmentRebuildManifest.cs`, `HeightNpzReader.cs`)
  are in `WowViewer.Core.IO/Maps/`, not the frozen reader/writer directories.
