# Quickstart — Epic 320 Archive Layer Consolidation

**Date**: 2026-12-17
**Input**: [spec.md](spec.md), [plan.md](plan.md)

## Build

```powershell
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
```

## Focused tests

```powershell
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~Archive"
```

## Byte-equality regression (the gate)

The regression test reads a bounded set of real client files (ADT, WDT, WDL, BLP, DBC, M2, WMO,
PM4) through the old and new paths and asserts byte equality. The client root is a runtime input
(never hardcoded):

```powershell
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~ArchiveByteEquality"
```

## Tool smoke (bounded)

```powershell
# inspect: read a client file through the single catalog
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect -- archive read-text --client-root <client-root> --path "World\Maps\Northrend\Northrend_32_16.adt"

# wdl-read: read a WDL through the single catalog
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/wdl-read/WowViewer.Tool.WdlRead -- read --client-root <client-root> --map Northrend --output <out.npz>
```

## Viewer smoke (operator-owned)

The operator loads a map in the viewer and confirms it renders identically. Builds and unit tests
never prove runtime.

## Notes

- The client root is a runtime input; never hardcode a machine-local path.
- The `IArchiveCatalog` contract is frozen for the viewer; any change is additive and opt-in.
- `AlphaArchiveReader` keeps its public API (the viewer uses it for per-asset MPQ fallback).
