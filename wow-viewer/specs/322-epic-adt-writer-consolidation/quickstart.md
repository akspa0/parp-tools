# Quickstart — Epic 322 ADT Writer Consolidation

**Date**: 2026-12-17
**Input**: [spec.md](spec.md), [plan.md](plan.md)

## Build

```powershell
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
```

## Focused tests

```powershell
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~AdtWriter"
```

## Byte-identical regression (the gate)

The regression test writes a bounded set of real tiles through the old and new writers and asserts
byte equality. The client root is a runtime input (never hardcoded).

## Validate

```powershell
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect -- adt validate --input <output.adt>
```

## Viewer smoke (operator-owned)

The operator loads the output ADT in the viewer and confirms it renders identically. Builds and
unit tests never prove runtime.

## Notes

- The ADT format is unchanged; the viewer is untouched.
- The byte-identical regression is the gate for every adapter migration.
