# Epic 320 T011 — Real-client byte-equality run (2026-12-17)

## Command (operator-run, PowerShell 7)

```powershell
$env:WOWVIEWER_CLIENT_ROOT = 'H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8303\World of Warcraft'
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~ArchiveByteEquality"
```

## Result (real output)

```text
Test summary: total: 1, failed: 0, succeeded: 1, skipped: 0, duration: 4.5s
Build succeeded in 4.5s
```

The test exercised real client bytes (4.5 s, not the instant skip path): it loaded the 3.0.1.8303
client root through both `MpqArchiveCatalog` (new path) and `NativeMpqService` (old path), selected
a bounded set of virtual paths across `.adt .wdt .wdl .blp .dbc .m2 .mdx .wmo .pm4`, and asserted
`FileExists`, `ReadFile` bytes and `ReadFileCopiesLowestFirst` agree.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Same virtual path resolves to the same bytes before/after | `ArchiveByteEqualityTests.RealClientBoundedSet_OldAndNewPathsReturnIdenticalBytes` passed on the real 3.0.1.8303 client root |
| Bounded real client set | ≤ 8 files per extension across the 9 target extensions |
| Client root is a runtime input | `WOWVIEWER_CLIENT_ROOT` env var; no hardcoded path in source |
