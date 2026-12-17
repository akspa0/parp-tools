# Epic 322 — Foundations slice (T002–T004) — 2026-12-17

## Files changed

- `wow-viewer/src/core/WowViewer.Core.IO/Maps/LkAdtWriter.cs` (T002 + T003):
  - Added `public static byte[] RelocateMcnkPositions(byte[] adt, int targetTileX, int targetTileY)`
    — the ADR 319 MCNK position relocation hook, moved verbatim from
    `DevelopmentChunkStitchSupport` (same algorithm, same output bytes, same 256-chunk guard).
  - Added `public static byte[] BuildBytePreserving(byte[] adtBytes, int? targetTileX = null,
    int? targetTileY = null)` — returns a byte-identical copy when no relocation is requested;
    applies `RelocateMcnkPositions` when both tile coordinates are supplied; rejects
    half-specified coordinates.
  - Added `public static void WriteBytePreserving(string path, byte[] adtBytes, int? targetTileX =
    null, int? targetTileY = null)`.
  - File is ~804 lines (under the ~2,000 cap).
- `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentChunkStitchSupport.cs` (T002):
  - `RelocateMcnkPositions` is now a one-line delegating wrapper to
    `LkAdtWriter.RelocateMcnkPositions`; signature and behavior unchanged.
    `WriteByteCopyBytes` and `WriteStitchedTile` untouched (T005 migrates them).
- `wow-viewer/tests/WowViewer.Core.Tests/AdtWriterByteEqualityTests.cs` (T004, new):
  - `BuildBytePreserving_NoRelocation_IsByteIdentical`
  - `BuildBytePreserving_WithRelocation_MatchesRelocateMcnkPositions`
  - `BuildBytePreserving_RejectsHalfSpecifiedTileCoordinates`
  - `RelocateMcnkPositions_NewHook_MatchesOldWrapperAndRewritesPositions`
  - `WriteBytePreserving_MatchesOldWritePathByteForByte`
  - `RealTileSet_OldAndNewPaths_AreByteIdentical` (bounded to 4 tiles from
    `WOWVIEWER_ADT_BYTE_EQUALITY_DIR` or `WOWVIEWER_CLIENT_ROOT`; skips gracefully when absent)

## Verification (real output)

| Check | Command | Result |
|---|---|---|
| Build | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q` | **Build succeeded**, 0 errors, 18 warnings (pre-existing) |
| Byte-equality tests | `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~AdtWriterByteEquality"` | **Passed! Failed: 0, Passed: 6, Skipped: 0, Total: 6** |
| Archive tests | `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~Archive"` | **Passed! Failed: 0, Passed: 122, Skipped: 0, Total: 122** |
| Stitch tests | `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~DevelopmentChunkStitch"` | **Passed! Failed: 0, Passed: 16, Skipped: 0, Total: 16** |

## Honest limits / remaining

- The real-tile byte-equality test is a scaffold: it ran as a no-op pass because no staged ADT
  directory was configured in this environment. Operator-owned: set `WOWVIEWER_ADT_BYTE_EQUALITY_DIR`
  (or `WOWVIEWER_CLIENT_ROOT`) and rerun the filter.
- T005–T011 (adapter migrations) are next; T012–T014 (byte-equality run, `adt validate`, viewer
  smoke) are operator-owned / depend on the migrations.
- No ADT format, relocation algorithm, or existing output bytes changed.
