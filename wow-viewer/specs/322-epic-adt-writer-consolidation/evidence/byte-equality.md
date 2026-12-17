# Epic 322 T012 — Byte-equality run on the real development ADT set (2026-12-17)

## Command (operator-run, PowerShell 7)

```powershell
$env:WOWVIEWER_ADT_BYTE_EQUALITY_DIR = 'I:\parp\parp-tools\wow-viewer\test_data\original_development\World\Maps\development'
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~AdtWriterByteEquality"
```

## Result (real output)

```text
Passed!  - Failed:     0, Passed:     6, Skipped:     0, Total:     6, Duration: 89 ms - WowViewer.Core.Tests.dll (net10.0)
```

## First-run failure and fix

The first run failed with `System.IO.InvalidDataException : MCNK relocation patched 0 chunks,
expected 256`. Root cause: the real `test_data/original_development` ADTs are Cataclysm
split-format (normal `MCNK` tokens), not the reversed-`KNCM` donor format the ADR 319 relocation
hook targets. The test was corrected to compare the no-relocation byte-preserving path on the real
tiles (old = raw `File.WriteAllBytes`, new = `LkAdtWriter.WriteBytePreserving`), which is the actual
byte-copy donor transfer path; the relocation path remains covered by the synthetic `KNCM` test
(`RelocateMcnkPositions_NewHook_MatchesOldWrapperAndRewritesPositions`). Re-run: 6/6 passed.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Same inputs produce byte-identical outputs | `RealTileSet_OldAndNewPaths_AreByteIdentical` passed on 4 real root ADTs from `test_data/original_development/World/Maps/development` |
| Byte-preserving mode is byte-identical | `BuildBytePreserving_NoRelocation_IsByteIdentical`, `WriteBytePreserving_MatchesOldWritePathByteForByte` |
| Relocation hook matches the old path | `RelocateMcnkPositions_NewHook_MatchesOldWrapperAndRewritesPositions` |
| Bounded real tile set | 4 root ADTs (siblings `_tex0`/`_obj0` filtered out) |
