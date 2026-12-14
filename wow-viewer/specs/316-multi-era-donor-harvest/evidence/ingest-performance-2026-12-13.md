# Receipt — Spec 316 ingest performance, 2026-12-13

**Operator hypothesis (first pass):** ingest is slow because of compression; disable it and rely on deduplication. **Measured finding:** compression was not the bottleneck. Frame decode is 0.039 s for 3,126 frames; the cost was one sequential TensorStore `.write().result()` per frame (~10 ms each). Batching writes with a bounded 256-future drain cut ingest from 32.9 s to 6.6 s (**5.0×**).

**Operator directive (second pass, 2026-12-13):** make `zstd` the default Zarr v3 chunk codec — a fast modern codec, not gzip and not uncompressed. `gzip` and `none` remain accepted for backward compatibility. Both readers were extended and the three-codec comparison below was re-measured on the same real 2-tile export.

## Files changed

| File | Change |
|---|---|
| `data-harvester/src/harvester/v316/store.py` | `DonorArchiveStore(compression=None\|"gzip"\|"zstd")`, default `"zstd"` level 3; constants `COMPRESSION_CODEC="zstd"`, `COMPRESSION_LEVEL=3`, `LEGACY_GZIP_*`; `_open_zarr_array` emits `[bytes, zstd(3)]` by default, `[bytes, gzip(4)]` for legacy, `[bytes]` for `none`; batched writes unchanged |
| `data-harvester/src/harvester/v316/plainfile.py` | `PlainZarrArray` decodes `zstd` via Python 3.14 `compression.zstd` and `gzip` via `gzip`; `none` unchanged |
| `data-harvester/scripts/v316_dataset.py` | `build --codec zstd\|gzip\|none` (default `zstd`); passed to the store |
| `data-harvester/tests/v316/test_store.py` | codec round-trip parametrized over all three; default-is-zstd test asserts level 3 |
| `data-harvester/tests/v316/test_plainfile.py` | zstd level-3 round-trip; unsupported-codec fixture now uses `blosc` |
| `data-harvester/tests/v316/test_v316_dataset.py` | `test_build_codec_defaults_to_zstd` asserts CLI default and all three choices |
| `src/core/WowViewer.Core.IO/Maps/DonorArchiveReader.cs` | `DonorZarrArray.Open` accepts `zstd`; `ReadChunk` decompresses via `ZstdSharp.Decompressor.Unwrap`; gzip/none unchanged; public API unchanged |
| `src/core/WowViewer.Core.IO/WowViewer.Core.IO.csproj` | `PackageReference Include="ZstdSharp.Port"` |
| `Directory.Packages.props` | `PackageVersion Include="ZstdSharp.Port" Version="0.8.7"` (central package management) |
| `tests/WowViewer.Core.Tests/DonorArchiveReaderTests.cs` | `WriteArray` codec parameter; new `ReadPrefix_DecodesZstdChunk` test |

Existing digest-based dedup (`objects_skipped_unchanged`) is unchanged; it already avoids rewriting identical payloads on re-harvest. The archive layout is unchanged.

## Commands and exit status

| Command | Exit | Result |
|---|---|---|
| `uv run python ../../wow-viewer/output/tmp/profile-ingest.py` (cwd `wow-viewer/data-harvester`) | 0 | `frames=3126 read_only_s=0.039 frames_per_s=80276.5` |
| `powershell -NoProfile -ExecutionPolicy Bypass -File wow-viewer/output/tmp/benchmark-codec.ps1` (before batching) | 0 | gzip `ingest_ms=32864 archive_bytes=1404043 transfer_ms=1717`; none `ingest_ms=42240 archive_bytes=3473935 transfer_ms=1235` |
| same command (after batching) | 0 | gzip `ingest_ms=6638 archive_bytes=1404039 transfer_ms=1518`; none `ingest_ms=9465 archive_bytes=3514173 transfer_ms=1226` |
| `powershell -NoProfile -ExecutionPolicy Bypass -File wow-viewer/output/tmp/benchmark-codec-zstd.ps1` (three codecs, after zstd) | 0 | zstd `ingest_ms=6768 archive_bytes=1387095 transfer_ms=1586`; gzip `ingest_ms=6767 archive_bytes=1404043 transfer_ms=1252`; none `ingest_ms=8832 archive_bytes=3514173 transfer_ms=1141`; all `written=3106 failed=0 verify_ok=True source_reads=0 tiles_succeeded=2 tiles_failed=0 valid=2 total_bytes=842648`; all `adt validate FAILED=0` |
| `uv run python -m pytest tests/v316 -q` | 0 | `149 passed in 40.37s` |
| `uv run ruff check src/harvester/v316/store.py src/harvester/v316/plainfile.py scripts/v316_dataset.py tests/v316/test_store.py tests/v316/test_plainfile.py tests/v316/test_v316_dataset.py` | 0 | `All checks passed!` |
| `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `0 Error(s)` |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~DonorArchive"` | 0 | `Failed: 0, Passed: 32, Skipped: 0` |
| `dotnet <tool.dll> donor-archive-transfer --archive .../codec-bench-zstd --rev-id 01M9Q6213J2W8E3324BGB1CD7H --map Kalimdor --tiles 0_0,1_0 --out-dir .../codec-bench-zstd-transfer` | 0 | `tiles_succeeded 2`, `tiles_failed 0`, both `validation.valid true`, 842,648 bytes, 1,195 ms |
| `dotnet <tool.dll> adt validate .../codec-bench-zstd-transfer/Kalimdor_0_0.adt` | 0 | `files=1 passed=1 FAILED=0`; `chunks=268 odd=0 mcnk=256` |

## Measured tradeoff (2-tile real archive, 3,106 objects, after batching)

| Codec | Ingest | Archive bytes | Batch transfer |
|---|---|---|---|
| `zstd` level 3 (**new default**) | 6,768 ms | **1,387,095** | 1,586 ms |
| `gzip` level 4 (legacy) | 6,767 ms | 1,404,039 | 1,252 ms |
| `none` (uncompressed) | 8,832 ms | 3,514,173 | **1,141 ms** |

zstd is the smallest of the three (1.2% smaller than gzip, 2.5× smaller than none) and ingests at parity with gzip; uncompressed remains the fastest to read in this single run. All three produce byte-identical transfer output (842,648 bytes) and valid ADTs. These are single-run numbers on this machine, not a benchmark claim.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Find the real bottleneck | Profile: 3,126 frames decoded in 0.039 s; 32.9 s ingest is TensorStore write latency |
| Speed up ingest | Batched writes: 32,864 ms → 6,638 ms (gzip), 42,240 ms → 9,465 ms (none) |
| zstd is the default | `DonorArchiveStore` default `compression="zstd"`; CLI `build --codec` default `zstd`; `test_default_codec_is_zstd` asserts level 3 in `zarr.json` |
| Backward compatibility | `test_codec_round_trip` parametrized over `None`, `gzip`, `zstd`; all three read byte-identically through `PlainZarrArray` |
| Both readers decode zstd | Python `compression.zstd` test; C# `ReadPrefix_DecodesZstdChunk` test; real zstd archive `zarr.json` shows `[bytes, zstd(level 3)]` and C# transfer 2/2 valid |
| No regression | `pytest tests/v316` 149/149, ruff clean, C# `DonorArchive` 32/32, solution build 0 errors |
| End-to-end proof | zstd archive build/finalize/verify `source_reads 0`; `donor-archive-transfer` 2/2 valid; `adt validate` FAILED=0 |

## Independent verification (primary agent)

Re-ran outside the implementing context: `dotnet build wow-viewer/WowViewer.slnx -c Debug`
→ `0 Error(s)`; `dotnet test ... --filter "FullyQualifiedName~DonorArchive"` →
`Failed: 0, Passed: 32`; `uv run python -m pytest tests/v316 -q` → `149 passed in 37.93s`;
`donor-archive-transfer` on `codec-bench-zstd` rev `01M9Q6213J2W8E3324BGB1CD7H` →
`tiles_succeeded 2`, `validation.valid true`, 842,648 bytes; `adt validate` on the
output ADT → `files=1 passed=1 FAILED=0`, `chunks=268 odd=0 mcnk=256`. The C# reader
decoded the zstd chunks end to end.

## Boundaries

No visual, FPS, audio or client-load claim. The full seven-revision harvest remains operator-owned; the commands in [`run-full-harvest-2026-12-13.ps1`](../../../../scripts/run-full-harvest-2026-12-13.ps1) now write zstd by default. Preferred delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` was unavailable in this harness (no model-pinning sub-agent tool); primary-agent fallback used.
