# Contract: harvest ingest (C# decoder → Python store writer)

**Feature**: 316 Multi-era donor harvest · **Date**: 2026-12-12 ·
**Consumers**: operator quickstart, harvest lane, receipts ·
**Transport**: CLI + length-prefixed stdout stream (`donor-stream-v1`) — no HTTP, no shared process.

Authority: [`../research.md`](../research.md) R4 (protocol), R5 (threading), R6 (resume/publication);
[`../data-model.md`](../data-model.md) §1–§4, §11.

---

## 1. Two processes, one pipe

```text
WowViewer.Tool.Inspect donor-archive-export   ──stdout frames──▶   harvester.donor_archive ingest --from-stdin
   (C#: frozen readers decode client data)                          (Python: TensorStore zarr3 writer)
```

The C# side never opens the Zarr store. The Python side never opens a client archive. The pipe is the
only seam (FR09/FR10).

## 2. Frame format — `donor-stream-v1`

```text
frame  := magic "D316" (4 bytes) | body_len (uint32 LE) | body
body   := header_len (uint32 LE) | header (UTF-8 JSON) | payload (raw bytes)
stream := frame* | "ENDS" (4 bytes) sentinel
```

Header fields (all required unless marked optional):

| field | type | notes |
|---|---|---|
| `stream_version` | str | `donor-stream-v1` |
| `build_id` | str | canonical underscore form (`3_0_1_8303`) |
| `map` | str | map directory name |
| `tile_x`, `tile_y` | int | 0..63 |
| `chunk_row`, `chunk_col` | int | 0..15; `-1` for tile-level kinds |
| `kind` | str | a kind from [`../data-model.md`](../data-model.md) §13 |
| `dtype` | str | `float32` \| `uint8` \| `int32` \| `int64` \| `uint16` \| `bool` \| `bytes` |
| `shape` | list[int] | exact payload shape; `[]` for scalars |
| `payload_sha256` | str | SHA-256 of `payload` |
| `source_path` | str | forward slashes, lowercase |
| `source_sha256` | str | SHA-256 of the whole source file |
| `source_bytes_sha256` | str | SHA-256 of the raw chunk/file bytes carried in `raw` frames |
| `era_profile` | str | `alpha-0.5.3` \| `lk-monolithic` \| `cata-split` |
| `raw` | bool | true when `payload` is undecoded source bytes |
| `area_id`, `mcnk_flags`, `liquid_type`, `wdl_region_id` | int | metadata markers; `-1` when not applicable |
| `derivation` | str | `harvested` or `derived:<rule-id>` |
| `absent_reason` | str (optional) | set on an `absent` frame — the writer records it, never zero-fills |

Rules:
- A frame is written atomically under one mutex; frames are never interleaved (research R5).
- Frame order is **not** guaranteed. The writer is order-independent: every write is keyed.
- Diagnostics go to stderr only. stdout carries frames and the final `ENDS` sentinel.
- An `absent` frame is a first-class record: it produces a `present_<kind>=0` entry and a manifest
  row with `reason`. Silence is never used to mean absent (FR03).

## 3. C# exporter invocation

```powershell
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll `
  donor-archive-export `
  --client-root <configured-client-root> `
  --build-id 3_0_1_8303 `
  --maps all `
  --kinds all `
  --workers 8 `
  --out-frames - `
  --out-summary wow-viewer/output/tmp/donor316/export-3_0_1_8303.json
```

- `--client-root` — runtime configuration; never a source default (AGENTS §5, FR03).
- `--maps` — `all` or a comma list; `--tiles` optional `x_y` filter for bounded runs.
- `--kinds` — `all` or a comma list of §13 kinds; `all` includes `raw_*` custody frames.
- `--workers` — decode threads; one archive-reader instance per worker (research R5).
- `--out-frames -` — stdout; a file path is allowed for offline replay of a captured stream.
- `--out-summary` — JSON summary (counts, per-kind totals, wall-clock, worker count).

## 4. Python writer invocation

```powershell
# from wow-viewer/data-harvester (uv env)
uv run python -m harvester.donor_archive ingest `
  --from-stdin `
  --archive ../output/zarr/donor-archive `
  --build-id 3_0_1_8303 `
  [--dry-run] `
  [--limit-tiles <n>] `
  [--out-summary ../output/tmp/donor316/ingest-3_0_1_8303.json]
```

- `--archive` — archive root; must resolve under `wow-viewer/output/` or an operator-supplied path
  (write containment; refusal is exit 2).
- `--build-id` — must match every frame's `build_id`; a mismatch aborts the run (exit 2) rather than
  writing into the wrong revision.
- `--dry-run` — **default posture for agent-side validation**: consume frames, hash, report
  would-write/would-skip counts, write nothing.
- `--limit-tiles` — bounded sample for agent-side validation; full runs are operator-owned.

## 5. Behaviour

1. Open or create `revisions/<rev_id>/` with `state=staging` (a resumed run reuses the staging
   revision named in `manifest/latest.json`).
2. Per frame: verify `payload_sha256`; consult `manifest/chunks.parquet` (or `tiles.parquet` for
   tile-level kinds); unchanged → skip; changed/new → write the array chunk, the `present_<kind>`
   entry, the Parquet row and the raw blob.
3. Batch commits per tile so a kill mid-tile loses at most one tile of work.
4. Append the run row to `manifest/runs.parquet`; update `manifest/latest.json`.
5. `finalize` (separate verb) writes `COMPLETE.json` and the `catalog.parquet` row, flipping
   `state=complete`. **Ingest never publishes a revision as complete.**

## 6. stdout (machine summary, single JSON line at end)

```json
{
  "run_id": "01JD...",
  "rev_id": "01JD...",
  "build_id": "3_0_1_8303",
  "archive": "../output/zarr/donor-archive",
  "frames_read": 412000,
  "objects_written": 398000,
  "objects_skipped_unchanged": 14000,
  "objects_failed": 0,
  "absent_recorded": 812,
  "wall_clock_s": 0.0,
  "schema_version": "donor-archive-v1"
}
```

`wall_clock_s` is measured and quoted verbatim in the §9.2 receipt.

## 7. Exit codes

| code | meaning |
|---|---|
| 0 | success (including an all-skipped re-run) |
| 1 | one or more frames failed (recorded in the manifest with reasons; accounting still completes) |
| 2 | usage/containment error (bad args, archive root outside allowed roots, build-id mismatch, missing stream) |
| 3 | stream protocol violation (bad magic, truncated frame, sha mismatch) — the run aborts and the staging revision is marked `failed` |

## 8. Acceptance hooks

- US1: a killed harvest resumes without re-reading completed tiles — proven by killing a bounded run
  and re-running with `--dry-run` (expect `objects_written ≈ 0` for completed tiles).
- US1: a second pass on unchanged clients rewrites 0 signal bytes (success criterion 1).
- FR03: every map/WDT/ADT/WDL/asset is either written or recorded absent with a reason; the summary
  counts must sum to the exporter's inventory count.
- FR09: the receipt records that no C# process opened the Zarr store and no Python process opened a
  client archive.
- Receipts: command + exit code + both summary JSONs → `specs/316-multi-era-donor-harvest/evidence/`.
