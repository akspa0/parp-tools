# Contract — Pairing ledger (FR-001)

**Owner**: `harvester.v317.pairing` (Python). **Consumers**: `corpus.py`, `evaluate.py`, the C#
`development-rebuild` verb (read-only).

## 1. Inputs

| Input | CLI argument | Rule |
|---|---|---|
| Minimap directory | `--minimap-dir` | contains `development_{tile_x}_{tile_y}.png` |
| Tile inventory | `--inventory` | `tile-inventory.json` from `inspect development-tile-inventory` (C# reads the ADT/WDL) |
| Output | `--out` | `pairing.parquet` + `pairing-summary.json` |

The C# verb is the format authority:

```text
inspect development-tile-inventory --base-dir <development-adt-dir> --wdl <development.wdl> --out <tile-inventory.json>
```

It emits `{tileX, tileY, adtPath, adtSha256, terrainSpanYd, wdlOuter17, wdlInner16}` per tile, so no
ADT/WDL parsing is duplicated in Python.

## 2. Output schema (`pairing.parquet`)

| Column | Type | Nullable | Rule |
|---|---|---|---|
| `pairing_id` | string | no | `development/<x>_<y>` |
| `tile_x`, `tile_y` | int32 | no | `0..63` |
| `minimap_path` | string | no | relative to `--minimap-dir` |
| `minimap_sha256` | string | no | 64 hex chars |
| `adt_path` | string | yes | relative to `--base-dir` |
| `adt_sha256` | string | yes | required iff `adt_path` is set |
| `has_real_terrain` | bool | no | `terrain_span_yd >= 1.0` |
| `terrain_span_yd` | float32 | no | `0.0` when no ADT |
| `wdl_outer_17` | list<float32>[289] | yes | row-major 17×17 |
| `wdl_inner_16` | list<float32>[256] | yes | row-major 16×16 |
| `status` | string | no | `paired` \| `minimap_only` \| `adt_only` |
| `reason` | string | yes | required when `status != paired` |

## 3. Summary (`pairing-summary.json`)

```json
{
  "minimaps": 2252,
  "adts": 1496,
  "paired": 1496,
  "minimap_only": 756,
  "adt_only": 0,
  "real_terrain": 976,
  "flat_or_blank": 520,
  "unmatched_reasons": {"out_of_grid": 756}
}
```

## 4. Rules

1. **Total coverage.** Every `development_*.png` in `--minimap-dir` produces exactly one row.
2. **No guessing.** A minimap with no ADT is `minimap_only` with a reason; it is never paired to a
   neighbouring tile.
3. **Span is measured, not assumed.** `terrain_span_yd` is `max(height) − min(height)` over the base
   ADT's 257×257 lattice; `has_real_terrain` is derived from it.
4. **Hashes are content hashes** of the file bytes at read time.
5. **Determinism.** Rows are sorted by `(tile_y, tile_x)`; the Parquet file is byte-identical across
   runs on unchanged inputs.

## 5. Exit codes

| Code | Meaning |
|---|---|
| 0 | ledger written, all rows valid |
| 1 | ledger written, at least one row failed validation (named in the summary) |
| 2 | bad arguments or unreadable input root |
