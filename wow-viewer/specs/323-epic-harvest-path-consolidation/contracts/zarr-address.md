# Contract: Zarr v3 Layout & Address Grammar (Epic 323)

**Status**: the C#/Python contract; the two implementations reference it.
**Producers**: `DonorArchiveExportSupport` (C#), `harvester/v316/store.py` (Python).
**Consumers**: `DonorZarrArray` (C#), `PlainZarrArray` (Python), `DonorArchiveAddress` (C#),
`harvester/v316/contracts.py` (Python).
**Verified against**: `harvester/v316/contracts.py`, `harvester/v316/plainfile.py`,
`harvester/v316/addressing.py`, `DonorArchiveAddress.cs`, `DonorArchiveReader.cs` (2026-12-17).

## Zarr v3 layout

- `zarr_format`: 3
- `node_type`: array
- `shape`: `[64, 64, 256, 256, 4]` for `alpha_256`; per-kind shapes in `contracts.py`
  (`SignalSpec.array_shape`: `[64, 64, *per_tile_shape]` for grid kinds,
  `[64, 64, 256, *per_chunk_shape]` for chunkgrid kinds)
- `chunk_grid`: regular, `chunk_shape` per kind (`SignalSpec.array_chunk_shape`:
  `[1, 1, *per_tile_shape]` for grid kinds, `[1, 1, 256, *per_chunk_shape]` for chunkgrid kinds)
- `chunk_key_encoding`: default, separator `/`; chunk key is `c/<c0>/<c1>/...`
- `codecs`: `bytes` (little-endian) + optional `zstd` (default, level 3) or `gzip` (legacy level 4);
  no compression is also accepted
- `data_type`: `bool`, `uint8`, `uint16`, `int32`, `int64`, `float32` (the Python reader also
  accepts `float64`; the store writes the `SIGNAL_SPECS` dtypes)
- `fill_value`: 0

### Presence arrays

- `signals/<map>/present_<kind>`: `uint8`, shape `[64, 64]` (grid/ragged) or `[64, 64, 256]`
  (chunkgrid), chunk `[1, 1]` / `[1, 1, 256]`; `1` = present, `0` = absent.

### Ragged kinds (`mddf`, `modf`, `mmdx`, `mwmo`, `mtex_texture_paths`, `mcrf`, `liquid_instances`,
`pm4_mprr`, `pm4_mprl`)

- Stored as one plain file per tile: `signals/<map>/<kind>/tiles/<tile_y>_<tile_x>.bin`
- Payload: `uint32 row_count`, `uint32 row_bytes`, then the rows (fixed-size when `row_bytes > 0`,
  length-prefixed `uint32 length + bytes` when `row_bytes == 0`)
- Presence array `present_<kind>` as above.

### Blob kinds (`raw_adt`, `raw_wdl`, `raw_wdt`)

- Stored as one plain file per tile: `raw/<map>/<kind>/<tile_y>_<tile_x>.bin`
- No presence array; the catalog row is the presence record.

### Revision layout

- `revisions/<rev_id>/zarr.json` (group; attributes `build_id`, `revision`, `state`, ...)
- `revisions/<rev_id>/COMPLETE.json` (written by `finalize`; `state=complete`)
- `revisions/<rev_id>/signals/<map>/<kind>` and `present_<kind>`
- `revisions/<rev_id>/raw/<map>/<kind>/<tile_y>_<tile_x>.bin`
- `catalog.parquet` (one row per stored signal object), `revisions.parquet` (one row per revision)

## Address grammar

```text
<build_id>/<map>/<tile_x>_<tile_y>/<chunk>/<kind>[#<cell>]
```

- `build_id`: canonical underscore form, regex `^[0-9a-z]+(?:_[0-9a-z]+){2,3}$`, e.g. `3_0_1_8303`
- `map`: a safe path component, e.g. `Northrend`
- `tile_x` / `tile_y`: 0..63
- `chunk`: 0..255 (or `-` for tile-level kinds); the parser also accepts `row,col` with row/col
  0..15 and converts to `row * 16 + col`
- `kind`: the signal kind (a safe path component; the kind set is `contracts.py` `SIGNAL_SPECS`)
- `cell`: 0..80 (optional)

Dense array index: `[tile_y, tile_x]` for tile-level kinds, `[tile_y, tile_x, chunk]` for
chunk-level kinds, plus `cell` when set.

## Signal kinds

- 33 required kinds (`REQUIRED_KINDS`)
- 6 derived-optional kinds (`DERIVED_OPTIONAL_KINDS`)
- 26 deferred kinds (`DEFERRED_KINDS`)
- 65 kinds total in `SIGNAL_SPECS`; see `specs/316-multi-era-donor-harvest/contracts/signal-requirements.md`

## Obligations

- The C# and Python readers implement the same layout and grammar.
- A new signal kind updates the contract in the same change.
- The verify path catches an incomplete or corrupt revision (a revision without `COMPLETE.json` /
  `state=complete`, or a stored object whose digest/presence disagrees with the catalog).
- The original tile's chunks predate the 3.0.1 tile by about 10 years; the native 64×64 paint
  (PAINT1) and the original chunk bytes are kept, not replaced by the downsampled zarr `alpha_256`.
