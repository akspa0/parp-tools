# Contract: direct addressing and query

**Feature**: 316 Multi-era donor harvest · **Date**: 2026-12-12 ·
**Consumers**: Spec 315 brush matcher, whole-tile donor transfer, reconstruction lanes, operator
receipts · **Transport**: CLI + JSON request/response files — no HTTP.

Authority: [`../research.md`](../research.md) R2 (addressing), R9 (embeddings), R13 (C# read path);
[`../data-model.md`](../data-model.md) §4, §12.

---

## 1. The address

```text
<build_id>/<map>/<tile_x>_<tile_y>/<chunk>/<kind>
```

- `chunk` — MCNK index `0..255` (`chunk_row*16 + chunk_col`), or `-` for tile-level kinds.
- `kind` — a kind from [`../data-model.md`](../data-model.md) §13.
- `cell` — appended as `#<cell>` for cell-level kinds (`liquid_present`, `liquid_height`,
  `liquid_type_256`).

Examples:

```text
2_0_1_xxxxx/Expansion01/34_35/53/wdl_outer_17      # MCNK (3,5) of Expansion01_34_35
2_0_1_xxxxx/Expansion01/34_35/-/height_257         # the whole tile's height field
3_3_5_12340/Northrend/12_28/137/mcvt               # one chunk's 145 heights
0_5_3_3368/Azeroth/29_40/-/minimap_rgb             # alpha-era minimap bytes
```

The address is the array index (research R2): resolving it performs no index lookup on the payload
path. `chunk_row`/`chunk_col` in a request are converted to the canonical index by the reader.

## 2. `fetch` — direct addressing

```powershell
# from wow-viewer/data-harvester (uv env)
uv run python -m harvester.donor_archive fetch `
  --archive ../output/zarr/donor-archive `
  --build-id 2_0_1_xxxxx `
  --map Expansion01 `
  --tile 34_35 `
  --chunk 3,5 `
  --kinds wdl_outer_17,wdl_inner_16,mcvt,mcnr,mcnk_flags_16 `
  [--include-raw] `
  [--out ../output/tmp/donor316/fetch-Expansion01-34_35-3_5.json]
```

- `--chunk 3,5` — `row,col` form; `--chunk 53` — canonical index form. Both accepted.
- `--kinds` — comma list, or `all` for every present kind at that address.
- `--include-raw` — include the raw source bytes (base64) for the addressed chunk/tile.
- `--rev-id` — pin a revision; omitted means the newest `complete` revision for `--build-id`.

## 3. `query` — the single request object (spec US4)

```powershell
uv run python -m harvester.donor_archive query `
  --archive ../output/zarr/donor-archive `
  --request ../output/tmp/donor316/request-object.json `
  --out ../output/tmp/donor316/query-result.json
```

Request object (schema: [`../data-model.md`](../data-model.md) §12):

```json
{
  "build_id": "3_3_5_12340",
  "map": "Northrend",
  "tile": "12_28",
  "chunk": [3, 5],
  "kinds": ["height_257", "mcvt", "mcly_texture_ids", "alpha_256"],
  "object": { "kind": "mddf", "unique_id": 4021 },
  "units": ["cell-shape"],
  "top_k": 20,
  "include_raw": false
}
```

Resolution order (fixed, so results are reproducible):

1. **Exact address** — resolve `(build, map, tile, chunk, kinds)` and return payloads + metadata.
2. **Object resolution** — an `object` selector resolves to its placement row, its texture PNGs, its
   mask rows, and the terrain cell(s) it covers. The response always names the resolved terrain
   address.
3. **Exact-match stage** — when the request carries a target shape, exact MCVT/WDL matching runs
   first and its result is authoritative.
4. **Embedding stage** — only if `units` is present; ranked suggestions are appended with
   `authority: "suggestion"`. They never suppress, reorder or override stage 3 (FR04).

## 4. Embedding similarity query (spec US2b)

```powershell
uv run python -m harvester.donor_archive query `
  --archive ../output/zarr/donor-archive `
  --similar-to 3_3_5_12340/Northrend/12_28/-/height_257 `
  --units cell-shape `
  --top-k 20 `
  --out ../output/tmp/donor316/similar-12_28.json
```

- `--similar-to` — an existing address whose stored pattern is the query vector.
- `--units` — one or more of `cell-shape`, `tile-shape`, `texture-descriptor`,
  `minimap-descriptor`. Rows from different `model_key` directories are never mixed (research R9).
- Ranking is exact brute-force dot product over L2-normalized vectors, so a cold process restart
  returns identical results (US2b test).
- `--model-key` — pin a specific embedding space; omitted means the newest complete space for the
  requested units.

## 5. Response shape

```json
{
  "request": { "...": "echo of the request object" },
  "query_meta": {
    "wall_clock_s": 0.031,
    "rev_id": "01JD...",
    "schema_version": "donor-archive-v1",
    "stages_used": ["exact-address", "object-resolution"],
    "candidates_considered": 0,
    "model_key": null
  },
  "addresses": [
    {
      "address": "3_3_5_12340/Northrend/12_28/53/mcvt",
      "kind": "mcvt",
      "dtype": "float32",
      "shape": [145],
      "payload_sha256": "…",
      "payload": [0.0],
      "metadata": {
        "area_id": 394,
        "area_name": "Icecrown",
        "mcnk_flags": 0,
        "liquid_type": 0,
        "liquid_name": "",
        "era_profile": "lk-monolithic",
        "source_path": "world/maps/northrend/northrend_12_28.adt",
        "source_sha256": "…",
        "derivation": "harvested"
      }
    }
  ],
  "objects": [
    {
      "kind": "mddf",
      "unique_id": 4021,
      "model_path": "world/.../foo.m2",
      "dbc_name": "Foo",
      "texture_pngs": ["textures/3_3_5_12340/ab12….png"],
      "mask_addresses": ["3_3_5_12340/Northrend/12_28/-/object_precise_mask"],
      "terrain_address": "3_3_5_12340/Northrend/12_28/53/height_257"
    }
  ],
  "similar": [
    {
      "rank": 1,
      "address": "3_3_5_12340/Northrend/44_19/-/height_257",
      "unit": "cell-shape",
      "score": 0.9812,
      "authority": "suggestion",
      "model_key": "embedding-gemma@<rev>#<finetune-run>"
    }
  ]
}
```

`query_meta.wall_clock_s` is measured per query and quoted in receipts.

## 6. Exit codes

| code | meaning |
|---|---|
| 0 | resolved (including a legitimately empty `similar` list) |
| 1 | address not present in the pinned revision, or the revision is not `complete` — the message names the address and the revision state |
| 2 | usage/containment error (bad args, output path outside allowed roots, malformed request object) |
| 3 | store unreadable / schema version mismatch |

## 7. Acceptance hooks

- US2: direct chunk addressing returns the exact source bytes/signals for a known
  `(build, map, ADT, chunk)` — compared byte-for-byte against the raw custody blob.
- US2b: the same query returns identical results after a cold process restart; a symmetric cell
  returns all orientations with multiplicity; an embedding-only match on a shared map name or
  coordinate carries `authority: "suggestion"` and no copy authority.
- US4: an object request resolves to its mask, its placement row and the terrain cell it covers.
- FR05: `verify --no-source-reads` runs the same queries with source roots guarded; any source open
  fails the gate.
- FR08: `metadata.area_name` / `liquid_name` / `dbc_name` are populated from
  `dbc/<build_id>/*.parquet`, never from a client file at query time.
- Receipts: command + exit code + response JSON → `specs/316-multi-era-donor-harvest/evidence/`.
