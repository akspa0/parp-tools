# Contract: Donor Lock Manifest (v1)

## Purpose

Portable, versioned JSON produced by the viewer's "Export Locked Donors" action from a saved Cartography layer project, and consumed by `MinimapLab build-map --donor-lock-manifest <file>`.

## Schema

```json
{
  "schema_version": 1,
  "map_name": "development",
  "locks": [
    {
      "layer_index": 0,
      "layer_name": "Azeroth",
      "donor_tile_x": 12,
      "donor_tile_y": 34,
      "target_tile_x": 40,
      "target_tile_y": 16,
      "channels": 1023,
      "chunk_mask_hex": null,
      "locked": true,
      "included": true,
      "z_offset": 0.0,
      "z_scale": 1.0,
      "rotation_degrees": 0.0,
      "mirror_horizontal": false,
      "mirror_vertical": false,
      "tile_offset_x": 0,
      "tile_offset_y": 0,
      "use_placed_tiles_only": true,
      "group_transform": null
    }
  ]
}
```

`channels` is the 10-bit `PhaseDataChannel` bitmask (`1=Heightmap`, `2=Normals`, `4=TextureLayers`, `8=VertexColors`, `16=Holes`, `32=Shadows`, `64=Liquid`, `128=Doodads`, `256=WorldObjects`, `512=AreaId`; `1023=All`). Any negative value or bit outside `[0, 1023]` is reported with the named code `invalid_channels`. `chunk_mask_hex` is 64 hex chars in the same bit order as `PhaseChunkMask` (bit `chunkY*16 + chunkX`), or `null` for all 256 chunks.

## Guarantees

1. Only placements with `Locked == true` and `Included == true` on enabled layers are exported.
2. Export is deterministic: identical project inputs yield byte-identical JSON, emitted in `(layer_index, list order)` ascending.
3. Build resolves entries in `(layer_index, list order)` ascending; later layer wins over earlier, then later placement within a layer, per `(target tile, chunk, channel)`, and conflicts are reported with `superseded_by_index`.
4. Lock channels are authoritative over automatic donor surface, liquid, and object transfer; non-locked channels keep existing behavior.
5. `schema_version != 1` is rejected with a named error and non-zero exit status. Individual invalid entries are non-fatal named `unfulfilled` diagnostics from the single `DonorLockManifest.Validate()` rule table; the build continues with the remaining locks.
6. See [Amendment A1](../AMENDMENT-2026-12-26.md) for the 2026-12-26 contract decisions.
