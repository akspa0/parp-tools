# Contract — Signal requirements for the current restoration work (A12)

**Status:** binding for Spec 316 Phase 11. Supersedes the "FR07 = full v50/v60 catalog"
reading for the current donor-tile restoration work. The old catalog remains the
*historical* baseline; it is no longer the required set.

## 1. Why this contract exists

The v50/v60 catalogs were built for a different job: training terrain-reconstruction
models from a large corpus of loss/weight masks, object-occlusion chains and
object-sieve library rows. The current work is **donor-tile restoration**: find a
donor tile, copy its complete terrain/texture/placement/liquid fields into a target
ADT, and prove the result. That work consumes a much smaller set.

Evidence: the consumers in the repository today.

| Consumer | Kinds it reads |
|---|---|
| [`DonorArchiveTransferSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/DonorArchiveTransferSupport.cs) | `mcvt`, `base_height`, `mcnr`, `mcsh` (tolerates empty), `mcnk_flags_16`, `hole_mask_16`, `mcly_texture_ids`, `mccv_rgb`, `alpha_256`, `mtex_texture_paths`, `mmdx`, `mwmo`, `mddf`, `modf`, `liquid_present`, `liquid_height`, `liquid_type_256` |
| [`correlate.py`](../../../data-harvester/src/harvester/v316/correlate.py) | `mcvt`, `wdl_outer_17`, `wdl_inner_16`, `mcnk_flags_16`, `minimap_rgb`, `area_id_16` |
| [`pastes.py`](../../../data-harvester/src/harvester/v316/pastes.py) | `mcvt`, `mcnr`, `mcly_texture_ids` |
| [`minimap_atlas.py`](../../../data-harvester/src/harvester/v316/minimap_atlas.py) | `minimap_rgb`, `mcly_texture_ids` |
| [`object_masks.py`](../../../data-harvester/src/harvester/v316/object_masks.py) | `mddf`, `modf` |
| [`tilesets.py`](../../../data-harvester/src/harvester/v316/tilesets.py) | `mtex_texture_paths`, `mcly_texture_ids` |
| [`embed.py`](../../../data-harvester/src/harvester/v316/embed.py) | `mcvt`, `minimap_rgb` |
| [`replay.py`](../../../data-harvester/src/harvester/v316/replay.py) | every stored kind (generic) |
| PM4 fallback (T036) | `pm4_mprr`, `pm4_mprl`, `pm4_provenance` |
| A2 custody | `raw_adt`, `raw_wdl`, `raw_wdt` |

## 2. Required set (33 kinds)

A kind is **required** when a current consumer reads it, or when a complete tile
cannot be written without it.

### Terrain / geometry (11)
`mcvt`, `base_height`, `mcnr`, `height_257`, `normal_xyz`, `mcnk_flags_16`,
`hole_mask_16`, `area_id_16`, `wdt_flags`, `mfbo_flight_bounds`, `mcrf`

**Normals are required for every era, not just alpha.** `mcnr` is the raw chunk
signal the transfer writes; `normal_xyz` is the decoded 257×257×3 grid. Today the
exporter emits `normal_xyz` only for alpha; LK/Cata tiles carry raw `mcnr` but no
decoded grid. Normals are what keep flat-looking terrain readable (shading carries
the detail the height field alone loses), so the LK path must decode MCNR into
`normal_xyz` as well. The validity masks (`normal_mask`, `mcnr_mask_257`) are
derived-optional: they distinguish real normals from the transfer's neutral
up-normal fallback.

### Textures / layers (6)
`mcly_texture_ids`, `mcly_layer_mask`, `alpha_256`, `mccv_rgb`,
`mtex_texture_paths`, `mmdx`, `mwmo` *(7 with the two name tables)*

### Liquid (4)
`liquid_present`, `liquid_height`, `liquid_type_256`, `liquid_instances`

### WDL (2)
`wdl_outer_17`, `wdl_inner_16`

### Minimap (1)
`minimap_rgb` — **required but not yet harvested** (see §4)

### Objects / placements (2)
`mddf`, `modf`

### PM4 (3)
`pm4_mprr`, `pm4_mprl`, `pm4_provenance`

### Custody (3)
`raw_adt`, `raw_wdl`, `raw_wdt`

## 3. Derived-optional set (6 kinds)

Cheap, useful for the atlas/ML later, but not required for a transfer:

`mcly_tileset_ids`, `mddf_mask`, `modf_mask`, `object_mask`, `normal_mask`,
`mcnr_mask_257`

`normal_mask`/`mcnr_mask_257` are the normal-validity masks: they mark where the
normal grid is real and where the transfer fell back to the neutral up-normal. They
are cheap and make the normals signal trustworthy.

## 4. Deferred set (26 kinds)

Registered for a future ML lane; **not harvested now** and **not a coverage gap**:

- Derived terrain/loss masks: `ground_intent_height_257`, `signal_class`,
  `surviving_height_levels`, `terrain_shadow_256`, `weight_257`,
  `terrain_valid_mask_257`, `object_presence_257`
- Object occlusion chain / clean-signal lane: `object_filtered_mask`,
  `object_precise_mask`, `object_instance_mask`, `object_geometry_visible_mask_257`,
  `object_geometry_visible_source_257`, `object_geometry_visible_instance_257`,
  `object_contamination_mask_256`, `object_instance_id_256`, `object_roof_mask`,
  `object_roof_confidence`
- Minimap extras: `minimap_rgb_1024`, `minimap_rgb_authored`, `minimap_raw`
- Texture artwork: `texture_png`
- WDL presence grids: `wdl_outer_present`, `wdl_inner_present`
- Dropped by operator: `mcsh`
- Redundant custody: `raw_chunk` (raw_adt covers the tile)
- Alpha shadow: `shadow_mask` (MCSH is not a signal we use)

## 5. Coverage semantics (binding)

`coverage.py` must report three states, not two:

| State | Meaning | Is it a gap? |
|---|---|---|
| `present` | rows exist for the kind | no |
| `recorded-absent` | rows exist with a named reason | no |
| `deferred` | kind is in the deferred set and was not harvested | **no** |
| `not-harvested` | kind is **required** and has no rows | **yes** |

The FR07 baseline for the current work is the **required set**, not
`tuple(sorted(SIGNAL_SPECS))`.

## 6. Exporter contract

- `--kinds required` (new default) emits the required set.
- `--kinds all` emits required + derived-optional + deferred (the old behaviour).
- `raw_adt` is default-on for ADTs (A2 ground truth); `raw_wdt`/`raw_wdl` stay
  opt-in because a whole WDT can exceed the 512 MiB frame cap.
- A required kind with no source data is recorded absent with a named reason; it is
  never silently skipped.

## 7. Acceptance

1. `coverage` on a real revision reports `deferred` for the 26 deferred kinds and
   `not-harvested` only for required kinds.
2. `donor-archive-export --kinds required` emits every required kind that the source
   tile carries, and records the rest absent with a reason.
3. A complete-tile transfer still carries terrain, MCCV, MCLY/MCAL, MDDF/MODF,
   liquid and MCRF (the A2/A8/A9 gates unchanged).
4. `pytest tests/v316` stays green; the new coverage semantics have a test.
