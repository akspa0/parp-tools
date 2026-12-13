# Handoff — 2026-12-13 · Spec 316 harvest state, Alpha→LK caveats, AreaID crosswalk

**Read this first, then [`activeContext.md`](activeContext.md) and
[`specs/STATUS.md`](../specs/STATUS.md).** Branch: `313-zarr-donor-datastore`.

## 1. Where the work stands

Spec 316 is at a clean stopping point. The archive pipeline is proven end to end on
bounded real slices for both era families:

| Lane | Receipt | Result |
|---|---|---|
| Phase 1–9 (T001–T034, T037–T040) | [`phase1-2`](../specs/316-multi-era-donor-harvest/evidence/phase1-2-receipt-2026-12-12.md) … [`phase9-final-audit`](../specs/316-multi-era-donor-harvest/evidence/phase9-final-audit-2026-12-13.md) | store, stream, A2 gate, addressing, correlation, embeddings, replay, signal corpus |
| T035/T036 PM4 + transfer | [`phase10-t036-pm4-wiring`](../specs/316-multi-era-donor-harvest/evidence/phase10-t036-pm4-wiring-2026-12-13.md) | PM4 fallback, provenance, base height, per-chunk reads, gzip level 4 |
| Real 3.3.5 Kalimdor slice | [`phase10-real-slice-3_3_5-kalimdor`](../specs/316-multi-era-donor-harvest/evidence/phase10-real-slice-3_3_5-kalimdor-2026-12-13.md) | 3096 written / 0 failed, transfer + A2 gate 1546/1546 |
| MCCV on real Northrend | [`phase10-mccv-northrend`](../specs/316-multi-era-donor-harvest/evidence/phase10-mccv-northrend-2026-12-13.md) | `mccv=true`, `mcal=true`, placements 757 MDDF / 1 MODF, gate 1548/1548 |
| Alpha 0.5.3 full-signal | [`phase10-alpha-0_5_3`](../specs/316-multi-era-donor-harvest/evidence/phase10-alpha-0_5_3-2026-12-13.md) | 1570 written / 0 failed / 0 absent, no unavailable signals |

Commits: `966701c2`, `1032854a`, `44f35ae2`, `3f0f549f`, `ebf27382`, `ea70c59e`,
`8be43479`.

## 2. Binding operator directive: do NOT convert Alpha → LK

Alpha 0.5.3 data must be stored and consumed **as its own revision**, not converted to LK
ADTs. Reasons, in the operator's words and from the code:

- **Terrain is encoded differently** in the alpha WDT (headerless 256×145 float32 per
  tile, heights relative to a per-chunk base) than in an LK ADT (MCNK + MCVT + MCNR).
- **Normals may be inverted** in the alpha data; the conversion's normal handling is not
  proven faithful.
- The existing [`AlphaToLkConverter`](../src/core/WowViewer.Core.IO/Maps/AlphaToLkConverter.cs)
  is based on an old 2012 program by **Mjollna** (GitHub) and is "pretty weird" — it is a
  best-effort bridge, not a lossless transform.
- The one genuinely hard part is **AreaID mapping** from 0.5.3 to LK DBCs (see §3).

**Consequence for Spec 316:** the archive keeps alpha signals in their native form
(`height_257`, `normal_xyz`, `shadow_mask`, `alpha_256`, `mcly_*`, `mtex`, `mddf`/`modf`,
`liquid_*`, `area_id_16`, `wdt_flags`, `wdl_*`). `donor-archive-transfer` stays LK-only.
Any alpha→LK conversion is a separate, explicitly opt-in lane and must be labelled as
lossy.

## 3. AreaID crosswalk — what exists and what to do instead

**The artifact:** [`src/core/WowViewer.Core.IO/Resources/area_crosswalk.csv`](../src/core/WowViewer.Core.IO/Resources/area_crosswalk.csv)
(490 rows). Columns:

```
src_mapId,src_areaId,src_parentId,src_isZone,src_name,match_count,matches
```

`matches` is a `|`-separated list of `mapId:areaId:parentId:match_kind:status:name`
candidates (e.g. `0:1:1:map_name:active:Dun Morogh`). It was built by a months-long
analysis tool that cross-referenced the 0.5.3 and LK `AreaTable.dbc` / `Map.dbc` sets.
[`AreaIdMapper`](../src/core/WowViewer.Core.IO/Dbc/AreaIdMapper.cs) embeds it and can
also load the real DBCs from archives (`TryLoadFromArchives`).

**The operator's preferred direction:** do not keep the old tool as the authority.
Cross-reference the **actual inputs and DBC files on the fly** into the archive metadata
and Zarr arrays. Concretely, for each revision:

- store the raw `AreaTable.dbc` / `Map.dbc` rows (or the resolved names) in
  `dbc/<build_id>/<table>.parquet` (the `dbc` lane already exists);
- store `area_id_16` per chunk (already emitted);
- store a per-revision `area_name` / `map_name` resolution table;
- build the cross-era mapping as a **derived, labelled** table (never as source data),
  with the match kind and confidence recorded per row.

That makes the mapping reproducible from the archive alone and removes the dependency on
the 2012-era conversion assumptions.

## 4. "Harvest once" checklist (before building the Zarr revisions)

The operator wants the archive built **once**, with every signal, metadata and artwork
needed later. Before the full run, confirm each item is covered:

**Terrain / geometry**
- [x] `mcvt`, `base_height`, `mcnr` (LK/Cata)
- [x] `height_257`, `normal_xyz` (alpha)
- [x] `hole_mask_16`, `mcnk_flags_16`, `area_id_16`, `wdt_flags`
- [x] `liquid_present`, `liquid_height`, `liquid_type_256` (LK MH2O + alpha MCLQ)
- [x] `liquid_instances` (ragged, multi-layer) — T048
- [x] `mfbo_flight_bounds` — T048 (grid `(2,3,3)`)
- [x] `mcrf` doodad/WMO refs — T048 (256 variable rows)

**Textures / layers**
- [x] `mcly_texture_ids`, `mcly_layer_mask`, `alpha_256`
- [x] `mtex_texture_paths`, `mmdx`, `mwmo`
- [x] `mccv_rgb` (LK)
- [x] `mcly_tileset_ids` (DBC-resolved) — T049 derived lane; needs
  `metadata/<build>/tileset_map.parquet` (fails closed without it)
- [ ] `texture_png` (A1 artwork lane) — CLI exists, not run on the full corpus
- [ ] `minimap_rgb`, `minimap_rgb_1024`, `minimap_raw` — CLI exists, not run on the full corpus

**Objects / placements**
- [x] `mddf`, `modf` (LK + alpha)
- [x] `object_*` masks (derived) — T049 `object-masks` lane
- [x] `mcrf` refs (see above)
- [x] `pm4_mprr`, `pm4_mprl` — T048 (from the client `.pm4`)

**Metadata / DBC**
- [x] `dbc/<build>/<table>.parquet` lane
- [x] per-revision `area_name` / `map_name` resolution table — T047, `metadata/<build>/`
- [x] cross-era AreaID mapping as a labelled derived table — T047,
  `derived/area_crosswalk/<src>__<dst>.parquet` (`match_kind`/`confidence`/`candidate_count`)

**Custody**
- [x] `raw_adt`, `raw_wdt`, `raw_wdl` — T048 opt-in blob custody
  (`raw/<map>/<kind>/<y>_<x>.bin`). An alpha WDT is ~750 MB and still exceeds the
  512 MiB frame cap, so whole-WDT custody needs a chunked lane.

## 5. Next bounded steps (for the next chat)

1. **Decide the alpha-native consumption contract.** Confirm that alpha revisions are
   read directly (`height_257` + `normal_xyz` + `alpha_256` + `mcly_*` + `mtex` +
   `mddf`/`modf` + `liquid_*`) and that no alpha→LK conversion is part of the harvest.
2. **Add the missing signals** from §4: `liquid_instances`, `mfbo_flight_bounds`,
   `mcrf` refs, `mcly_tileset_ids`, and the per-revision area/map name tables.
3. **Replace the crosswalk dependency** with the on-the-fly DBC cross-reference described
   in §3; keep the CSV only as a labelled fallback. **Done 2026-12-13 (T047):**
   `metadata/<build>/` name tables + `derived/area_crosswalk/` labelled mapping.
4. **Run the artwork lanes** (`texture`, `minimap`) on a bounded slice per era, then the
   full corpus.
5. **Only then** run the full seven-revision harvest (T016) and the atlases. The runbook
   with concrete client roots is in
   [`docs/donor-archive-runbook.md`](../docs/donor-archive-runbook.md) §13.

## 6. Operator-owned (never run by the agent)

Full seven-revision harvest (T016), GPU fine-tune (T024), long artwork runs, real-client
G5 proof, release pushes.
