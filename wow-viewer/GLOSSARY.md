# WoW Viewer

The development-map reconstruction context: assembling a target map from authentic tiles, donor map layers, and operator-authored overrides.

## Language

**Donor Lock Manifest**:
A portable, versioned collection of **Lock Entries** exported from a **Cartography Layer Project** and consumed by map assembly.
_Avoid_: lock file, override JSON

**Lock Entry**:
One authoritative binding of a target tile and optional **Chunk Mask** to a donor map tile and a **Phase Data Channel** selection.
_Avoid_: lock, placement lock

**Lock Flag**:
The operator's per-placement mark in a **Cartography Layer Project** that makes a placement eligible for export as a **Lock Entry**.
_Avoid_: locked state, lock

**Phase Data Channel**:
One independently selectable kind of map data a **Lock Entry** can claim, such as heightmap, texturing, liquid, or objects.
_Avoid_: channel, layer type

**Channel Presence Mask**:
The set of **Phase Data Channel** kinds a given chunk actually carries, independent of what an operator has selected.
_Avoid_: channel mask, channels

**Chunk Mask**:
The 256-bit selection of sub-tile chunks within a target tile to which a **Lock Entry** applies.
_Avoid_: tile mask, region mask

**Cartography Layer Project**:
The operator's saved, ordered stack of donor map layers with placed tiles, **Lock Flags**, and channel settings; the source of truth for exporting a **Donor Lock Manifest**.
_Avoid_: layer stack, project file

**WDL17 Prior**:
The predicted 17×17 WDL lattice for a development tile that has a minimap but no real WDL, produced from the minimap and its 3×3 tile neighborhood context and consumed as a trestle by the **Trestle Residual** refiner.
_Avoid_: synthesized WDL, fake WDL

**Blank Minimap Exclusion**:
The cross-cutting rule that excludes a tile whose minimap has `luma_std < 0.01` from minimap-driven terrain inference, overriding **Tier 1** and **Tier 2** assignment in favour of Museum/rebuild fallback.
_Avoid_: blank tier, empty tile
