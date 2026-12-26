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
