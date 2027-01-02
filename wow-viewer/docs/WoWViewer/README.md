# WoWViewer viewer docs

This folder is the viewer-facing guide layer for the current `wow-viewer` app.

## Guides

- [Viewer project overview](../../README.md)
- [Desktop app overview](../../src/viewer/WoWViewer/README.md)
- [User guide](USERGUIDE.md)
- [UI reference](UI-REFERENCE.md) — generated list of every documented control, its shortcut and its home surface
- [Development map restoration](development-map-restoration.md)
- [Reconstruction efforts](reconstruction-efforts.md) — ghost tiles, PM4 findings and every terrain-restoration attempt
- [CLI tooling](../../tools/README.md)
- [Expanded CLI reference](../CLI-TOOLS.md)

## Current viewer truth

- The viewer app lives at `src/viewer/WoWViewer/`.
- Start with staged client roots only.
- Legacy `MdxViewer` is a reference/compatibility lane, not the primary app.
- Command-line tooling is documented from `tools/README.md`; this folder stays viewer-facing.
- PM4/PD4 semantics follow the 2027-01-01 Titi alignment (`MVER 0x3010` / PD4 `0x30`, `PATHCELL_FLAGS` bit flags, `SMPathRef` `u30+u2`, MSLK bit rules, PD4 chunk order); see the [alignment receipt](../../specs/279-decode-pm4-format/evidence/titi-2027-01-01-alignment-receipt.md) and the [current CLI reality section](development-map-restoration.md#current-cli-reality-2027-01-02) for the verified restoration chain.
- The viewer (`v0.7.3`) is one scene-first `ViewerUiManager` shell with left and right anchored action rails (`[`, `]`), resizable `LeftDock` and `RightDock` panels, three workbenches (`Viewer` via its 7 right-rail panels or `View > Workspaces > Viewer Workbench`, plus dedicated `Editor` and `Archaeology` buttons on the right rail and in `View > Workspaces`), a top-middle contextual selection header, and a non-scrolling bottom scene-toggle toolbar; the [user guide](USERGUIDE.md) describes the workflows and the [UI reference](UI-REFERENCE.md) lists all 208 controls.

## What this folder should contain

- End-user quickstart
- Controls
- Viewer workflows
- Troubleshooting

This folder is for current user workflows, controls, and troubleshooting.
