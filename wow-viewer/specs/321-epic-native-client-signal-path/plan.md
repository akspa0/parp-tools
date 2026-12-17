# Implementation Plan: Epic 321 — Native Client Signal Path

**Branch** `321-epic-native-client-signal-path` | **Updated** 2026-12-17 | [Specification](spec.md)

## Summary

Restore selected gaps in `original_development` using verified 0.5.3 or 2.0.1 lineage. Preserve
existing development files and use the original client archives for donor terrain. Combine
minimap, WDL, terrain, and painted-footprint evidence to decide which parts of a match to use.
Keep PAINT1 as a decoded matching signal and Zarr as a coarse search index.

The operator's donor-era correction makes 0.5.3.3368 Azeroth `29_52` → development `62_2` the
first qualified candidate. The local archive has a complete 0.5.3 revision. The TBC files
checked so far are from different builds than the requested 2.0.1. The fresh 3.0.1 transfer
remains a file-operation control. A later comparison can paste a restored development piece
into a separate 3.0.1 overlay at the matched coordinates.
[Audit and evidence](evidence/paint1-restoration-review-2026-12-17.md)

## Technical context

- **Readers and writers.** Use the existing C# `IArchiveCatalog`, `AlphaWdtReader`,
  `AlphaTileData.ToTileLoadResult`, `DonorArchiveReader`, PAINT1 reader, and `LkAdtWriter`.
  The historical matcher in `harvester/v319` supplies controls and evidence for the next C#
  read-only search. Use Spec 315 for selected-footprint writes.
- **Inputs.** Pin the complete 0.5.3 revision and qualify each native dump by build, map, tile,
  and native resolution. The 1,872 saved Alpha PAINT1 files are on disk. Add 2.0.1 once a
  client is identified and verified.
- **Execution.** Agents run bounded archive reads, matching, staging, and file checks. Broad
  harvests, GPU jobs, and live viewer or real-client acceptance follow the workspace proof
  rules. The MCP reviews supplement file evidence.
- **Ownership.** Add data tooling in C#. Keep the working readers and `AlphaWdtWriter` frozen
  and use the existing writer APIs. The workflow needs no new `WorldScene` or `ViewerApp`
  members.

## Recovery phases

1. **Qualify one whole-tile gap.** Done for development `62_2`. Full-resolution RGB correlation
   was 0.97575 and WDL residual MAE was 0.061 yards. The same-offset authored neighbor is a
   positive control. The WDT marks `62_2` as occupied, and the root ADT and companions are absent.
   **Operator correction 2026-12-17:** `62_2` is covered by the Spec 317 rebuild output, so it is
   not a donor target; the T013 staged tile is a diagnostic control only. Donor replacement is
   only for tiles the rebuild does not cover (135 truly missing WDT-indexed tiles).
   [Coverage policy](evidence/rebuild-coverage-policy-2026-12-17.md)
2. **Stage the qualified early donor (T013).** Read the named Alpha WDT tile at source
   coordinates. Use its native masks and correct chunk order, then encode the LK paint with
   consistent flags and offsets. Rebase terrain and placements with the target transform
   and verify positions, paint readback, and unchanged development files outside the tile.
   `development-alpha-donor-transfer` requires `--rebuild-root` and refuses covered targets.
3. **Requalify swaths (T011).** Pin complete donor revisions, key PAINT1 by build and coordinates,
   and report actual catalog and pixel coverage. Use the existing authored matches as controls.
   Accept a write after confirming a missing channel and the exact donor footprint. Use the
   Spec 315 selected-footprint work before any partial terrain patch.
4. **Verify the first integrated historical fill (T014).** Pick a target from the 135 truly
   missing tiles, qualify a donor, stage it with `--rebuild-root`, then use a copy of the rebuild
   output and check asset resolution, visuals, and the join to authored terrain in the viewer.

## Limits that affect execution

- The current Alpha converter changes 220 of 256 source texture stacks on the qualified donor.
  T013 requires native-resolution readback and a C# transfer with distinct source and target
  coordinates.
- The surviving snapshot has 114 disabled WDT coordinates with matching empty root, texture,
  object, and PM4 files. Track them as placeholders. Start with enabled missing slots and
  independently evidenced missing channels.
- A 3.0.1 index run selected a one-tile smoke revision in place of the full 736-tile Northrend
  revision. Capture explicit revision IDs and actual coverage before drawing conclusions about
  missing candidates. A catalog-verified all-zero tile can be legitimate sparse storage.
