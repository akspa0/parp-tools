# Restoring the `development` Map (Deterministic PM4/PD4 Pipeline)

This guide covers the current deterministic `MinimapLab` restoration workflow for the
`development` map. For the design rationale, Mermaid flowcharts, and paused/retired lanes, start
with:

- **Architecture:** [`../architecture/development-restoration-architecture.md`](../architecture/development-restoration-architecture.md)
- **4-Phase Engineering Plan:** [`../architecture/pm4-mastering-and-inspector-plan.md`](../architecture/pm4-mastering-and-inspector-plan.md)
- **Titi PM4 Authority:** [`../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31b.md`](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31b.md)

> [!IMPORTANT]
> **Before running full-client PM4 mastering:** Phase 1 in
> [`pm4-mastering-and-inspector-plan.md`](../architecture/pm4-mastering-and-inspector-plan.md)
> documents a known link-explosion bug in `Pm4NavmeshMasterBuilder.BuildAdjacencyAndPools`
> (observed on `AhnQiraj_29_48.pm4` as 121 MB / 213 s). Apply Phase 1 before running full-map
> `master-pm4` jobs across large donor clients.

---

## Canonical Inputs

All client paths are supplied at runtime via PowerShell variables (`$ClientRoot*`) — never
hardcoded into source or docs. Always use `original_development` as the base corpus (never derived
or generated `development/` trees).

| Input | Role |
|---|---|
| `wow-viewer/test_data/original_development/World/Maps/development` | Authentic `development` split ADTs, `.pm4` files, `development.wdl`, `WL*` liquids |
| `wow-viewer/test_data/original_development/World/Textures/Minimap` | Authentic `development` minimap PNGs |
| `$ClientRoot053` / `$ClientRoot301` / `$ClientRoot40x` | Approved donor game client roots (read directly from MPQs via C# `MpqArchiveCatalog`) |

*Naming note:* PM4 stems are zero-padded (`development_00_00.pm4`), while ADT stems are unpadded
for single digits (`development_0_0.adt`, `development_0_0_tex0.adt`, `development_0_0_obj0.adt`).
The C# tools resolve companions automatically.

---

## Pipeline Overview

```mermaid
flowchart LR
    S1["1. master-pm4\nPD4 WMO library +\ncomplete PM4 + provenance"] --> S2["2. match-mprr-donors\nDonor matching\n(incl. self-authored)"]
    S1 --> S3["3. match-pm4-objects\nWMO & M2 matching\n(--include-m2)"]
    S3 --> S4["4. decode-pm4-objects\n7-DOF Umeyama + ICP\n+ Z lock + scale1024 snap"]
    S2 --> S5["5. restore-development\n5-tier deterministic output\n+ Z-anchoring"]
    S4 --> S5
    S5 --> VIEW["6. Open in WoWViewer\nwith --loose-map-overlay"]
```

---

## Command Outline (PowerShell 7)

Run from the repository root (`$Repo = (Get-Location).Path`) with `-c Release` for real corpus
batches. Replace `<...>` placeholders with your local approved client roots and fresh output
directory.

```powershell
$Repo = (Get-Location).Path
$MinimapLab = Join-Path $Repo "wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.csproj"
$OrigDevMaps = Join-Path $Repo "wow-viewer/test_data/original_development/World/Maps/development"
$OrigDevMinimaps = Join-Path $Repo "wow-viewer/test_data/original_development/World/Textures/Minimap"
$OutRoot = Join-Path $Repo "wow-viewer/output/development-restore-run"
$DonorClientRoot = "<path-to-approved-donor-client-root>"
```

1. **Master donor PM4s (with Stage-1 PD4 WMO library):**
   Use `master-pm4` with `--use-pd4` / `--save-pd4-dir` (or `--load-pd4-dir` across clients) and
   `--resume` / `--jobs`. Run against a single small map first to confirm timing and file sizes.
2. **Match donors (`match-mprr-donors`):**
   Include `--include-self-authored` so copied tiles inside `original_development` can match
   authentic tiles at other coordinates (self-tile/overlap is excluded automatically).
3. **Match & decode PM4 objects (`match-pm4-objects --include-m2`, `decode-pm4-objects`):**
   Uses the Stage-1 PD4 WMO library, M2 collision library, and complete PM4 provenance. 7-DOF
   Kabsch/Umeyama + trimmed ICP + M2 `scale1024` snap + WMO `MSUR+0x1C` Z lock run by default.
4. **Assemble deterministic tiles (`restore-development`):**
   Pass repeatable `--pm4-placements` manifests and donor roots. Authentic Tier 1 split ADTs are
   converted cleanly and protected from overwrites; Tier 2 donors are Z-anchored by
   `DevelopmentDonorZAligner` (WDL → `WL*` → `MPRL` → neighbor borders → `--donor-max-relief-no-wdl`).
   3.3.5 is excluded by default per Amendment A4.
5. **Inspect in `WoWViewer`:**
   Pass the run root (the parent of `World/Maps/development`) via `--loose-map-overlay` along with
   an approved `--game-path` containing the assets.

> **Verify counts and output folders before loading:** Always write to a fresh `$OutRoot`, never
> overwrite `original_development`, and inspect per-command JSON reports alongside exit codes.

---

## Legacy v0.7.3 Tooling Note

The earlier v0.7.3 `Inspect restore-unauthored` workflow (which started from `WoWMuseum/335-dev`
and an association ledger) is superseded by the deterministic `MinimapLab` pipeline above. See
[`reconstruction-efforts.md`](reconstruction-efforts.md) for the historical record through
2026-12-18.
