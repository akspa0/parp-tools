# Restoring the `development` Map (Deterministic PM4/PD4 Pipeline)

This guide covers the current deterministic `MinimapLab` restoration workflow for the
`development` map. For the design rationale, Mermaid flowcharts, and paused/retired lanes, start
with:

- **Architecture:** [`../architecture/development-restoration-architecture.md`](../architecture/development-restoration-architecture.md)
- **4-Phase Engineering Plan:** [`../architecture/pm4-mastering-and-inspector-plan.md`](../architecture/pm4-mastering-and-inspector-plan.md)
- **Titi PM4 Authority:** [`../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31b.md`](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31b.md)
- **2027-01-01 Titi alignment:** [`../../specs/279-decode-pm4-format/evidence/titi-2027-01-01-alignment-receipt.md`](../../specs/279-decode-pm4-format/evidence/titi-2027-01-01-alignment-receipt.md)

> [!NOTE]
> **2026-12-31 / 2027-01-01 status:** The earlier `Pm4NavmeshMasterBuilder.BuildAdjacencyAndPools`
> link-explosion bug (121 MB / 213 s on `AhnQiraj_29_48.pm4`) described in
> [`pm4-mastering-and-inspector-plan.md`](../architecture/pm4-mastering-and-inspector-plan.md)
> was fixed by Spec 330 Phase 1 (`Pm4FloorTree`/`Pm4TileSight`/`Pm4FloorLinker`/`Pm4VertexPool`;
> see the [Phase 1 receipt](../../specs/330-deterministic-restoration-and-pm4-inspector/evidence/phase1-implementation-receipt-2026-12-31.md)).
> `BuildAdjacencyAndPools` no longer exists in source. Mastered PM4s now emit `MVER 0x3010`
> (PD4 `0x30`) and `PATHCELL_FLAGS` bit-flag MPRR leaves per the 2027-01-01 alignment receipt.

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

1. **Master donor PM4s (`master-pm4`):**
   Use `--pd4` to emit per-WMO `.pd4` files, `--client-root` for WMO/M2 geometry,
   `--write-provenance` for `<tile>.pm4.provenance.json` siblings, plus `--resume` / `--jobs`
   (and `--pm4-version 1.0|3.3.5`). `--use-pd4`, `--save-pd4-dir`, and `--load-pd4-dir` are
   **`match-pm4-objects` flags, not `master-pm4` flags**. Run against a single small map first to
   confirm timing and file sizes.
2. **Match donors (`match-mprr-donors`):**
   Include `--include-self-authored` so copied tiles inside `original_development` can match
   authentic tiles at other coordinates (self-tile/overlap is excluded automatically). For large
   donor pools (e.g. 2,374 donors), pass `--macro-block-size 1 --no-reflections`; the default
   `--macro-block-size 3` with reflections enabled can hang. See [Current CLI reality](#current-cli-reality-2027-01-02).
3. **Match & decode PM4 objects (`match-pm4-objects --include-m2`, `decode-pm4-objects`):**
   `match-pm4-objects` owns `--use-pd4` / `--save-pd4-dir` / `--load-pd4-dir` (Stage-1 PD4 WMO
   library) and `--include-m2`. `decode-pm4-objects` consumes `--donor-matches` plus `--client-root`
   and complete PM4 provenance. 7-DOF Kabsch/Umeyama + trimmed ICP + M2 `scale1024` snap +
   WMO `MSUR+0x1C` Z lock run by default.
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

## Current CLI reality (2027-01-02)

Verified working chain against the authentic `original_development` corpus and approved runtime
client roots (`H:\CLIENTS` library; never hardcoded into source). All flags below are present in
[`Program.cs`](../../tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs:1060)–[`1094`] and the
command `Run` methods. Full flag-by-flag verification and zero-result diagnosis:
[`MATCHING-GUIDE.md`](../../output/tmp/titi-2027-01-01-smoke/MATCHING-GUIDE.md).

```powershell
$Repo       = (Get-Location).Path
$Wv         = Join-Path $Repo "wow-viewer"
$MinimapLab = Join-Path $Wv "tools/minimap-lab/WowViewer.Tool.MinimapLab/WowViewer.Tool.MinimapLab.csproj"
$OrigDev    = Join-Path $Wv "test_data/original_development/World/Maps/development"
$Client053  = "H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft"
$Client335  = "H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft"
$Out        = Join-Path $Wv "output/tmp/titi-2027-01-01-smoke"

# 1. Target PM4s with client MPQ geometry (--pd4, --write-provenance; NOT --use-pd4)
dotnet run --project $MinimapLab -c Debug -- master-pm4 `
    --map-dir $OrigDev --map development --tiles 0_0,1_0,2_0 `
    --client-root $Client335 --out "$Out/master-dev-geom" `
    --pm4-version 3.3.5 --pd4 --write-provenance --jobs 4 --cache-budget-mb 256

# 2. MPRR donor matching: --macro-block-size 1 --no-reflections is REQUIRED for large donor pools
#    (default --macro-block-size 3 + reflections hung the operator's machine on 2,374 donors)
dotnet run --project $MinimapLab -c Debug -- match-mprr-donors `
    --target-pm4-dir "$Out/master-dev-geom" `
    --donor-pm4-dir "vanilla053=$Out/master-053-all" `
    --donor-pm4-dir "authentic=$OrigDev" `
    --macro-block-size 1 --no-reflections --top-k 5 --min-score 0.15 `
    --out "$Out/mprr-donors-053"

# 3. Object decode: --donor-matches + --client-root (--allow-any-era for 3.3.5 paths)
dotnet run --project $MinimapLab -c Debug -- decode-pm4-objects `
    --target-pm4-dir "$Out/master-dev-geom" `
    --donor-matches "$Out/mprr-donors-053/mprr-donor-matches.json" `
    --donor-map-dir $OrigDev --client-root $Client335 `
    --target-map development --allow-any-era `
    --out "$Out/pm4-placements.json" --jobs 4

# 4. Deterministic restore (Tier 1 + Tier 2 + Tier 3 placements)
dotnet run --project $MinimapLab -c Debug -- restore-development `
    --original-dev-dir $OrigDev --out "$Out/restored-development" `
    --mprr-matches "$Out/mprr-donors-053/mprr-donor-matches.json" `
    --donor-mprr-root "$Out/master-053-all" --client-root $Client053 `
    --pm4-placements "$Out/pm4-placements.json" `
    --min-mprr-score 0.45 --min-minimap-corr 0.55 --min-geometry-score 0.55
```

**Measured 2027-01-02 results (operator run):**

| Step | Flags that fixed the hang / zero result | Wall time | Result |
|---|---|---:|---|
| `match-mprr-donors` | `--macro-block-size 1 --no-reflections` | **16.3 s** | `targets=3, donors=2374, macroMatches=15, fineMatches=15` |
| `decode-pm4-objects` | `--donor-matches` + `--client-root` | **8.0 s** | `matchedTiles=3, placements=26, 7-DOF refined=26, medianRms=0.0000 yd` |

[`pm4-placements.json`](../../output/tmp/titi-2027-01-01-smoke/pm4-placements.json:3) records
`TotalEntries: 26` for `TargetMap: "development"`.

**2027-01-01 Titi PM4 alignment:** PM4 `MVER` is `0x3010` and PD4 `MVER` is `0x30` (the high byte
of PM4's word); MPRR leaf types are `PATHCELL_FLAGS` bit flags — `0x01` every cell, `0x02` walkable,
`0x04` steep, `0x08` deep liquid, `0x10` closed, `0x20` M2 obstacle in water staying open (e.g.
`0x03` walkable, `0x05` steep, `0x09` deep liquid, `0x11` closed, `0x19` deep liquid + closed,
`0x29` deep liquid + M2 obstacle). `SMPathRef` is `u30+u2`, MSLK link flags and PD4 chunk order
follow the upstream document. Receipt:
[`titi-2027-01-01-alignment-receipt.md`](../../specs/279-decode-pm4-format/evidence/titi-2027-01-01-alignment-receipt.md).

---

## Legacy v0.7.3 Tooling Note

The earlier v0.7.3 `Inspect restore-unauthored` workflow (which started from `WoWMuseum/335-dev`
and an association ledger) is superseded by the deterministic `MinimapLab` pipeline above. See
[`reconstruction-efforts.md`](reconstruction-efforts.md) for the historical record through
2026-12-18.
