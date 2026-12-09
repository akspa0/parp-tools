# Evidence — Donor extraction + proposal schema (Slice A, Epic 311 E-05)

Date: 2026-12-09 · Slice: A (read-only discovery) · Status: evidence only, no production code, no ADT writes.

## 0. Scope, premise correction, and model note

**Premise correction (important).** The handoff asks for "the exact MPQ/archive file and internal path
holding the development-map WDL and ADTs" in each approved client root. Listing every approved root
shows that **no approved client ships a map named `development`**. Four roots ship a 9-tile
`development_nonweighted` map; the Cata beta root ships neither. The donor terrain for the
development corpus therefore comes from the **whole map corpus** in each approved client (all maps,
all tiles), not from a single `development` map inside a client. This note inventories that whole
corpus and gives the extraction + ledger commands for it.

**Model note.** Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` was not
available in this harness; this slice ran on the active fallback `tencent/hy4-flash` (code mode).
Recorded per handoff constraint.

**Constraints honoured.** Only the five approved roots, `test_data/original_development`, and the
PM4 development files were read. No zarr store, no WoWMuseum folder, and no ledger derived from
either was used as a donor source. All scratch artifacts live under `wow-viewer/output/tmp/`. Client
roots below are recorded as validation inputs only; they are runtime arguments, never source or
portable-doc defaults.

---

## 1. Approved roots — archive inventory and extraction commands

### 1.1 Roots and physical MPQ sets (listing command output)

Command used for every root (exit 0 each time):

```
wowviewer-inspect archive build-listfile-cache --archive-root <ROOT> --cache-key <KEY> --cache-dir wow-viewer/output/tmp/slice-a-listfile-cache
```

| Key | Root (runtime input) | Trusted internal entries | Known file universe | Physical MPQ files |
|---|---|---:|---:|---:|
| `3.3.5-12340` | `H:/CLIENTS/WoW335/3.X_Retail_Windows_enUS_3.3.5.12340/World of Warcraft` | 205,902 | 205,902 | 18 |
| `3.0.1-8303` | `H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft` | 131,106 | 131,106 | 12 |
| `3.0.1-8334` | `H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8334/World of Warcraft` | 137,728 | 137,728 | 14 |
| `3.0.1-8391` | `H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8391/World of Warcraft` | 139,189 | 139,189 | 16 |
| `cata-beta-11927` | `H:/CLIENTS/World of Warcraft Cata beta 11927` | 222,645 | 222,645 | 14 |

Physical MPQ files per root (from the same read-only walk of each root's `Data/`):

- **3.3.5-12340 (18):** `common.MPQ`, `common-2.MPQ`, `expansion.MPQ`, `lichking.MPQ`,
  `patch.MPQ`, `patch-2.MPQ`, `patch-3.MPQ`, `enUS/{base,locale,speech,backup-enUS,
  expansion-locale-enUS,expansion-speech-enUS,lichking-locale-enUS,lichking-speech-enUS,
  patch-enUS,patch-enUS-2,patch-enUS-3}.MPQ`.
- **3.0.1-8303 (12):** `common.MPQ`, `common-2.MPQ`, `expansion.MPQ`, `lichking.MPQ`,
  `enUS/{base,locale,speech,backup-enUS,expansion-locale-enUS,expansion-speech-enUS,
  lichking-locale-enUS,lichking-speech-enUS}.MPQ`.
- **3.0.1-8334 (14):** as 8303 plus `patch.MPQ`, `enUS/patch-enUS.MPQ`.
- **3.0.1-8391 (16):** as 8334 plus `patch-2.MPQ`, `enUS/patch-enUS-2.MPQ`.
- **cata-beta-11927 (14):** `common.MPQ`, `common-2.MPQ`, `common-3.MPQ`, `expansion.MPQ`,
  `expansion2.MPQ`, `expansion3.MPQ`, `enGB/{base,locale,speech,backup-enGB,
  expansion-locale-enGB,expansion-speech-enGB,expansion2-locale-enGB,expansion2-speech-enGB}.MPQ`.

### 1.2 Internal paths holding WDL / WDT / ADT (confirmed by listing, not inferred)

Every map's terrain data uses the same internal virtual-path pattern, confirmed for all 501 WDL
files across the five roots by the listfile-cache listing and by `MpqArchiveCatalog.TryResolveFileSource`:

```
World\Maps\<map>\<map>.wdl
World\Maps\<map>\<map>.wdt
World\Maps\<map>\<map>_<tileX>_<tileY>.adt
```

The physical MPQ that actually serves a given virtual path varies by map and build; it was resolved
with the existing C# catalog API (`MpqArchiveCatalog.TryResolveFileSource`, the same catalog the CLI
uses). Representative confirmed resolutions:

| Root | Map | Internal WDL path | Serving MPQ | WDL MARE tiles | ADTs |
|---|---|---|---|---:|---:|
| 3.3.5-12340 | `development_nonweighted` | `World\Maps\development_nonweighted\development_nonweighted.wdl` | `patch.MPQ` | 9 | 9 |
| 3.3.5-12340 | `EmeraldDream` | `World\Maps\EmeraldDream\EmeraldDream.wdl` | `patch.MPQ` | 256 | 256 |
| 3.3.5-12340 | `Northrend` | `World\Maps\Northrend\Northrend.wdl` | `patch-3.MPQ` | 1,131 | 1,131 |
| 3.0.1-8303 | `development_nonweighted` | `World\Maps\development_nonweighted\development_nonweighted.wdl` | `common-2.MPQ` | 9 | 9 |
| 3.0.1-8303 | `EmeraldDream` | `World\Maps\EmeraldDream\EmeraldDream.wdl` | `common-2.MPQ` | 256 | 256 |
| 3.0.1-8303 | `Northrend` | `World\Maps\Northrend\Northrend.wdl` | `lichking.MPQ` | 736 | 736 |
| 3.0.1-8391 | `EmeraldDream` | `World\Maps\EmeraldDream\EmeraldDream.wdl` | `patch-2.MPQ` | 256 | 256 |
| cata-beta-11927 | `EmeraldDream` | `World\Maps\EmeraldDream\EmeraldDream.wdl` | `common-2.MPQ` | 256 | 256 |
| cata-beta-11927 | `Northrend` | `World\Maps\Northrend\Northrend.wdl` | `expansion2.MPQ` | 1,131 | 1,131 |

`development_nonweighted` is present in 3.3.5-12340, 3.0.1-8303, 3.0.1-8334 and 3.0.1-8391
(9 tiles each: `56_59`..`58_61`) and **absent** from cata-beta-11927. No root has a `development`
map. `EmeraldDream` (256 tiles) is present in all five roots — relevant because the operator has
observed EmeraldDream terrain reused, rotated and retextured throughout the development map.

### 1.3 Existing CLI commands that list / extract

- **List / enumerate archive contents:**
  `wowviewer-inspect archive build-listfile-cache --archive-root <ROOT> --cache-key <KEY> --cache-dir <DIR>`
  (writes a JSON cache whose `AllEntries` array is the confirmed virtual-path universe; counts above).
- **Extract a map's WDL to NPZ (real command output below):**
  `WowViewer.Tool.WdlRead read --client-root <ROOT> --map <MAP> --output <FILE.npz>`
  It resolves the WDL through `NativeMpqService` and prints the exact internal path and byte count.
- **Extract a single ADT tile from MPQ:**
  `WowViewer.Tool.Harvest extract-unified --client-root <ROOT> --map <MAP> --tile-x <X> --tile-y <Y> --output <FILE.npz>`
  (reads tileset BLP + ADT + WDL from the archive; see `WowViewer.Tool.Harvest --help`).
- **Read any archived file by virtual path:**
  `wowviewer-inspect archive read-text --archive-root <ROOT> --virtual-path <PATH>`.

Real WDL extraction output (exit 0 for each):

```
Resolved WDL: World\Maps\development_nonweighted\development_nonweighted.wdl (26670 bytes)
read: wrote 9 MARE tile(s) to .../335-devnonweighted.npz
Resolved WDL: World\Maps\development_nonweighted\development_nonweighted.wdl (26646 bytes)
read: wrote 9 MARE tile(s) to .../301-8303-devnonweighted.npz
Resolved WDL: World\Maps\development_nonweighted\development_nonweighted.wdl (26646 bytes)
read: wrote 9 MARE tile(s) to .../301-8334-devnonweighted.npz
Resolved WDL: World\Maps\development_nonweighted\development_nonweighted.wdl (26646 bytes)
read: wrote 9 MARE tile(s) to .../301-8391-devnonweighted.npz
Resolved WDL: World\Maps\Northrend\Northrend.wdl (853972 bytes)
read: wrote 736 MARE tile(s) to .../301-8303-Northrend.npz
Resolved WDL: World\Maps\Northrend\Northrend.wdl (1303949 bytes)
read: wrote 1131 MARE tile(s) to .../335-Northrend.npz
Resolved WDL: World\Maps\Northrend\Northrend.wdl (1303949 bytes)
read: wrote 1131 MARE tile(s) to .../cata11927-Northrend.npz
Resolved WDL: World\Maps\EmeraldDream\EmeraldDream.wdl (307732 bytes)
read: wrote 256 MARE tile(s) to .../301-8303-EmeraldDream.npz
```

---

## 2. Maps present per root (dungeon maps flagged)

Counts are from the read-only catalog probe (one load per root). "WDL tiles" is the number of MARE
entries in that map's WDL; 0 means the WDL has no terrain tiles (typical of small interior/dungeon
maps). Dungeon/raid/interior maps are flagged `D`; PvP/arena maps `P`; test/QA maps `T`; world maps
unmarked. Flag is by map name convention plus the zero-tile interior signature — it is a discovery
aid, not a DBC-authoritative classification.

### 3.3.5-12340 — 106 WDL maps, 5,774 ADTs, 5,744 WDL MARE tiles

`AhnQiraj` 40 · `AhnQirajTemple` 25 D · `AlliancePVPBarracks` 0 P · `ArgentTournamentDungeon` 16 D ·
`ArgentTournamentRaid` 25 D · `AuchindounDemon` 0 D · `AuchindounDraenei` 0 D ·
`AuchindounEthereal` 0 D · `AuchindounShadow` 0 D · `Azeroth` 687 · `Azjol_LowerCity` 49 D ·
`Azjol_Uppercity` 16 D · `Blackfathom` 0 D · `BlackrockDepths` 0 D · `BlackRockSpire` 0 D ·
`BlackTemple` 30 D · `BlackwingLair` 16 D · `bladesedgearena` 9 P · `CavernsOfTime` 39 D ·
`ChamberOfAspectsBlack` 16 D · `ChamberofAspectsRed` 16 D · `CoilfangDraenei` 0 D ·
`CoilfangMarsh` 0 D · `CoilfangPumping` 0 D · `CoilfangRaid` 0 D · `Collin` 0 T · `CraigTest` 0 T ·
`DalaranArena` 9 P · `DalaranPrison` 25 D · `DeadminesInstance` 36 D · `DeathKnightStart` 42 ·
`DeeprunTram` 0 D · `development_nonweighted` 9 · `DireMaul` 0 D · `DrakTheronKeep` 25 D ·
`EmeraldDream` 256 · `Expansion01` 800 · `ExteriorTest` 29 T · `GnomeragonInstance` 0 D ·
`GruulsLair` 0 D · `GunDrak` 25 D · `HallsOfReflection` 20 D · `HellfireDemon` 0 D ·
`HellfireMilitary` 0 D · `HellfireRaid` 0 D · `HellfireRampart` 72 D · `HillsbradPast` 36 ·
`HordePVPBarracks` 0 P · `HyjalPast` 30 · `IcecrownCitadel5Man` 6 D · `IcecrownCitadel` 89 D ·
`IsleofConquest` 83 P · `Kalimdor` 988 · `Karazahn` 9 D · `Mauradon` 0 D · `MoltenCore` 0 D ·
`MonasteryInstances` 36 D · `Monastery` 0 D · `NetherstormBG` 36 P · `Nexus70` 0 D ·
`Nexus80` 64 D · `NexusRaid` 25 D · `NorthrendBG` 68 P · `Northrend` 1,131 ·
`OnyxiaLairInstance` 0 D · `OrgrimmarArena` 9 P · `OrgrimmarInstance` 0 D · `PVPLordaeron` 25 P ·
`PVPZone01` 35 P · `PVPZone02` 30 P · `PVPZone03` 16 P · `PVPZone04` 16 P · `PVPZone05` 9 P ·
`QA_DVD` 2 T · `QuarryofTears` 9 · `RazorfenDowns` 24 D · `RazorfenKraulInstance` 6 D ·
`SchoolofNecromancy` 16 D · `ScottTest` 0 T · `Shadowfang` 25 D · `StormwindJail` 0 D ·
`StormwindPrison` 0 D · `Stormwind` 25 · `Stratholme Raid` 24 D · `StratholmeCOT` 36 D ·
`Stratholme` 20 D · `SunkenTemple` 0 D · `Sunwell5ManFix` 90 D · `Sunwell5Man` 0 D ·
`SunwellPlateau` 30 D · `TanarisInstance` 21 D · `TempestKeepArcane` 0 D ·
`TempestKeepAtrium` 0 D · `TempestKeepFactory` 0 D · `TempestKeepRaid` 0 D · `test` 0 T ·
`Uldaman` 0 D · `Ulduar70` 25 D · `Ulduar80` 49 D · `UlduarRaid` 82 D · `UtgardePinnacle` 64 D ·
`Valgarde70` 64 · `WailingCaverns` 0 D · `WintergraspRaid` 9 P · `Zul'gurub` 25 D · `ZulAman` 25 D.

### 3.0.1-8303 — 89 WDL maps, 4,745 ADTs, 4,745 WDL MARE tiles

Same 89-map set as 8334 below. Notable: `Azeroth` 687 · `Kalimdor` 1,018 · `Expansion01` 800 ·
`Northrend` 736 · `EmeraldDream` 256 · `development_nonweighted` 9 · `Nexus80` 16 ·
`Ulduar80` 25 · `UlduarRaid` 25 · `NorthrendBG` 36. Dungeon maps (0-tile interiors): `Auchindoun*`,
`Blackfathom`, `BlackrockDepths`, `BlackRockSpire`, `Coilfang*`, `DireMaul`, `GnomeragonInstance`,
`GruulsLair`, `HellfireDemon/Military/Raid`, `Mauradon`, `MoltenCore`, `Monastery`,
`OnyxiaLairInstance`, `OrgrimmarInstance`, `StormwindJail`, `StormwindPrison`, `SunkenTemple`,
`Sunwell5Man`, `TempestKeep*`, `Uldaman`, `WailingCaverns`. Non-zero dungeons: `AhnQirajTemple` 25,
`BlackTemple` 30, `BlackwingLair` 16, `CavernsOfTime` 39, `DeadminesInstance` 36,
`DrakTheronKeep` 25, `GunDrak` 25, `HellfireRampart` 72, `HillsbradPast` 36, `HyjalPast` 30,
`Karazahn` 9, `MonasteryInstances` 36, `RazorfenDowns` 24, `RazorfenKraulInstance` 6,
`SchoolofNecromancy` 16, `Shadowfang` 25, `Stratholme Raid` 24, `StratholmeCOT` 36, `Stratholme` 20,
`Sunwell5ManFix` 90, `SunwellPlateau` 30, `TanarisInstance` 21, `Ulduar70` 25, `UtgardePinnacle` 64,
`Zul'gurub` 25, `ZulAman` 25. PvP/arena: `AlliancePVPBarracks`, `BladesEdgeArena`,
`HordePVPBarracks`, `NetherstormBG`, `NorthrendBG`, `PVPLordaeron`, `PVPZone01..05`.
Test/QA: `Collin`, `CraigTest`, `ExteriorTest`, `QA_DVD`, `ScottTest`, `test`.

### 3.0.1-8334 — 89 WDL maps, 4,745 ADTs, 4,745 WDL MARE tiles

Identical map set and tile counts to 8303 (verified line-for-line in the probe output). Same dungeon
flags. `development_nonweighted` 9, `EmeraldDream` 256, `Northrend` 736.

### 3.0.1-8391 — 92 WDL maps, 4,828 ADTs, 4,828 WDL MARE tiles

The 8303/8334 set plus `ChamberOfAspectsBlack` 16 D, `DalaranPrison` 25 D, `DeathKnightStart` 42.
`development_nonweighted` 9, `EmeraldDream` 256, `Northrend` 736. Same dungeon flags as above for
shared maps.

### cata-beta-11927 — 125 WDL maps, 6,635 ADTs, 6,635 WDL MARE tiles

Superset including Cata-era maps. Notable world maps: `Azeroth` 839 · `Kalimdor` 1,011 ·
`Expansion01` 800 · `Northrend` 1,131 · `EmeraldDream` 256 · `Deephome` · `Gilneas` ·
`LostIsles` 149 · `MaelstromZone` 25 · `MountHyjalPhase1` 9 · `TolBarad` 42 · `Uldum` 25 ·
`TwilightHighlandsDragonmawPhase` 2 · `TheBattleforGilneas` 16. **No `development_nonweighted`.**
Dungeon/raid maps include `AbyssalMaw` 25 D · `AbyssalMaw_Interior` 9 D · `AhnQirajTerrace` 4 D ·
`ArgentTournamentDungeon` 16 D · `ArgentTournamentRaid` 25 D · `BlackRockSpire_4_0` 9 D ·
`BlackwingDescent` 9 D · `DeepholmeDungeon` D · `GrimBatolDungeon` D · `GrimBatolRaid` D ·
`Firelands1/2` D · `SkywallDungeon` 25 D · `BlackTemple` 30 D · `SunwellPlateau` 30 D ·
`UlduarRaid` 82 D · `UtgardePinnacle` 64 D · plus the classic 0-tile interiors listed for 8303.
PvP/arena: `CataclysmCTF`, `DalaranArena`, `IsleofConquest`, `NetherstormBG`, `NorthrendBG`,
`OrgrimmarArena`, `STV_Mine_BG`, `TheBattleforGilneas`, `TolBarad`, `PVPZone01..05`.

---

## 3. Review-file JSON schema (`--propose` output, zero ADTs)

Design follows Spec 281 US2: `--propose` writes only this file; `--apply` reads operator decisions
and writes only proposals with `decision: "accept"`. One file per base tile. Terrain proposals carry
MCVT/MCNR only; PM4 proposals carry ghost geometry / missing-MH2O / object-anchor candidates and
never raw height (MPRR has no ground Z).

### 3.1 Schema (JSON Schema draft 2020-12)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://wowviewer.local/schemas/three-way-merge-proposal-1.json",
  "title": "Epic311ThreeWayMergeProposal",
  "type": "object",
  "required": ["schemaVersion", "map", "sources", "tile", "proposals"],
  "additionalProperties": false,
  "properties": {
    "schemaVersion": { "const": 1 },
    "map": { "type": "string", "description": "base map name, e.g. development" },
    "sources": {
      "type": "object",
      "required": ["base", "pm4", "donor"],
      "additionalProperties": false,
      "properties": {
        "base":  { "type": "string", "description": "base corpus root (runtime input)" },
        "pm4":   { "type": "string", "description": "PM4 corpus root (runtime input)" },
        "donor": {
          "type": "object",
          "required": ["clientBuild", "map", "archive", "wdlVirtualPath"],
          "properties": {
            "clientBuild":   { "type": "string", "examples": ["3.0.1.8303"] },
            "map":           { "type": "string", "examples": ["EmeraldDream"] },
            "archive":       { "type": "string", "description": "physical MPQ serving the WDL/ADT" },
            "wdlVirtualPath":{ "type": "string", "examples": ["World\\Maps\\EmeraldDream\\EmeraldDream.wdl"] }
          }
        }
      }
    },
    "tile": { "type": "string", "pattern": "^[0-9]+_[0-9]+$", "description": "base tile x_y" },
    "proposals": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "required": ["id", "field", "source", "action", "evidence", "decision"],
        "additionalProperties": false,
        "properties": {
          "id":     { "type": "string", "pattern": "^[A-Za-z0-9_.-]+$" },
          "field":  { "enum": ["MCVT", "MCNR", "MH2O", "ghost-geometry", "object-anchor"] },
          "source": { "enum": ["donor", "pm4"] },
          "action": { "enum": ["replace", "fill", "add"] },
          "evidence": {
            "type": "object",
            "required": ["cellSsd", "wdlDeltaYd", "transform", "anchorResidualYd"],
            "additionalProperties": false,
            "properties": {
              "cellSsd":          { "type": ["number", "null"], "description": "17x17 outer WDL SSD; null for PM4-only proposals" },
              "wdlDeltaYd":       { "type": ["number", "null"], "description": "max |dZ| in yards between base and donor WDL lattice" },
              "transform":        { "enum": ["identity","rot90","rot180","rot270","mirrorH","mirrorV","transpose","antiTranspose","none"] },
              "anchorResidualYd": { "type": ["number", "null"], "description": "object-anchor residual; null until G3 anchor passes" }
            }
          },
          "decision": { "enum": ["pending", "accept", "reject"], "default": "pending" }
        }
      }
    }
  }
}
```

### 3.2 Worked example — real tile, real measured evidence

Real development tile `development_0_0` (present in the PM4 development WDL, 1,496 MARE tiles),
matched against the whole-field EmeraldDream WDL from approved build 3.0.1-8303 (256 MARE tiles).
Values are the actual output of the read-only scratch matcher (see §5, command C5); the proposal is
left `pending` because the cell SSD is high — exactly the case the review gate exists to decide.

```json
{
  "schemaVersion": 1,
  "map": "development",
  "sources": {
    "base": "test_data/original_development/World/Maps/development",
    "pm4": "test_data/development/World/Maps/development",
    "donor": {
      "clientBuild": "3.0.1.8303",
      "map": "EmeraldDream",
      "archive": "common-2.MPQ",
      "wdlVirtualPath": "World\\Maps\\EmeraldDream\\EmeraldDream.wdl"
    }
  },
  "tile": "0_0",
  "proposals": [
    {
      "id": "donor-mcv-0_0-emeralddream-3018303",
      "field": "MCVT",
      "source": "donor",
      "action": "replace",
      "evidence": {
        "cellSsd": 10831.766,
        "wdlDeltaYd": 13.25,
        "transform": "identity",
        "anchorResidualYd": null
      },
      "decision": "pending"
    },
    {
      "id": "donor-mcnr-0_0-emeralddream-3018303",
      "field": "MCNR",
      "source": "donor",
      "action": "replace",
      "evidence": {
        "cellSsd": 10831.766,
        "wdlDeltaYd": 13.25,
        "transform": "identity",
        "anchorResidualYd": null
      },
      "decision": "pending"
    }
  ]
}
```

The example was validated by parsing it as JSON and checking every required field is present
(verification record in §6). `anchorResidualYd: null` is deliberate: no G3 anchor has passed for
this tile, so the object-anchor evidence is not fabricated.

---

## 4. Cell/WDL ledger regeneration from approved clients (NOT the Museum WDL)

The existing matcher scripts default their donor to
`test_data/WoWMuseum/335-dev/.../development.wdl` — a forbidden source for this amendment. The
regeneration path below overrides it with `--donor-npz` produced from an approved client's WDL by
`WowViewer.Tool.WdlRead`. The base development WDL is the PM4 development file
`test_data/development/World/Maps/development/development.wdl` (1,719,068 bytes, 1,496 MARE tiles),
which is in scope.

### 4.1 Exact command sequence (PowerShell 7, run from `wow-viewer/data-harvester`)

```powershell
# C1 — enumerate every map in each approved root (listfile cache; one command per root)
wowviewer-inspect archive build-listfile-cache --archive-root '<ROOT>' --cache-key '<KEY>' --cache-dir 'I:/parp/parp-tools/wow-viewer/output/tmp/slice-a-listfile-cache'

# C2 — extract each approved client's WDL to NPZ (one command per map; examples)
$w = 'I:/parp/parp-tools/wow-viewer/tools/wdl-read/WowViewer.Tool.WdlRead/bin/Debug/net10.0/WowViewer.Tool.WdlRead.exe'
& $w read --client-root '<ROOT>' --map EmeraldDream --output 'I:/parp/parp-tools/wow-viewer/output/tmp/slice-a-wdl/<KEY>-EmeraldDream.npz'
& $w read --client-root '<ROOT>' --map Northrend   --output 'I:/parp/parp-tools/wow-viewer/output/tmp/slice-a-wdl/<KEY>-Northrend.npz'
# ...repeat for every map in the root's listfile cache (whole corpus, not one map)

# C3 — whole-field FFT cell ledger against an approved-client donor NPZ (no Museum WDL)
uv run python scripts/wdl_cell_matcher_fast.py `
  --donor-npz ../output/tmp/slice-a-wdl/301-8303-EmeraldDream.npz `
  --dev-divisor 8 `
  --out ../output/tmp/slice-a-wdl/cell-ledger-301-8303-EmeraldDream.json

# C4 — minimap-guided cell ledger (alternative; needs the minimap-derived guess ledger)
uv run python scripts/wdl_terrain_cell_matcher.py `
  --donor-npz ../output/tmp/slice-a-wdl/301-8303-Northrend.npz `
  --dev-divisor 8 `
  --ledger ../output/multi_era_donor_matches.json `
  --out ../output/tmp/slice-a-wdl/cell-ledger-301-8303.json `
  --limit 2000

# C5 — WDL gate of a donor ledger against an approved-client WDL NPZ
uv run python scripts/wdl_gate_donor_matches.py `
  --ledger ../output/multi_era_donor_matches.json `
  --dev-wdl ../test_data/development/World/Maps/development/development.wdl `
  --nr-wdl ../output/tmp/slice-a-wdl/301-8303-Northrend.npz
```

`--dev-divisor 8` is required: the development WDL stores 1/8-yard shorts, the client WDL NPZ is in
yards. `wdl_cell_matcher_fast.py` tries all 8 dihedral transforms and searches the entire donor
field at 1-cell resolution — appropriate for the operator's observation that EmeraldDream terrain
appears rotated and retextured throughout the development map.

### 4.2 Expected row counts (measured)

| Artifact | Expected rows | Measured |
|---|---:|---:|
| Development WDL MARE tiles (base) | 1,496 | 1,496 |
| `multi_era_donor_matches.json` `chosen` (minimap guesses, existing) | 1,894 | 1,894 |
| `wdl_terrain_cell_matcher.py` cell ledger, 3.0.1-8303 Northrend donor, `--limit 2000` | ≤ 1,261 | 1,261 |
| `wdl_cell_matcher_fast.py` cell ledger, any approved donor, `--limit 0` | 1,496 (one per dev tile) | not run to completion in this slice |
| WDL MARE tiles per root (whole donor corpus) | 3.3.5: 5,744 · 8303: 4,745 · 8334: 4,745 · 8391: 4,828 · cata: 6,635 | measured (§2) |

The 1,261-row figure is the count actually produced by command C4 in this slice; it is lower than
1,496 because tiles with no donor-minimap guess in that era are skipped. The fast matcher (C3) does
not use minimap guesses and therefore yields one row per development tile.

---

## 5. Verification record

- All five roots confirmed present (`if exist` on each root, exit 0).
- Five `archive build-listfile-cache` runs, exit 0; counts in §1.1.
- Catalog probe (`output/tmp/slice-a-probe`, scratch C# using the shipped `WowViewer.Core.IO`
  `MpqArchiveCatalog` + `ArchiveCatalogBootstrapper`, no production code changed), exit 0; full
  per-map output persisted as command artifact `cmd-1796788795137.txt`. Per-root WDL/ADT/tile totals
  in §2; serving-MPQ resolutions in §1.2.
- Nine `WowViewer.Tool.WdlRead read` runs, exit 0; exact resolved paths and tile counts in §1.3.
- `wdl_terrain_cell_matcher.py` C4 run, exit 0; produced 1,261-row ledger at
  `output/tmp/slice-a-wdl/cell-ledger-301-8303.json`. Note: that script's `donorWdl` metadata field
  still prints the Museum path because it is hardcoded in the script — the donor bytes actually read
  were the approved-client NPZ passed via `--donor-npz`. Slice B must correct that metadata field so
  the ledger does not falsely claim a Museum source.
- Worked-example JSON in §3.2 parsed successfully with all required fields present; values are the
  real output of the scratch matcher against `301-8303-EmeraldDream.npz` (256 donor tiles).
- No production source file, ADT, spec status, or task checklist was modified by this slice.

## 6. Open items for Slice B

1. Fix `wdl_terrain_cell_matcher.py` / `wdl_cell_matcher_fast.py` `donorWdl` metadata to record the
   actual `--donor-npz` path, so no ledger claims a Museum source it did not use.
2. Decide donor selection policy across the whole corpus (all 89–125 maps per root) — the operator
   has not fixed a single donor map; EmeraldDream is a strong candidate but not the only one.
3. Populate `anchorResidualYd` only after a G3 anchor passes for the tile; leave `null` otherwise.
4. `--propose` must write zero ADTs; `--apply` must write only `decision: "accept"` proposals through
   `MuseumPm4MapMerger` (one byte-level writer, no Python ADT fork).
