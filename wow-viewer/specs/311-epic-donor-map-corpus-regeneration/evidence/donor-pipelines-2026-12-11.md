# Original development WDL → individual donor meshes · 2026-12-11

**Current run** · [Main donor preview](../../../output/exports/original-wdl-donors/main/donor-preview/World/Maps/development/) · [Ghost donor preview](../../../output/exports/original-wdl-donors/ghost-wdl/donor-preview/World/Maps/development/) · [Retained portal ghosts](../../../output/exports/original-wdl-donors/ghost-inspection/World/Maps/development/)

These are terrain inspection maps. Neither the original files nor the existing production map was overwritten. The previews contain synthetic base ADTs with terrain, not original textures, objects or liquid. No operator acceptance or viewer proof is claimed.

## 1 · Index original target, then build the low-resolution maps

```mermaid
flowchart TD
    A["original_development / World / Maps / development / development.wdl"] --> B["Index 1496 grids · 289 corners and 256 centers each"]
    B --> C["Expand each WDL cell into four triangles in native yards"]
    C --> D["1437 main low-resolution ADTs"]
    C --> E["59 separate ghost low-resolution ADTs"]
    F["Existing ghost manifest"] --> G["44 retained portal ADTs in ghost-inspection"]
    F --> H["15 without portal geometry remain inspectable in ghost-wdl"]
```

[Original index](../../../output/exports/original-wdl-donors/original-wdl-index.json) · [Target generation](../../../src/core/WowViewer.Core.IO/Maps/OriginalWdlTerrain.cs).
The two test_data WDL copies share SHA-256 `1161BC93895C63813D3AFD91A8DC750205DCA4A16AD079F2C486F64286E70B1B`. The new path explicitly reads original_development and never uses its own generated overview for matching.

Scale check against the 352 overlapping original loose ADTs with LkAdtReader and WdlWriter.ExtractTileHeightsFromLk yielded 101,728 outer samples. Raw heights were all within one yard (mean absolute error 0.288 yd). Dividing by eight yielded 61.443 yd mean error. This supersedes the previous /8 assumption for this file.

## 2 · Match WDL cells globally, independent of ADT origins

```mermaid
flowchart LR
    A["49 native donor WDLs"] --> B["1214720 cells backed by 4745 ADTs"]
    B --> C["Index four corner heights and the center"]
    D["Original WDL · 382976 individual cells"] --> E["Search 8 orientations with no tile-coordinate filter"]
    C --> E
    E --> F["Flat, missing or multiple location-orientation pairs: retain low-res"]
    E --> G["One exact five-height match: look up source mesh"]
```

[Matcher](../../../src/core/WowViewer.Core.IO/Maps/WdlCellMatcher.cs) · [Donor source hashes](../../../output/exports/original-wdl-donors/donor-wdl-sources.json).
There is no whole-ADT winner. The donor WDL position identifies a cell in that donor map. It imposes no relationship to the destination coordinates. Exact five-height agreement can occur coincidentally and does not establish historical provenance.

## 3 · Copy the mesh into the detected target cell

```mermaid
flowchart TD
    A["Donor global cell X,Y"] --> B["Source ADT = floor of X,Y divided by 16"]
    A --> C["Source MCNK = X,Y modulo 16"]
    B --> D["Read MPQ ADT and verify inventory SHA-256"]
    C --> D
    D --> E["Read 145 absolute heights and rotate or reflect into target order"]
    E --> F{"Shared source edges agree within 0.0001 yd?"}
    F -->|No| G["Hold conflicting cells out of preview"]
    F -->|Yes| H["Write into target MCNK · propagate shared vertices across ADT edges"]
    H --> I["Regenerate normals, WDT and WDL on a separate preview copy"]
    I --> J["Read back all 145 MCVT heights per retained match"]
```

[Resolution](../../../src/core/WowViewer.Core.IO/Maps/OriginalDonorReview.cs) · [Transfer](../../../src/core/WowViewer.Core.IO/Maps/WdlCellTransfer.cs) · [Main cell ledger](../../../output/exports/original-wdl-donors/main/cell-transfers.json) · [Ghost cell ledger](../../../output/exports/original-wdl-donors/ghost-wdl/cell-transfers.json)

| Measured result | Main | Separate ghosts |
|---|---:|---:|
| Target ADTs | 1,437 | 59 |
| Target WDL cells | 367,872 | 15,104 |
| Flat | 229,719 | 5,814 |
| Ambiguous | 31,786 | 1,777 |
| No exact signature | 88,656 | 6,480 |
| Unique location and orientation | 17,711 | 1,033 |
| Edge conflicts withheld | 1,815 | 98 |
| Source meshes verified on disk | 15,896 | 935 |
| ADTs with changed heights | 782 | 43 |

Shared vertices can change the edge of an otherwise unmatched neighbor. Review remains pending. The separate 44-file portal export follows the T012 manifest. Its producer warning says 43 rebuilt versus 44 expected, so the 44 files establish inventory only.

## A measured crossing inside development_36_20

```mermaid
flowchart LR
    subgraph S["Two PVPZone01 source ADTs"]
        A["32_31 · MCNK 15,0"]
        B["33_31 · MCNK 0,0"]
    end
    subgraph T["One target ADT · development_36_20"]
        C["MCNK 8,0"]
        D["MCNK 9,0"]
    end
    A -->|"145/145 heights"| C
    B -->|"145/145 heights"| D
```

Direct MPQ read-back confirmed all 290 target vertices agree with their donors within 0.0001 yd and all 290 differ from the low-resolution frame. Of 15,896 main transfers, 10,080 changed local chunk position. The two coincident tile-number pairs also changed local position. No main transfer used the same global cell address.

## Reproduce

From the repository root, use `pwsh -File wow-viewer/scripts/Build-OriginalWdlDonors.ps1` to replay the existing operator inventory in a fresh output folder. The all-client launcher is for a new operator harvest. [Verification receipt](original-wdl-cells-2026-12-11.md).


---
[Superseded whole-tile diagnostic](historical-whole-tile-2026-12-11.md)
