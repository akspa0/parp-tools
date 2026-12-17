# PM4 / PD4 — Format Reference

## What our probes established (2026-12-05/06/07/17)

Read this first. Every item below has a local §9.2 receipt; no item rests on build output or on an external article alone.

- **MPRR leaves are adaptive, and small leaves are enriched on steep donor normals.** Leaves are power-of-two squares in `{1,2,4,8,16,32}` under 256 roots; the four measured fixtures partition the 512×512 grid exactly once. On `14_50`, small leaves (1×1+2×2) have steep-normal fraction `0.1325` vs `0.0023` for large leaves (16×16+32×32), ratio `57.98`; the shuffled-label control is `−0.0001`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md)
- **`MPRL.PolygonEdgeIndex` is a polygon edge ordinal.** On one 7,120-record denominator, recorded edge points match the nearest polygon edge `4,153/4,714` (`88.10%`) against `1,233/4,714` (`26.16%`) shuffled; `InteriorMarker == 0x3FFF` on `2,406/2,406` interior points. Permuted record order leaves the rate unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md)
- **M2/MODF footprints align with PM4 object-covered cells after the MPRR axis convention is applied.** On 10 real tiles, covered-in-footprint recall is `0.6191` against `0.1035` shuffled-placement and `0.2956` shuffled-label controls; walkable-in-footprint is `0.1942` against `0.2220` shuffled. This is a placement/scale constraint signal, not per-object identity; Q16 is unchanged. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md)
- **Coverage is not complete.** The 2026-12-06 register scores 37 questions: 3 Resolved, 2 Refuted, 17 Partial, 12 Open, 3 operator-blocked. Full PM4 comprehension (SC-005) is withheld. [Receipt](../../specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md)
- **The 2026-12-07 upstream adds a two-stage generation reconstruction.** Titi's new `How the generator was built` section states stage 1 merges/cuts walkable WMO triangles **once per model in model coordinates** (shared by every placement), then stage 2 fans from vertex 0, places in float32, cuts under other objects, clips to tile and merges. A local read-only probe reconstructed stage-1 rings from real WMO source (251/251 corpus models resolved through MPQ archives) and compared them to PM4 model-space rings: near-match `4,288/435,806 = 0.0098` vs unmerged baseline `1,862/435,806 = 0.0043` and shuffled `0`; positive-self `1.0000` after excluding 70,184 degenerate rings. The claim is **not established** — the rate is ~2.3× baseline but far below 0.5. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2n-stage1-performance-2026-12-07.md)
- **This client stores WMO chunk tags byte-reversed.** The 3.3.5 WMOs in `H:\CLIENTS\WoW335` carry `REVM`/`PGOM`/`YPOM`/`IVOM`/`TVOM` (reversed `MVER`/`MOGP`/`MOPY`/`MOVI`/`MOVT`) in both loose and MPQ-packed files; a reader that only accepts the forward tags sees zero groups. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2m-stage1-mpq-coverage-2026-12-07.md)
- **`MSLK` connection flags are geometry bits.** Flag `0x01` links are fully shared edges — `669,956/669,956 = 1.0000` on-target and collinear, zero separation; flag `0x04` is non-collinear (`145/54,696 = 0.0027` collinear); bit `0x08` marks a higher target (`84,860/88,465 = 0.9592` higher, mean `+1.08` yd); flag `0x02` is partly shared collinear (`244,470/450,670 = 0.5425` collinear vs `0.0027` for `0x04`). Positive control `673,910/673,910 = 1.0000`; shuffled-label separation `0.3445`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md)
- **`MSLK._0x0c` upper half is a constant `0xFFFF` marker.** `1,273,335/1,273,335 = 1.0000` across present-target (`1,272,221`) and absent-target (`1,114`) groups; contingency spread `0.0000`, Cramér's V `0.0000`; a bit field varying by target presence is refuted. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2y-mslk-upper-half-2026-12-07.md)
- **`MSPV`/`MSPI` portal quads are vertical wall quads.** 4/5/6-index quads are `99.98–100%` vertical and planar; portal-centre reconstruction is `447,759/824,318 = 0.5432` (complement `0.4568`); strict bottom-on-source/top-on-target contact is `0.0001` for 4-index, with shuffled `0.0000` and wrong-target `0.0000`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md)
- **`MSUR._0x00` class is an addressed-topology category.** Same-class link rates are `0.8442–0.9953` against shuffled `0.2687–0.3117` (Δ `0.5325–0.7264`); global `1,259,724/1,272,221 = 0.9902` vs `0.2717` shuffled. The placement rival is not supported (MODF-keyed `7,433/518,092 = 0.0143`). Class 20/21 are topology-associated (`0.8442`/`0.9060`). [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2x-msur-finer-classes-2026-12-07.md)
- **Neither ground nor water sets the vertical extent of stretched `_0x1c == 0` surfaces.** On 100,920 stretched surfaces (352,219 vertices), companion-ADT ground (MCVT) has median residual `42.10` yd (`105/111,229` within 0.1 yd) and MH2O water has median `18.82` yd (`120/21,684` within 0.1 yd); neither rival explains the vertex Z. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2v-stretched-surface-vertical-extent-2026-12-07.md)
- **`MSUR` floor vertices are a worse terrain-height source than `MPRL`.** MSUR floor vertices vs MCVT: coverage `108,785/366,632 = 0.2967`, `129` within 0.1 yd (`0.0012`), median `53.31` yd; MPRL vs MCVT: coverage `69,652/178,588 = 0.3900`, `1,450` within 0.1 yd (`0.0208`), median `24.72` yd. MPRR carries no terrain Z. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2w-msur-terrain-height-source-2026-12-07.md)
- **`MDBI` = MODF uniqueIds; `MDBF` = alternate WMO paths.** MDBI matches MODF uniqueIds `10/10 = 1.0000` (same-tile and 3×3); all 16 non-empty MDBF payloads are WMO path strings (8 exact MODF paths + 8 destruction-state variants); `MDOS.word0 → MDBI` is `24/24 = 1.0000`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md)
- **`MDSF.word0` → `MSUR` index and `MDSF.word1` → `MDOS` index both hold `2,684/2,684 = 1.0000`.** All addressed surfaces are destructible class `0x10–0x15`; `MDSF.word1` addresses a placement uniqueId `2,684/2,684 = 1.0000`. Three of four wrong-domain controls do not separate (homogeneous populations). [Receipt](../../specs/279-decode-pm4-format/evidence/phase-3a-mdos-mdsf-association-2026-12-07.md)
- **`MSLK.Subtype` is a zero-based source polygon edge ordinal; `GroupObjectId` is not a direct point index (`T021`).** Across `502` files (`1,273,335` window links), `source-zero-based` separates strongly (`OtherBnd = 674,013`, `AuxEdge = 143,325`, `AuxPlane = 536,142` vs `source-shift-1-control` `137`/`71`/`3,120`), while all 12 `GroupObjectId` point-index candidates stay ≤ `0.2%` or lose to `source-MSCN-hashed-control` (`source-MSCN` `Both = 1` vs `209`; `source-MPRL-raw` `0`). [Drive report](../../specs/279-decode-pm4-format/evidence/research-drive-T021-2026-12-07.md)
- **MPRR small-leaf steepness correlation generalizes whole-map (`280` companion ADTs), and the `MVER`/`MCNR` conflict is resolved (`2D residuals`).** Across `502` MPRR tiles (`280` with companion root ADTs; `33_38`/`42_49` absent), `201/207` subdivided steep tiles have `small > large` (`187` at `≥ 2×`), corpus small-leaf steep rate `0.2571` vs large-leaf `0.0251` (`10.24×` enrichment; `14_50` reproduces `57.98×`; all 6 controls pass). Across all `280/280` ADTs (`3,512,320` samples), `MVER` chunk size at `+4` is `4` while `MVER` version payload at `+8` is `18`, and `MCVT` normal Z matches `MCNR` byte `+2` (`MAE = 0.0152` vs `0.8663`/`0.8660`). [Drive report](../../specs/279-decode-pm4-format/evidence/research-drive-2D_residuals-2026-12-07.md)
- **MPRR is complete, and the terrain signals are now measured.** All 616 files: 114 empty stubs, 502 exact 512×512 partitions, depth 0–5; leaf `+0x00`/`+0x02` is a validated in-bounds MPRL window; no unexplained hidden bit band. MPRR steep correlates with the minimap's baked shadow (`r = -0.1104` vs controls ~0; steep 19% darker). Cross-tile links recover 59 absent tiles, 44 with portal geometry; the portal minimum Z matches the WDL minimum within 5 yd on 13/44. The WDL+MPRL fallback does not reproduce a real ADT (`r ≈ 0` on the `0_0` Rosetta tile), so a merge must be per chunk against the base. See §6. [Receipts](../../specs/306-pm4-mprr-signal-completeness/evidence/museum-pm4-terrain-merge-2026-12-08.md)
- **Titi's 2026-12-17 upstream delta is recorded.** The upstream `PM4.md` grew from 330 to 1,619 lines (1,504 insertions, 215 deletions). New verified rules: terrain heights are not stored in PM4 (they are the ADT's); chunk order is verified on 502/502 files; MSVI and MSLK windows are back to back in MSUR order (309 files); MSUR `0x1C` is the WMO's MODF `position[1]` (0 for M2s); MSLK flags carry measured horizontal-offset/height-step medians; MPRL position is the nearest leaf cell centre or the perpendicular to the furthest-outside edge line; MPRR steep is 99.98% on the 2×2-cell rule; object cover is the band/inside rule (IoU 0.975/0.974/0.930/0.796). The doc also adds a large *Ruled out: do not retry* register and an 11-item *What is left* list. [Delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-17.md)
- **Slack space is empty, and the windows are contiguous (Spec 324, 2026-12-17).** Every constant/reserved field is constant across the 502 non-empty files: MSHD five zero `u32`s `0x0:502`; MSLK `0x02` `0x0:1,273,335`; MPRL `0x02` `-1:178,588`; MPRL `0x06` `0x8000:178,588`; MSUR `0x03` `0x0:518,092`; MPRR leaf `0x06` `0x0:3,247,873`. Inter-chunk coverage: `file=177,290,071` = `chunkCovered=177,290,071`, `uncovered=0`, no chunk-size-vs-record-sum mismatches. MSVI/MSLK windows are back-to-back `517,783/517,783`; MSVT is first-use order `309/309`. [Slack receipt](../../specs/324-pm4-slack-window-audit/evidence/slack-field-audit-2026-12-17.md) · [Coverage receipt](../../specs/324-pm4-slack-window-audit/evidence/chunk-coverage-2026-12-17.md) · [Window receipt](../../specs/324-pm4-slack-window-audit/evidence/msur-window-2026-12-17.md)
- **MPRR carries no terrain Z, and its leaf types are classification only (Spec 324, 2026-12-17).** Leaf-type correlations with terrain Z: `0x19` `0.0049` (5,277 leaves), `0x29` `0.0002` (17,820 leaves), `0x20` 0 records; liquid height vs terrain Z `0.0158` (shuffled `0.0001`). MPRL Z − ADT terrain Z `medianAbs=24.7246` yd (reproduces Q20); MSUR placement Z − terrain `15.7929`; MODF placement Z − terrain `49.1558` (255 samples); MPRL Z − placement Z `3.1397`. [MPRR-Z receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md)
- **MPRR steep correlates with the minimap gradient, not with MCNR or the terrain mesh (Spec 324, 2026-12-17).** MPRR steep vs MCNR normal Z `r=-0.0290` (shuffled `-0.0003`, wrong-tile `-0.0042`, 73,400,320 samples); vs ADT terrain mesh `r=-0.0240`; vs minimap gradient `r=0.1771` (shuffled `0.0001`, wrong-tile `0.0159`, 131,334,144 samples). MPRR walkable vs `_tex0` MCAL/MCLY `r=-0.0133` (shuffled `0.0008`, wrong-tile `-0.0100`, 6,340,608 samples). MPRR covered vs `_obj0` object placements `frac=0.0342` (shuffled `0.0473`, wrong-tile `0.0236`, 58,338 samples). MPRR steep `10.0249%` vs WDL steep `11.9008%` (delta `−1.8760 pp`; MPRR higher on 176 tiles, WDL higher on 246; 23,606,293 of 131,596,288 covered cells disagree). [Terrain-signal receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md)
- **The MSHD multi-tile rectangle holds (Spec 324, 2026-12-17).** Shared-rectangle fit `620/657` exact (`0.9437`, MAE `10.10`) vs shuffled `0.7370` and random `0.4977`; the named groups (`31_38..31_42` `b=974`, `30_38` `b=974`, `27_29_49_50` `b=3285`) match; `a`/`c` follow geometry (`C~MsvtSpanX r=0.7298`, `A~MsvtSpanY r=0.7242`). [MSHD receipt](../../specs/324-pm4-slack-window-audit/evidence/mshd-rectangle-2026-12-17.md)
- **Corpus-reading note (2026-12-17).** The development map is Cataclysm split-format: the root `development_X_Y.adt` carries MCVT/MCNR only; MCLY/MCAL live in `_tex0.adt` and MDDF/MODF in `_obj0.adt`. A probe that reads only the root ADT will report the textures and objects as absent.

## M2 placement reconstruction from PM4 terrain

Operator observation (2026-12-06): PM4 terrain shows walkable corridors (leaf type `0x03`) weaving through cells covered by objects (`0x11`, `0x19`, `0x29`). The walkable path therefore constrains where M2 objects were placed as walls and ceilings, and M2 models can be matched to PM4 data and scaled to their PM4 footprints from those corridors.

A read-only probe on 10 tiles with companion `_obj0` placements measured the consequence. With the MPRR cell-axis convention applied to the footprint projection (cell x along world −Y, cell y along world −X, cell (0,0) at the tile's largest-world corner), the object-covered mask aligns with M2/MODF footprints at micro recall `0.6191` against `0.1035` shuffled-placement and `0.2956` shuffled-label controls; walkable-in-footprint is `0.1942` against `0.2220` shuffled. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md)

**Scope:** this is a placement/scale constraint signal. It does not recover per-object identity; Q16 is unchanged. Footprint precision is `0.2264`, so the footprint is a coarse proxy, and walkable-corridor avoidance is weak. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md)

---

**Status:** current reference, rewritten 2026-12-07 against the current upstream [Titi PM4 reference](https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md) (fetched and diffed this session; [check record](../../specs/279-decode-pm4-format/evidence/titi-upstream-check-2026-12-06.md)); the 2026-12-17 upstream delta is recorded in [`titi-upstream-delta-2026-12-17.md`](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-17.md); updated 2026-12-17 with the Spec 324 slack/window/MPRR findings ([slack](../../specs/324-pm4-slack-window-audit/evidence/slack-field-audit-2026-12-17.md), [coverage](../../specs/324-pm4-slack-window-audit/evidence/chunk-coverage-2026-12-17.md), [MPRR-Z](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md), [window](../../specs/324-pm4-slack-window-audit/evidence/msur-window-2026-12-17.md), [MSHD](../../specs/324-pm4-slack-window-audit/evidence/mshd-rectangle-2026-12-17.md), [terrain-signal](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md)). Baseline articles: [PM4](https://wowdev.wiki/PM4) · [PD4](https://wowdev.wiki/PD4). For Mermaid diagrams of chunk relationships, build-out, cross-tile topology, and query flow — plus consolidated flag tables — see [`pm4-data-relationships.md`](pm4-data-relationships.md).

**Sources and citation convention:** `[Titi Verified]` means a claim carrying the Verified label in the current upstream Titi PM4 reference. `[Receipt: …]` means a local §9.2 receipt under `wow-viewer/specs/`. Corpus measurements (`616` PM4 files, `502` structured, `309` with geometry; `2` PD4 v48 files) are cited to [Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) and the [anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md). Claims without either citation are labelled Working or moved to Open questions.

**Confidence:** **Verified** = Titi Verified label or corpus-wide measurement with a control; **Working** = supported interpretation, not proven; **Open** = observed, unexplained.

---

## 1. Scope

PM4 and PD4 are **server-side navigation data** produced by Blizzard's toolchain. They never shipped to players and are not read by the game client. They contain no renderable geometry: they describe walkable surfaces, their connections, terrain classification, and ground contacts.

| | PM4 | PD4 |
|---|---|---|
| unit | one ADT tile | one WMO |
| `MVER` | `12304` (`0x3010`) | `48` (`0x0030`) |
| coordinates | distance-from-origin, tile-independent | object-local, centred near origin |
| chunks | `MVER MPRL MPRR MDBH [MDBI MDBF MDBF MDBF]* MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR MDOS MDSF` | `MVER MCRC MSPV MSPI MSCN MSLK MSVI MSVT MSUR` |

`MVER` is a **format version**, not a build stamp: PD4 carries `48`, which is not a WoW build number. The PM4 high byte `0x30` is undecoded.

PD4 differs structurally from PM4: `MSLK` is **24 bytes/entry** (vs 20), `MSVT` is object-local with `(y, x, z)` swap and no `MapOrigin` subtraction, `MSHD` is absent, and `MCRC` is present (`0` in the v48 sample).

---

## 2. Coordinates

`MapOrigin = 17066.66666` (32 × 533.33333).

| stream | stored frame | renderer transform |
|---|---|---|
| `MSVT`, `MSPV`, `MSCN` | `(MO - worldX, MO - worldY, worldZ)` | `renderer = (MO - raw.X, MO - raw.Y, raw.Z)` |
| `MPRL` | `(MO - worldY, worldZ, MO - worldX)` | `renderer = (MO - p.Z, MO - p.X, p.Y)` |
| PD4 `MSVT` | object-local `(y, x, z)` | render around origin; do **not** subtract `MapOrigin` |

`MPRR` cell coordinates are tile-relative:

```text
cellX = (MPRL.X - firstTileIndex * 533.33333) / 1.0416667
cellY = (MPRL.Z - secondTileIndex * 533.33333) / 1.0416667
```

Verified on tile `14_50`: `X=7759.9 → cell 281.5`, `Z=27093.2 → cell 409.5`, matching the owning leaf's rectangle `(281,409)`. MPRL points fall within 3 cells of their leaf for **98.37%** of records and within 8 cells for **100%**. [Receipt: Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)

Apply `/36.0` to Z only when the source is in internal inches; this corpus is in yards.

---

## 3. Chunk field reference

### 3.1 `MSUR` — walkable surfaces (32 bytes)

| offset | type | meaning |
|---|---|---|
| `0x00` | u8 | **class flags**: `0x10` WMO surface, `0x02` outdoor, `0x04` floor under WMO liquid, `0x01` Working. Classes `16..21` are WMO surfaces; class `3` is M2 doodads (100% `_0x1C == 0`). [Titi Verified] |
| `0x01` | u8 | vertex count, **3–24** |
| `0x02` | u8 | count of this surface's `MSLK` entries |
| `0x03` | u8 | padding, always `0` |
| `0x04` | f32[3] | unit plane normal |
| `0x10` | f32 | signed plane distance `-dot(normal, v0)` in raw `MSVT` space (99.998% exact) |
| `0x14` | u32 | first index into `MSVI`, window length `0x01` |
| `0x18` | u32 | first index into `MSLK`, window length `0x02` |
| `0x1C` | f32 | **the WMO's MODF `position[1]` (height)** for WMO floors; `0.0f` for M2s. On `0x04` WMO liquid floors it is the **liquid surface height** (MODF height + MLIQ height). [Titi Verified: 1057/1061 bit-exact against the MODF rows of the tile and its neighbours, the other 4 are bit 0x04] |

A surface is a polygon fan over `MSVI[0x14 .. +0x01)` → `MSVT`. Faces = Σ(count − 2). Steepness is an **MPRR leaf** classification (53°, normal Z `< 0.6018`); it is not an `MSUR` class. [Titi Verified]

**WMO liquid-floor height arithmetic (Titi's research and inline renderer output, shared by the operator on 2026-12-05).** On floors with bit `0x04`, `MSUR._0x1C` stores the liquid surface height, verified against the client's WMO liquid data (MLIQ) to the last digit:

| Floor | Liquid in WMO | Sum | Value stored in floors |
|---|---|---|---|
| Stormwind canals (class 21, `14_37`–`16_37`) | canal water at `−6.483` | `101.957 − 6.483` | `95.474` |
| Moonwell (class 21, `14_37`) | 5×5-tile water group (21 yd) at `−7.636` | `101.957 − 7.636` | `94.321` |
| Class 20, five times | Undead Ziggurat slime pool at `+4.709` | each ziggurat's height `+ 4.709` | all five values |

Titi's renderer shows these floors with its `Unplaced WMOs` toggle and marks class `0x14`/`0x15` violet to indicate that the ADT places no WMO there. The `0x04` bit identifies a liquid floor.

**`MSUR._0x00` class-bit semantics.** Class bits use the same bit set as MPRR leaf types. [Titi Verified]

| Bit | Meaning | Evidence |
|---|---|---|
| `0x10` | WMO surface | Every class `16..21` key matches a `MODF` row. Class `3` is key `0` (M2 doodads, including whole-tile doodad navmeshes such as `42_49`'s Tauren camp). |
| `0x02` | Outdoor | 99–100% verified by placing surfaces into WMO groups: class `18`/`19` lie in exterior groups (`MOGP` flag `0x8`); class `16`/`17` lie in interior groups (`0x2000`) 90–100%. |
| `0x04` | Floor under WMO liquid (bottom of a WMO's water/slime where an agent swims) | See the triangle rule below. `_0x1C` is the liquid surface height, not the `MODF` height. |
| `0x01` | Working; tracks WMO group flag `0x8000` | 96% (class `17`) and 83% (class `19`) with the bit, against 21% and 0% without it. Terrain cells and M2 surfaces always carry it. Meaning unknown. [Titi Working] |

**`0x04` floor rule (Working; exact depth limit open).** An up-facing triangle of a WMO group, under that group's own liquid, can become a `0x04` floor when its deepest vertex is roughly 1.5 yd or more under the surface; it is then kept even when steep. Otherwise it stays an ordinary floor and the walkable bit applies. Only the liquid's own group qualifies. Stormwind (moonwell and canals): 705 `0x04` triangles at 1.61–9.72 yd; ziggurat steep triangles at 1.87–3.59 yd. WMOs whose liquid is nowhere deeper than about 1 yd get no such floors (`ND_WinterLauren_BigWall` 1.03 yd, `ND_NerubianEntrance01` 1.00 and 0.59, `NightElfSmallHouse` 0.44). Links into water are ordinary (`0x01`, `0x02`, `0x0A` climbing out, target 2.9 yd higher on average). Stormwind has no `MODF` row in this corpus; `Stormwind.wmo`'s placement puts its vertices exactly on the floors (13,118 of 15,295 polygons on `15_37`). [Titi Working]

`_0x1C` is an IEEE-754 float. It matches `MODF`/`MDDF` `Position.Z` bit-exactly (93.58% on the paired corpus, 2.10% rotated control; 84.8% across the tile + 8 neighbours in the anomaly sweep). [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md) Equal-Z objects collide on this field, so viewer object identity uses composite `(TileX, TileY, ComponentId)`.

**Measured — class is an addressed-topology category (Q03).** The finer `MSUR._0x00` classes (beyond `0x03` and `0x10`–`0x15`) predict the class of the surfaces their `MSLK` window addresses, not a placement category. Same-class link rates are `0.8442–0.9953` per class against shuffled-label `0.2687–0.3117` (Δ `0.5325–0.7264`); the global same-class rate is `1,259,724/1,272,221 = 0.9902` against `0.2717` shuffled (Δ `0.7185`) and `0.5649` wrong-target (Δ `0.4253`). The placement rival is not supported as a fine partition: the one-point MODF-keyed rate is `7,433/518,092 = 0.0143` (per class `0.0017–0.0667`), and the placement-kind share is mixed (`0x10` MODF-majority; `0x12`/`0x13` MDDF-majority). Class 20/21 are topology-associated (`0x14`: same-class `260/308 = 0.8442` vs shuffled `0.3117`; `0x15`: `559/617 = 0.9060` vs `0.2771`) with almost no MODF coverage (`7/105` and `0/243`). The corpus has no `.wmo` files, so the `0x01`↔`MOGP 0x8000` group-flag join is undecided. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2x-msur-finer-classes-2026-12-07.md)

**Measured — stretched `_0x1c == 0` vertical extent (Q18).** On `100,920` stretched `_0x1C == 0` surfaces (`352,219` vertices), neither the companion-ADT ground height nor the MH2O water surface explains the vertex Z. Ground (MCVT, bilinear 9×9 outer grid): median absolute residual `42.10` yd, `105/111,229` within 0.1 yd (`0.0009`). Water (MH2O, nearest-cell): median `18.82` yd, `120/21,684` within 0.1 yd (`0.0055`). The water surface is marginally better (`18.82 < 42.10`) but both are far above the 0.1-yd tolerance; the vertical extent comes from another source. Shuffled-vertex controls separate (ground `42.10 → 107.28`, water `18.82 → 101.24`). [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2v-stretched-surface-vertical-extent-2026-12-07.md)

**Measured — `MSUR` floor vertices as a terrain-height source (Q20).** Class-`0x03` floor vertices are a **worse** terrain-height source than `MPRL`. MSUR floor vertices vs MCVT: coverage `108,785/366,632 = 0.2967`, `129` within 0.1 yd (`0.0012`), median `53.31` yd. MPRL contacts vs MCVT: coverage `69,652/178,588 = 0.3900`, `1,450` within 0.1 yd (`0.0208`), median `24.72` yd. `MPRR` is structurally not applicable (no terrain Z). Neither source is usable at the 0.1-yd tolerance. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2w-msur-terrain-height-source-2026-12-07.md)

**Measured — MSUR window layout and placement-Z residuals (Spec 324, 2026-12-17).** Across the 309 object files, the MSUR → MSVI / MSLK windows are contiguous and back-to-back: `517,783/517,783` MSVI pairs and `517,783/517,783` MSLK pairs satisfy `first[n] + count[n] == first[n+1]`; MSVT is in first-use order on `309/309` files; 0 gaps or overlaps. Placement Z vs companion-ADT terrain Z: MSUR `0x1C` `medianAbs=15.7929` yd (`46/18,895` within 0.1 yd); MODF `position[1]` `medianAbs=49.1558` yd (`5/255` within 0.1 yd; shuffled `49.1558`, wrong-tile `48.6442`); MPRL Z − placement Z `medianAbs=3.1397` yd (`940/18,895` within 0.1 yd). [Window receipt](../../specs/324-pm4-slack-window-audit/evidence/msur-window-2026-12-17.md) · [MPRR-Z receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md)

### 3.2 `MSLK` — surface adjacency (20 bytes PM4 / 24 bytes PD4)

**Portals.** The red quads are **MSLK portals** (`MSPV`/`MSPI` geometry), marking crossings between neighbouring floor polygons. A portal sits on the shared part of an edge between two polygons, rising `2.0` yd from the floor (about character height). Portals exist where two polygons share a full edge at the same height (`MSLK` flag `1`, about `53%` of links); flag `2` marks a partly shared edge where the quad marks the usable span; flag `+8` marks a step up (target about `1` yd higher); flag `4` marks a non-collinear target edge; bit `0x10` means only between WMO surfaces (meaning unknown). Stairs are full of portals because each tread is its own polygon and its edges rarely line up with the floor. [Titi Verified for flags 1/2/+8; Working for bit `0x10`]

| offset | type | meaning |
|---|---|---|
| `0x00` | u8 | connection-role flags (below) |
| `0x01` | u8 | zero-based source-polygon edge ordinal |
| `0x02` | u16 | `0` |
| `0x04` | u32 | **dense connection id**; `MSCN[len(MSUR) + id]` is its portal point |
| `0x08` | i24 | first `MSPI` index; `-1` = no portal |
| `0x0B` | u8 | `MSPI` count (usually 4) |
| `0x0C` | u32 | target tile `0xFFFF0000 | (tileY << 8) | tileX` |
| `0x10` | u16 | target `MSUR` index in that tile |
| `0x12` | u16 | `0x8000` |

Each `MSUR` owns the contiguous run `MSLK[0x18 .. +0x02)`. `RefIndex` names a neighbouring surface. Same-tile reciprocity is 98.76%; cross-tile reciprocity is 91.0% (`14,356 / 15,773`). `1,114` cross-tile links target a tile with no PM4 on disk. [Receipt: Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)

The upper half of `0x0C` is `0xFFFF` in `1,273,335 / 1,273,335` records: `1,272,221 / 1,272,221` present-target and `1,114 / 1,114` absent-target, with zero rate spread and zero chi-square in the 3x2 contingency. Shuffled-address and wrong-target controls both have delta `0.0000`, so the upper half is a constant marker, not a bit field varying by target presence. The out-of-range group is empty on this corpus. [Receipt: Spec 279 phase 2Y](../../specs/279-decode-pm4-format/evidence/phase-2y-mslk-upper-half-2026-12-07.md)

Connection flags (Titi 2026-12-17 table: horizontal offset median / 99th pct, height step): bit `0` (`0x01`) = fully shared edge, no portal (0 / 0, 0); bit `1` (`0x02`) = partly shared collinear, 2-yard portal quad (0.001 / 0.09 yd, −1.9 to +0.5 yd); `+0x08` (`0x0A`, `0x0C`) = target higher by >0.5 yd (up to 1.9); bit `2` (`0x04`) = non-collinear, gap 0.3–1.3 yd (0.29 / 1.33 yd); bit `4` (`0x10`) = only between WMO surfaces, never across tiles (open). [Titi Verified for bits 0/1/2/3; Working for bit 4] Spec 304 verified `672,246 / 672,246` flag-1 edge ordinals. [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

`47.03%` of links carry an `MSPI`/`MSPV` portal window — vertical quads (0% Z-dominant). The rest are open passages.

**Measured — flag-bit geometry (Q07).** The four-way geometry probe over `1,273,335` `MSLK` records (only the 10 documented flag values occur: `0x01, 0x02, 0x04, 0x0A, 0x0C, 0x11, 0x12, 0x14, 0x1A, 0x1C`) resolves the geometry rivals:

| Flag | Measured | Disposition |
|---|---|---|
| `0x01` fully shared edge | `669,956/669,956 = 1.0000` on-target and collinear, mean separation `0.0000`, mean dZ `0.0000`; bit `0x01` set `673,910/673,910 = 1.0000` | supported |
| `0x02` partly shared collinear | `244,470/450,670 = 0.5425` collinear, mean separation `1.5038`, mean dZ `−0.1595` | directionally supported (54.25% vs `0.0027` for `0x04` and `0.4111` for the non-flag-1 base; not uniform) |
| `0x04` non-collinear | `145/54,696 = 0.0027` collinear, mean separation `1.5974`, mean dZ `−0.4242`; bit `0x04` set `145/78,672 = 0.0018` collinear | supported |
| bit `0x08` higher target | `84,860/88,465 = 0.9592` target higher, mean dZ `+1.0808`; exact `0x0A` `97.57%` higher (`+1.0992`), `0x0C` `91.33%` (`+1.0270`), `0x1A` `97.85%` (`+1.1852`), `0x1C` `97.87%` (`+1.0064`) | supported |
| bit `0x10` | `4,681/9,458 = 0.4949` on-target, `5,280/9,458 = 0.5583` collinear; clear `0.6568`/`0.7243`; population is a mix of `0x11`/`0x12`/`0x14`/`0x1A`/`0x1C` | mixed; locality not tested |

Positive control `673,910/673,910 = 1.0000`; shuffled-label separation `0.3445` (the corpus base rate of "both endpoints on target" is `834,034/1,272,221 = 0.6556`); wrong-target `523/1,272,219 = 0.0004`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md)

### 3.3 `MSPI` / `MSPV` — portal geometry

`MSPI` is a u32 index list into `MSPV` (2,418,205 fits, 0 misses). Portal quads are vertical, 98.05% four-index, 99.6% coplanar.

**Measured — path kinds (Q09).** Portal quads are **vertical wall quads**: 4-index `587,134/587,229 = 0.9998`, 5-index `629/629 = 1.0000`, 6-index `11,024/11,024 = 1.0000` have a horizontal dominant normal (mean `|normal.Z|` `0.0001/0.0002/0.0002`); planarity within 0.1 yd is `0.9998/1.0000/1.0000`. Portal-centre reconstruction reproduces the phase-0 rate exactly: `447,759/824,318 = 0.5432` (complement `0.4568`; per-link view `524,599/598,882 = 0.8760`). Strict bottom-on-source/top-on-target contact is `0.0001` for 4-index (`31/586,696`), `0.0000` for 5-index, `0.0006` for 6-index; shuffled `1/598,882 = 0.0000` and wrong-target `0/598,311 = 0.0000`. The secondary any-edge context shows the quads do touch both boundaries in about half the cases (4-index `srcAny 0.7184`, `tgtAny 0.6925`, `bridged 0.4961`). The drops/jumps/portals/traversability roles remain unlabeled. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md)

### 3.4 `MSCN` — path-graph points

`MSCN.Count == len(MSUR) + distinct(MSLK._0x04)` — verified on **309/309** files.

- `MSCN[i]` for `i < len(MSUR)` is polygon `i`'s point: 68% are exact area centroids within `0.02` yd; the rest have small near-constant xy offsets (cause open). Local probe: 96.15% within `1.0` yd of a vertex-average centroid. [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)
- `MSCN[len(MSUR) + connectionId]` is the connection's portal point (portal quad xy centre within `0.001` yd in Titi's reference; local reconstruction reached 54.32% within `0.01` yd). [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)
- Points are in the `MSVT` frame and are not normals. [Titi Verified]
- Consecutive entries are spatially ordered (median step 4.417 vs 161.247 random), reflecting polygon + connection-id emission order. [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

### 3.5 `MPRR` — terrain quadtree (16-byte nodes)

| offset | type | inner node | leaf |
|---|---|---|---|
| `0x00` | u16 | child 0 (low) | first `MPRL` index |
| `0x02` | u16 | child 0 (high) | low byte = `MPRL` count; high byte = **type flags** (nonzero → leaf) |
| `0x04` | i16 | child 1 (low) | liquid height in quarter yards; `0xFFFF` on non-liquid |
| `0x06` | u16 | child 1 (high) | `0` |
| `0x08` | u16 | child 2 (low) | first cell x (`0..511`) |
| `0x0A` | u16 | child 2 (high) | first cell y |
| `0x0C` | u16 | child 3 (low) | last cell x |
| `0x0E` | u16 | child 3 (high) | last cell y |

Inner nodes hold four u32 child **node indices** (quadrants `(x,y)`, `(x+1,y)`, `(x+1,y+1)`, `(x,y+1)`), all `< N_blk`. Nodes `0..255` are the tile's ADT chunks, each a `32×32`-cell square. The tree is minimal by type: a leaf is a maximal aligned square of one type. Liquid height and `MPRL` membership never cause a split.

Measured: **4,287,660 nodes** across 502 files — **3,247,873 leaves**, **1,039,787 inner nodes**. Leaf types: `3=1,483,949` walkable, `5=1,016,226` too steep, `17=655,672`, `9=62,688` liquid, `41=20,663`, `25=8,675`. `76,463` liquid leaves carry a height; `3,155,847 / 3,155,847` non-liquid leaves have `0xFFFF`. All leaf rectangles are ordered and inside `0..511`. Leaf ranges cover **178,588 / 178,588** `MPRL` records exactly once (permuted control 63.62%). [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

**Leaf shape (Spec 279 T022, 2026-12-05).** A read-only probe over four development fixtures measured leaves as **variable-size power-of-two squares in `{1,2,4,8,16,32}`**. The 256 roots are the tile's 16×16 array of 32×32 MCNK-sized chunks; subdivision depth `d` maps to leaf side `32/2^d` for `d=0..5`. In all four tiles the leaf rectangles partition the 512×512 grid exactly once (area sum 262,144, zero gaps, zero overlaps, max coverage 1). On `development_14_50`, small leaves (1×1+2×2) have steep-normal fraction 0.1325 vs 0.0023 for large leaves (16×16+32×32), ratio 57.98; a shuffled-label control gives −0.0001. No companion ADT exists for `33_38`/`42_49`, so the steepness correlation is untested there. [Receipt: Spec 279 T022](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md)

Leaf type flags: `0x03` walkable, `0x05` too steep, `0x09` liquid [Titi Verified]; bit `0x10` covered by object, bit `0x20` object-in-liquid, and the combined types `0x11`, `0x19` (liquid under an object floor) and `0x29` (liquid with an object in it) [Titi Working]. Their generation rules are open (§7).

**Per-square (2×2-cell) steepness rule.** Steepness is set per `2×2`-cell square (a quarter of an ADT cell), and a square is too steep when *either* of its two ADT triangles has normal Z `< cos 53° = 0.6018`; otherwise it is walkable. Verified on 14 tiles: `2,795,386 / 2,795,927` of the walkable/too-steep cells; Titi 2026-12-17 reports 99.98% on the corpus. Liquid height equals `4 × MH2O` height for `534,752 / 534,786` cells on 14 tiles. [Titi Verified]

**Object cover bit `0x10` (Titi 2026-12-17, working).** A cell is covered when, for some placed object (M2 or WMO collision triangles): (1) **band** — a triangle crosses the cell's column box, from the ground at the cell centre to 2 yd above it (triangle–box overlap by separating axes); or (2) **inside** — an odd number of the object's triangles lie over the centre above the ground, and the first is up-facing. Per object. ADT holes are always covered (3328/3328). IoU: 32_23 0.975, 20_38 0.974, 60_1 0.930, 46_52 0.796 (the big WMOs there lose 6000 cells: open). **Liquid depth (open):** no single depth fits; 32_23's river best 1.8 yd, still 6.4% wrong on the shores; 31_22 and 23_18 1.6 and 1.45 yd.

**Measured — MPRR carries no terrain Z; leaf types are classification only (Spec 324, 2026-12-17).** Leaf-type correlations with companion-ADT terrain Z: `0x19` `0.0049` (5,277 leaves), `0x29` `0.0002` (17,820 leaves), `0x20` 0 records; liquid height vs terrain Z `0.0158` (shuffled `0.0001`). The leaf types are liquid/object classifications, not height carriers. [MPRR-Z receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md)

**Measured — MPRR steep vs MCNR, terrain mesh, minimap gradient, MCAL/MCLY and object placements (Spec 324, 2026-12-17).** MPRR steep vs MCNR normal Z `r=-0.0290` (shuffled `-0.0003`, wrong-tile `-0.0042`, 73,400,320 samples); vs ADT terrain mesh `r=-0.0240` (shuffled `0.0000`, wrong-tile `0.0015`, 72,828,000 samples); vs minimap gradient `r=0.1771` (shuffled `0.0001`, wrong-tile `0.0159`, 131,334,144 samples). MPRR walkable vs `_tex0` MCAL/MCLY `r=-0.0133` (shuffled `0.0008`, wrong-tile `-0.0100`, 6,340,608 samples). MPRR covered vs `_obj0` object placements `frac=0.0342` (shuffled `0.0473`, wrong-tile `0.0236`, 58,338 samples). MPRR steep `10.0249%` vs WDL steep `11.9008%` (delta `−1.8760 pp`; MPRR higher on 176 tiles, WDL higher on 246; 23,606,293 of 131,596,288 covered cells disagree). [Terrain-signal receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md)

### 3.6 `MPRL` — terrain contacts (24 bytes)

| offset | type | meaning |
|---|---|---|
| `0x00` | u16 | tile id `(fileY << 8) | fileX` (265/265 verified) |
| `0x02` | i16 | `-1` |
| `0x04` | u16 | index of the touched `MSUR` polygon |
| `0x06` | u16 | `0x8000` |
| `0x08` | f32[3] | position in placement frame |
| `0x14` | i16 | edge ordinal of the touched polygon; `-1` = interior point |
| `0x16` | u16 | `0x3FFF` exactly when `0x14 == -1`, else `0` |

`PolygonEdgeIndex` is the ordinal of the polygon edge the point lies on; `−1` marks an interior point and `InteriorMarker == 0x3FFF` is its companion sentinel. The controlled local test gives **88.10%** nearest-edge agreement against **26.16%** shuffled on one 7,120-record denominator, with **2,406 / 2,406** interior markers. Polygons have up to 24 vertices. [Receipt: Spec 279 Phase 2E](../../specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md)

Interior points sit on the ADT surface inside the polygon (60–75% within `0.01` yd). Edge points lie on the polygon edge with a step-on margin of `−0.09..+1.33` yd above ground. [Titi Verified]

**Position (Titi 2026-12-17, verified).** Take the leaf cell whose centre is nearest the polygon's MSCN point. If that centre is inside the polygon it is the contact (interior point). Otherwise drop a perpendicular from it onto the line of the edge it is furthest outside of, **not clamped to the segment**: the edge point (98.1% exact on ten clean tiles). **Height and existence (working).** No contact attaches to a covered leaf (`0x11`). Interior points: at the ground height of the cell centre, present when the polygon lies 0–1 yd under the ground. Edge points: stored at `max(plane, ground)` at the foot (60_1, clean terrain: 283/283), present within a step of the ground (about −1.6 to +1.5 yd). Best existence rule so far: foot on the segment, edge without an MSLK link, within 2.5 cells of the chosen centre, in the step band: Jaccard 0.56. In liquid leaves the contact is on the water surface (the leaf's liquid height, or MH2O). On near-vertical cliffs measure the gap along the ground normal.

`MPRL` height is a local terrain sample: median error `0.202` yd, 80.8% within 1 yd, but only 9.51% cell coverage. [Receipt: Spec 304 Phase 4D](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4d-mprr-adt-terrain-receipt.md)

### 3.7 `MDBH` / `MDBI` / `MDBF` — destructible building payloads

Present essentially on tile `00_00`. `MDBH` holds a building count (10); each `MDBI` holds a building's `MODF` **uniqueId**; `MDBF` holds alternate WMO paths.

**Measured — raw payloads (Q13).** `MDBI` words are `MODF` uniqueIds: `10/10 = 1.0000` on both same-tile and 3×3 groups, with shuffled-uniqueId and wrong-tile controls both `0/10 = 0.0000` (delta `1.0000`). `MDBF` payloads are WMO path strings: all 16 non-empty payloads are valid WMO path strings, 8 resolve exactly to MODF-referenced paths and 8 are destruction-state variants (`*_damaged`, `*_destroyed`, `WG_Gate01C`); 14 of 30 MDBF payloads are zero-length. `MDOS.word0 → MDBI` is `24/24 = 1.0000` on the non-empty denominator (25 raw records, 1 zero-word excluded). [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md)

### 3.8 `MSHD` (32 bytes)

- `0x00` (`a`), `0x08` (`c`): clamped at `534` (`ceil(533.333)`) in 502/502 files. Titi 2026-12-17: `a` and `c` follow the object geometry's extent (r = 0.72, about +28 yd margin) and behave like the overlap of a multi-tile rectangle with the tile; `b` is constant over a group of neighbouring tiles (e.g. `b=974` on 27_38…31_42, `b=3262` on 35_42…47_51). No count, span, height or liquid extent explains them. [Receipt: Spec 304 Phase 3](../../specs/279-decode-pm4-format/evidence/phase-3-mshd-2026-10-20.md)
- `0x04`: `1` marks a tile with no surfaces (140 of 193 empty tiles, 0 of 309 with geometry). [Receipt: Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)
- `0x0C..0x1C`: zero in 502/502 files. [Receipt: Spec 304 Phase 3](../../specs/279-decode-pm4-format/evidence/phase-3-mshd-2026-10-20.md)

**Measured — the multi-tile rectangle holds (Spec 324, 2026-12-17).** Shared-rectangle fit `620/657` exact (`0.9437`, MAE `10.10`) vs shuffled `0.7370` and random `0.4977`; the named groups (`31_38..31_42` `b=974`, `30_38` `b=974`, `27_29_49_50` `b=3285`) match on `a`/`b`/`c`; `a`/`c` follow geometry (`C~MsvtSpanX r=0.7298`, `A~MsvtSpanY r=0.7242`). The `b=1` no-geometry arm is 140 tiles. [MSHD receipt](../../specs/324-pm4-slack-window-audit/evidence/mshd-rectangle-2026-12-17.md)

The meaning of `0x00`, `0x04` and `0x08` is open; see §7. The shared-rectangle fit is the current best explanation for `a`/`c` and the group-constant `b`.

### 3.9 `MDOS` / `MDSF` — destructible state association

`MDOS` is `(u32 MODF uniqueId, u32 state)`; `MDSF` maps `MSUR` index → `MDOS` index (2,684 fits, 0 misses).

`MDOS.word0` is a `MODF` **uniqueId**: all 24 non-empty entries match an `MDBI` value, 0 are `< MDBH.count`. [Receipt: Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)

**Measured — association rules (Q14).** `MDSF.word0` is in range and addresses a destructible `MSUR` (class `0x10..0x15`) in `2,684/2,684 = 1.0000` cases; `MDSF.word1` is in range and addresses an `MDOS` record whose word0 is a placement uniqueId in `2,684/2,684 = 1.0000` cases. The wrong-target control (`0/2,684 = 0.0000`, delta `1.0000`) and the random-state control (`676/2,684 = 0.2519`, delta `0.7481`) separate; the legacy invalid-index reading is `1/526 = 0.0019`. Three of four wrong-domain controls do not separate: shuffled-label controls stay at `1.0000` (delta `0.0000`), random MSUR index `2,678/2,684 = 0.9978` (delta `0.0022`), random MDOS index `2,575/2,684 = 0.9594` (delta `0.0406`), because the populated tile's MSUR population is overwhelmingly destructible and nearly every `MDOS.word0` is a valid placement uniqueId. The positive rates are necessary but not sufficient to prove word1 is specifically an MDOS index. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-3a-mdos-mdsf-association-2026-12-07.md)

---

## 4. Generation

The 2026-12-07 upstream adds a **two-stage generation reconstruction** (`How the generator was built`, L313–355). This is a generation-pipeline hypothesis, not a PM4 field decode; it does not change any Q-row status. [Receipt](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-07.md)

**Two-stage recipe (Titi, external claim).** One directed merge (convex, ≤10 corners, receivers in list order, straight corners dropped, refuse a corner bending inward >0.2 mm, plane tolerance 1/6 yd) and one cut (subtract what lies 0.1–2 yd under a cutter polygon's least-squares plane; other objects' cutters lowest first; cuts under 0.005 yd² skipped).

- **Stage 1 — per model, in model coordinates, WMOs only.** Merge kept walkable triangles per group, cut under the WMO's own merged floors, merge the pieces. Shared by every placement.
- **Stage 2 — per placement, in float32 world coordinates, every object.** Cut the triangle list under its own merged floors (M2s) and other objects' merged floors, clip to tile, merge. M2 list = walkable triangles ≥1 yd²; WMO list = stage-1 polygons fanned from vertex 0.

**Measured — stage-1 reconstruction (Q: shared stage-1 geometry).** A local read-only probe reconstructed stage-1 rings from real WMO source and compared them to PM4 model-space rings. The uncapped census processes `1,059,943` triangles into `505,990` reconstructed rings (`435,806` non-degenerate after excluding `70,184` degenerate rings). Near-match (±0.05 yd) is `4,288/435,806 = 0.0098` vs unmerged-triangle baseline `1,862/435,806 = 0.0043` and shuffled `0`; exact (±0.001 yd) `2,908/435,806 = 0.0067`; positive-self `435,806/435,806 = 1.0000`. The rate is ~2.3× baseline but far below 0.5, so shared stage-1 geometry is **not established**. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2n-stage1-performance-2026-12-07.md)

**Measured — cut-remainder refinement (92 single-placement models).** On the exact-rule fixture, the phase-2R cut-remainder bucket of `6,917 (24.61%)` splits into `718` genuine cut remainders (`2.55%`) and `6,199` containment artifacts (`22.06%`). The two-way overlap guard fails `4,577` of the 6,917 old cut candidates (`66.2%`) and the boundary-contact guard fails `5,496` (`79.5%`); only `718` (`10.4%`) pass both. Over-merge `2,076 (7.39%)`, under-merge `2,943 (10.47%)`, stage-2 `107 (0.38%)` and unclassified `16,062 (57.15%)` are unchanged; the attributed total stays `12,043 (42.85%)`. The cut-remainder real/shuffled ratio rises from `2.13×` to `5.30×`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2s-stage1-cut-refinement-2026-12-07.md)

**Measured — WMO source coverage.** All `251/251` ring-level models resolve to a WMO source through MPQ virtual paths (`0` loose, `0` missing); the MPQ catalog read `179,318` internal listfile entries, `177,796` known files, `11,340` `.wmo` virtual paths. This client stores WMO chunk tags byte-reversed (`REVM`/`PGOM`/`YPOM`/`IVOM`/`TVOM`) in both loose and MPQ-packed files. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2m-stage1-mpq-coverage-2026-12-07.md)

---

## 5. Flag tables

Consolidated flag tables with the measured values from §3.1, §3.2, §3.5 and §3.9.

### `MSUR._0x00` class bits (same bit set as MPRR leaf types)

| Bit | Meaning | Evidence |
|---|---|---|
| `0x10` | WMO surface | Every class `16..21` key matches a `MODF` row. Class `3` is key `0` (M2 doodads). |
| `0x02` | Outdoor | Class `18`/`19` in exterior groups (`MOGP` flag `0x8`); class `16`/`17` in interior groups (`0x2000`) 90–100%. |
| `0x04` | Floor under WMO liquid | `_0x1C` is the liquid surface height, not the `MODF` height. |
| `0x01` | Working; tracks WMO group flag `0x8000` | 96% (class `17`) and 83% (class `19`) with the bit, against 21% and 0% without it. Meaning unknown. [Titi Working] |

**Measured (Q03):** the class is an addressed-topology category. Same-class link rates `0.8442–0.9953` vs shuffled `0.2687–0.3117` (Δ `0.5325–0.7264`); global `1,259,724/1,272,221 = 0.9902` vs `0.2717` shuffled. Placement not supported (MODF-keyed `7,433/518,092 = 0.0143`). Class 20/21 topology-associated (`0.8442`/`0.9060`). [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2x-msur-finer-classes-2026-12-07.md)

### `MSLK._0x00` connection flags

| Bit | Meaning | Measured (Q07) |
|---|---|---|
| `0x01` | fully shared edge | `669,956/669,956 = 1.0000` on-target and collinear, zero separation |
| `0x02` | partly shared collinear edge | `244,470/450,670 = 0.5425` collinear (vs `0.0027` for `0x04`); not uniform |
| `0x04` | non-collinear target edge | `145/54,696 = 0.0027` collinear |
| `0x08` | higher target | `84,860/88,465 = 0.9592` higher, mean `+1.08` yd |
| `0x10` | local WMO-only (meaning open) | mixed geometry; locality not tested |

Positive control `673,910/673,910 = 1.0000`; shuffled-label separation `0.3445`; wrong-target `523/1,272,219 = 0.0004`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md)

### `MSLK._0x0c` upper half

| Value | Present-target | Absent-target | Out-of-range |
|---|---|---|---|
| `0xFFFF` | `1,272,221/1,272,221 = 1.0000` | `1,114/1,114 = 1.0000` | empty on this corpus |

Contingency spread `0.0000`, chi-square `0.0000`, Cramér's V `0.0000`; shuffled-address and wrong-target controls both delta `0.0000`. A bit field varying by target presence is refuted. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2y-mslk-upper-half-2026-12-07.md)

### `MPRR` leaf type flags

| Value | Meaning |
|---|---|
| `0x03` | walkable |
| `0x05` | too steep |
| `0x09` | liquid |
| `0x10` | covered by object |
| `0x20` | object-in-liquid |
| `0x11`, `0x19`, `0x29` | combined types (liquid under an object floor; liquid with an object in it) |

`0x03`/`0x05`/`0x09` [Titi Verified]; `0x10`/`0x20` and the combined types [Titi Working]. Generation rules open (§7).

### `MDOS` state word

`MDOS.word1` is the state (0 intact, 1 damaged, 2 destroyed, 3 rebuilding) per reference §5.6. Measured (Q14): `MDSF.word1` is in range and addresses an `MDOS` record whose word0 is a placement uniqueId in `2,684/2,684 = 1.0000` cases; `681/2,684 = 0.2537` of `MDSF.word1` values are `<= 3`. [Receipt](../../specs/279-decode-pm4-format/evidence/phase-3a-mdos-mdsf-association-2026-12-07.md)

---

## 6. Corpus scale

### Corpus census

| Measure | Count |
|---|---|
| PM4 files enumerated | `616` |
| structured (non-zero-byte) | `502` |
| with geometry (`MSUR`) | `309` |
| zero-byte | `114` |
| `MSHD.b=1` stubs | `140` |
| PD4 v48 files | `2` |
| `MSUR` surfaces | `518,092` |
| `MSLK` records | `1,273,335` |
| resolved `MSLK` targets | `1,272,221` |
| unresolved (absent target) | `1,114` |
| `MPRR` nodes | `4,287,660` (3,247,873 leaves, 1,039,787 inner) |
| `MPRL` contacts | `178,588` |
| distinct stage-1 models (MPQ-resolved) | `251/251` |

### Corpus anomalies (2026-12-05 sweep)

- **No skipped data.** All 502 structured files contain exactly the 16 known chunks; 0 unknown signatures, 0 parse diagnostics. 114 files are zero-byte; 140 are `MSHD.b=1` stubs.
- **Cross-tile links.** 15,773 links target another tile; 1,114 (7.1%) target a tile with no PM4 on disk (top: `29_47` 158, `35_40` 115, `55_23` 82). 0 out-of-range target indices; 91.0% reciprocal.
- **Placement-Z drift.** 230,280 / 271,603 (84.8%) non-zero `MSUR._0x1C` values match a placement Z in the tile or its 8 neighbours within `0.001` yd. The 41,323 unmatched (15.2%) are consistent with companion ADTs being newer than the PM4 bake.
- **Liquid mismatch.** 92,000 liquid leaves across 109 tiles; 79 tiles have companion `MH2O`, 30 have none — water removed since the bake.

All four rows: [Receipt: Spec 304 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md)

**Slack-space audit (Spec 324, 2026-12-17).** Every constant/reserved field is constant across the 502 non-empty files (MSHD five zero `u32`s `0x0:502`; MSLK `0x02` `0x0:1,273,335`; MPRL `0x02` `-1:178,588`; MPRL `0x06` `0x8000:178,588`; MSUR `0x03` `0x0:518,092`; MPRR leaf `0x06` `0x0:3,247,873`). Inter-chunk coverage: `file=177,290,071` = `chunkCovered=177,290,071`, `uncovered=0`, no chunk-size-vs-record-sum mismatches. [Slack receipt](../../specs/324-pm4-slack-window-audit/evidence/slack-field-audit-2026-12-17.md) · [Coverage receipt](../../specs/324-pm4-slack-window-audit/evidence/chunk-coverage-2026-12-17.md)

**Split-ADT corpus note (2026-12-17).** The development map is Cataclysm split-format: the root `development_X_Y.adt` carries MCVT/MCNR only; MCLY/MCAL live in `_tex0.adt` and MDDF/MODF in `_obj0.adt`. A probe that reads only the root ADT will report the textures and objects as absent.

### WL\* weld graph cross-reference

`WLW`/`WLM`/`WLL` are a separate liquid format (see [`wl-draft.md`](wl-draft.md)), but their weld table matters for PM4 terrain/liquid reconstruction:

- `Data[0..63]` is **16 × { int32 neighborBlockIndex, uint32 subIndex }**. Across 3,949 blocks and 29,598 non-`-1` links: 0 out-of-range neighbors, 0 out-of-range subIndices (`0..3`), `Data[64..79] == 0` in every block.
- **100%** of links connect blocks sharing a boundary vertex (shuffled control 5.77%). Slots `12..15` are axial `S/E/N/W` edge links (99.89–100%); slots `0..11` are corner links including diagonal neighbours.
- Raw `WL*` vertex Z matches companion `MH2O` Z (`< 0.01` yd). [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

### Terrain recovery and the minimap shadow (2026-12-08)

**MPRR is complete on the whole corpus.** All 616 files: 114 empty stubs (`blocks = 0`); all 502
with data partition the 512×512 grid exactly (0 gaps, 0 overlaps, square power-of-two leaves). Depth
varies: 288 reach 1×1 (depth 5), 127 depth 4, 11 depth 3, 76 flat depth 0. The leaf's `+0x06`/`+0x07`
word is constant zero across 4,287,660 blocks. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-subdivision-depth-full-corpus-2026-12-08.md)

**MPRR leaf `+0x00`/`+0x02` is a validated in-bounds MPRL window.** 133,482 non-empty windows, 0
out-of-bounds, lengths 1–22; 3,114,391 count-0 windows are valid empty windows. `MPRL +0x16 ==
0x3FFF` is the interior sentinel on 48,887/178,588 records. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-index-sentinel-probe-2026-12-08.md)

**No unexplained hidden bit band.** Every rare-but-non-zero bit in MPRR/MPRL/MSLK maps to a known
field's value range. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/pm4-rare-bit-probe-2026-12-08.md)

**The MPRR liquid-leaf height is already grounded in Z.** The quarter-yard value at `+0x04` matches
the ADT's `MH2O` liquid surface within 0.25 yd on `53,359/54,065` comparisons (`98.7%`), median miss
`0.049` yd. `WL*` is not needed to ground it; the remaining use is the 26 tiles that have MPRR liquid
leaves but no `MH2O`. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-liquid-height-2026-12-08.md)

**The minimap alone does not predict height.** A deterministic least-squares model on minimap
luminance, gradient, local variance and RGB reaches `r = 0.2017` and a mean error of `104.75` yd
against a mean-height baseline of `105.73` yd — a `0.97` yd improvement, i.e. nothing. The minimap
encodes slope shading and object colour, not absolute elevation. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/minimap-height-predictor-2026-12-08.md)

**Ghost tiles are rebuilt from their neighbours' shared edges.** The four neighbours' edge heights
are copied exactly onto the tile boundary and the interior is a weighted blend of the available
edges, so the tile is seamless. Fallbacks: the tile's own `MH2O` liquid surface (terrain within
~2.7 yd of liquid), then a `WL*` body, then the portal IDW. 44 of 59 ghost tiles rebuild.

### Donor-map restoration: what the minimap and WDL actually tell us (2026-12-08)

**Multi-era minimap matching.** At a 0.90 similarity gate, 1,747 development tiles match a 3.0.1
Northrend tile and 1,878 match a 3.3.5 Kalimdor tile; 1,894 of the 2,252 development minimaps get a
donor, preferring 3.0.1. Ledger `output/multi_era_donor_matches.json`. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/donor-match-wdl-gate-2026-12-08.md)

**The WDL gate rejects every cross-map match.** Comparing the development tile's WDL to the matched
donor tile's WDL rejects **all 1,184** evaluable 3.0.1 matches: `0/1184` within 2 yd, median
`max|dZ| = 652` shorts (`81.5` yd). Minimap similarity is texture and colour, not terrain identity.
[Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/donor-match-wdl-gate-2026-12-08.md)

**Copy/paste re-aligns onto the optimal square tile grid; it does not rescale.** The Strand of the
Ancients block is `52_21`..`56_25` on the development map and `29_26`..`34_31` on the donor map: the
terrain is the same size, but the editor re-cut it onto a new tile grid with a **sub-tile offset**,
so the cells line up with neither map's ADT boundaries. A tile-to-tile compare can therefore never
match. The translation must be derived from **object anchors** — PM4 object hulls on the development
map against real object placements on the donor map. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/donor-match-wdl-gate-2026-12-08.md)

**A translation-only terrain-cell search finds only trivial matches.** Sliding a 17×17 development
window over the donor WDL field gives 46 exact matches in 100 sampled tiles, but most are
flat-on-flat regions, not a location. Scale is not the missing parameter (the paste is 1:1); the
missing parameter is the object-anchored sub-tile offset.

**Museum ADT housekeeping.** 22 of the 2,364 Museum ADTs failed a strict chunk walk; every one was
**trailing zero padding** after the last real chunk (`16` bytes on 19 files, `324` on 3, all zero).
Trimming them makes the folder `2364/2364` valid. Tiles with MPRR liquid leaves but no `MH2O` get an
`MH2O` chunk from the grounded liquid height (`24/26` filled). [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/museum-invalid-adts-and-multi-era-matching-2026-12-08.md)

**Cross-tile links recover absent tiles.** 1,114 of 15,773 cross-tile `MSLK` links point to 59 tiles
with no PM4 file. Each link's `MspiFirstIndex`/`MspiIndexCount` window selects `MSPI` indices into
`MSPV`; those vertices are the portal wall in the source tile. 44 of the 59 absent tiles have
recoverable portal geometry (571 polygons); 15 are anchor-only links. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-reconstruction-2026-12-08.md)

**The portal polygons are vertical walls, so their minimum Z is the ground contact.** Against the
WDL for the same tile: per-sample mean within 5 yd on 7/44, `r >= 0.5` on 11/44, but the tile-level
`|portalMin - wdlMin| <= 5 yd` on **13/44 (30%)**. On `35_40` the portal Z runs `34..423` while the
WDL runs `34..51` — the wall bottom is the ground, the top is the wall. On the other 31 tiles the
portal minimum is far from the WDL (up to 258 yd), so the portal points alone cannot decide the tile
Z. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-wdl-2026-12-08.md)

**MPRR steep correlates with the minimap's baked terrain shadow.** On 207 tiles,
`corr(steep, luminance) = -0.1104` mean against `+0.0001` shuffled and `-0.0125` wrong-tile; mean
luminance on steep cells `0.3997` vs `0.4924` non-steep (19% darker); `143/207` tiles darker;
`corr(steep, luminance gradient) = +0.2056`. Real but weak: a prior, not a reconstruction.
[Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/mprr-steep-shadow-correlation-2026-12-08.md)

**The WDL+MPRL fallback does not reproduce a real ADT.** Tile `0_0` is a Rosetta stone (its ADT
shipped in every client through ~2011). The real tile is `0..15.2` yd; the WDL tile is `-12..106`
yd; correlation is `0.0000` under every axis flip and transpose, and no WDL tile in the file
correlates above `|r| = 0.0003`. The MPRL points land in-bounds after the frame fix but still do not
correlate (`r = -0.0054`, `meanAbs = 12.975`). The fallback is not a usable terrain base.
[Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/museum-pm4-terrain-merge-2026-12-08.md)

**Merging PM4 terrain into a map must be per chunk and against the base.** The Museum's 2,364 ADTs
all carry complete terrain (605,184/605,184 chunks) and 4,075 MDDF + 3,405 MODF on 1,700 tiles; the
616 PM4 tiles carry zero objects. A whole-ADT overlay replaces real terrain for no gain. The correct
merge keeps every base-owned field (MTEX, MMDX/MMID, MWMO/MWID, MDDF/MODF, MCLY/MCAL, MCSH, MH2O,
holes, area ids) and replaces only MCVT/MCNR, with the MPRR relief bounded to ±1.5 yd. Result:
MTEX/MDDF/MODF/MCLY preserved 616/616, `|dZ|` mean 0.61 / max 1.50 yd, 1,704/1,748 Museum-only tiles
byte-identical. [Receipt](../../specs/306-pm4-mprr-signal-completeness/evidence/museum-pm4-terrain-merge-2026-12-08.md)

---

## 7. Open questions

Each row states the measured status and the receipt that covers it. Rows with no probe finding are marked "no probe finding recorded".

Titi's 2026-12-17 *What is left* list is the current frontier: (1) MSHD a/b/c; (2) MSUR class bit 0x01 and MPRR types 0x20/0x29/0x19; (3) MSLK link existence, flag 4's partner choice, bit 0x10; (4) MPRL edge-point existence (Jaccard 0.56); (5) MSCN 4+ corner z and outliers; (6) object cover on 46_52's big WMOs (IoU 0.80); (7) swim depth for 0x09 and the 1.45–1.61 yd limit for bit 0x04 floors; (8) WMO floor near-miss corner shifts and several-cutter lines; (9) M2 floor cutter order and float32 crossings; (10) MSUR order (prefix and WMO head); (11) why the bake's M2 scales differ from `_obj0`'s and why some objects were not baked. Titi's *Ruled out: do not retry* register is the authority for measured negatives; consult it before any new probe. Spec 324 owns the slack/window/MPRR-Z audit and the MPRR↔MCAL/MCLY/minimap/normals comparison.

| Item | Measured status | Receipt |
|---|---|---|
| `MSHD` `a/b/c` exact meaning | shared multi-tile rectangle holds `620/657` exact (`0.9437`, MAE `10.10`) vs shuffled `0.7370` / random `0.4977`; named groups match; `a`/`c` follow geometry (`r≈0.72`); exact meaning of `a`/`b`/`c` still open | [Receipt](../../specs/324-pm4-slack-window-audit/evidence/mshd-rectangle-2026-12-17.md) |
| `MPRR` object-cover bits `0x10`/`0x20` and types `0x11`/`0x19`/`0x29` generation rules | height question closed: leaf types are classification only (`0x19` 0.0049, `0x29` 0.0002, `0x20` 0 records; liquid height 0.0158); object-placement enrichment negative (`frac=0.0342` vs shuffled `0.0473`); generation rules still open | [MPRR-Z receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md) · [Terrain-signal receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md) |
| Hidden data in constant/reserved fields or inter-chunk slack space | ruled out: every constant field is constant across 502 non-empty files; `uncovered=0` of 177,290,071 bytes; no chunk-size mismatches | [Slack receipt](../../specs/324-pm4-slack-window-audit/evidence/slack-field-audit-2026-12-17.md) · [Coverage receipt](../../specs/324-pm4-slack-window-audit/evidence/chunk-coverage-2026-12-17.md) |
| MPRR steep vs MCNR / terrain mesh / minimap gradient | MCNR `r=-0.0290`, terrain mesh `r=-0.0240`, minimap gradient `r=0.1771` (shuffled `0.0001`, wrong-tile `0.0159`); MPRR steep `10.02%` vs WDL steep `11.90%` (delta `−1.88 pp`; MPRR higher on 176 tiles, WDL higher on 246) | [Terrain-signal receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md) |
| MPRR walkable vs MCAL/MCLY; MPRR covered vs object placements | walkable vs `_tex0` MCAL/MCLY `r=-0.0133` (6,340,608 samples); covered vs `_obj0` placements `frac=0.0342` (shuffled `0.0473`, wrong-tile `0.0236`) | [Terrain-signal receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md) |
| MODF placement Z vs ADT terrain Z | `medianAbs=49.1558` yd (255 samples; shuffled `49.1558`, wrong-tile `48.6442`); MSUR `0x1C` `15.7929`; MPRL Z − placement Z `3.1397` | [MPRR-Z receipt](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md) |
| `MSUR._0x10` exact plane-distance convention | no probe finding recorded | — |
| `MSCN` centroid shifts (~32% of polygon points) and portal-centre reconstruction | portal-centre reconstruction `447,759/824,318 = 0.5432` (complement `0.4568`); centroid-shift cause open | [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md) |
| What sets the vertical extent of stretched `_0x1C == 0` surfaces | neither ground (median `42.10` yd) nor water (median `18.82` yd) explains the vertex Z; source unidentified | [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2v-stretched-surface-vertical-extent-2026-12-07.md) |
| `MVER` high byte `0x30` on PM4 | no probe finding recorded | — |
| `MSLK` flag `0x04` and bit `0x10` mechanisms | flag `0x04` non-collinear (`0.0027` collinear); bit `0x10` mixed geometry, locality untested | [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md) |
| `MSLK._0x0c` upper half | constant `0xFFFF` marker supported (`1,273,335/1,273,335 = 1.0000`); semantic role of the marker open | [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2y-mslk-upper-half-2026-12-07.md) |
| Rotation for placement reconstruction | no probe finding recorded | — |
| Whether ground-level `MSUR` surfaces are a further terrain-height source | MSUR floor vertices worse than MPRL (median `53.31` yd vs `24.72` yd); neither usable at 0.1 yd | [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2w-msur-terrain-height-source-2026-12-07.md) |
| M2 placement/scale from PM4 walkable corridors | covered-in-footprint recall `0.6191` vs `0.1035` shuffled-placement and `0.2956` shuffled-label; per-object identity (Q16) unchanged | [Receipt](../../specs/279-decode-pm4-format/evidence/phase-2f-m2-terrain-footprint-2026-12-06.md) |
| Overlay `WL*` from donor maps to regenerate missing development-map water | no probe finding recorded | — |

---

## 8. History

Provenance notes for readers of older artifacts; none is used in the body above.

- **4-byte `MPRR` run framing.** Older artifacts split the payload on `0xFFFF` at offset `+4` into 4-byte records and report `4k+3` run lengths and a `(0, 768)` terminator. The current model is the 16-byte node layout in §3.5. [Receipt: Spec 304 Phase 0](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md)

---

## Appendix A. Rendering guide

### Coordinate transforms

```text
# PM4 MSVT / MSPV / MSCN
rendererX = MapOrigin - raw.X
rendererY = MapOrigin - raw.Y
rendererZ = raw.Z

# PM4 MPRL
rendererX = MapOrigin - p.Z
rendererY = MapOrigin - p.X
rendererZ = p.Y

# PD4 MSVT: render around origin, no MapOrigin subtraction
```

Prevent Z-fighting with `glPolygonOffset(-1.0, -1.0)` or a small `+0.5` yd lift.

### Geometry construction

1. **Surfaces:** fan `MSVI[0x14 .. +0x01)` → `MSVT`; emit perimeter wireframes deduplicated by undirected vertex pair; drop edges > 64 yd.
2. **Portals:** for links with `MspiFirstIndex >= 0`, fan-triangulate `MSPI` → `MSPV` as vertical quads in a distinct wall colour.
3. **Path points:** draw `MSCN` as markers; polygon points and portal points can be distinguished by index.
4. **Contacts:** draw `MPRL` pins grouped by touched polygon index (`0x04`).
5. **Envelope extrusion:** convex hull over component vertices; `topZ = max(Z)`, `baseZ` from `_0x1C` → mean `MPRL.Z` → bounds fallback → `topZ - 3.0`.

### Pass ordering and colouring

Draw in the debug-overlay pass after opaque terrain/WMO/M2 and liquids. Translucent fills (`alpha ~ 0.20`, `GL_BLEND`, `glDepthMask(false)`), then markers, then wireframes; restore state afterwards.

- **Semantic colour:** key off `MSUR._0x00` flag bits (WMO / outdoor / under-liquid floor / Working). Preserve hues on selection.
- **Instance colour:** seed from `_0x1C` when nonzero; otherwise from world anchor + component.
- **Cross-tile assembly:** stitch hulls across 533.33-yd borders using coincident `MSCN`/`MSPV` points and `MSLK` cross-tile targets.

**External renderer reference (not a local receipt; colours and readouts unverified here).** `.secrets/from_Titi/rendering-toggles.png` shows Titi's own renderer with toggles for M2 floors, WMO floors, portals, `MSCN`, `MPRL`, walkable, steep, liquid, under-objects, fills and outlines. Its palette and tile readout describe that implementation only; they are not used as evidence for any format claim in this document.

### Viewer implementation notes

Core algorithms live in `WowViewer.Core.PM4`; overlay rendering in `wow-viewer/src/viewer/WoWViewer/Terrain/Pm4/`. Spec 304 Phases 0–3 and 4D/4E landed the loose `.pd4` routing, wall-buffer separation, world-space centroid pins and VBO fingerprint hashing fixes. Remaining gates are operator live visual proof (T073), Phase 4 LIT rendering (T032–T040) and Phase 4C weak-signal UI (T059–T060).

---

## Appendix B. Reproducing measurements

```powershell
# Core inspection
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 inspect --input <file.pm4>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 audit-directory --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pd4 inspect --input <file.pd4>

# Structural probes
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 msur-window --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 placement-z --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 mshd --input <dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 mprr --input <dir>

# Spec 324 slack/window/MPRR probes (2026-12-17)
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 slack-field-audit --input <dir> --output <json>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 chunk-coverage --input <dir> --output <json>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 mprr-z --input <dir> --adt-dir <dir> --output <json>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 msur-window --input <dir> --output <json>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4 mprr-terrain-signal --input <dir> --adt-dir <dir> --wdl <file> --minimap-dir <dir> --output <json>

# Spec 304 forensic probes
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- phase0-forensic --pm4-dir <dir> --wl-dir <dir> --output <receipt.json>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- phase0-forensic --pm4-dir <dir> --anomaly-sweep --output <sweep.json>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- phase0-forensic --diagnose-file <file.pm4>

# Spec 306 terrain probes (2026-12-08)
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4-investigation rosetta-calibrate --adt <real.adt> --pm4 <file.pm4> --tile <x_y> [--wdl <file>] [--scan-wdl]
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4-investigation ghost-portal-wdl --pm4-src <dir> --wdl <file>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- pm4-investigation merge-museum-pm4 --museum <dir> --pm4-src <dir> --out <dir> [--wdl <file>] [--map development]

# Spec 306 Python probes (data-harvester)
uv run python scripts/mprr_steep_shadow_probe.py --limit 400
uv run python scripts/museum_tile_completeness_probe.py
uv run python scripts/ghost_tile_presence_probe.py
uv run python scripts/verify_pm4terrain_merge.py
uv run python scripts/verify_ghost_tiles.py
uv run python scripts/make_patched_adt_set.py
```

`--adt-dir` wants the directory holding the tiles' ADTs. Two traps produce clean-looking nulls: split tiles may have a zero-byte root with content in `_obj0`/`_tex0`, and `MCNK` terrain lives only in a monolithic or non-empty root ADT, never in `_obj0`.

<!-- PM4-DOC-FACTS:BEGIN -->
## Measured facts (auto-generated by `pm4 research docs`)

| Chunk | Measured fact | Receipt |
|---|---|---|
| MVER | no probe finding recorded | n/a |
| MSHD | PASS — `files: 616 (nonzero 502, zero-byte 114, with MSHD 502)` | [../../specs/279-decode-pm4-format/evidence/phase-2g-mshd-rectangle-2026-12-06.md](../../specs/279-decode-pm4-format/evidence/phase-2g-mshd-rectangle-2026-12-06.md) |
| MSUR | PASS — `files: 616 (zero-byte 114, with MSUR 309, ADT tiles 263)`; `nonzero surfaces: 332032; distinct (file, raw) objects: 1638; placement rows: 64388` | [../../specs/279-decode-pm4-format/evidence/phase-2j-msur-placement-z-2026-12-06.md](../../specs/279-decode-pm4-format/evidence/phase-2j-msur-placement-z-2026-12-06.md) |
| MSVT | PASS — `files: 616 (nonzero 502, zero-byte 114, with MSHD 502)` | [../../specs/279-decode-pm4-format/evidence/phase-2g-mshd-rectangle-2026-12-06.md](../../specs/279-decode-pm4-format/evidence/phase-2g-mshd-rectangle-2026-12-06.md) |
| MSVI | PASS — `files: 502 (zero-byte 114, with geometry 309)`; 616 `.pm4` enumerated | [../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2t-mslk-flag-bits-2026-12-07.md) |
| MSLK | PASS — `files: 502 (zero-byte 114, with surfaces 309)`; 616 `.pm4` enumerated | [../../specs/279-decode-pm4-format/evidence/phase-2h-mslk-adjacency-component-2026-12-06.md](../../specs/279-decode-pm4-format/evidence/phase-2h-mslk-adjacency-component-2026-12-06.md) |
| MSPV | PASS — `files: 502 (zero-byte 114, with portal geometry 289)`; companion ADT census `1225` files, `342` zero-byte (no ADT bytes read) | [../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md) |
| MSPI | PASS — `files: 502 (zero-byte 114, with portal geometry 289)`; companion ADT census `1225` files, `342` zero-byte (no ADT bytes read) | [../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2u-mspv-mspi-path-kinds-2026-12-07.md) |
| MSCN | 177,525 / 178,588 (99.4%) inside | [../../specs/279-decode-pm4-format/evidence/phase-3-path-nodes-2026-10-20.md](../../specs/279-decode-pm4-format/evidence/phase-3-path-nodes-2026-10-20.md) |
| MPRR | Pass — Raw output "leaf size histogram" blocks for all four tiles; 6 distinct sizes in subdivided tiles, 1 in 13_28 | [../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md) |
| MPRL | Pass — Raw output "leaf size histogram" blocks for all four tiles; 6 distinct sizes in subdivided tiles, 1 in 13_28 | [../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md) |
| MDBH | PASS — `files: 616 (zero-byte 114, tiles with MDBH>0 1)`; `MDBH total: 10` | [../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md) |
| MDBI | PASS — `files: 616 (zero-byte 114, tiles with MDBH>0 1)`; `MDBH total: 10` | [../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md) |
| MDBF | PASS — `files: 616 (zero-byte 114, tiles with MDBH>0 1)`; `MDBH total: 10` | [../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md) |
| MDOS | PASS — `files: 616 (zero-byte 114, tiles with MDBH>0 1)`; `MDBH total: 10` | [../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-2z-mdbh-payloads-2026-12-07.md) |
| MDSF | PASS — `files: 502 (zero-byte 114, tiles with MDSF 1)`; `MDSF 2684, MDOS 526, MSUR 518092 (destructible 333736)` | [../../specs/279-decode-pm4-format/evidence/phase-3a-mdos-mdsf-association-2026-12-07.md](../../specs/279-decode-pm4-format/evidence/phase-3a-mdos-mdsf-association-2026-12-07.md) |
<!-- PM4-DOC-FACTS:END -->
