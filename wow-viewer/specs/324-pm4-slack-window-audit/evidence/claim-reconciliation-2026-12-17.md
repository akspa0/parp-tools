# Spec 324 US6 — claim reconciliation (2026-12-17)

**Type:** reconciliation table (T017). **Scope:** read-only. **Owning spec:** 324 (US6, FR-006, SC-006).
**Inputs:** Titi's `PM4.md` 2026-12-17 delta (`specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-17.md`),
the Spec 279 coverage-gap register (`coverage-gap-register-2026-12-06.md`), the Spec 279 research
manifest (`research-manifest.json`), and the Spec 324 probe receipts.

## Titi's 11 *What is left* items

| # | Item (verbatim summary) | Owning spec | Probe id | Disposition |
|---|---|---|---|---|
| 1 | MSHD a/b/c | 324 | `mshd-rectangle`, `mshd-rectangle-origin` | **probe** — US5 receipt `mshd-rectangle-2026-12-17.md`: shared rectangle holds (`620/657` exact), named groups match, `b` constant over groups, `a`/`c` follow geometry (`r≈0.72`). |
| 2 | MSUR class bit 0x01; MPRR types 0x20/0x29 and 0x19 (not reproduced) | 279 / 324 | `q03-msur-0x00-finer-classes-beyond-0x03-0x10-0x1`, `mprr-z` | **probe** — `mprr-z` counts `0x19` 8,675, `0x29` 20,663, `0x20` 0; leaf types are classification only (no height signal). MSUR bit 0x01 remains with the Q03 probe. |
| 3 | MSLK: which candidates become links; flag 4's partner choice; bit 0x10 | 279 | `mslk-adjacency`, `q07-remaining-mslk-0x00-bits`, `q08-mslk-0x0c-upper-half` | **probe** — existing Spec 279 probes; not re-run here. |
| 4 | MPRL edge points: which (polygon, leaf) pairs get one (best Jaccard 0.56) | 279 | `mprl-0x14`, `t021-point-reference` | **probe** — existing Spec 279 probes; not re-run here. |
| 5 | MSCN: the 4+ corner polygons 0.01–0.02 yd off; their z; the 10–28 yd outliers | 279 | `mscn`, `mscn-chain` | **probe** — existing Spec 279 probes; not re-run here. |
| 6 | Object cover on 46_52's big WMOs (IoU 0.80) | 279 | `m2-terrain-footprint` | **probe** — existing Spec 279 probe; not re-run here. |
| 7 | The swim depth for 0x09 and the exact 1.45–1.61 yd limit for bit 0x04 floors | 279 | `msur-placement-z` | **probe** — existing Spec 279 Q05 probe; not re-run here. |
| 8 | WMO floors: near-miss corner shifts; which line runs past a corner; stage-2 joins; the bench's t452 refusal; the footbridge panel; the other-diagonal quads | 279 | `generator-stage`, `stage1-reconstruct` | **probe** — existing Spec 279 stage-1 probes; not re-run here. |
| 9 | M2 floors: the order of other objects' cutters; the 29_18 plank and boardwalks; the float32 crossings | 279 | `generator-stage`, `stage1-reconstruct` | **probe** — existing Spec 279 stage-1 probes; not re-run here. |
| 10 | MSUR order: the prefix rule and order, and the WMO head on 29_18/29_19 | 324 / 279 | `msur-window` | **probe** — US4 receipt `msur-window-2026-12-17.md`: MSVI/MSLK windows back-to-back `517,783/517,783`, MSVT first-use order `309/309`. The prefix rule itself remains open. |
| 11 | Why the bake's M2 scales differ from the `_obj0`'s, and why the fences, giant barrels and ExcavationRopes were not baked | 279 | `generator-stage`, `stage1-reconstruct` | **probe** — existing Spec 279 stage-1 probes; not re-run here. |

## Titi's *Ruled out* lines that touch our ledger

| Ruled-out line | Owning spec | Probe id | Disposition |
|---|---|---|---|
| Terrain heights are stored in PM4 (MPRR Z) | 324 / 306 | `mprr-z` | **ruled-out** — US3 receipt: leaf-type correlations `0x19` 0.0049, `0x29` 0.0002, liquid height 0.0158; no terrain Z beyond the liquid height. Spec 306 T007–T009 already closed MPRR `+0x06/+0x07`. |
| Hidden MPRR data in the constant/reserved fields | 324 | `slack-field-audit` | **ruled-out** — US1 receipt: every constant field is constant across 502 non-empty files. |
| Hidden data in inter-chunk padding / slack space | 324 | `chunk-coverage` | **ruled-out** — US2 receipt: `uncovered=0` of 177,290,071 bytes; no chunk-size mismatches. |
| MSHD `a`/`b`/`c` explained by count, span, height or liquid extent | 279 / 324 | `mshd-rectangle`, `mshd-rectangle-origin` | **ruled-out** — US5 receipt: the shared multi-tile rectangle explains them; count/span/height/liquid do not. |
| MSUR class 20 = "too steep" | 279 | `q03-msur-0x00-finer-classes-beyond-0x03-0x10-0x1` | **ruled-out** — class 20/21 are unplaced WMO / WMO liquid floors; steepness is an MPRR cell classification. |
| `MSUR._0x18` = MSCN index | 279 | `msur-window-chain` | **ruled-out** — `_0x18` is the start of the MSLK window; the Spec 279 chain analyzer remains available as `pm4 msur-window-chain`. |
| `MSUR._0x1C` = CK24 / object id | 279 | `msur-placement-z` | **ruled-out** — `_0x1C` is the placement Z (float) / liquid surface height. |
| `MPRL._0x04` = object group id | 279 | `mprl-0x14` | **ruled-out** — `_0x04` is the touched MSUR polygon index. |
| `MPRL._0x14` = floor level / counter | 279 | `mprl-0x14` | **ruled-out** — `_0x14` is the polygon edge ordinal (`-1` interior). |
| MPRR as a `0xFFFF` run list | 279 | `mprr-leaf-shape` | **ruled-out** — MPRR is a fixed 16-byte quadtree. |
| `MSLK._0x04` = model id | 279 | `mslk-adjacency` | **ruled-out** — `_0x04` is a dense connection id. |
| `MSLK._0x00` bit 0x10 across tiles | 279 | `q07-remaining-mslk-0x00-bits` | **deferred** — open in Titi's list; existing probe. |

## Spec 279 ledger rows touched by Spec 324

| Ledger row | Spec 324 result | Disposition |
|---|---|---|
| Q02 MSHD rectangle | US5 receipt: shared rectangle holds; named groups match | **positive** (claim ledger updated) |
| Q05 MSUR `_0x1C` placement Z | US3 receipt: MPRL Z vs placement Z `medianAbs=3.1397`; MSUR placement Z vs terrain `medianAbs=15.7929`; `_obj0.adt` MODF `position[1]` vs terrain `medianAbs=49.1558` (`5/255`, controls `49.1558`/`48.6442`) | **unchanged** (existing Q05 disposition; MODF arm is new evidence) |
| Q20 MSUR floor surfaces as terrain-height source | US3 receipt reproduces Q20 MPRL residual `medianAbs=24.7246`, `within=1450` | **unchanged** (existing Q20 disposition) |
| 2D residuals steepness generality | US7 receipt: MPRR steep vs MCNR `r=-0.0290`; vs minimap gradient `r=0.1771`; vs `_tex0.adt` MCAL/MCLY `r=-0.0133` (6,340,608 samples); vs WDL steep disagreement 17.9%; `_obj0.adt` placement-on-cover `3.42%` vs `4.73%` permuted mask | **new evidence** (see US7 receipt) |
| "Windows" observation | US4 receipt: MSVI/MSLK back-to-back `517,783/517,783`, MSVT first-use `309/309` | **positive** (claim ledger updated) |

## Correction note (2026-12-17, same day)

Both MPRR receipts were re-run on the authentic `test_data/original_development` map after the
split-ADT companion reading was fixed: the root carries `MCVT`/`MCNR` only, `_tex0.adt` carries
`MCLY`/`MCAL` in headerless MCNK chunks, and `_obj0.adt` carries `MDDF`/`MODF`. The earlier
"MCAL/MCLY structurally unavailable (0 occurrences)" claim is retracted and replaced by measured
samples with controls (register R7); a new negative for object placements on MPRR object-covered
cells was added (register R9).

## Criterion → evidence

| Criterion | Evidence | Verdict |
|---|---|---|
| Every *What is left* item maps to a probe or disposition | 11/11 rows above | PASS |
| Every *Ruled out* line touching our ledger maps to a probe or disposition | 12/12 rows above | PASS |
| No probe duplicates a *Ruled out* item | Spec 306 T007–T009 not re-run; `mprr-z` tests leaf types and residuals, not `+0x06/+0x07` | PASS |
| Every negative in the Spec 279 ruled-out register | `specs/279-decode-pm4-format/evidence/ruled-out-register-2026-12-17.md` (R5, R6, R7, R9) | PASS |
| Every positive correlation has shuffled and wrong-tile controls | minimap `r=0.1771` with `0.0001` / `0.0159` | PASS |
| Split-format companions are read | US7: `_tex0.adt` 72 parsed (6,340,608 MCAL/MCLY samples), `_obj0.adt` 297 resolved (58,338 placements); US3: `_obj0.adt` 297 resolved (1,116 MODF, 255 sampled) | PASS |

## Limitations

- This is a reconciliation table, not a new measurement. The numbers are in the owning receipts.
- Titi's *Ruled out* register is large; only the lines that touch our ledger are mapped here.
- The `deferred` row (MSLK bit 0x10) remains open in Titi's list.
