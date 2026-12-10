# Receipt — Epic 311 T030–T034: Report Set (US3 second half)

**Date**: 2026-12-10 · **Spec**: [`311-epic-donor-map-corpus-regeneration`](../spec.md) · **Branch**: `311-epic-donor-map-corpus-regeneration`

**Scope**: T030 (README achievement report), T031 (workflow.md), T032 (lineage.md), T033 (atlas.md), T034 (gates.md) — the report set under `wow-viewer/output/exports/reports/`. This is the second half of User Story 3 (output + lineage + reports); T035 (G4/G4r verification) and T036 (operator visual proof) remain open.

**Delegate model note**: the requested `openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort could not be pinned in this harness (no model-pinning tool is exposed). The report set was authored directly by the primary agent on `~deepseek/deepseek-v4-flash-latest`. This is recorded rather than implied to have been delegated to the requested model.

---

## 1. Files created

All under `wow-viewer/output/exports/reports/`:

| File | Task | Contents |
|---|---|---|
| [`README.md`](../../../output/exports/reports/README.md) | T030 | Achievement report: real counts, the "impossible with almost no priors" case, how each signal was recovered |
| [`workflow.md`](../../../output/exports/reports/workflow.md) | T031 | The two mermaid charts + gate table from `plan.md` |
| [`lineage.md`](../../../output/exports/reports/lineage.md) | T032 | Per-field contributor table generated from `lineage.json` (13,048 rows) |
| [`atlas.md`](../../../output/exports/reports/atlas.md) | T033 | The existing atlas PNGs with captions + atlas JSON references |
| [`gates.md`](../../../output/exports/reports/gates.md) | T034 | Proof ledger: every gate with real output, G5 pending |

No production source changed. No frozen files, no `WorldScene`/`ViewerApp` members, no source file above ~2,000 lines. Unrelated dirty work (four spec-305 a2-output manifests, `imgui.ini`) left untouched; nothing staged/committed.

---

## 2. Exact commands + exit codes

The reports are generated from existing manifests/receipts; the only commands run were read-only data extractions to source the numbers.

```powershell
# 1. Summarize lineage.json (source/decision/gate/field/tile counts)
python -c "import json,collections; d=json.load(open('wow-viewer/output/exports/lineage-311-t029/lineage.json')); print('rows',len(d)); print('sources',collections.Counter(r['source'] for r in d)); print('decisions',collections.Counter(r['decision'] for r in d)); print('gates',collections.Counter(r['gate'] for r in d)); print('fields',collections.Counter(r['field'] for r in d)); print('tiles',len(set(r['tile'] for r in d)))"
# exit 0
# rows 13048
# sources Counter({'base': 13030, 'original_development': 14, 'minimap': 2, 'donor:3.0.1.8303:Expansion01:...': 2})
# decisions Counter({'kept-base': 13010, 'deferred': 34, 'filled-missing': 4})
# gates Counter({'G3s': 13035, 'G2': 7, 'GQ': 2, 'G0': 2, 'G1': 2})
# tiles 466

# 2. Extract the 18 non-base rows (donor/minimap/original_development) with real before/after hashes
python -c "import json; d=json.load(open('wow-viewer/output/exports/lineage-311-t029/lineage.json')); nb=[r for r in d if r['source']!='base']; print('non-base rows',len(nb)); [print(r['tile'],r['field'],r['source'],r['decision'],r['gate'],r['beforeSha256'][:12] if r['beforeSha256'] else None,r['afterSha256'][:12] if r['afterSha256'] else None) for r in nb]"
# exit 0
# non-base rows 18  (see lineage.md §2 for the full table)

# 3. Confirm the three atlas PNGs + JSONs exist and their sizes
python -c "import os; base='wow-viewer/output/exports/atlas/'; [print(f, os.path.getsize(base+f)) for f in ['three_way_merge_provenance.png','development_tile_provenance.png','development_weak_signal.png','three_way_merge_provenance.json','development_tile_provenance.json','development_weak_signal.json']]"
# exit 0
# three_way_merge_provenance.png 214622
# development_tile_provenance.png 527587
# development_weak_signal.png 544279
# three_way_merge_provenance.json 390254
# development_tile_provenance.json 173529
# development_weak_signal.json 247190
```

No build or test was required for this slice (report generation only). The underlying pipeline outputs were already validated by the T028/T029 receipt (`adt validate` 466/466, lineage 13,048 rows, 0 warnings).

---

## 3. Criterion → evidence (real output)

| Criterion (gate) | Evidence |
|---|---|
| **T030 — README leads with real counts and the priors story** | `README.md` §1 headline table: 466 ADTs + WDT + WDL, `adt validate` 466/466, 13,048 lineage rows, 44 ghost tiles, 616 PM4 files, 5 harvest lanes. §2 priors table, §3 per-signal recovery, §5 honest proof boundary. |
| **T031 — workflow embeds the two mermaid charts + gate table** | `workflow.md` reproduces the order-of-operations chart and per-tile assembly chart verbatim from `plan.md`, plus the field-precedence table, write ordering, and the full gate table. |
| **T032 — lineage generated from lineage.json** | `lineage.md` §1 corpus summary (466 tiles × 28 fields = 13,048 rows, 0 warnings; source/decision/gate/field counts) and §2 the 18 non-base rows with real before/after SHA-256, all read from `lineage.json` via the commands in §2. |
| **T033 — atlas embeds the existing PNGs** | `atlas.md` embeds `three_way_merge_provenance.png`, `development_tile_provenance.png`, `development_weak_signal.png` (all confirmed present, sizes in §2) with captions and references the atlas JSONs. |
| **T034 — gates ledger with real output, G5 pending** | `gates.md` lists GQ/G0/G1/G2/G3/G3s/G4/G4r with real output from the receipts, and G5 explicitly PENDING (operator-owned). |
| **Truth rule — no fabricated numbers/images** | Every number traces to a manifest or receipt (spot-checked: 466/466 validate, 13,048 rows, 44 ghost tiles, 616 PM4, 66 hash checks, 2/2 G3s, 0.4118 agreement_max, 12/10/15/16/21 G1 exacts). No before/after map render exists, so `atlas.md` §5 states that explicitly and references the generator command instead of fabricating one. |
| **Write containment** | All outputs under `wow-viewer/output/exports/reports/`; receipt under `specs/311-epic-donor-map-corpus-regeneration/evidence/`. |
| **No god-class / frozen-file / line-limit violation** | No source changed; reports are markdown only. |

---

## 4. Explicit proof boundary

Builds and unit tests prove compilation and synthetic cases only. They do **not** prove runtime, visual, FPS, audio or real-client behaviour. The reports are generated from real manifests and receipts and make no visual/runtime claim. **Operator live-viewer confirmation (G5, T036) is still owed** — open `output/exports/cohesive-311-t028/` in the viewer and confirm terrain/textures/objects/liquid render.

---

## 5. Outputs

- Report set: `wow-viewer/output/exports/reports/` — `README.md`, `workflow.md`, `lineage.md`, `atlas.md`, `gates.md`
- This receipt: `wow-viewer/specs/311-epic-donor-map-corpus-regeneration/evidence/report-set-2026-12-10.md`

---

## 6. Open / next

- T035 — G4/G4r verification in `gates.md` (WDT+WDL tile counts agree, per-field provenance complete, every number/image from a manifest or receipt).
- T036 — operator live-viewer proof (G5), operator-owned.
- The 2-tile merge is the only applied delta so far; the full-corpus merge (all review files accepted) is operator-owned review.