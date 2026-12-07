# Documentation reality pass — 2026-12-07

**Type:** documentation-only audit receipt. **Scope:** `wow-viewer` docs vs current code, specs and
receipts. No code, test, spec `tasks.md` checkbox or `[x]` status was changed.

**Model pinning:** AGENTS.md §2 default `openrouter/deepseek/deepseek-v4.1-flash-1017` was **not
available in this harness**; the fallback used is `tencent/hy4-flash`. No sub-agent delegation was
available; the pass was bounded to the docs listed below.

## Source of truth used

- [`memory-bank/activeContext.md`](../../memory-bank/activeContext.md) and
  [`progress.md`](../../memory-bank/progress.md) — already current through phase-2r.
- The 2026-12-07 PM4 receipts under
  [`specs/279-decode-pm4-format/evidence/`](../../specs/279-decode-pm4-format/evidence/):
  `titi-upstream-delta-2026-12-07.md`, `phase-2k` … `phase-2r`.
- [`docs/wowdev-wiki/pm4-pd4-draft.md`](../wowdev-wiki/pm4-pd4-draft.md) and
  [`pm4-data-relationships.md`](../wowdev-wiki/pm4-data-relationships.md) — already updated with the
  two-stage generation and byte-reversed chunk tags.

## Docs changed

| Doc | Stale claim | Change |
|---|---|---|
| [`specs/STATUS.md`](../../specs/STATUS.md) | Header "Reconciled 2026-12-05"; "Current step" named only Specs 304/305; Spec 279 row said "Phases 0–1 + 2A validated; next 2B reciprocal-edge test". | Header → 2026-12-07 with this audit as the pass receipt; "Current step" now names Spec 279 as a live lane through phases 2K–2R with the ~57% unclassified stage-1 ring gap; Spec 279 row → "Phases 0–1, 2A–2R validated; two-stage generation probed (stage-1 near 9.15%, 57.15% unclassified); point layer/decode open". Registry format and §9.2 rule preserved. |
| [`docs/research/pm4-format-reference.md`](../research/pm4-format-reference.md) | "What our probes established (2026-12-05/06)"; intro cited only the 2026-12-06 upstream check; no two-stage generation, exact face rule, stage-1 result or byte-reversed tags. | Header → 2026-12-05/06/07; four new bullets (two-stage generation, exact collidable face rule `0x08 OR (0x20 AND NOT 0x04)` + walkable normal z ≥ 0.6, stage-1 result near 9.15% / 57.15% unclassified, byte-reversed WMO tags); intro fetch date → 2026-12-07 with the delta receipt; new §7 `Q24` row for the two-stage generation. Confidence labels and unknown register kept; no full-comprehension claim. |
| [`docs/architecture/pm4-chunk-semantics.md`](../architecture/pm4-chunk-semantics.md) | Status "reconciled 2026-12-04"; no generation/face-rule section. | Status → 2026-12-07; new "Generation (two-stage reconstruction, 2026-12-07)" section with the two stages, the exact collidable face rule, the local stage-1 result and the byte-reversed WMO tags, each cited to its receipt. |
| [`docs/CLI-TOOLS.md`](../CLI-TOOLS.md) | No `pm4 stage1-reconstruct` or `pm4 generator-stage` entry. | Added both commands with examples, the full flag lists (`--input`, `--adt-dir`, `--wmo-dir`, `--mpq-dir`, `--single-placement`, `--face-rule exact\|collidable-only\|current\|authority`, `--no-cut`/`--cut none`, `--fit-transform`, `--shape-audit`, `--shape-audit-many`, `--max-triangles-per-group`; `--transform generator\|no-half-turn\|translation-only`) and receipt links. |
| [`docs/DOCUMENTATION-STATUS.md`](../DOCUMENTATION-STATUS.md) | No dated status. | Added a dated reality-pass line. The page is a redirect with no status table; the canonical router is [`docs/README.md`](../README.md). |
| [`docs/WoWViewer/README.md`](../WoWViewer/README.md) | "lists all 206 controls". | → 198 controls, matching `README.md`, `USERGUIDE.md` and `UI-REFERENCE.md`. |
| [`docs/WoWViewer/development-map-restoration.md`](../WoWViewer/development-map-restoration.md) | "the v0.7.1 PM4-backed development-map restoration". | → "v0.7.2 … (introduced in v0.7.1)". |
| [`docs/wowdev-wiki/README.md`](../wowdev-wiki/README.md) | PM4 draft row said "2026-12-05/06 probe findings" without the 2026-12-07 additions. | → "2026-12-05/06/07 probe findings" and names the two-stage generation reconstruction and byte-reversed WMO chunk tags. |

## Docs checked, no change

| Doc | Why no change |
|---|---|
| [`README.md`](../../README.md) | Version `v0.7.2` and feature claims are current. The CLI overview table is a summary, not an exhaustive command list; `CLI-TOOLS.md` and `tools/README.md` are canonical. |
| [`CHANGELOG.md`](../../CHANGELOG.md) | The `v0.7.2` entry is a release snapshot; "12-probe" is the release-time count, not a current-state claim. Left as history. |
| [`docs/WoWViewer/USERGUIDE.md`](../WoWViewer/USERGUIDE.md) | `v0.7.2`, 198 controls, and the PM4 workbench section are current. |
| [`docs/wowdev-wiki/pm4-pd4-draft.md`](../wowdev-wiki/pm4-pd4-draft.md) | Consistent with `pm4-data-relationships.md` and the reference; already carries the two-stage generation and byte-reversed tags. Cites phase-2n (uncapped `0.0098`), which is not contradicted by the reference's phase-2p/2r fixture numbers. |
| [`docs/wowdev-wiki/pm4-data-relationships.md`](../wowdev-wiki/pm4-data-relationships.md) | Same as above; the §7 open-mechanism row already records the two-stage generation as `Partial`. |

## Left stale (with reason)

- **`pm4-pd4-draft.md` / `pm4-data-relationships.md` do not yet carry the exact face rule or the
  phase-2r unclassified split.** Reason: task scope item 2 targets the reference; these two were
  already updated for the two-stage generation and byte-reversed tags and are consistent with each
  other. They are less detailed than the reference, not wrong. A follow-up can fold in 2P–2R.
- **`CHANGELOG.md` "12-probe" count.** Reason: release snapshot; changing it would rewrite history.
- **`README.md` CLI overview table omits the two new probes.** Reason: summary table, not an
  exhaustive command list.

## Verification

- `git status --short` scoped to the changed docs; no code, test, spec `tasks.md` checkbox or `[x]`
  status file is modified.
- Each changed section was re-read: relative links resolve and the claims match the cited receipts.
- No runtime, visual, FPS, GPU, audio or real-client proof is claimed. The stage-1 result is
  `partially-answered`.
