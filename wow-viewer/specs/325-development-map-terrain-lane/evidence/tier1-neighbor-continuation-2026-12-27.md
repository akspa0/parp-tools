# Wayfinder T4 / Q8 — Tier 1 Neighbor Continuation: PASS (2026-12-27)

**Question:** Deterministically continue real WDL heights into the 59 `original_development` tiles
with 1–3 cardinal real WDL neighbors, with exact neighbor-edge continuity and the operator-approved
gate ΔZ ≤ 2 yd, respecting the cross-cutting Blank Minimap Exclusion.

**Resolution:** LANDED — **PASS**. Coons transfinite interpolation + red-black SOR harmonic
relaxation produces a 257×257 trestle for each of the **48 non-blank** Tier 1 tiles with
**ΔZ = 0.0 yd** (max, mean, median, p95, p99) across all **51 continuation-controlled cardinal
edges**. The **11 blank-minimap** Tier 1 tiles receive no fabricated relief. Two pre-existing
real-WDL corner seams on `03_01` (NW 60.0 yd, SW 11.0 yd) are reported explicitly; they are
corpus seams between two adjacent real WDL neighbors, not continuation error. Tier 2 (WDL17 Prior)
is stopped and untouched.

## Implementation

- [`tier1_neighbor_continuation.py`](../../../data-harvester/src/harvester/v60/tier1_neighbor_continuation.py):
  canonical-corpus-guarded loader (`load_frozen_benchmark` + `canonical_source_ok` on every tile
  and neighbor), `coons_patch`, `relax_harmonic` (Dirichlet on known cardinal edges, zero-flux
  Neumann on unknown edges, ω = 1.98, residual tolerance 0.01 yd), `measure_edge_continuity`,
  `continue_tile`, `evaluate_gate`, `run_evaluation`. Horizontal (N/S) edges take deterministic
  precedence at shared corners; pre-existing corner disagreements are recorded in
  `preexisting_corner_seams`.
- [`v325_tier1_neighbor_continuation.py`](../../../data-harvester/scripts/v325_tier1_neighbor_continuation.py):
  `--check` dataset/neighbor verification, bounded real-corpus evaluation writing JSON metrics,
  optional `--out-dir` for 257×257 trestle NPZs (`trestle` + `lattice17`); no ADT/WDL writes.
- [`test_v325_tier1_neighbor_continuation.py`](../../../data-harvester/tests/v60/test_v325_tier1_neighbor_continuation.py):
  7 focused tests (canonical guard, neighbor discovery, synthetic + real exact edge continuity,
  blank exclusion, gate pass/fail, pre-existing corner seam reporting).
- Raw metrics: [`output/tmp/tier1-neighbor-continuation-2026-12-27.json`](../../../output/tmp/tier1-neighbor-continuation-2026-12-27.json).
- Optional trestle NPZs: `output/tmp/tier1-neighbor-trestles-2026-12-27/` (48 files, one per
  non-blank tile; no blank-tile NPZ).

## Commands and exit status (§9.2)

| Command | Exit | Real output |
|---|---:|---|
| `cd wow-viewer/data-harvester && uv run pytest tests/v60/test_v325_tier1_neighbor_continuation.py -q` | 0 | `7 passed in 11.31s` |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v60/tier1_neighbor_continuation.py scripts/v325_tier1_neighbor_continuation.py tests/v60/test_v325_tier1_neighbor_continuation.py` | 0 | `All checks passed!` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_tier1_neighbor_continuation.py --check` | 0 | `{"ok": true, "benchmark_version": "no-wdl-v1", "canonical_corpus": "original_development", "tier1_total": 59, "nonblank": 48, "blank_excluded": 11, "neighbor_counts": {"1": 56, "2": 2, "3": 1}, "measured_edges": 63, "gate_limit_yd": 2.0}` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_tier1_neighbor_continuation.py --out-dir ../output/tmp/tier1-neighbor-trestles-2026-12-27` | 0 | `evaluated_tiles: 48`, `measured_edges: 51`, `gate_passed: true`, `gate_failures: []`, `trestle_npz_written: 48`, `harmonic.residual_max_yd: 0.009999567557088085` |

## Real measured ΔZ distribution (48 non-blank Tier 1 tiles, 51 edges)

| Statistic (yd) | Gate ΔZ (continuation-controlled vertices) | Raw ΔZ (all vertices) | Per-edge mean ΔZ |
|---|---:|---:|---:|
| max | **0.0** | 60.0 | 0.2763 |
| mean | **0.0** | 1.1765 | 0.0054 |
| median | **0.0** | 0.0 | 0.0 |
| p95 | **0.0** | 0.0 | 0.0 |
| p99 | **0.0** | 30.0 | 0.1381 |
| min | **0.0** | 0.0 | 0.0 |

- All 48 `per_tile_max` gate values are **0.0 yd**; all 51 `edge_p99` values are **0.0 yd**.
- Harmonic solve: `iterations_mean = 508.19`, `iterations_max = 1914`,
  `residual_max_yd = 0.0099996` (≤ 0.01 yd tolerance).
- Pre-existing real-WDL corner seams (2, both on `03_01`): NW `N` vs `W` = **60.0 yd**,
  SW `S` vs `W` = **11.0 yd**. Horizontal precedence pins N/S exactly; the W edge has 2 seam
  vertices excluded from the continuation-controlled gate metric and reported in the JSON.
  No single-valued height field can equal both disagreeing real WDL neighbors at a shared corner.

## Criterion → evidence

| Criterion | Threshold | Measured | Result |
|---|---:|---:|---|
| Edge continuity ΔZ (continuation-controlled) | ≤ 2 yd | 0.0 yd max over 51 edges / 48 tiles | PASS |
| Tier 1 corpus coverage | 59 total = 48 non-blank + 11 blank | 59 / 48 / 11; neighbor counts 1:56, 2:2, 3:1 | PASS |
| Blank Minimap Exclusion | 0 fabricated relief tiles | 11 excluded, 48 NPZs written, 0 blank NPZs | PASS |
| Canonical corpus only | `original_development` | `canonical_source_ok` on all 1,890 tiles + 63 neighbor edges; `--check` ok | PASS |
| 257×257 trestle contract | finite (257, 257) + 17×17 lattice | 48 finite trestles, `lattice17 = trestle[::16, ::16]` | PASS |
| Harmonic convergence | residual ≤ 0.01 yd | max 0.0099996 yd | PASS |
| Focused tests / lint | pass | 7 passed; `All checks passed!` | PASS |

## Decision and proof boundary

Tier 1 neighbor continuation passes the operator-approved ΔZ ≤ 2 yd gate with exact edge
continuity and is ready to feed the landed Trestle Residual refiner (with
`suppress_spikes(6.0, 0.6)` per T6) as a trestle generator, not a finished heightmap. Tier 2
remains stopped under the fail-closed policy; this slice does not touch Tier 2 or any
docs/specs/memory bank/STATUS.md outside this receipt.

Proof boundary: canonical-corpus read-only evaluation + focused tests + optional NPZ output under
`output/tmp/`. No GPU training, MPQ harvest, ADT/WDL write, viewer, visual, FPS, audio, or
real-client proof is claimed.
