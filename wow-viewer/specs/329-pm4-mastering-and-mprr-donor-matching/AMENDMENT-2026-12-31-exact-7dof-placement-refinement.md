# Spec 329 Amendment A1 — Exact 7-DOF Kabsch/Umeyama & `Pm4TitiPlacementMath` Inverse Placement Refinement (2026-12-31)

**Parent spec:** [spec.md](spec.md) · **Tasks:** `T023`–`T027` in [tasks.md](tasks.md)

## Motivation

In real PM4 files, `MSHD` is a single tile-wide integer yard span (no per-object origin or breakdown) and `MSUR+0x1C` (formerly `ck24`) is `0.0f` for all M2 doodads (and `MODF position[1]` Z-only for WMOs). However, any object that emitted walkable floors in `MSUR`/`MSVT` carries its exact placed vertices in `MSVT`. Once a donor template is aligned to target PM4 geometry, a 7-DOF similarity fit (`X, Y, Z, rotX, rotY, rotZ, scale`) against `MSVT` vertices — verified through Titi's bit-exact forward placement math (`Pm4TitiPlacementMath`) — recovers the true placement pose, snaps M2 scales to integer `scale1024`, and locks WMO `Z` to `MSUR+0x1C`.

Note: Objects that emit no walkable `MSUR` floors (narrow M2 props `< 1.0 yd` wide or steep/vertical doodads) remain outside inverse geometry fitting and continue to rely on donor-map matching.

## Contract

1. **Stored MSVT frame & forward law:**
   - `v_stored = s * R * v_local + t_stored`, where `t_stored = (MapOrigin - adt.X, MapOrigin - adt.Y, adt.Z)`.
   - `R = Rz(rot.Y) * Ry(rot.X) * Rx(rot.Z)` ∈ `SO(3)` (`det(R) = +1`, strictly non-mirroring).
   - `WorldToStored(w) = (MapOrigin - w.X, MapOrigin - w.Y, w.Z)` and `StoredToWorld(s) = Pm4CoordinateService.Pm4LocalToAdtPlacement(s)`.
2. **Umeyama (1991) 7-DOF solver (`Pm4ExactPlacementSolver`):**
   - Double-precision 3×3 symmetric Jacobi eigendecomposition on `H^T H` (≤ 30 sweeps, tol `1e-15`).
   - Full rank-3 enforces `det(V) = +1` and `det(U) = +1` (setting `S2 = -1` only inside the trace numerator when flipping `u2` to maintain `SO(3)`).
   - Coplanar rank-2 (`σ_1 > 1e-10 && σ_2 <= 1e-10`) constructs `u2 = u0 × u1` with `S2 = +1`, never mirroring flat floors.
   - Rank ≤ 1 preserves the fallback rotation and solves translation only.
3. **Trimmed ICP refinement (`RefineIcp`):**
   - Exponentially annealed inlier radius (`12.0 yd → 1.5 yd`) with trimmed closest subset (`TrimFraction = 0.75`) when `inliers >= 6`.
   - Enforces `MaxShiftYards` displacement guard (`12.0 yd`).
   - **WMO `MSUR+0x1C` Z lock:** evaluates `pos with { Z = lockedWmoPlacementZ }` when non-zero; adopts it if forward RMS ≤ `unconstrainedRms + 0.05 yd`.
   - **M2 integer `scale1024` snap & Titi verification:** tests `{ s-1, s, s+1, BakeScalePlusOne(s) }` via `Pm4TitiPlacementMath.ScaleOf` and forward `PlaceVertex` (`Wmo` or `M2Corner12`), picking lowest RMS.
   - Rejects refinement if final forward RMS does not match or improve upon initial forward RMS (`ImprovedOverInitial = false`).
4. **Backward compatibility & CLI default:**
   - Library `Pm4ProvenanceMatchOptions.EnableExact7DofRefinement` defaults to `false` so existing library tests remain unchanged.
   - CLI `MinimapLab decode-pm4-objects` enables 7-DOF refinement **by default** (`--no-refine-7dof` disables it; `--allow-wmo-scale` opts into WMO scale fitting).
   - `Pm4MatchedPlacementManifest` JSON schema stays 100% compatible with `build-map --pm4-placements`.
