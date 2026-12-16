# Research: Pre-Alpha Northrend Remix Map

**Feature**: `319-northrend-prealpha-remix` | **Date**: 2026-12-16

## R1 — What chunk-level matching machinery already exists?

**Decision**: reuse the Spec 316 paste-atlas machinery (`harvester/v316/pastes.py`) as the
chunk-signature index, not a new matcher.

**Rationale**: `pastes.py` already extracts per-chunk signatures from the zarr signals —
`chunk_alpha_signature` (16×16×4 `alpha_256` sub-block, quantised) and the MCVT 145-vertex
sample (`_chunk_arrays_from_dense`) — and builds pattern→instance atlases with blocks and macro
blocks, per revision and merged cross-era. The T057 alpha query (`v318_alpha_query.py`) already
demonstrated the query direction (target chunk signature → donor ranking). The remix's chunk
ledger is the same query run over every dev chunk with all three signals.

**Alternatives considered**: a fresh embedding-based chunk index (Spec 313's Gemma embeddings) —
deferred; the exact-hash + score shortlist path is already proven and needs no new infrastructure.

## R2 — Which signals define a chunk match?

**Decision**: three evidence channels, scored independently and combined:
1. **Height shape** — MCVT 145-vertex sample, mean-removed, MAE-ranked (era-safe: shape, not
   absolute Z).
2. **Alpha paint** — quantised 16×16×4 MCAL signature (the operator's "guidance per chunk").
3. **Normals** — MCNR, when present in both source and donor (3.0.1 zarr has `mcnr` +
   `normal_mask`).

**Rationale**: height shape alone false-positives on flat chunks; alpha paint is the most
distinctive authored signal (roads/rivers/fields); normals corroborate. The T063 finding that
32×32 *minimap* matching over-matches does not transfer to chunk signatures, which are
higher-dimensional and spatially local.

**Alternatives considered**: minimap-imagery correlation at chunk level (64×64 crop) — kept as a
tie-breaker for contested chunks, not a primary channel.

## R3 — How do chunks stitch into tiles without seams?

**Decision**: reuse the proven per-chunk lattice writer pattern from Spec 315's
`DonorBrushTransfer` (write each chunk into the shared 257×257 lattice, then
`FeatherNeighbourRing` rebuilds non-written ring chunks as Coons patches with shared edges fixed).

**Rationale**: the "chunk spike" failure mode and its fix are already regression-tested
(Spec 315 receipt, 2026-12-14). Stitching is the same operation with a per-chunk donor ledger
instead of a brush match.

**Alternatives considered**: whole-tile donor copy when coverage is 100% from one donor tile
(cheaper and byte-exact — keep as the fast path; the stitcher falls back to per-chunk composition
only when coverage is mixed).

## R4 — How is a new map's WDT/WDL synthesized?

**Decision**: synthesize an LK WDT (MAID/MWMO/MHDR-free minimal v18 WDT with a tile flag bitmap)
and a WDL whose outer/inner lattice is sampled from the assembled terrain anchors; both via new
C# support built on the existing LK writer stack. Bounded first: single-region assembly before
whole-map.

**Rationale**: the dev map's own WDT/WDL cannot be copied (the remix has a different tile span);
`AdtWdlWriterSupport` and the LK ADT writer prove the format surface. The WDL is low-res and the
operator has repeatedly called it unreliable — a sampled WDL is acceptable for a remix map.

**Alternatives considered**: reusing the dev map's WDL verbatim — rejected: it would disagree
with the assembled terrain exactly like the original did.

## R5 — What are the human-verified seeds?

**Decision**: seed the ledger from the mosaic's hand-drawn annotations — the "Dragonblight"
maroon wash (~tiles 36–44 × 34–41), "Lake /Intergrasp", "VCham", "Nothing" — plus the Spec 318
verified copied regions (Northrend +7,+19; PVPLordaeron +16,+21; the 28-tile verified transfer
set).

**Rationale**: these are author-intent evidence, stronger than any matcher score; the matcher
confirms and extends them rather than discovering from zero.

## R6 — Object placements in the remix

**Decision**: chunk-level terrain stitching carries terrain/alpha/normals; object placements
(MDDF/MODF) come only from whole-tile donor copies (byte-exact fast path) until the zarr
`mddf`/`modf` signal gap (T063 finding) is re-harvested. Recorded as a named limitation.

**Rationale**: the zarr placement signals read 0 for all donor maps (signal gap); fabricating
placement transfer at chunk level without signals would be invention.

## R7 — Determinism and provenance

**Decision**: every stage writes deterministic artifacts (sorted keys, stable row order); the
stitch plan is the single input to the C# writer; two-run SHA-256 equality is the gate; the
manifest carries per-chunk source (rev, map, tile, chunk, score) or hole marker.

**Rationale**: matches the governance receipts standard and the Spec 317/318 determinism gates.
