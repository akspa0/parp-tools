# Feature Specification: Pre-Alpha Northrend Remix Map

**Operator correction, 2026-12-17.** The current restoration target is `development`, based on
`original_development`. The terrain and paint work below remains evidence for matching and donor
transfer. Assembly of a separate `northrend_prealpha` map is historical.
[Corrected scope and bounded development target](../321-epic-native-client-signal-path/evidence/development-target-correction-2026-12-17.md)

## Amendment A6 — paint-region matching: match the painted region, score the painted footprint, index the whole corpus (2026-12-17)

Operator: "our current matcher is a pile of shit, please for the love of christ, just look at this
with fresh eyes, look at the data and its structure and come up with a fresh method of patching
and matching and everything else."

Diagnosis ([evidence](evidence/fresh-eyes-diagnosis-2026-12-17.md)): the A5 canvas matcher scores
MAE over the whole 256×256 canvas, so it matches **absence** (shared zeros), not presence — its
top candidate is 15/16 empty chunks. The dev paint is sparse (57 of 466 tiles, 6,926 of 119,296
chunks) and is **not** byte-identical to the donor paint (exact chunk-signature overlap = 1
generic blanket). The matcher indexes 20 donor tiles (0.4% of the 3.0.1 `alpha_256` corpus); the
0.5.3 archive is not dumped at all. The US1 exact-hash ledger is dominated by generic signatures
(92% of scored rows → one donor tile, Azeroth `25_56`). The patching pastes per-chunk donor chunks
into a flat lattice and copies whole donor tiles on the "byte-copy fast path".

**Corrected approach** ([ADR 319 paint-region matching](../../docs/architecture/adr-319-paint-region-matching-2026-12-17.md)):

1. **Unit = painted region** (4-connected component of painted chunks; 92 in the dev map), not a
   fixed 4×4 window and not an identical-chunk swath.
2. **Descriptor = masked, layer-agnostic, native-resolution** alpha field + gradient orientation
   histogram; normalized; translation/rotation/scale-invariant. Similarity is computed **only over
   the painted footprint** (masked MAE, masked correlation, mask IoU, density ratio), never over
   the whole canvas. Density gate ≥ 20%; region size ≥ 1 chunk.
3. **Index = whole corpus** (3.0.1 + 0.5.3 + 2.0.0) coarse index from zarr `alpha_256`; fine
   verification from native 64×64 paint.
4. **Matching = coarse-to-fine, translation-invariant, multi-signal**: masked similarity gates
   (`mask_iou ≥ 0.5`, `masked_corr ≥ 0.7`, `density_ratio ∈ [0.5, 2.0]`); height/normal/minimap/WDL
   are corroboration score components, not hard gates (A3). RANSAC-like offset consensus across
   the region's stamps.
5. **Patching = region paste**: base = the dev tile's existing terrain (real) or flat at the WDL
   anchor (blank); the matched region replaces the corresponding chunks; Z-fit; feather; MCNK
   position relocation (ADR 319); provenance in the manifest.
6. **Assembly = the existing `northrend_prealpha` map folder** (WDT/WDL/ADTs/minimaps).

A2–A5 matchers are demoted to evidence artifacts; their ledgers stay on disk. **Bounded
implementation landed 2026-12-17** ([receipt](evidence/paint-region-bounded-2026-12-17.md)):
`harvester/v319/paint_regions.py` + `v319_paint_region_match.py` / `v319_paint_region_contact.py`
+ 11 tests; 466 dev tiles → 153 regions → 18 matched (113 rows) against 3.0.1 Northrend + 0.5.3
all maps (561,097 coarse-index rows). Real large-region matches: dev `1_0` → 0.5.3 Azeroth `1_0`
(36/38 consensus), dev `0_1`/`0_0` → 0.5.3 Azeroth `0_0`/`0_1` (188–198/201), dev `2_0` → 0.5.3
Azeroth `2_0`/`31_49` + 3.0.1 Azeroth `31_49` (242–252/253, agrees with the Spec 318 minimap
match). 16 ambiguous 2-chunk generic regions flagged `distinctive=false`. pytest 96/96, ruff
clean. No map/ADT/writer/training/GPU/viewer proof in this slice.

## Amendment A5 — the unit is the assembled alpha canvas, not the identical chunk (2026-12-16)

Operator: "it's literally blank and black tiles with no data. what the fuck use is this?!"

Root cause of A2–A4: `discover_swaths` groups chunks with **identical** alpha signatures. That
can only find repeated flat chunks (all-zero / all-255 blankets) — the blank/black contact sheet.
A real brush pattern is a **shape spanning chunks**: a road enters chunk (0,0) from the left,
continues through (0,1), curves in (1,1). Each chunk's 64×64 alpha is *different*, but assembled
into a canvas they form a recognizable road. Matching identical chunks is structurally incapable
of finding this.

**Corrected approach**: assemble a window of chunks (e.g. 4×4) into a native-resolution alpha
canvas per layer (4×4 × 64×64 = 256×256), then match that **canvas shape** against donor canvases
at every position. The unit is the assembled pattern, not the identical chunk. Uniform all-zero /
all-255 layers carry no shape and are excluded from the canvas. Texture IDs remain provenance
only (A4); no minimap gate (A3); no resizing (A3).

A2–A4 matchers are superseded as placement authorities; they remain as evidence artifacts only.

## Amendment A4 — texture IDs are provenance only; match on alpha-mask layer patterns (2026-12-16)

Operator: "texture ID's only play into things if we care about the textures, but we currently are
only caring about the patterns in the alpha mask layers, not the fucking textures, which we really
cannot do anything with, without synthesizing minimaps for every alpha mask layer for every donor
tile."

The A3 matcher required same texture IDs across builds — wrong. MTEX indices are build-specific
and irrelevant to the brush pattern. **Corrected rule**: the swath signature is the **alpha-mask
layer patterns only** — per chunk, the ordered list of native 64×64 MCAL alpha maps (layer count,
per-layer alpha bytes, and layer flags if they affect paint). Texture IDs are recorded as
provenance in the ledger but are **excluded from equality and scoring**. Cross-build matching is
therefore possible: the same fractal brush paint has the same alpha pattern regardless of which
MTEX slot the build assigned it.

Synthesizing a minimap per alpha-mask layer per donor tile is explicitly out of scope (a possible
future minimap-decompiler model lane, not this feature).

## Amendment A3 — operator correction: native MCAL/MCLY, no resizing, no minimap gate (2026-12-16)

The operator rejected the first swath matcher: "it is all kinda of resized, which does not happen
with real data. plus, you're obsessed with a single object or some shit, which is not the
mcal/mcly data at all, and you're also obsessed with water tiles that contain no minimap data to
really discern what's under the water. you do not comprehend what the fuck it is I'm asking for."

Three concrete errors in the A2 implementation:
1. **Resizing**: `AdtAlphaDumpSupport` downsamples native 64×64 MCAL alpha to 16×16 per chunk in
   the 256×256 tile grid. The fractal brush pattern is encoded at native 64×64; downsampling
   destroys it. Matching must use native-resolution MCAL, not the resized tile grid.
2. **Single-object hash**: `chunk_alpha_signature` quantises a chunk to one 16×16×4 key, collapsing
   the MCLY layer stack (texture IDs, layer flags, per-layer alpha maps) into one signature. The
   operator wants the **MCAL/MCLY layer structure** — the actual paint — not one hash per chunk.
3. **Minimap gate on water**: minimap crop correlation was the acceptance gate. On water tiles the
   minimap shows only water; the paint underneath is invisible, so the gate rejects valid matches
   and is not evidence of anything. Minimap must not gate swath acceptance.

**Corrected approach**: discover swaths from the **native MCAL/MCLY layer stack** — per chunk, the
MCLY texture IDs + flags + 64×64 alpha maps, at native resolution, with no downsampling and no
single-key quantisation. A swath is a contiguous block of chunks whose **layer stacks** match a
donor block at a constant offset. Minimap is optional corroboration for non-water tiles only,
never an acceptance gate. Water tiles match on paint alone.

This supersedes Amendment A2's implementation (the 16×16 quantised-key swath matcher). The
paste atlas must be rebuilt or queried at native MCAL/MCLY resolution if the existing
`pastes-alpha` atlas is 16×16-keyed.

## Amendment A2 — operator verdict: per-chunk matching is nonsense; match swaths (2026-12-16)

The operator's viewer verdict on the relocated 34-tile assembly: "this is really the only result
that is actually correct in that whole thing... you still are not matching against parts of tiles
and then placing just that part, or parts of swaths, and then just that paste. There's a lot of
nonsense matches that are not matches to the minimaps nor what I think are matches by my eye."

Measured evidence supports the verdict: 92% of the 16,510 scored chunks went to a single generic
donor tile (Azeroth 25_56); 16,299 chunks were flagged `inconsistent_region`; 702 were contested
(mcvt-vs-alpha disagreement); and the only correct output was the byte-exact whole-tile copy.
The per-chunk exact-hash ledger is not a swath matcher.

**Corrected approach**: match **contiguous multi-chunk swaths** (pastes) — a block of chunks whose
alpha paint, height shape and minimap crop all agree with one donor block at one constant offset —
and place **only the matched swath** into the target tile, leaving the rest as declared holes.
The Spec 318 paste atlas (`v316/pastes.py`, `blocks.parquet`, `macro_blocks`) is the index to use;
the operator's eye-verified swaths are the ground truth the matcher must reproduce. Per-chunk
exact-hash hits are evidence only, never a placement decision on their own.

This supersedes the US1 ledger's `ChunkVerdict` as the placement authority; it becomes a
candidate source for swath discovery. US2's stitch plan must consume swath placements, not
per-chunk votes.

**Feature Branch**: `319-northrend-prealpha-remix`

**Created**: 2026-12-16

**Status**: Draft

**Input**: User description: "try to piece together the northrend pre-alpha map from simply the
data that does exist of development, and the whole data corpus, as a new map. lots of the
minimaps exist in the development and 3.0.1 builds, we can probably ascertain what parts of
development were parts of this map, and rebuild it as a bizarre blender/remix experiment for the
tooling." Reference image: the BlizzCon 2003 "Northrend Sneak Peek" zone map (yellow = revealed
pre-alpha zones — Crystalsong, Borean Tundra, Dragonblight, Grizzly Hills, Howling Fjord and
neighbours; gray/black = unrevealed or placeholder).

## User Scenarios & Testing *(mandatory)*

### Amendment A1 — chunk-level matching and stitching (operator directive, 2026-12-16)

The operator's verdict on the tile-level work: "it also looks like we did full tiles only and not
chunks — if we could figure out how to stitch all the regeneration stuff we have to do this right,
then we'd have the best damn tool for resorting the tiles back into these early development maps."

The unit of matching and assembly therefore drops from the tile to the **chunk** (16×16 chunks per
tile). The donor archive already stores per-chunk signals (height shape, normals, alpha paint,
texture layer masks), so:

- **US1 (identify)** gains a chunk-level pass: every chunk of every development tile gets a ledger
  row — which corpus chunks match its height shape / normals / alpha paint, in which donor map, at
  what score. Tile-level matches become aggregates of chunk-level evidence instead of the only
  evidence.
- **US2 (assemble)** gains a stitching stage: a tile is assembled from its matched chunks
  (consensus across evidence sources when they agree; a named conflict policy when they don't),
  with per-chunk coverage tracked. A tile is complete when all 256 chunks have a sourced chunk or
  an explicit hole marker.
- The mosaic (US0) gains a chunk-level view: per-chunk state maps showing which chunks are
  evidenced, contested, or holes — the "photoshop reconstruction" at working resolution.

Success criterion added: for any chunk in the assembled map, the manifest names its source
(donor map, tile, chunk, score) or its explicit hole marker.

---

### User Story 0 — The mosaic reconstruction (Priority: P1)

As the operator, I want the development map's minimap tiles stitched into a whole-map mosaic
(some tiles original, some regenerated) so it can be compared against the BlizzCon sneak-peek
image and the pre-alpha Northrend parts of the development map can be identified by eye and by
matcher alike.

The development minimaps are not just terrain pictures: the mosaic reveals hand-drawn zone
annotations and colour washes left in the dev map (visible labels include "Dragonblight",
"Lake Intergrasp", "VCham", "Nothing") — the authors' own pre-alpha Northrend workspace. The
mosaic is both the reconstruction canvas and an evidence source.

**Why this priority**: it is the cheapest, most direct way to see what the development map
actually contains, and it produces the shared reference every later story checks against.

**Independent Test**: render the mosaic from the minimap set; a human can locate the
Northrend-like regions and the hand-written zone labels in it without any matching run.

**Acceptance Scenarios**:

1. **Given** the development minimap set, **When** the mosaic renders, **Then** every available
   tile appears at its grid position, with a state-coloured variant (real / regenerable /
   missing) alongside.
2. **Given** the mosaic, **When** it is compared with the sneak-peek image, **Then** candidate
   pre-alpha Northrend regions can be marked on the mosaic and carried into the ledger as
   human-verified seeds.

---

### User Story 1 — Identify the pre-alpha Northrend material (Priority: P1)

As the operator, I want every tile in the development map and in the donor corpus that belongs to
pre-alpha Northrend identified with evidence, so the remix is assembled from proven material
instead of guesswork.

The development map already contains whole tiles copied from shipping maps (Spec 318 discovery:
minimap matches up to 0.997, clustered into copied regions with constant offsets). The same
matching machinery, pointed at Northrend-era signals in the development map and at the 3.0.1 /
3.3.5 / 0.5.3 corpus, produces a tile ledger: which development tiles are Northrend-derived, which
corpus tiles they correspond to, at what offset, and with what confidence.

**Why this priority**: without a defensible tile ledger the remix is fabrication; every later
story consumes this ledger.

**Independent Test**: run the identification pass and inspect the ledger + contact sheet; each
ledger row carries a match score, an offset, and a provenance source that can be spot-checked
visually.

**Acceptance Scenarios**:

1. **Given** the development map's real-terrain tiles and the corpus minimap sets, **When** the
   identification pass runs, **Then** every Northrend-candidate tile has a ledger row with donor
   map, donor tile, offset, match score at 32×32 and at full resolution, and a named rejection
   reason where it fails.
2. **Given** the ledger, **When** the contact sheet is rendered, **Then** each candidate row shows
   the development minimap beside its donor minimap so a human can confirm or reject it.
3. **Given** a copied region in the ledger, **When** its members are checked, **Then** the region
   is internally consistent (neighbouring dev tiles map to neighbouring donor tiles in the same
   donor map), and inconsistent members are flagged rather than silently included.

---

### User Story 2 — Assemble the remix map (Priority: P2)

As the operator, I want the identified tiles assembled into a new, viewer-loadable map
(working name `northrend_prealpha`), keeping the tiles' original relative arrangement, so the
pre-alpha Northrend exists as a walkable map rather than a spreadsheet.

The assembly preserves the relative geometry the evidence gives us: copied regions carry constant
offsets, so the tiles' positions relative to each other are known exactly. Tiles are placed on the
new map's grid at their evidence-derived relative positions; gaps (tiles with no evidence) are
left as declared holes or filled from the corpus donor tile at the mapped position, per the
assembly policy in force for the run. The output is a complete map folder (WDT, WDL, ADTs,
minimaps) that the viewer can load like any other map.

**Why this priority**: this is the deliverable the operator asked for; it depends on US1's ledger
but is independently demonstrable once any non-empty ledger exists.

**Independent Test**: run the assembly on a bounded tile set and load the result in the viewer;
the assembled map shows the placed tiles at their expected relative positions with no missing
chunks.

**Acceptance Scenarios**:

1. **Given** a verified tile ledger, **When** the assembly runs, **Then** the output map folder
   contains a WDT covering the placed tile span, a WDL consistent with the placed terrain, one
   ADT per placed tile with all 256 chunks written, and a minimap per placed tile.
2. **Given** the assembled map, **When** every output ADT is validated, **Then** all placed tiles
   pass validation with zero failed tiles.
3. **Given** two assembly runs over the same ledger and inputs, **When** the outputs are compared,
   **Then** they are byte-identical (deterministic assembly).
4. **Given** a ledger row whose evidence is below the verification gate, **When** the assembly
   runs, **Then** that tile is omitted (or hole-filled per policy) and the omission is recorded
   with a named reason — never silently filled with invented terrain.

---

### User Story 3 — Remix review loop (Priority: P3)

As the operator, I want the remix to be iterable — re-run identification with different gates,
re-assemble, and compare — so the "bizarre blender/remix experiment" can be tuned without
rebuilding the tooling.

**Why this priority**: the experiment's value is exploration; iteration cost dominates long-term.

**Independent Test**: change one gate (e.g. the full-resolution correlation threshold), re-run,
and observe the ledger/assembly change accordingly with both runs' artifacts preserved.

**Acceptance Scenarios**:

1. **Given** two identification runs with different gates, **When** their ledgers are compared,
   **Then** the differences are enumerable (added/removed tiles with reasons).
2. **Given** the assembled map, **When** the operator reviews it in the viewer, **Then** the
   verdict (accepted / rejected per tile or region) is recorded and feeds the next iteration.

---

## Requirements *(mandatory)*

### Functional Requirements

- **FR-1**: The identification pass MUST evaluate every development-map tile with real terrain and
  every corpus tile of the candidate donor maps, and emit a ledger row per candidate with donor
  map, donor tile, offset, 32×32 score, full-resolution score, and verification state.
- **FR-2**: The identification pass MUST reject a candidate whose full-resolution verification is
  below the configured gate, recording a named rejection reason (no silent inclusion).
- **FR-3**: The identification pass MUST flag copied regions whose members are internally
  inconsistent (neighbours not mapping to neighbouring donor tiles) instead of including them
  silently.
- **FR-4**: The assembly MUST emit a complete, viewer-loadable map folder: WDT, WDL, one ADT per
  placed tile (all 256 chunks written), and one minimap per placed tile.
- **FR-5**: The assembly MUST place tiles at evidence-derived relative positions (constant-offset
  regions preserved exactly); absolute placement on the new grid is a single global translation
  chosen by the assembly policy.
- **FR-6**: The assembly MUST be deterministic: identical inputs produce byte-identical outputs.
- **FR-7**: Every written artifact MUST record its provenance (source map, source tile, source
  build, match score) in a machine-readable manifest.
- **FR-8**: Terrain I/O and ADT writing MUST go through the existing C# map tooling; Python may
  orchestrate and match but never parses or writes ADT binaries.
- **FR-9**: Gaps (no-evidence positions) MUST be handled by an explicit, named policy (hole,
  flat tile, or corpus fill) recorded per position in the manifest; the default policy is hole.
- **FR-10**: No machine-local client paths in source or docs; client roots are runtime inputs.

### Key Entities

- **TileLedgerRow**: development tile, donor map/tile, offset, 32×32 score, full-resolution score,
  verification state, rejection reason, region id.
- **CopiedRegion**: donor map + constant offset + member tiles + consistency state.
- **AssemblyPlan**: ordered placement list (new-map position → source tile), gap policy per
  position, global translation.
- **RemixMapFolder**: WDT + WDL + ADTs + minimaps + provenance manifest.

### Success Criteria

- The identification ledger covers 100% of development real-terrain tiles with a verdict
  (candidate, verified, or named rejection) — no unexamined tiles.
- The assembled map loads in the viewer and every placed tile passes ADT validation with
  `missing_chunks == 0`.
- Two assembly runs over the same ledger produce byte-identical outputs.
- The operator can name, for any placed tile, its donor source and match score from the manifest.

### Assumptions

- **Layout source**: the BlizzCon 2003 "Northrend Sneak Peek" zone map is the *conceptual*
  reference (it tells us this is pre-alpha Northrend), but the tile *placement* comes from the
  evidence — the copied regions' constant offsets already encode the original relative layout.
  The remix does not attempt to geolocate zones from the photo.
- **Map name**: `northrend_prealpha` (a new map identity; the dev map and shipping maps are
  untouched).
- **Era of the placed terrain**: donor terrain comes from the 3.0.1 builds per the operator's
  standing directive; 0.5.3 and 3.3.5 sources are used for matching evidence, not terrain, unless
  the operator says otherwise.
- **Gap policy default**: holes (omitted tiles), recorded in the manifest — invented filler
  terrain is out of scope for the first iteration.
- This is an exploratory remix experiment: "wrong" placements are acceptable and expected; the
  requirement is that every placement is *evidenced and reviewable*, not that the result is
  historically correct.

### Out of Scope

- Training any model; regenerating depth maps.
- Historically authoritative reconstruction of pre-alpha Northrend (the evidence does not exist).
- Zone borders/labels from the BlizzCon photo as data (the photo is reference, not input).
- Viewer UI changes beyond loading the new map like any other map.

## Dependencies & Constraints

- Depends on Spec 318's matching machinery (`v318_minimap_donor_match.py`, full-resolution
  verification) and Spec 316's donor archive; depends on the C# map tooling for ADT/WDT/WDL
  writing (Spec 317's writer stack).
- Operator-owned: viewer verdicts, client-root configuration, any GPU work (none expected).
- Governance: receipts per landed task; `[x]` requires real output evidence.
