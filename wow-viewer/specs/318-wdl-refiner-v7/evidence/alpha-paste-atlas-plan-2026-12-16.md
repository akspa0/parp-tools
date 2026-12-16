# Alpha-mask paste atlas — bite-sized plan (2026-12-16)

**Purpose**: break the operator's alpha-mask paste route into small, independently validatable
steps. The operator's correction: *use the alpha masks as the guidance per chunk; find donors in
the corpus that build up every other chunk, then find the macro things built from many chunks to
form big works of art / dedicated scene pieces.*

**Inputs**: `alpha_256` `(256, 256, 4)` float32 per tile (the paint), `mcly_layer_mask`
`(16, 16, 4)` float32, `mcly_texture_ids` `(16, 16, 4)` int32. Archive:
`output/zarr/donor-archive` (0.5.3 rev `01M9Q6PN7KG4SZ52Q2EQY2XEXE`, 3.0.1 rev
`01M9QRGXMW9T126DWCSXC910ZB`).

## Phase 1 — Alpha-mask signature (source)

1. **Signature function.** Add `chunk_alpha_signature(alpha, chunk)` and `alpha_key_grid(alpha)` to
   `harvester/v316/pastes.py`: 16×16×4 sub-block, quantise to 0.25, empty chunk (`max < 0.05`) → `""`.
   *Validate*: unit test stable + shape-sensitive + empty-chunk.
2. **Signal mode.** Add `signal` column to the pattern/instance schemas and a `signal="mcvt"|"alpha"`
   parameter to `build_paste_atlas`; alpha mode reads `alpha_256`, keys on the alpha signature,
   addresses `.../alpha_256`. *Validate*: unit test alpha atlas groups repeated tiles.
3. **CLI.** Add `--signal mcvt|alpha` to the `pastes` subcommand. *Validate*: `--help` parses.

## Phase 2 — Real alpha atlas build

4. **0.5.3 Azeroth alpha atlas** → `output/zarr/donor-archive/pastes-alpha-0_5_3/`.
5. **3.0.1 Northrend alpha atlas** → `output/zarr/donor-archive/pastes-alpha-3_0_1/`.
6. **Cross-era alpha rosetta merge** → `output/zarr/donor-archive/pastes-alpha/`.

## Phase 3 — Macro scene pieces

7. **Block ledger.** Write `blocks.parquet` (one row per block: rect, chunk count, pattern) and add
   `macro_blocks` (≥4 chunks) + `largest_block_chunks` to the summary.
8. **Contact sheet.** Render the top macro blocks as alpha-mask crops to
   `output/tmp/v318/alpha_macro_contact.png` for the operator.
9. **Receipt + memory bank.** Write the evidence receipt, update `activeContext.md` + `progress.md`,
   commit.

## Constraints

- No depth regeneration. No training without operator approval.
- C# owns ADT parsing; Python never reads ADT binaries.
- One concern per step; validate after each step.
