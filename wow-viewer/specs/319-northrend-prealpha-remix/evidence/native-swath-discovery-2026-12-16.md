# Native-resolution MCAL/MCLY swath discovery — receipt (2026-12-16)

**Purpose**: land Spec 319 Amendment A3 — the operator's corrected unit: *native 64×64 MCAL per
chunk + full MCLY layer stack (texture IDs/flags/alpha), contiguous blocks at constant offset, no
minimap gate*. This supersedes A2's 16×16 quantised single-key matcher. No resizing, no
quantisation, no single hash, no minimap gate, no zarr primary signal, no writer change.

## What changed

| File | Change |
|---|---|
| `tools/inspect/WowViewer.Tool.Inspect/AdtNativePaintDumpSupport.cs` | NEW. `adt native-paint-dump` writes deterministic `PAINT1` binaries: 6-byte magic + int32 tileX/tileY/chunkCount=256, then 256 chunks in `chunkY*16+chunkX` order; each chunk = int32 layerCount (0..4) then per layer int32 textureId/flags/alphaMapOffset/effectId + **4096 raw uint8 alpha bytes** (native 64×64, zeros when no decoded alpha). Directory mode prefers the `_tex0.adt` companion (where dev alpha lives) and skips `_tex0`/`_obj0` siblings. A bounded `--client/--map/--tiles` mode reads donor ADTs straight from client MPQs through `MpqArchiveCatalog` — no extraction scripts, no downsampled fallback. |
| `tools/inspect/WowViewer.Tool.Inspect/Program.cs` | `case "native-paint-dump":` after `alpha-dump` + one usage line. No other edits. |
| `data-harvester/src/harvester/v319/native_swaths.py` | NEW. Strict PAINT1 parser; lossless `chunk_paint_signature` = ordered `(texture_id, flags, alpha bytes)` per layer; `alpha_mae`/`texture_agreement`/`paint_score`; 4-connected seed-anchored `discover_native_swaths` (exact by default, documented tolerance option); `build_donor_paint_index`; `query_native_swath` with constant-offset verification and deterministic ranking. No minimap/zarr/water gate anywhere. |
| `data-harvester/scripts/v319_native_swath_match.py` | NEW CLI: `--dev-paint-dir --donor-paint-dir --out --min-chunks --min-score --alpha-mae-tolerance --top --limit --tiles`. Writes `native-swath-ledger.parquet` + `native-swath-summary.json`; every row carries `signal_source="native-paint1-64x64-mcal-mcly"`. Empty donor dir → exit 2 with `inspect adt native-paint-dump` guidance (no silent zarr fallback). |
| `data-harvester/scripts/v319_native_swath_contact.py` | NEW CLI: per-layer native 64×64 dev-vs-donor alpha pairs with texture-ID, score, offset and uniform-alpha labels. Borders make uniform-255 maps visible. |
| `data-harvester/tests/v319/test_native_swaths.py` | NEW: 7 tests — binary round-trip, no-resizing invariant, layer-stack equality/scoring, swath discovery, constant-offset query, water-tile no-minimap case (signature introspection), malformed-binary rejection. |

`src/harvester/v319/swaths.py` (A2) and `v316/pastes.py` were **not** modified — A2 stays as a
superseded artifact. No C# writer, spec, memory-bank or viewer file touched.

## Verification

| Command | Exit | Result |
|---|---:|---|
| `dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug` | 0 | **0 errors**, 72 pre-existing warnings in unrelated files. |
| `dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- adt native-paint-dump --input-dir wow-viewer/test_data/original_development/World/Maps/development --output-dir wow-viewer/output/tmp/v319/dev-native-paint` | 0 | `native-paint-dump: written=466 skipped=0 out=wow-viewer/output/tmp/v319/dev-native-paint` |
| Independent PAINT1 parse of `development_0_0_paint.bin` | 0 | magic `PAINT1`, tile 0,0, chunkCount 256, len 3,187,842; layer-count distribution `{1:53, 2:17, 3:56, 4:130}`; 775 layers, **518 with non-zero alpha**; consumed == file length (exact, no trailing bytes). |
| `adt native-paint-dump --client <3.0.1.8303 root> --map Northrend --tiles <12 tiles> --output-dir .../donor-301-native` | 0 | `written=11 skipped=1` (only `30_56` absent). All 11 parse exactly; 197–595 non-zero alpha layers per tile. |
| Wider donor probe (56 requested) + merge | 0 | `written=20 skipped=36`; merged donor set = **29 native 3.0.1 Northrend tiles**. |
| `cd wow-viewer/data-harvester && uv run pytest tests/v319 -q` | 0 | **78 passed** (7 new + 71 existing A2 tests). |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v319 tests/v319 scripts/v319_*.py` | 0 | `All checks passed!` |
| `uv run python scripts/v319_native_swath_match.py --dev-paint-dir ../output/tmp/v319/dev-native-paint --donor-paint-dir ../output/tmp/v319/donor-301-merged --out ../output/tmp/v319/native-swath-ledger-final --min-chunks 4 --min-score 0.0` | 0 | `native-swath-match: dev_tiles=466 swaths=16 candidates=24 out=.../native-swath-ledger-final` |
| `uv run python scripts/v319_native_swath_contact.py --ledger .../native-swath-ledger-final/native-swath-ledger.parquet --dev-paint-dir ... --donor-paint-dir ... --out ../output/tmp/v319/native-swath-contact.png --top 12` | 0 | `native-swath-contact: rows=12 out=.../native-swath-contact.png`; PNG 54 KB, 592×1216. |

Client root used for donor proof (runtime input, never in source):
`H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft` (build 3.0.1.8303).

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Native 64×64, no resizing | PAINT1 parser rejects any layer whose alpha is not exactly 4096 bytes; `test_no_resizing_invariant` plants a single pixel at (63,63)=255 and asserts byte-exact survival. Independent parse of a real dump consumed exactly 3,187,842 bytes with 4096-byte layers. |
| Full MCLY stack, not one hash | `chunk_paint_signature` is an ordered tuple of `(texture_id, flags, alpha)` per layer; `alpha_map_offset`/`effect_id` are retained on `NativeLayer` for round-trip but excluded from the paint authority (provenance fields). `test_binary_round_trip` asserts every field survives. |
| Contiguous blocks at constant offset | `discover_native_swaths` grows 4-connected blocks; `query_native_swath` requires every swath member to map in-bounds to a matching donor stack under one `(dev_row-donor_row, dev_col-donor_col)` translation. Synthetic test recovers the exact offset; oversized swath returns no candidate. |
| No minimap gate | `query_native_swath` signature has no minimap/corr parameter; `test_water_tile_no_minimap_needed` introspects the signature and matches a "water" tile on paint alone. No minimap file is read by either CLI. |
| No zarr primary signal | Both CLIs read only `*_paint.bin`; the match CLI exits 2 if the donor dir has no dumps. Zarr `alpha_256`/`mcly_texture_ids` are 16×16 downsampled and explicitly documented as unacceptable here. |
| Determinism | Sorted path enumeration, sorted chunk order, `(-score, -matched, mae, donor, offset, chunk)` candidate rank, `(-chunk_count, signature repr, rect)` swath sort, fully sorted ledger rows. |

## Bounded real run

- **Dev dumps**: 466 tiles (`output/tmp/v319/dev-native-paint`).
- **Donor dumps**: 29 native tiles from 3.0.1.8303 Northrend (`output/tmp/v319/donor-301-merged`).
- **Swaths discovered**: 16 (all ≥ 4 chunks, exact lossless equality); 3 swaths produced candidates.
- **Candidate rows**: 24, all `score=1.0`, `alpha_mae=0.0`, `texture_agreement=1.0` — byte-exact native paint matches at constant offsets.
- **Top donor maps**: `Northrend_40_16_paint.bin` — 24/24 rows. (Earlier 11-tile donor set: `Northrend_41_20` 21 rows, `Northrend_42_20` 3 rows.)
- **Dev tiles with candidates**: `17_34` and `53_41`; e.g. dev `17_34` → `Northrend_40_16` at offset `(-11,-15)`, 5/5 chunks.
- **Ledger**: `output/tmp/v319/native-swath-ledger-final/native-swath-ledger.parquet`; summary
  `output/tmp/v319/native-swath-ledger-final/native-swath-summary.json`.
- **Contact sheet**: `output/tmp/v319/native-swath-contact.png` (top 12 rows, per-layer 64×64 dev vs donor + labels).

## Honest limits

- **All 24 candidates are ONE signature**: layer 0 `(tid=0, flags=0, alpha all 0)` + layer 1
  `(tid=1, flags=768, alpha all 255)`. This is uniform generic paint, **not** a fractal brush
  pattern. The contact sheet labels it `[uniform alpha=0]` / `[uniform alpha=255]` so this is
  visible rather than hidden. The matcher works; the cross-build evidence it found so far is the
  trivial case.
- **Tolerance path found nothing**: a 7-tile probe at `--alpha-mae-tolerance 0.05 --min-score 0.5`
  discovered 22 swaths but 0 candidates. The query does scan all donor signatures in tolerance
  mode; the zero is a real absence, not an index bug. The run is slow (~5 min for 7 tiles) because
  MAE is computed over 4096 bytes per comparison, so it was not scaled to 466 tiles.
- **Texture IDs are build-specific indices** into each build's MTEX. Exact cross-build equality
  therefore favours the generic 0/1 IDs; distinctive brush paint with different texture-ID
  assignments will not match under the current "same texture-ID sequence" rule. This is a
  deliberate consequence of the operator's specified unit, not a bug.
- Only 16 swaths exist across 466 dev tiles under exact equality (6,926 painted chunks, 5,912
  distinct signatures, 21 signatures occurring ≥4 times). The native signal is highly specific —
  that is the point of the correction, but it means a wider donor corpus is needed for more hits.
- No training, GPU, viewer verdict or real-client runtime proof in this slice. No ADT/WDT/WDL was
  written.

## Next bounded step

Operator eye-review of `output/tmp/v319/native-swath-contact.png` to confirm that the 24 generic
matches are real but non-distinctive. Then either (a) widen the 3.0.1 donor dump to the full
Northrend tile set to look for non-uniform brush signatures, or (b) authorise a documented
amendment relaxing the texture-ID-sequence requirement for the tolerance path so cross-build
brush patterns can be scored on alpha alone. No writer change until a placement set is signed off.
