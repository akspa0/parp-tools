# Amendment A4 — texture IDs excluded from swath matching (2026-12-16)

**Operator**: "texture ID's only play into things if we care about the textures, but we currently
are only caring about the patterns in the alpha mask layers, not the fucking textures."

## Change

`native_swaths.py` (Amendment A4):
- `chunk_paint_signature` = `(flags, alpha)` per layer — texture IDs removed from equality.
- `paint_score` = `layer_count_agreement * (1 - alpha_mae)` — texture IDs removed from scoring.
- `_stacks_match` tolerance path compares layer count + alpha MAE only.
- Texture IDs remain on `NativeLayer` as provenance (parsed from PAINT1, written to the ledger
  via `signal_source`), but never affect a match decision.

## Result (bounded run, 466 dev tiles vs 20 native 3.0.1 donor dumps)

| | A3 (texture IDs required) | A4 (alpha patterns only) |
|---|---|---|
| Swaths discovered | 16 | 9 |
| Candidates | 24 (all one generic uniform signature) | **16** |
| Multi-chunk non-generic matches | 0 | **yes** |

Example: dev `53_41` → Northrend `32_28`, offset `(-4,+1)`, **7 chunks**, alpha MAE **0.0**,
score 1.0 — a real cross-build brush pattern that was impossible when texture IDs had to match.

## Verification

- `uv run pytest tests/v319 -q` → 78 passed; `uv run ruff check ...` → clean.
- `v319_native_swath_match.py` → exit 0, 16 candidates; `v319_native_swath_contact.py` → exit 0,
  12-row sheet at `output/tmp/v319/native-swath-contact-a4.png`.

**Next**: operator eye-review of `native-swath-contact-a4.png`; if the patterns are right, wire
the accepted swaths into the stitch plan (swath-only placement, rest holes).
