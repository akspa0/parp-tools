# Operator Observation — Mirrored Ironforge Approach and "Cracktown River" (2026-12-28)

**Operator finding (recorded verbatim in substance):** on the development map, a region leading to **Ironforge** was **mirrored**, and a **frozen river** was renamed **"Cracktown River"**. Of the earlier luminance pair sheet, only rows 1, 5 and 6 were anywhere close to a match by eye; the rest were not matches.

**Implication for tooling:** donor regions may be reflected (flip X, flip Y, or 180°) relative to the target, so translation-only matching misses them. Mirror/reflection modes (`none`, `flipx`, `flipy`, `rot180`) were added to `macro-restore` ([receipt](macro-restore-mirror-2026-12-28.md)) with the reflected donor patch rendered in `macro-match-pairs.png` for visual verification. Mirrored `--apply` intentionally skips donor ADT copying (`skippedMirroredDonorAdts`) rather than emitting a wrong-orientation ADT.

**Current status:** the structural + mirror run over all 43 populated 3.0.1 / 0.5.3 donor maps produced 3 selected regions (`output/tmp/macro-restore-mirror-2026-12-28/macro-match-pairs.png`): Azeroth 301 `none` r=0.657, Kalimdor 053 `flipx` r=0.550, Kalimdor 053 `none` r=0.512. None shows a convincing terrain alignment by eye, so **`macro-restore --apply` remains blocked**. The Ironforge / Cracktown River mirrored region has not yet been located by the automated matcher.

**No matching criteria or regeneration procedure are fixed by this note.**
