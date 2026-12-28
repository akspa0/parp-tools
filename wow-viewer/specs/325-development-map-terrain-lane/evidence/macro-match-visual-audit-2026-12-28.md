# Visual Audit of `macro-restore` Matches (2026-12-28)

**Operator finding:** the `macro-restore` matches and overlay are nonsense and do not match up to any minimaps. **Confirmed.**

## What was wrong in the first run

`output/tmp/macro-restore-match-2026-12-27/macro-matches.json` (24 regions, 6,232 raw candidates): the top r=0.985 `PVPZone04` 4×4 match had only **245 / 1,024 valid pixels (24%)** — it correlated the *layout* of a dark 2×2 square surrounded by bright tiles against a similar dark square in a PvP zone, not terrain. `MinTemplateValidFraction=0.40` / `MinJointValidFraction=0.35` allowed correlations over tiny low-information subsets.

## Tightened thresholds (committed fix, partial)

Raised `MinTemplateValidFraction` and `MinJointValidFraction` to **0.75** in [`MacroMinimapMatcher.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/MacroMinimapMatcher.cs:67). Raw candidates dropped 6,232 → **174**, selected regions 24 → **16**, and valid pixels per 4×4 window rose to 589–822 / 1,024. Build 0 errors, 207/207 tests pass. New match-only output: `output/tmp/macro-restore-match-tight-2026-12-28/`.

## Visual side-by-side audit — still not real matches

[`macro-match-pairs-tight-2026-12-28.png`](../../../output/tmp/macro-match-pairs-tight-2026-12-28.png) shows dev patch (left) vs donor patch (right) for the top 8 tightened matches:

| Donor | r | Visual verdict |
|---|---:|---|
| Kalimdor (301) | 0.831 | Similar green/brown color distribution, different terrain shapes |
| Northrend (301) | 0.726 | Dev tan/blue blocky tiles vs donor snowy city — no match |
| Stratholme Raid (301) | 0.677 | Dev green grid vs donor red/green dungeon — no match |
| Azeroth (053) | 0.674 | Dev white/blue vs donor snow/orange — no match |
| Kalimdor (301) | 0.673 | Snowy ridge + water on both sides — only plausible candidate, still unverified |
| Azeroth (053) | 0.618 | Dev patchwork vs donor snow — no match |
| Kalimdor (301) | 0.614 | Dev dark/blue vs donor tan — no match |
| Azeroth (301) | 0.601 | Dev "Nothi..." text artifact vs donor snow — no match |

**Root cause:** raw luminance NCC on 8 px/tile mosaics matches color/luminance histograms and text/UI artifacts, not terrain feature geometry. Greedy non-overlapping selection also prefers high-r 4×4 color patches over larger genuine feature alignments (the earlier Python prototype's 12×12 Northrend (+2.38, +16.0) r=0.540 visually aligned the snowy mountain range, but was rejected by higher-r 4×4 candidates).

**Status:** `macro-restore --apply` must **not** be trusted on the real corpus yet. Fixing the scoring requires structural/gradient (edge) matching, large-window preference, text/UI artifact rejection, and side-by-side dev/donor patch output in the tool itself. No matching criteria or regeneration procedure is fixed by this note.
