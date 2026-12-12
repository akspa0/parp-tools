# Spec 315 evidence

Receipt fragments for the Donor Brush / Prefab Terrain Matcher (§9.2 governance).

## Output root

All generated artifacts — match ledgers (`cell-matches.json`), transform histograms, brush libraries
(`brush-library.json`), candidate JSON and transferred ADTs — live under the project-managed output
root `wow-viewer/output/exports/donor-brush-matcher/`. This satisfies AGENTS §5 write containment;
any `--out` override must stay inside the repository or an operator-supplied project root.

## Receipt naming

- `p0-mirror-pair-*.md` — P0 proof-harness receipts on the Stonetalon↔Wetlands/Grim Batol mirror
  pair (S1): transform histogram and WDL-anchor MAE.
- `p5-transfer-*.md` — P5 review-gated transfer receipts (S3/S4): gate results, two-run SHA-256 and
  provenance rows.

Each receipt records inputs, SHA-256 fingerprints, counts, gate results and the exact commands with
exit status. Builds and unit tests never prove runtime, visual, FPS, audio or client behaviour; those
claims stay operator-owned.
