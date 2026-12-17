# Epic 321 T011 — native-vs-native matcher re-run

The recorded 0.5.3 matches remain useful controls. A later audit recovered the selected
3.0.1 revision and found it contained only the Northrend `40_16` smoke tile. The complete
736-tile Northrend revision and its PAINT1 files remain on disk.
[Revision and provenance audit](paint1-restoration-review-2026-12-17.md#what-paint1-can-establish)

- **Operator run (UTC):** 2026-12-17T06:07:59Z — `written=1872` 0.5.3 tiles, `written=466` dev tiles, coarse index 215,871 rows, 6 regions matched / 9 rows, contact sheet 9 rows.
- **Agent re-run (UTC):** 2026-12-17T06:34:28Z — after the same-coordinate preference fix; identical counts, corrected ranking.

## Command

```powershell
pwsh -File wow-viewer/scripts/run-operator-runs.ps1 -Only 321T005,321T011
# then (agent, on the dumps already on disk):
cd wow-viewer/data-harvester
uv run python scripts/v319_paint_region_match.py --dev-paint-dir ../output/tmp/v319/dev-native-paint --archive ../output/zarr/donor-archive --builds 3_0_1_8303,0_5_3_3368 --maps Northrend,Azeroth,Kalimdor,Kalidar,PVPZone01,PVPZone02,Shadowfang,DeadminesInstance,RazorfenKraulInstance --donor-paint-dir ../output/tmp/v319/donor-native-all --out ../output/tmp/v319/paint-region-ledger-native
uv run python scripts/v319_paint_region_contact.py --ledger ../output/tmp/v319/paint-region-ledger-native/paint-region-ledger.parquet --dev-paint-dir ../output/tmp/v319/dev-native-paint --archive ../output/zarr/donor-archive --donor-paint-dir ../output/tmp/v319/donor-native-all --out ../output/tmp/v319/paint-region-contact-native.png --top 12
```

## Result

| Metric | Value |
|---|---|
| Coarse index rows (native) | 215,871 |
| Dev tiles read | 466 |
| Painted regions discovered | 153 |
| Regions with candidates | 6 |
| Candidate rows | 9 |
| `donor_source` | `native` for all 9 rows |

## Corrected ranking (same-coordinate preference)

Operator ground truth: dev `2_0` comes from Azeroth `2_0`, not Azeroth `31_49`. The matcher
now ranks a donor at the dev tile's own coordinate with zero offset first
(`same_coordinate=True`), demoting lookalikes at other coordinates.

| Dev tile | Top donor | Score | `same_coordinate` |
|---|---|---:|---|
| `1_0` | 0.5.3 Azeroth `1_0` | 0.9631 | True |
| `0_1` | 0.5.3 Azeroth `0_1` | 0.9817 | True |
| `0_0` | 0.5.3 Azeroth `0_0` | 0.9515 | True |
| `2_0` | 0.5.3 Azeroth `2_0` | 0.9499 | True |
| `17_33` | 0.5.3 Kalimdor `33_24` | 0.9380 | False |
| `16_33` | 0.5.3 Kalimdor `33_24` | 0.8482 | False |

Demoted lookalikes (now below the same-coordinate rows): dev `0_1` → Azeroth `0_0`,
dev `0_0` → Azeroth `0_1`, dev `2_0` → Azeroth `31_49` (score 0.9298, `same_coordinate=False`).

## Verification

| Check | Result |
|---|---|
| `uv run pytest tests/v319 -q` | **98 passed** |
| `uv run ruff check src/harvester/v319 tests/v319 scripts/v319_paint_region_match.py scripts/v319_paint_region_contact.py` | **All checks passed** |
| Agent re-run of matcher + contact sheet | exit 0, 9 rows |

## Honest limits

- The six matched regions are on authored development tiles. This run recorded no distinctive
  donor for the pre-alpha painted regions at `15_34`/`16_34`/`17_34`/`48_24`/`53_41`. Donor
  coverage limits that result.
- Same-coordinate preference is a provenance prior, not proof of byte identity; the
  masked similarity metrics are unchanged and remain in the ledger.
- No map, ADT, C# writer, training, GPU or viewer proof in this slice.
