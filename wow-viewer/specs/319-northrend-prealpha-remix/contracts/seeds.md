# Contract: Seeds (Spec 319)

**Producer**: operator / mosaic hand-labels + Spec 318 verified regions
(research [R5](../research.md))
**Consumer**: `scripts/v319_chunk_ledger.py` (`--seeds`), later the stitch plan
**Format**: JSON, UTF-8

Seeds are author-intent evidence, stronger than any matcher score: the matcher
confirms and extends them rather than discovering from zero. A seed is a
weighting (a prior toward a donor map/offset), never a constraint.

## Top-level object

| Field | Type | Required | Notes |
|---|---|---|---|
| `spec` | string | yes | `"319-northrend-prealpha-remix"` |
| `regions` | array | yes | one entry per human-verified region |

## Region entry

| Field | Type | Required | Notes |
|---|---|---|---|
| `name` | string | yes | stable label, e.g. `"dragonblight-wash"` |
| `source` | string | yes | `mosaic-hand-label` \| `spec318-verified` |
| `dev_tiles` | object \| array | yes | rect `{x_min, x_max, y_min, y_max}` (inclusive) or explicit `[[x, y], ...]` pairs |
| `donor_rev` | string | yes | zarr revision directory id (e.g. `01M9QRGXMW9T126DWCSXC910ZB`), not a build label |
| `donor_map` | string | yes | donor map name in that revision |
| `offset` | object | yes | `{dx, dy}`; donor tile = dev tile + offset |
| `weight` | number | no | prior strength 0..1, default 1.0 |

## Validation

- `dev_tiles` non-empty; coordinates within the 64×64 tile grid.
- `weight` in 0..1; `source` from the enum above.
- `donor_rev` must exist under `<archive>/revisions/` at read time.
- Overlapping regions are allowed; their priors union (a dev chunk in two
  regions gets both donor addresses on the shortlist).

## Known seeds (2026-12-16)

- Mosaic hand-labels: "Dragonblight" maroon wash (~tiles 36–44 × 34–41),
  "Lake /Intergrasp", "VCham", "Nothing".
- Spec 318 verified copied regions: Northrend +7,+19; PVPLordaeron +16,+21;
  the 28-tile verified transfer set (`transfer-plan-verified.json`).