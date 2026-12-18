# Coverage correction — the Museum corpus covers all 159 rebuild-uncovered slots (2026-12-18)

**Operator finding:** *"the tile generated was a tile we already had, in the Museum corpus, and
it's not a proper donor either."*

The 2026-12-17 coverage policy defined the "135 truly missing" tiles as WDT-indexed slots with
**neither an original root ADT nor a Spec 317 rebuild tile**. It did not count the Museum corpus
`wow-viewer/test_data/WoWMuseum/335-dev/World/Maps/development/`, which is the base the rebuild was
anchored to. Recounting against the Museum removes the entire 135-tile set.

## Recount (WDT MAIN → overlay presence)

Command: `powershell -NoProfile -ExecutionPolicy Bypass -File wow-viewer/output/tmp/development-coverage-museum-2026-12-18.ps1`
(reads the Cataclysm reversed `NIAM` chunk, 4096 × 8-byte cells; checks
`original_development`, the rebuild output and `WoWMuseum/335-dev`).

```text
wdt_tiles=1496 wdt_with_museum=1496 wdt_with_orig=352 wdt_with_rebuild=1337
uncovered_by_rebuild=159 uncovered_with_orig=24 uncovered_with_museum=159
uncovered_with_neither=0
```

| Set | Count |
|---|---:|
| WDT-indexed slots (`development.wdt`) | 1,496 |
| Present in the **Museum** corpus (`335-dev`) | **1,496 (100%)** |
| Present in `original_development` | 352 |
| Present in the Spec 317 rebuild output | 1,337 |
| Not in the rebuild output | 159 |
| — of those, with an original root ADT | 24 |
| — of those, with a Museum ADT | **159 (100%)** |
| — of those, with neither an original ADT nor a Museum ADT | **0** |

**There are no truly missing WDT-indexed tiles.** The 135-tile donor-replacement lane is void: every
tile in the list already has an authored Museum tile.

## The `42_52` tile

`development_42_52.adt` in `WoWMuseum/335-dev` (500,319 bytes; also in `335-pm4` and
`development - Copy`) is a real authored tile:

```text
map inspect: textures=3 doodadNames=33 wmoNames=4 doodadPlacements=625 wmoPlacements=8
             mcnk=256 mcly=256 totalLayers=159 maxLayers=1 mccv=256 mcvt=256 mcnr=256
```

The 0.5.3.3368 Azeroth `28_28` donor staged on 2026-12-18 had a weak match — minimap MAE 44.40
(WDL-signal match 3.0.1 `38_26` MAE 78.92) — so it is not a qualified donor for `42_52` either.
The `42_52` staging receipt is a diagnostic control only and must not be integrated.

## Guard added

`inspect development-alpha-donor-transfer` gained `--museum-root <dir>`; when the target's Museum
tile exists it refuses with `target-covered-by-museum` (exit 1, no file written).

Verified on `42_52`:

```text
Refused: "target-covered-by-museum"
Valid: false, exit 1, output not written
```

## What this means for the lane

- No donor-replacement target exists: all 1,496 WDT-indexed slots already have a Museum tile, and
  1,337 of them also have the Spec 317 rebuild tile.
- The remaining real work is not donor replacement but comparing the 159 Museum-only slots against
  the rebuild output (do they need a rebuild tile to match the rest of the map, or is the Museum
  tile the intended state?).
- `development-missing-triage` remains a valid read-only classifier, but its 135-tile input set was
  defined without the Museum corpus.

## Artifacts

- Coverage recount script: `wow-viewer/output/tmp/development-coverage-museum-2026-12-18.ps1`
- Coverage recount JSON: `wow-viewer/output/tmp/development-coverage-museum-2026-12-18.json`
- Guard check output: `Refused: "target-covered-by-museum"` on `42_52`
- Prior policy: [`rebuild-coverage-policy-2026-12-17.md`](rebuild-coverage-policy-2026-12-17.md)
- Superseded staging: [`t014-staging-42_52-2026-12-18.md`](t014-staging-42_52-2026-12-18.md)
