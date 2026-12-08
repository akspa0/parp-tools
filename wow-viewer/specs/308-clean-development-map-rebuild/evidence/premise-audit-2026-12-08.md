# Premise audit — is the Museum development map fake terrain? — 2026-12-08

**Type:** §9.2-style receipt. **Owning spec:** 308 (`T001`).
**Probe:** `data-harvester/scripts/map_source_audit_probe.py` (read-only).

## Question

The operator suspected the WoWMuseum 335-dev development map used as the PM4 merge base was a
"bad, fake" map. This probe compares the Museum's terrain against the real development ADTs on
every tile present in both maps.

## Method

For each tile present in both `test_data/development/World/Maps/development` (alpha split format:
reversed fourCC, absolute non-interleaved MCVT) and
`test_data/WoWMuseum/335-dev/World/Maps/development` (LK format: normal fourCC, MCVT relative to
the MCNK base height), read the 145 MCVT heights per chunk, convert both to absolute yards, and
report the per-vertex delta.

## Command and output

```
uv run python scripts/map_source_audit_probe.py
```

```
development root ADTs: 466
museum root ADTs: 2303
tiles in both maps: 405
tiles compared: 352
chunk-vertex comparisons: 13066240
  within 0.1 yd: 12821379/13066240 (0.9813)
  mean |dZ|: 0.7001 yd
  median |dZ|: 0.0000 yd
  max |dZ|: 820.0000 yd
tiles with mean |dZ| <= 0.1 yd (faithful): 330/352
tiles with mean |dZ| > 5 yd (regenerated): 9/352
tile mean |dZ| median: 0.0000 yd
worst tiles by mean |dZ|:
  25_34  mean=  70.9501  max= 731.9061 yd
  15_34  mean=  38.3973  max= 685.1253 yd
  18_34  mean=  38.2879  max= 652.9061 yd
  26_34  mean=  35.4700  max= 722.9061 yd
  48_17  mean=  13.2270  max= 451.0000 yd
  25_35  mean=   7.6334  max= 225.0820 yd
  18_37  mean=   7.5255  max= 127.9060 yd
  18_36  mean=   7.4979  max= 127.9060 yd
  18_35  mean=   7.4979  max= 127.9060 yd
  26_52  mean=   4.7275  max= 235.4821 yd
  28_36  mean=   3.1810  max= 820.0000 yd
  16_34  mean=   2.5328  max= 652.9061 yd
  51_39  mean=   1.4757  max=  25.1854 yd
  51_38  mean=   1.4655  max=  25.0000 yd
  51_37  mean=   1.4655  max=  25.0000 yd
  15_44  mean=   0.7395  max=  29.0000 yd
  26_51  mean=   0.1852  max=  25.1853 yd
  38_51  mean=   0.1238  max= 139.6745 yd
  46_51  mean=   0.1214  max= 234.5957 yd
  17_36  mean=   0.1126  max= 341.1753 yd
VERDICT: Museum terrain is a faithful copy of the development terrain
```

## Coverage facts

```
development root ADTs: 466
museum root ADTs: 2303
tiles in both maps: 405
development WDT tiles: 1496
WDT tiles in Museum: 1496
WDT tiles in dev ADTs: 352
WDT tiles missing from both: 0
dev-only tiles (not in Museum): 61  (13..24 x 53..57 plus 63_59)
```

## What this settles

- **Settles:** the Museum terrain is **not** fake. 330/352 overlapping tiles match the real
  development ADTs exactly (median |dZ| 0.0000 yd).
- **Settles:** the real defect is 9 bad tiles (`25_34`, `15_34`, `18_34`, `26_34`, `48_17`,
  `25_35`, `18_37`, `18_36`, `18_35`) plus 3 borderline (`26_52`, `28_36`, `16_34`).
- **Settles:** the Museum covers all 1,496 development WDT tiles; the dev ADT corpus supplies
  authentic terrain for 352 of them.
- **Does not settle:** the 61 dev-only tiles outside the WDT (out of scope for spec 308).
- No runtime, visual or client proof is claimed.
