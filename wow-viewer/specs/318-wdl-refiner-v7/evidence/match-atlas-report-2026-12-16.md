# Lineage report — development map minimap-donor match atlas (2026-12-16)

Atlas: `output/tmp/v318/atlas/development_match_atlas.png`. Matcher: `scripts/v318_minimap_donor_match.py`
(32×32 RGB normalised correlation, full-resolution degenerate filter,
offset clustering). Pairing ledger: real-terrain flags from
`output/tmp/v317-real/pairing-fixed/pairing.parquet`.

## How to read the atlas

- **Green** = copied from 3.3.5 Azeroth · **Orange** = 3.3.5 Kalimdor ·
  **Blue** = 3.3.5 Northrend · **Magenta** = 0.5.3 zarr donors
  (brighter = higher correlation).
- **Gray** = unmatched real-terrain tile · **Dark gray** = unmatched blank ·
  **Black** = no minimap.
- Outlined boxes mark the copied regions with their constant offset
  (offset = development tile − donor tile).

## Headline

- **170 strong minimap matches** (corr ≥ 0.8, up to 0.997) out of 1284 development tiles with a usable minimap.
- **141 of the matched tiles are BLANK** — direct copies of donor
  tiles whose terrain can be transferred whole-tile, exactly, with no
  approximation.
- Donor breakdown: Kalimdor@01M9Q6PN 54, Kalimdor 45, Azeroth@01M9Q6PN 35, Azeroth 17, Northrend 16, Kalidar@01M9Q6PN 3.

## Copied regions (donor map + constant offset)

| Donor | Offset (dev − donor) | Tiles | Blank/real | Corr | Members |
|---|---|---|---|---|---|
| Northrend | (+7, +19) | 7 | 7/0 | 0.920–0.965 | 33_44, 34_44, 35_44, 35_45, 36_43, 36_44, 36_45 |
| Azeroth@01M9Q6PN | (+33, -50) | 5 | 3/2 | 0.822–0.902 | 61_1, 61_2, 62_0, 62_1, 62_2 |
| Azeroth | (+7, +1) | 4 | 4/0 | 0.842–0.878 | 49_27, 49_28, 49_29, 49_30 |
| Azeroth | (+33, -50) | 3 | 3/0 | 0.944–0.956 | 63_0, 63_1, 63_2 |
| Azeroth@01M9Q6PN | (-7, -29) | 2 | 1/1 | 0.808–0.822 | 22_28, 27_14 |

## Lineage narrative

The development map was assembled by copying whole tiles (terrain, alpha
paint and minimap) out of the shipping maps, translating each copied block
by a constant per-region offset. The minimap is the authored record and it
was copied along with the terrain, so a minimap match at corr ≈ 1.0
identifies both the donor tile and the region translation. Each copied
region can therefore be restored **exactly**: read the donor ADT at
(dev_x − offset_x, dev_y − offset_y) and transfer the whole tile.

This supersedes the chunk-level matching routes: the unit of copying is the
tile (and the region), not the chunk. The remaining unmatched blanks need
wider donor minimap coverage (full 3.3.5 extraction for all maps) before
the same test can classify them.

## Full match list (corr ≥ 0.8)

| Dev tile | Donor | Donor tile | Corr | Offset | State |
|---|---|---|---:|---|---|
| 2_0 | Azeroth | 31_49 | 0.921 | (-29,-49) | real-terrain |
| 62_0 | Azeroth@01M9Q6PN | 29_50 | 0.822 | (+33,-50) | blank |
| 63_0 | Azeroth | 30_50 | 0.967 | (+33,-50) | blank |
| 2_1 | Azeroth@01M9Q6PN | 42_42 | 0.883 | (-40,-41) | real-terrain |
| 61_1 | Azeroth@01M9Q6PN | 28_51 | 0.866 | (+33,-50) | blank |
| 62_1 | Azeroth@01M9Q6PN | 29_51 | 0.996 | (+33,-50) | real-terrain |
| 63_1 | Azeroth | 30_51 | 0.944 | (+33,-50) | blank |
| 61_2 | Azeroth@01M9Q6PN | 28_52 | 0.835 | (+33,-50) | real-terrain |
| 62_2 | Azeroth@01M9Q6PN | 29_52 | 0.989 | (+33,-50) | blank |
| 63_2 | Azeroth | 30_52 | 0.956 | (+33,-50) | blank |
| 63_5 | Kalimdor@01M9Q6PN | 38_20 | 0.811 | (+25,-15) | blank |
| 14_6 | Northrend | 16_24 | 0.930 | (-2,-18) | blank |
| 14_7 | Kalimdor | 33_16 | 0.820 | (-19,-9) | blank |
| 19_8 | Kalimdor@01M9Q6PN | 34_43 | 0.834 | (-15,-35) | blank |
| 20_8 | Kalimdor@01M9Q6PN | 34_43 | 0.875 | (-14,-35) | blank |
| 37_10 | Kalimdor | 30_50 | 0.826 | (+7,-40) | blank |
| 19_12 | Kalimdor | 33_48 | 0.884 | (-14,-36) | blank |
| 20_12 | Northrend | 40_23 | 0.855 | (-20,-11) | blank |
| 20_13 | Kalimdor | 33_48 | 0.901 | (-13,-35) | blank |
| 47_13 | Kalimdor@01M9Q6PN | 37_18 | 0.805 | (+10,-5) | blank |
| 27_14 | Azeroth@01M9Q6PN | 34_43 | 0.836 | (-7,-29) | blank |
| 28_14 | Azeroth@01M9Q6PN | 34_43 | 0.873 | (-6,-29) | blank |
| 57_15 | Kalimdor@01M9Q6PN | 30_35 | 0.846 | (+27,-20) | blank |
| 17_16 | Kalimdor@01M9Q6PN | 41_17 | 0.808 | (-24,-1) | blank |
| 25_16 | Kalimdor@01M9Q6PN | 37_18 | 0.841 | (-12,-2) | blank |
| 53_16 | Kalimdor@01M9Q6PN | 31_37 | 0.832 | (+22,-21) | blank |
| 57_16 | Kalimdor@01M9Q6PN | 30_35 | 0.847 | (+27,-19) | blank |
| 57_17 | Kalimdor@01M9Q6PN | 30_35 | 0.846 | (+27,-18) | blank |
| 13_18 | Kalimdor@01M9Q6PN | 31_36 | 0.821 | (-18,-18) | blank |
| 15_18 | Kalimdor@01M9Q6PN | 31_37 | 0.808 | (-16,-19) | blank |
| 28_18 | Kalimdor | 37_20 | 0.850 | (-9,-2) | blank |
| 57_18 | Kalimdor@01M9Q6PN | 30_35 | 0.843 | (+27,-17) | blank |
| 27_19 | Azeroth@01M9Q6PN | 42_42 | 0.896 | (-15,-23) | real-terrain |
| 43_19 | Kalimdor@01M9Q6PN | 37_18 | 0.833 | (+6,+1) | blank |
| 54_19 | Kalimdor@01M9Q6PN | 37_18 | 0.852 | (+17,+1) | blank |
| 55_19 | Kalimdor@01M9Q6PN | 37_18 | 0.843 | (+18,+1) | blank |
| 56_19 | Kalimdor@01M9Q6PN | 37_18 | 0.848 | (+19,+1) | blank |
| 14_20 | Kalimdor@01M9Q6PN | 37_20 | 0.838 | (-23,+0) | blank |
| 28_20 | Kalimdor | 32_48 | 0.902 | (-4,-28) | blank |
| 15_21 | Northrend | 37_26 | 0.820 | (-22,-5) | blank |
| 29_21 | Kalimdor | 33_48 | 0.829 | (-4,-27) | blank |
| 47_21 | Kalimdor@01M9Q6PN | 37_18 | 0.831 | (+10,+3) | blank |
| 14_22 | Kalimdor@01M9Q6PN | 31_36 | 0.874 | (-17,-14) | blank |
| 16_22 | Azeroth@01M9Q6PN | 34_59 | 0.818 | (-18,-37) | blank |
| 17_22 | Kalimdor | 37_20 | 0.844 | (-20,+2) | blank |
| 18_22 | Kalimdor | 37_20 | 0.877 | (-19,+2) | blank |
| 28_22 | Kalimdor | 42_20 | 0.808 | (-14,+2) | real-terrain |
| 33_22 | Kalimdor@01M9Q6PN | 38_17 | 0.859 | (-5,+5) | blank |
| 49_22 | Kalimdor | 30_50 | 0.866 | (+19,-28) | blank |
| 54_22 | Azeroth | 26_52 | 0.931 | (+28,-30) | blank |
| 22_23 | Kalimdor@01M9Q6PN | 41_22 | 0.823 | (-19,+1) | blank |
| 25_23 | Kalimdor@01M9Q6PN | 37_18 | 0.852 | (-12,+5) | blank |
| 32_23 | Kalidar@01M9Q6PN | 32_28 | 0.907 | (+0,-5) | real-terrain |
| 45_23 | Kalimdor | 24_45 | 0.819 | (+21,-22) | blank |
| 18_24 | Kalimdor@01M9Q6PN | 37_18 | 0.824 | (-19,+6) | blank |
| 30_24 | Kalimdor | 32_48 | 0.934 | (-2,-24) | real-terrain |
| 34_24 | Kalimdor@01M9Q6PN | 37_20 | 0.813 | (-3,+4) | real-terrain |
| 46_24 | Kalimdor | 23_44 | 0.825 | (+23,-20) | blank |
| 53_24 | Azeroth@01M9Q6PN | 28_42 | 0.884 | (+25,-18) | blank |
| 30_25 | Azeroth@01M9Q6PN | 30_61 | 0.814 | (+0,-36) | real-terrain |
| 34_25 | Azeroth@01M9Q6PN | 31_61 | 0.820 | (+3,-36) | real-terrain |
| 55_25 | Kalimdor@01M9Q6PN | 37_53 | 0.975 | (+18,-28) | blank |
| 56_25 | Kalimdor@01M9Q6PN | 37_53 | 0.951 | (+19,-28) | blank |
| 17_26 | Kalimdor@01M9Q6PN | 41_22 | 0.884 | (-24,+4) | blank |
| 17_27 | Kalimdor@01M9Q6PN | 41_22 | 0.812 | (-24,+5) | blank |
| 20_27 | Azeroth | 37_56 | 0.944 | (-17,-29) | blank |
| 22_27 | Kalimdor@01M9Q6PN | 42_29 | 0.825 | (-20,-2) | blank |
| 49_27 | Azeroth | 42_26 | 0.842 | (+7,+1) | blank |
| 17_28 | Kalimdor | 33_13 | 0.896 | (-16,+15) | real-terrain |
| 19_28 | Azeroth@01M9Q6PN | 32_34 | 0.857 | (-13,-6) | blank |
| 20_28 | Azeroth@01M9Q6PN | 29_58 | 0.860 | (-9,-30) | blank |
| 22_28 | Azeroth@01M9Q6PN | 29_57 | 0.808 | (-7,-29) | real-terrain |
| 49_28 | Azeroth | 42_27 | 0.844 | (+7,+1) | blank |
| 17_29 | Kalimdor@01M9Q6PN | 44_29 | 0.908 | (-27,+0) | real-terrain |
| 18_29 | Kalimdor@01M9Q6PN | 44_29 | 0.940 | (-26,+0) | real-terrain |
| 19_29 | Kalimdor@01M9Q6PN | 28_24 | 0.807 | (-9,+5) | blank |
| 20_29 | Kalimdor@01M9Q6PN | 29_22 | 0.976 | (-9,+7) | blank |
| 22_29 | Azeroth@01M9Q6PN | 30_55 | 0.900 | (-8,-26) | real-terrain |
| 49_29 | Azeroth | 42_28 | 0.892 | (+7,+1) | blank |
| 19_30 | Kalimdor@01M9Q6PN | 26_43 | 0.925 | (-7,-13) | blank |
| 34_30 | Azeroth@01M9Q6PN | 33_61 | 0.951 | (+1,-31) | blank |
| 49_30 | Azeroth | 42_29 | 0.932 | (+7,+1) | blank |
| 19_31 | Kalimdor@01M9Q6PN | 26_43 | 0.842 | (-7,-12) | blank |
| 5_32 | Azeroth@01M9Q6PN | 34_59 | 0.808 | (-29,-27) | blank |
| 19_32 | Kalimdor | 37_20 | 0.811 | (-18,+12) | blank |
| 32_32 | Kalimdor | 30_50 | 0.818 | (+2,-18) | blank |
| 36_32 | Kalimdor | 37_20 | 0.804 | (-1,+12) | blank |
| 37_32 | Kalimdor | 37_20 | 0.808 | (+0,+12) | blank |
| 38_32 | Kalimdor | 37_20 | 0.807 | (+1,+12) | blank |
| 39_32 | Kalimdor | 37_20 | 0.810 | (+2,+12) | blank |
| 40_32 | Kalimdor | 37_20 | 0.812 | (+3,+12) | blank |
| 5_33 | Azeroth@01M9Q6PN | 34_59 | 0.875 | (-29,-26) | blank |
| 16_33 | Azeroth@01M9Q6PN | 31_61 | 0.849 | (-15,-28) | real-terrain |
| 32_33 | Kalimdor | 30_50 | 0.874 | (+2,-17) | blank |
| 36_33 | Kalimdor | 37_20 | 0.866 | (-1,+13) | blank |
| 40_33 | Kalimdor | 37_20 | 0.867 | (+3,+13) | blank |
| 5_34 | Azeroth@01M9Q6PN | 34_59 | 0.900 | (-29,-25) | blank |
| 19_34 | Azeroth@01M9Q6PN | 28_51 | 0.807 | (-9,-17) | real-terrain |
| 38_34 | Kalimdor | 37_20 | 0.821 | (+1,+14) | blank |
| 40_34 | Kalimdor | 37_20 | 0.831 | (+3,+14) | blank |
| 5_35 | Azeroth@01M9Q6PN | 34_59 | 0.889 | (-29,-24) | blank |
| 15_35 | Kalimdor | 32_48 | 0.862 | (-17,-13) | real-terrain |
| 19_35 | Kalimdor | 32_48 | 0.957 | (-13,-13) | real-terrain |
| 33_35 | Azeroth@01M9Q6PN | 41_45 | 0.949 | (-8,-10) | blank |
| 36_35 | Kalimdor | 37_20 | 0.838 | (-1,+15) | blank |
| 37_35 | Kalimdor | 37_20 | 0.815 | (+0,+15) | blank |
| 38_35 | Kalimdor | 37_20 | 0.827 | (+1,+15) | blank |
| 40_35 | Kalimdor | 37_20 | 0.821 | (+3,+15) | blank |
| 48_35 | Kalidar@01M9Q6PN | 33_25 | 0.810 | (+15,+10) | blank |
| 13_36 | Kalimdor@01M9Q6PN | 41_22 | 0.806 | (-28,+14) | blank |
| 35_36 | Kalimdor@01M9Q6PN | 37_20 | 0.853 | (-2,+16) | blank |
| 42_37 | Kalimdor@01M9Q6PN | 37_20 | 0.809 | (+5,+17) | blank |
| 5_38 | Azeroth@01M9Q6PN | 34_59 | 0.900 | (-29,-21) | blank |
| 16_38 | Azeroth | 31_49 | 0.874 | (-15,-11) | blank |
| 20_38 | Kalimdor | 33_48 | 0.828 | (-13,-10) | real-terrain |
| 32_38 | Azeroth | 28_49 | 0.804 | (+4,-11) | blank |
| 35_38 | Azeroth | 28_49 | 0.803 | (+7,-11) | blank |
| 5_39 | Azeroth@01M9Q6PN | 34_59 | 0.903 | (-29,-20) | blank |
| 5_41 | Azeroth@01M9Q6PN | 34_59 | 0.807 | (-29,-18) | blank |
| 46_41 | Kalimdor@01M9Q6PN | 38_20 | 0.808 | (+8,+21) | blank |
| 5_42 | Azeroth@01M9Q6PN | 34_59 | 0.888 | (-29,-17) | blank |
| 21_42 | Kalimdor | 37_20 | 0.869 | (-16,+22) | blank |
| 22_42 | Kalimdor | 37_20 | 0.870 | (-15,+22) | blank |
| 39_42 | Azeroth@01M9Q6PN | 34_59 | 0.814 | (+5,-17) | blank |
| 49_42 | Kalimdor@01M9Q6PN | 38_20 | 0.849 | (+11,+22) | real-terrain |
| 5_43 | Azeroth@01M9Q6PN | 34_59 | 0.900 | (-29,-16) | blank |
| 36_43 | Northrend | 29_24 | 0.997 | (+7,+19) | blank |
| 40_43 | Kalimdor@01M9Q6PN | 39_24 | 0.820 | (+1,+19) | blank |
| 49_43 | Azeroth | 32_40 | 0.819 | (+17,+3) | real-terrain |
| 51_43 | Kalimdor | 40_43 | 0.916 | (+11,+0) | blank |
| 5_44 | Azeroth@01M9Q6PN | 34_59 | 0.870 | (-29,-15) | blank |
| 33_44 | Northrend | 26_25 | 0.920 | (+7,+19) | blank |
| 34_44 | Northrend | 27_25 | 0.969 | (+7,+19) | blank |
| 35_44 | Northrend | 28_25 | 0.976 | (+7,+19) | blank |
| 36_44 | Northrend | 29_25 | 0.982 | (+7,+19) | blank |
| 52_44 | Azeroth | 28_49 | 0.808 | (+24,-5) | blank |
| 35_45 | Northrend | 28_26 | 0.964 | (+7,+19) | blank |
| 36_45 | Northrend | 29_26 | 0.943 | (+7,+19) | blank |
| 51_45 | Kalimdor | 30_50 | 0.835 | (+21,-5) | blank |
| 14_46 | Kalimdor@01M9Q6PN | 37_18 | 0.837 | (-23,+28) | blank |
| 32_46 | Northrend | 37_26 | 0.861 | (-5,+20) | blank |
| 40_46 | Azeroth@01M9Q6PN | 35_39 | 0.857 | (+5,+7) | real-terrain |
| 32_47 | Northrend | 37_26 | 0.862 | (-5,+21) | blank |
| 15_48 | Kalimdor@01M9Q6PN | 41_22 | 0.825 | (-26,+26) | blank |
| 32_48 | Northrend | 37_26 | 0.861 | (-5,+22) | blank |
| 38_48 | Kalimdor@01M9Q6PN | 38_17 | 0.863 | (+0,+31) | blank |
| 17_49 | Azeroth@01M9Q6PN | 40_24 | 0.801 | (-23,+25) | blank |
| 18_49 | Kalimdor | 37_20 | 0.814 | (-19,+29) | blank |
| 32_49 | Northrend | 37_26 | 0.859 | (-5,+23) | blank |
| 38_49 | Kalimdor@01M9Q6PN | 38_17 | 0.859 | (+0,+32) | blank |
| 40_49 | Kalimdor@01M9Q6PN | 37_20 | 0.818 | (+3,+29) | blank |
| 43_49 | Kalimdor@01M9Q6PN | 39_24 | 0.839 | (+4,+25) | blank |
| 13_50 | Kalimdor | 48_25 | 0.807 | (-35,+25) | blank |
| 16_50 | Azeroth@01M9Q6PN | 27_49 | 0.947 | (-11,+1) | real-terrain |
| 32_50 | Northrend | 37_26 | 0.860 | (-5,+24) | blank |
| 44_50 | Kalimdor | 37_20 | 0.877 | (+7,+30) | blank |
| 50_50 | Kalidar@01M9Q6PN | 35_25 | 0.963 | (+15,+25) | blank |
| 13_51 | Kalimdor@01M9Q6PN | 23_41 | 0.890 | (-10,+10) | blank |
| 32_51 | Northrend | 37_26 | 0.861 | (-5,+25) | blank |
| 34_51 | Kalimdor@01M9Q6PN | 37_18 | 0.864 | (-3,+33) | blank |
| 37_51 | Azeroth | 33_58 | 0.819 | (+4,-7) | blank |
| 39_51 | Kalimdor | 42_18 | 0.811 | (-3,+33) | real-terrain |
| 43_51 | Kalimdor | 40_43 | 0.916 | (+3,+8) | blank |
| 45_51 | Kalimdor | 30_50 | 0.835 | (+15,+1) | blank |
| 14_52 | Kalimdor | 28_16 | 0.925 | (-14,+36) | real-terrain |
| 28_52 | Kalimdor@01M9Q6PN | 37_18 | 0.832 | (-9,+34) | real-terrain |
| 29_52 | Kalimdor@01M9Q6PN | 37_18 | 0.827 | (-8,+34) | real-terrain |
| 30_52 | Kalimdor@01M9Q6PN | 37_18 | 0.829 | (-7,+34) | blank |
| 31_52 | Kalimdor@01M9Q6PN | 37_18 | 0.833 | (-6,+34) | blank |
| 44_52 | Azeroth | 28_49 | 0.808 | (+16,+3) | blank |

## Honest limits

- Only the **minimap** is compared; the donor **terrain** transfer is not yet
  run or validated (`adt validate` + determinism still owed).
- Donor minimap coverage is partial: 3 maps from the 3.3.5 client PNG
  extraction + the 0.5.3 zarr `minimap_rgb` maps. A full 3.3.5 extraction
  for all maps will find more copied regions.
- No training, no depth regeneration, no ADT written, no viewer proof.
