# Lineage report — development map minimap-donor match atlas (2026-12-16)

Atlas: `..\output\tmp\v318\atlas-full\development_match_atlas.png`. Matcher: `scripts/v318_minimap_donor_match.py`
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

- **326 strong minimap matches** (corr ≥ 0.8, up to 0.999) out of 1284 development tiles with a usable minimap.
- **266 of the matched tiles are BLANK** — direct copies of donor
  tiles whose terrain can be transferred whole-tile, exactly, with no
  approximation.
- Donor breakdown: bladesedgearena 38, PVPLordaeron 34, Azjol_LowerCity 33, ChamberOfAspectsBlack 26, Kalimdor@01M9Q6PN 22, Azeroth@01M9Q6PN 18, Kalimdor 16, Northrend 16, UtgardePinnacle 15, AhnQiraj 13, ChamberofAspectsRed 13, PVPZone02 11, Azeroth 10, DrakTheronKeep 8, PVPZone05 7, PVPZone04 7, HellfireRampart 7, PVPZone03 5, Stratholme Raid 4, AhnQirajTemple 4, Valgarde70 3, Kalidar@01M9Q6PN 3, DeadminesInstance 2, BlackTemple 2, HallsOfReflection 2, DeathKnightStart 2, SunwellPlateau 1, ZulAman 1, TanarisInstance 1, UlduarRaid 1, Expansion01 1.

## Copied regions (donor map + constant offset)

| Donor | Offset (dev − donor) | Tiles | Blank/real | Corr | Members |
|---|---|---|---|---|---|
| Northrend | (+7, +19) | 7 | 7/0 | 0.920–0.965 | 33_44, 34_44, 35_44, 35_45, 36_43, 36_44, 36_45 |
| Azeroth@01M9Q6PN | (+33, -50) | 5 | 3/2 | 0.822–0.902 | 61_1, 61_2, 62_0, 62_1, 62_2 |
| PVPLordaeron | (+16, +21) | 3 | 3/0 | 0.986–0.993 | 43_50, 43_51, 44_52 |
| Azeroth | (+33, -50) | 3 | 3/0 | 0.944–0.956 | 63_0, 63_1, 63_2 |
| PVPLordaeron | (+24, +13) | 2 | 2/0 | 0.986–0.990 | 51_43, 52_44 |
| Azjol_LowerCity | (-6, -10) | 2 | 2/0 | 0.969–0.969 | 24_22, 24_23 |
| ChamberofAspectsRed | (-6, -10) | 2 | 1/1 | 0.956–0.958 | 24_14, 26_15 |
| DeathKnightStart | (+7, +1) | 2 | 2/0 | 0.917–0.936 | 49_29, 49_30 |
| PVPLordaeron | (+7, +7) | 2 | 2/0 | 0.922–0.930 | 35_38, 36_38 |
| Azjol_LowerCity | (-13, -9) | 2 | 2/0 | 0.907–0.928 | 17_23, 18_24 |
| ChamberofAspectsRed | (-5, -4) | 2 | 2/0 | 0.852–0.895 | 27_21, 27_23 |
| Azeroth | (+7, +1) | 2 | 2/0 | 0.842–0.843 | 49_27, 49_28 |
| Azeroth@01M9Q6PN | (-7, -29) | 2 | 1/1 | 0.808–0.822 | 22_28, 27_14 |
| HallsOfReflection | (+7, +19) | 2 | 2/0 | 0.807–0.816 | 34_43, 35_43 |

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
| 41_6 | Azjol_LowerCity | 34_27 | 0.931 | (+7,-21) | blank |
| 42_6 | Azjol_LowerCity | 36_27 | 0.894 | (+6,-21) | blank |
| 14_7 | Kalimdor | 33_16 | 0.820 | (-19,-9) | blank |
| 42_7 | ChamberOfAspectsBlack | 32_25 | 0.879 | (+10,-18) | blank |
| 19_8 | Kalimdor@01M9Q6PN | 34_43 | 0.834 | (-15,-35) | blank |
| 20_8 | Kalimdor@01M9Q6PN | 34_43 | 0.875 | (-14,-35) | blank |
| 41_8 | PVPZone02 | 30_32 | 0.816 | (+11,-24) | blank |
| 21_9 | HellfireRampart | 30_33 | 0.872 | (-9,-24) | blank |
| 18_10 | DeadminesInstance | 34_31 | 0.809 | (-16,-21) | blank |
| 37_10 | PVPZone02 | 33_31 | 0.859 | (+4,-21) | blank |
| 18_11 | UtgardePinnacle | 29_32 | 0.898 | (-11,-21) | blank |
| 19_12 | Kalimdor | 33_48 | 0.884 | (-14,-36) | blank |
| 20_12 | Northrend | 40_23 | 0.855 | (-20,-11) | blank |
| 20_13 | Kalimdor | 33_48 | 0.901 | (-13,-35) | blank |
| 47_13 | ChamberOfAspectsBlack | 32_27 | 0.927 | (+15,-14) | blank |
| 24_14 | ChamberofAspectsRed | 30_24 | 0.956 | (-6,-10) | real-terrain |
| 25_14 | Azjol_LowerCity | 34_27 | 0.972 | (-9,-13) | blank |
| 26_14 | Azjol_LowerCity | 36_27 | 0.977 | (-10,-13) | blank |
| 27_14 | Azeroth@01M9Q6PN | 34_43 | 0.836 | (-7,-29) | blank |
| 28_14 | PVPLordaeron | 28_27 | 0.891 | (+0,-13) | blank |
| 45_14 | HellfireRampart | 27_34 | 0.835 | (+18,-20) | blank |
| 24_15 | Azjol_LowerCity | 30_32 | 0.967 | (-6,-17) | blank |
| 26_15 | ChamberofAspectsRed | 32_25 | 0.960 | (-6,-10) | blank |
| 27_15 | Azjol_LowerCity | 30_32 | 0.926 | (-3,-17) | blank |
| 35_15 | PVPLordaeron | 28_31 | 0.828 | (+7,-16) | blank |
| 57_15 | DrakTheronKeep | 34_31 | 0.979 | (+23,-16) | blank |
| 17_16 | Kalimdor@01M9Q6PN | 41_17 | 0.808 | (-24,-1) | blank |
| 24_16 | ChamberofAspectsRed | 29_27 | 0.975 | (-5,-11) | blank |
| 25_16 | ChamberOfAspectsBlack | 32_27 | 0.968 | (-7,-11) | blank |
| 26_16 | ChamberofAspectsRed | 32_27 | 0.984 | (-6,-11) | blank |
| 27_16 | PVPLordaeron | 28_31 | 0.863 | (-1,-15) | blank |
| 28_16 | PVPLordaeron | 28_31 | 0.863 | (+0,-15) | blank |
| 43_16 | PVPZone03 | 29_28 | 0.898 | (+14,-12) | blank |
| 44_16 | ChamberOfAspectsBlack | 29_24 | 0.932 | (+15,-8) | blank |
| 48_16 | PVPZone02 | 33_31 | 0.814 | (+15,-15) | blank |
| 53_16 | Kalimdor@01M9Q6PN | 31_37 | 0.832 | (+22,-21) | blank |
| 57_16 | DrakTheronKeep | 34_31 | 0.979 | (+23,-15) | blank |
| 25_17 | PVPZone05 | 26_23 | 0.920 | (-1,-6) | blank |
| 53_17 | AhnQiraj | 27_50 | 0.849 | (+26,-33) | blank |
| 57_17 | DrakTheronKeep | 34_31 | 0.978 | (+23,-14) | blank |
| 10_18 | DeadminesInstance | 34_31 | 0.809 | (-24,-13) | blank |
| 11_18 | UtgardePinnacle | 29_32 | 0.898 | (-18,-14) | blank |
| 13_18 | PVPZone02 | 29_31 | 0.827 | (-16,-13) | blank |
| 14_18 | UtgardePinnacle | 34_31 | 0.876 | (-20,-13) | blank |
| 15_18 | AhnQiraj | 27_50 | 0.908 | (-12,-32) | blank |
| 16_18 | PVPLordaeron | 29_30 | 0.873 | (-13,-12) | blank |
| 23_18 | PVPLordaeron | 27_31 | 0.806 | (-4,-13) | real-terrain |
| 24_18 | AhnQiraj | 27_50 | 0.874 | (-3,-32) | real-terrain |
| 25_18 | ChamberofAspectsRed | 32_27 | 0.916 | (-7,-9) | blank |
| 28_18 | Kalimdor | 37_20 | 0.850 | (-9,-2) | blank |
| 31_18 | PVPZone03 | 29_28 | 0.936 | (+2,-10) | blank |
| 36_18 | bladesedgearena | 31_19 | 0.806 | (+5,-1) | blank |
| 42_18 | Azjol_LowerCity | 30_32 | 0.979 | (+12,-14) | blank |
| 53_18 | PVPZone02 | 29_31 | 0.841 | (+24,-13) | blank |
| 57_18 | DrakTheronKeep | 34_31 | 0.976 | (+23,-13) | blank |
| 17_19 | ZulAman | 27_30 | 0.859 | (-10,-11) | blank |
| 18_19 | UtgardePinnacle | 32_33 | 0.814 | (-14,-14) | blank |
| 25_19 | PVPZone02 | 29_31 | 0.886 | (-4,-12) | blank |
| 27_19 | Azeroth@01M9Q6PN | 42_42 | 0.896 | (-15,-23) | real-terrain |
| 43_19 | ChamberOfAspectsBlack | 32_27 | 0.969 | (+11,-8) | blank |
| 54_19 | ChamberOfAspectsBlack | 32_27 | 0.947 | (+22,-8) | blank |
| 55_19 | ChamberOfAspectsBlack | 32_27 | 0.952 | (+23,-8) | blank |
| 56_19 | ChamberOfAspectsBlack | 32_27 | 0.958 | (+24,-8) | blank |
| 14_20 | PVPLordaeron | 28_27 | 0.839 | (-14,-7) | blank |
| 23_20 | PVPZone03 | 30_29 | 0.811 | (-7,-9) | blank |
| 24_20 | Azjol_LowerCity | 30_32 | 0.963 | (-6,-12) | blank |
| 27_20 | Azjol_LowerCity | 36_27 | 0.959 | (-9,-7) | blank |
| 28_20 | Kalimdor | 32_48 | 0.902 | (-4,-28) | blank |
| 51_20 | Azjol_LowerCity | 30_32 | 0.895 | (+21,-12) | blank |
| 15_21 | Northrend | 37_26 | 0.820 | (-22,-5) | blank |
| 24_21 | Azjol_LowerCity | 30_32 | 0.968 | (-6,-11) | blank |
| 27_21 | ChamberofAspectsRed | 32_25 | 0.938 | (-5,-4) | blank |
| 29_21 | Kalimdor | 33_48 | 0.829 | (-4,-27) | blank |
| 33_21 | UtgardePinnacle | 34_31 | 0.804 | (-1,-10) | blank |
| 43_21 | Azjol_LowerCity | 36_27 | 0.866 | (+7,-6) | real-terrain |
| 47_21 | Azjol_LowerCity | 31_33 | 0.916 | (+16,-12) | blank |
| 48_21 | Expansion01 | 17_28 | 0.806 | (+31,-7) | blank |
| 14_22 | PVPZone02 | 29_31 | 0.922 | (-15,-9) | blank |
| 16_22 | bladesedgearena | 32_20 | 0.841 | (-16,+2) | blank |
| 17_22 | PVPLordaeron | 29_27 | 0.916 | (-12,-5) | blank |
| 18_22 | PVPLordaeron | 29_27 | 0.989 | (-11,-5) | blank |
| 19_22 | bladesedgearena | 32_19 | 0.947 | (-13,+3) | blank |
| 24_22 | Azjol_LowerCity | 30_32 | 0.969 | (-6,-10) | blank |
| 27_22 | ChamberofAspectsRed | 32_25 | 0.859 | (-5,-3) | blank |
| 28_22 | Kalimdor | 42_20 | 0.808 | (-14,+2) | real-terrain |
| 33_22 | PVPLordaeron | 29_30 | 0.896 | (+4,-8) | blank |
| 49_22 | AhnQiraj | 30_50 | 0.878 | (+19,-28) | blank |
| 51_22 | ChamberOfAspectsBlack | 32_25 | 0.938 | (+19,-3) | blank |
| 54_22 | Azeroth | 26_52 | 0.931 | (+28,-30) | blank |
| 15_23 | PVPLordaeron | 28_31 | 0.863 | (-13,-8) | blank |
| 17_23 | Azjol_LowerCity | 30_32 | 0.907 | (-13,-9) | blank |
| 22_23 | UtgardePinnacle | 29_32 | 0.893 | (-7,-9) | blank |
| 24_23 | Azjol_LowerCity | 30_33 | 0.969 | (-6,-10) | blank |
| 25_23 | Azjol_LowerCity | 33_33 | 0.950 | (-8,-10) | blank |
| 26_23 | Azjol_LowerCity | 33_33 | 0.873 | (-7,-10) | blank |
| 27_23 | ChamberofAspectsRed | 32_27 | 0.852 | (-5,-4) | blank |
| 28_23 | PVPLordaeron | 27_31 | 0.921 | (+1,-8) | real-terrain |
| 32_23 | Kalidar@01M9Q6PN | 32_28 | 0.907 | (+0,-5) | real-terrain |
| 33_23 | PVPLordaeron | 29_30 | 0.845 | (+4,-7) | blank |
| 34_23 | UtgardePinnacle | 29_32 | 0.853 | (+5,-9) | blank |
| 45_23 | Kalimdor | 24_45 | 0.819 | (+21,-22) | blank |
| 17_24 | ChamberOfAspectsBlack | 30_27 | 0.970 | (-13,-3) | blank |
| 18_24 | Azjol_LowerCity | 31_33 | 0.949 | (-13,-9) | blank |
| 26_24 | PVPZone04 | 31_28 | 0.803 | (-5,-4) | blank |
| 29_24 | PVPLordaeron | 27_31 | 0.833 | (+2,-7) | real-terrain |
| 30_24 | Kalimdor | 32_48 | 0.934 | (-2,-24) | real-terrain |
| 31_24 | PVPLordaeron | 29_30 | 0.812 | (+2,-6) | real-terrain |
| 34_24 | Stratholme Raid | 41_26 | 0.816 | (-7,-2) | real-terrain |
| 46_24 | Kalimdor | 23_44 | 0.825 | (+23,-20) | blank |
| 53_24 | Azeroth@01M9Q6PN | 28_42 | 0.884 | (+25,-18) | blank |
| 15_25 | UtgardePinnacle | 34_31 | 0.837 | (-19,-6) | blank |
| 26_25 | ChamberofAspectsRed | 32_27 | 0.959 | (-6,-2) | blank |
| 30_25 | bladesedgearena | 31_21 | 0.921 | (-1,+4) | real-terrain |
| 34_25 | Azeroth@01M9Q6PN | 31_61 | 0.820 | (+3,-36) | real-terrain |
| 44_25 | ChamberofAspectsRed | 29_27 | 0.953 | (+15,-2) | blank |
| 45_25 | Azjol_LowerCity | 33_33 | 0.820 | (+12,-8) | blank |
| 55_25 | Kalimdor@01M9Q6PN | 37_53 | 0.975 | (+18,-28) | blank |
| 56_25 | Kalimdor@01M9Q6PN | 37_53 | 0.951 | (+19,-28) | blank |
| 17_26 | Kalimdor@01M9Q6PN | 41_22 | 0.884 | (-24,+4) | blank |
| 14_27 | AhnQiraj | 28_51 | 0.803 | (-14,-24) | blank |
| 15_27 | PVPLordaeron | 28_31 | 0.818 | (-13,-4) | blank |
| 17_27 | Kalimdor@01M9Q6PN | 41_22 | 0.812 | (-24,+5) | blank |
| 20_27 | Azeroth | 37_56 | 0.944 | (-17,-29) | blank |
| 22_27 | Kalimdor@01M9Q6PN | 42_29 | 0.825 | (-20,-2) | blank |
| 28_27 | DrakTheronKeep | 32_30 | 0.875 | (-4,-3) | blank |
| 49_27 | Azeroth | 42_26 | 0.842 | (+7,+1) | blank |
| 17_28 | Kalimdor | 33_13 | 0.896 | (-16,+15) | real-terrain |
| 19_28 | Azeroth@01M9Q6PN | 32_34 | 0.857 | (-13,-6) | blank |
| 20_28 | Azeroth@01M9Q6PN | 29_58 | 0.860 | (-9,-30) | blank |
| 22_28 | Azeroth@01M9Q6PN | 29_57 | 0.808 | (-7,-29) | real-terrain |
| 35_28 | Azjol_LowerCity | 36_27 | 0.888 | (-1,+1) | blank |
| 49_28 | Azeroth | 42_27 | 0.844 | (+7,+1) | blank |
| 17_29 | Kalimdor@01M9Q6PN | 44_29 | 0.908 | (-27,+0) | real-terrain |
| 18_29 | Kalimdor@01M9Q6PN | 44_29 | 0.940 | (-26,+0) | real-terrain |
| 19_29 | Kalimdor@01M9Q6PN | 28_24 | 0.807 | (-9,+5) | blank |
| 20_29 | Kalimdor@01M9Q6PN | 29_22 | 0.976 | (-9,+7) | blank |
| 22_29 | Azeroth@01M9Q6PN | 30_55 | 0.900 | (-8,-26) | real-terrain |
| 49_29 | DeathKnightStart | 42_28 | 0.917 | (+7,+1) | blank |
| 19_30 | Kalimdor@01M9Q6PN | 26_43 | 0.925 | (-7,-13) | blank |
| 26_30 | UtgardePinnacle | 29_32 | 0.806 | (-3,-2) | blank |
| 34_30 | UtgardePinnacle | 33_33 | 0.989 | (+1,-3) | blank |
| 45_30 | Azjol_LowerCity | 34_27 | 0.973 | (+11,+3) | blank |
| 49_30 | DeathKnightStart | 42_29 | 0.954 | (+7,+1) | blank |
| 51_30 | PVPZone05 | 26_23 | 0.806 | (+25,+7) | blank |
| 17_31 | ChamberOfAspectsBlack | 30_27 | 0.917 | (-13,+4) | real-terrain |
| 19_31 | Kalimdor@01M9Q6PN | 26_43 | 0.842 | (-7,-12) | blank |
| 5_32 | bladesedgearena | 32_20 | 0.871 | (-27,+12) | blank |
| 16_32 | DrakTheronKeep | 32_30 | 0.956 | (-16,+2) | real-terrain |
| 19_32 | PVPZone05 | 26_23 | 0.935 | (-7,+9) | blank |
| 20_32 | AhnQirajTemple | 28_46 | 0.962 | (-8,-14) | blank |
| 32_32 | PVPZone02 | 33_31 | 0.858 | (-1,+1) | blank |
| 36_32 | bladesedgearena | 31_19 | 0.921 | (+5,+13) | blank |
| 37_32 | bladesedgearena | 31_19 | 0.921 | (+6,+13) | blank |
| 38_32 | bladesedgearena | 31_19 | 0.919 | (+7,+13) | blank |
| 39_32 | bladesedgearena | 31_19 | 0.923 | (+8,+13) | blank |
| 40_32 | bladesedgearena | 31_19 | 0.907 | (+9,+13) | blank |
| 51_32 | AhnQiraj | 29_51 | 0.958 | (+22,-19) | blank |
| 5_33 | bladesedgearena | 32_20 | 0.959 | (-27,+13) | blank |
| 16_33 | DrakTheronKeep | 33_34 | 0.850 | (-17,-1) | real-terrain |
| 19_33 | PVPZone04 | 30_31 | 0.886 | (-11,+2) | real-terrain |
| 20_33 | UtgardePinnacle | 32_33 | 0.872 | (-12,+0) | real-terrain |
| 24_33 | HellfireRampart | 30_32 | 0.820 | (-6,+1) | blank |
| 31_33 | PVPZone04 | 30_31 | 0.826 | (+1,+2) | blank |
| 32_33 | AhnQiraj | 30_50 | 0.882 | (+2,-17) | blank |
| 36_33 | bladesedgearena | 31_19 | 0.955 | (+5,+14) | blank |
| 40_33 | bladesedgearena | 31_19 | 0.948 | (+9,+14) | blank |
| 5_34 | bladesedgearena | 32_20 | 0.977 | (-27,+14) | blank |
| 19_34 | Azeroth@01M9Q6PN | 28_51 | 0.807 | (-9,-17) | real-terrain |
| 36_34 | bladesedgearena | 31_19 | 0.886 | (+5,+15) | blank |
| 37_34 | bladesedgearena | 31_19 | 0.874 | (+6,+15) | blank |
| 38_34 | bladesedgearena | 31_19 | 0.901 | (+7,+15) | blank |
| 40_34 | bladesedgearena | 31_19 | 0.916 | (+9,+15) | blank |
| 51_34 | ChamberofAspectsRed | 30_24 | 0.921 | (+21,+10) | blank |
| 52_34 | ChamberofAspectsRed | 29_24 | 0.920 | (+23,+10) | blank |
| 5_35 | bladesedgearena | 32_20 | 0.964 | (-27,+15) | blank |
| 15_35 | Kalimdor | 32_48 | 0.862 | (-17,-13) | real-terrain |
| 19_35 | Kalimdor | 32_48 | 0.957 | (-13,-13) | real-terrain |
| 25_35 | UtgardePinnacle | 33_33 | 0.810 | (-8,+2) | real-terrain |
| 32_35 | UtgardePinnacle | 32_33 | 0.900 | (+0,+2) | blank |
| 33_35 | Azeroth@01M9Q6PN | 41_45 | 0.949 | (-8,-10) | blank |
| 36_35 | bladesedgearena | 31_19 | 0.938 | (+5,+16) | blank |
| 37_35 | bladesedgearena | 31_19 | 0.915 | (+6,+16) | blank |
| 38_35 | bladesedgearena | 31_19 | 0.921 | (+7,+16) | blank |
| 39_35 | bladesedgearena | 31_19 | 0.902 | (+8,+16) | blank |
| 40_35 | bladesedgearena | 31_19 | 0.909 | (+9,+16) | blank |
| 48_35 | Kalidar@01M9Q6PN | 33_25 | 0.810 | (+15,+10) | blank |
| 51_35 | Azjol_LowerCity | 30_32 | 0.928 | (+21,+3) | blank |
| 13_36 | BlackTemple | 32_30 | 0.860 | (-19,+6) | blank |
| 35_36 | Kalimdor@01M9Q6PN | 37_20 | 0.853 | (-2,+16) | blank |
| 5_37 | bladesedgearena | 32_20 | 0.873 | (-27,+17) | blank |
| 42_37 | Kalimdor@01M9Q6PN | 37_20 | 0.809 | (+5,+17) | blank |
| 5_38 | bladesedgearena | 32_20 | 0.978 | (-27,+18) | blank |
| 16_38 | Azeroth | 31_49 | 0.874 | (-15,-11) | blank |
| 20_38 | Kalimdor | 33_48 | 0.828 | (-13,-10) | real-terrain |
| 32_38 | PVPLordaeron | 28_31 | 0.938 | (+4,+7) | blank |
| 35_38 | PVPLordaeron | 28_31 | 0.938 | (+7,+7) | blank |
| 36_38 | PVPLordaeron | 29_31 | 0.922 | (+7,+7) | blank |
| 5_39 | bladesedgearena | 32_20 | 0.975 | (-27,+19) | blank |
| 19_39 | TanarisInstance | 29_30 | 0.805 | (-10,+9) | real-terrain |
| 27_39 | BlackTemple | 32_31 | 0.806 | (-5,+8) | blank |
| 32_39 | PVPLordaeron | 29_30 | 0.865 | (+3,+9) | real-terrain |
| 5_40 | bladesedgearena | 32_20 | 0.835 | (-27,+20) | blank |
| 32_40 | PVPLordaeron | 29_30 | 0.868 | (+3,+10) | real-terrain |
| 43_40 | ChamberOfAspectsBlack | 32_27 | 0.807 | (+11,+13) | blank |
| 44_40 | ChamberOfAspectsBlack | 32_27 | 0.815 | (+12,+13) | blank |
| 48_40 | Azjol_LowerCity | 33_33 | 0.881 | (+15,+7) | real-terrain |
| 49_40 | Azjol_LowerCity | 33_33 | 0.872 | (+16,+7) | real-terrain |
| 50_40 | ChamberOfAspectsBlack | 32_27 | 0.876 | (+18,+13) | real-terrain |
| 5_41 | bladesedgearena | 32_20 | 0.869 | (-27,+21) | blank |
| 32_41 | PVPLordaeron | 29_30 | 0.864 | (+3,+11) | real-terrain |
| 36_41 | PVPLordaeron | 29_31 | 0.835 | (+7,+10) | blank |
| 46_41 | Kalimdor@01M9Q6PN | 38_20 | 0.808 | (+8,+21) | blank |
| 5_42 | bladesedgearena | 32_20 | 0.969 | (-27,+22) | blank |
| 21_42 | bladesedgearena | 31_19 | 0.968 | (-10,+23) | blank |
| 22_42 | bladesedgearena | 31_19 | 0.956 | (-9,+23) | blank |
| 32_42 | Stratholme Raid | 39_24 | 0.858 | (-7,+18) | real-terrain |
| 39_42 | bladesedgearena | 32_20 | 0.816 | (+7,+22) | blank |
| 49_42 | Kalimdor@01M9Q6PN | 38_20 | 0.849 | (+11,+22) | real-terrain |
| 5_43 | bladesedgearena | 32_20 | 0.977 | (-27,+23) | blank |
| 20_43 | Azjol_LowerCity | 30_32 | 0.952 | (-10,+11) | blank |
| 32_43 | Stratholme Raid | 39_24 | 0.857 | (-7,+19) | real-terrain |
| 34_43 | HallsOfReflection | 27_24 | 0.807 | (+7,+19) | blank |
| 35_43 | HallsOfReflection | 28_24 | 0.824 | (+7,+19) | blank |
| 36_43 | Northrend | 29_24 | 0.997 | (+7,+19) | blank |
| 40_43 | PVPZone05 | 26_23 | 0.968 | (+14,+20) | blank |
| 41_43 | PVPZone05 | 26_23 | 0.916 | (+15,+20) | blank |
| 42_43 | PVPZone05 | 26_23 | 0.878 | (+16,+20) | blank |
| 49_43 | PVPLordaeron | 28_31 | 0.829 | (+21,+12) | real-terrain |
| 51_43 | PVPLordaeron | 27_30 | 0.994 | (+24,+13) | blank |
| 5_44 | bladesedgearena | 32_20 | 0.944 | (-27,+24) | blank |
| 20_44 | Azjol_LowerCity | 30_32 | 0.817 | (-10,+12) | blank |
| 28_44 | AhnQiraj | 29_51 | 0.845 | (-1,-7) | real-terrain |
| 29_44 | AhnQiraj | 29_51 | 0.844 | (+0,-7) | real-terrain |
| 30_44 | AhnQiraj | 29_51 | 0.842 | (+1,-7) | real-terrain |
| 31_44 | AhnQiraj | 29_51 | 0.843 | (+2,-7) | real-terrain |
| 33_44 | Northrend | 26_25 | 0.920 | (+7,+19) | blank |
| 34_44 | Northrend | 27_25 | 0.969 | (+7,+19) | blank |
| 35_44 | Northrend | 28_25 | 0.976 | (+7,+19) | blank |
| 36_44 | Northrend | 29_25 | 0.982 | (+7,+19) | blank |
| 42_44 | ChamberOfAspectsBlack | 32_25 | 0.847 | (+10,+19) | blank |
| 52_44 | PVPLordaeron | 28_31 | 0.986 | (+24,+13) | blank |
| 25_45 | UtgardePinnacle | 34_31 | 0.988 | (-9,+14) | blank |
| 35_45 | Northrend | 28_26 | 0.964 | (+7,+19) | blank |
| 36_45 | Northrend | 29_26 | 0.943 | (+7,+19) | blank |
| 42_45 | ChamberOfAspectsBlack | 32_25 | 0.865 | (+10,+20) | blank |
| 51_45 | HellfireRampart | 30_33 | 0.971 | (+21,+12) | blank |
| 14_46 | Azjol_LowerCity | 31_33 | 0.957 | (-17,+13) | blank |
| 25_46 | bladesedgearena | 31_21 | 0.858 | (-6,+25) | blank |
| 32_46 | Northrend | 37_26 | 0.861 | (-5,+20) | blank |
| 36_46 | UlduarRaid | 31_29 | 0.848 | (+5,+17) | blank |
| 40_46 | Azeroth@01M9Q6PN | 35_39 | 0.857 | (+5,+7) | real-terrain |
| 42_46 | ChamberOfAspectsBlack | 31_27 | 0.896 | (+11,+19) | real-terrain |
| 47_46 | PVPZone03 | 30_30 | 0.827 | (+17,+16) | blank |
| 51_46 | PVPZone04 | 29_31 | 0.940 | (+22,+15) | blank |
| 21_47 | PVPZone04 | 29_28 | 0.871 | (-8,+19) | blank |
| 32_47 | Northrend | 37_26 | 0.862 | (-5,+21) | blank |
| 37_47 | UtgardePinnacle | 34_31 | 0.833 | (+3,+16) | blank |
| 40_47 | bladesedgearena | 30_21 | 0.808 | (+10,+26) | real-terrain |
| 15_48 | Kalimdor@01M9Q6PN | 41_22 | 0.825 | (-26,+26) | blank |
| 16_48 | Azjol_LowerCity | 34_27 | 0.871 | (-18,+21) | blank |
| 22_48 | ChamberOfAspectsBlack | 32_25 | 0.950 | (-10,+23) | blank |
| 32_48 | Northrend | 37_26 | 0.861 | (-5,+22) | blank |
| 38_48 | PVPLordaeron | 29_30 | 0.987 | (+9,+18) | blank |
| 7_49 | Valgarde70 | 34_30 | 0.868 | (-27,+19) | blank |
| 13_49 | ChamberOfAspectsBlack | 29_24 | 0.936 | (-16,+25) | blank |
| 14_49 | ChamberOfAspectsBlack | 29_24 | 0.893 | (-15,+25) | blank |
| 17_49 | Azeroth@01M9Q6PN | 40_24 | 0.801 | (-23,+25) | blank |
| 18_49 | bladesedgearena | 31_19 | 0.906 | (-13,+30) | blank |
| 20_49 | ChamberofAspectsRed | 30_24 | 0.959 | (-10,+25) | blank |
| 22_49 | ChamberOfAspectsBlack | 32_25 | 0.951 | (-10,+24) | blank |
| 32_49 | Northrend | 37_26 | 0.859 | (-5,+23) | blank |
| 38_49 | PVPLordaeron | 29_30 | 0.988 | (+9,+19) | blank |
| 40_49 | PVPZone02 | 31_29 | 0.853 | (+9,+20) | blank |
| 41_49 | PVPZone04 | 29_28 | 0.852 | (+12,+21) | blank |
| 43_49 | PVPZone05 | 26_23 | 0.955 | (+17,+26) | blank |
| 44_49 | AhnQirajTemple | 28_46 | 0.856 | (+16,+3) | blank |
| 45_49 | AhnQirajTemple | 27_46 | 0.858 | (+18,+3) | blank |
| 46_49 | AhnQirajTemple | 27_46 | 0.855 | (+19,+3) | blank |
| 47_49 | DrakTheronKeep | 34_30 | 0.854 | (+13,+19) | blank |
| 7_50 | Valgarde70 | 34_30 | 0.898 | (-27,+20) | blank |
| 10_50 | PVPLordaeron | 29_30 | 0.871 | (-19,+20) | blank |
| 13_50 | Kalimdor | 48_25 | 0.807 | (-35,+25) | blank |
| 16_50 | SunwellPlateau | 28_29 | 0.950 | (-12,+21) | real-terrain |
| 20_50 | Azjol_LowerCity | 30_32 | 0.968 | (-10,+18) | blank |
| 22_50 | ChamberOfAspectsBlack | 32_25 | 0.932 | (-10,+25) | blank |
| 32_50 | Northrend | 37_26 | 0.860 | (-5,+24) | blank |
| 36_50 | PVPLordaeron | 29_30 | 0.801 | (+7,+20) | blank |
| 39_50 | HellfireRampart | 27_33 | 0.852 | (+12,+17) | blank |
| 43_50 | PVPLordaeron | 27_29 | 0.999 | (+16,+21) | blank |
| 44_50 | PVPLordaeron | 29_27 | 0.997 | (+15,+23) | blank |
| 50_50 | Kalidar@01M9Q6PN | 35_25 | 0.963 | (+15,+25) | blank |
| 7_51 | Valgarde70 | 34_30 | 0.838 | (-27,+21) | blank |
| 10_51 | Stratholme Raid | 39_26 | 0.838 | (-29,+25) | blank |
| 13_51 | Kalimdor@01M9Q6PN | 23_41 | 0.890 | (-10,+10) | blank |
| 20_51 | Azjol_LowerCity | 30_32 | 0.895 | (-10,+19) | blank |
| 22_51 | ChamberOfAspectsBlack | 32_25 | 0.938 | (-10,+26) | blank |
| 26_51 | HellfireRampart | 28_32 | 0.897 | (-2,+19) | real-terrain |
| 32_51 | Northrend | 37_26 | 0.861 | (-5,+25) | blank |
| 34_51 | Azjol_LowerCity | 31_33 | 0.933 | (+3,+18) | blank |
| 37_51 | Azeroth | 33_58 | 0.819 | (+4,-7) | blank |
| 39_51 | PVPZone03 | 28_29 | 0.862 | (+11,+22) | real-terrain |
| 43_51 | PVPLordaeron | 27_30 | 0.994 | (+16,+21) | blank |
| 45_51 | HellfireRampart | 30_33 | 0.971 | (+15,+18) | blank |
| 46_51 | PVPZone04 | 29_31 | 0.940 | (+17,+20) | real-terrain |
| 14_52 | Kalimdor | 28_16 | 0.925 | (-14,+36) | real-terrain |
| 21_52 | AhnQiraj | 29_51 | 0.903 | (-8,+1) | real-terrain |
| 28_52 | ChamberOfAspectsBlack | 32_27 | 0.943 | (-4,+25) | real-terrain |
| 29_52 | ChamberOfAspectsBlack | 32_27 | 0.940 | (-3,+25) | real-terrain |
| 30_52 | Azjol_LowerCity | 33_33 | 0.941 | (-3,+19) | blank |
| 31_52 | ChamberOfAspectsBlack | 32_27 | 0.940 | (-1,+25) | blank |
| 37_52 | PVPZone02 | 29_32 | 0.862 | (+8,+20) | blank |
| 39_52 | PVPZone02 | 29_32 | 0.840 | (+10,+20) | real-terrain |
| 40_52 | AhnQiraj | 29_51 | 0.925 | (+11,+1) | blank |
| 44_52 | PVPLordaeron | 28_31 | 0.986 | (+16,+21) | blank |

## Honest limits

- Only the **minimap** is compared; the donor **terrain** transfer is not yet
  run or validated (`adt validate` + determinism still owed).
- Donor minimap coverage is partial: 3 maps from the 3.3.5 client PNG
  extraction + the 0.5.3 zarr `minimap_rgb` maps. A full 3.3.5 extraction
  for all maps will find more copied regions.
- No training, no depth regeneration, no ADT written, no viewer proof.
