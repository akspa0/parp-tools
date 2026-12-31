# MakePathing: the server's pathing files (PM4)

`MakePathing` makes the pathing files of a whole map from the client's files, with the rules of the tool that made
Blizzard's files of the `development` map around 3.3.5. [PM4.md](PM4.md) has the format and the evidence for every rule;
this file has the tool: how to use it, how it is built, and what about it is inferred.

It is built with `WOWDECOMP_TOOL_FEATURES`, target `MakePathing`, code in `WoW/Tools/MakePathing`. The client does not
use any of it.

## Usage

```
MakePathing <map> -g <game> -o <project> [options]     every tile of a map, "Azeroth" as in World\Maps
MakePathing -w <wmo> -g <game> -o <project> [options]  one WMO's floors alone
```

| Option | Meaning |
| --- | --- |
| `-g <game>` | The game's directory, with `Data` in it |
| `-o <project>` | The project's directory. Its files come before the game's, and the new ones go into it |
| `-d <directory>` | More files over the game's, laid out as in its archives. Several can be given, the first one counts most |
| `-t <x_y>`, `-t <x_y-x_y>` | Only this tile, or those from corner to corner. Several can be given |
| `-j <threads>` | Default: all of the processor's but two |
| `-f` | Makes also the tiles whose files are up to date |
| `-l <locale>` | The game's language. Default: the first one that `Data` has |
| `-v <version>` | `3.3.5` (default) or `1.0` ([versions](#versions)) |

Exit code: 0 on success, 1 when a tile failed, 2 on bad usage. What goes wrong is reported on stderr.

In WowEdit: **World > Pathing Tool > Generate PM4** runs it for the tiles round the camera or the whole map, and the
Pathing view shows the new files at once.

### What it writes

| File, in the project | Content |
| --- | --- |
| `World\Maps\<map>\<map>_<x>_<y>.pm4` | A tile, x and y with two digits |
| `<the WMO's own path>.pd4` | The WMO's floors, used again by every tile and map |
| `World\Maps\<map>\<map>.pathlog` | A line per tile: x, y, the CRC of all that went into it, the CRC of its file |

Nothing is ever written to the game's directory. `MakePatch` and Export Patch leave all three out of a patch.

A tile is made again when something that went into it changed: its ADT, a neighbor's, a model on one of them, a
building's states, or the tool (`PATH_GENERATOR_VERSION`, which has to count up with every change of the output). It is
also made again when its file is not the one the tool wrote. A run that was stopped goes on where it was.

### Time and memory

A 16-thread machine, `-j 14`, the client's own archives:

| Map | Tiles | From nothing | With the WMOs' PD4s | Nothing changed | Peak memory |
| --- | --- | --- | --- | --- | --- |
| Azeroth | 687 | 11.2 s | 6.7 s | 1.8 s | 467 MB |
| Kalimdor | 988 | 11.2 s | 7.4 s | 1.9 s | 460 MB |
| Expansion01 | 800 | 13.7 s | 9.8 s | 1.9 s | 562 MB |
| Northrend | 1131 | 27.5 s | 20.4 s | 2.2 s | 899 MB |

All 106 maps of the client together take under three minutes. One WMO needs more than any continent: `Azjol_LowerCity` peaks at 1.3 GB while its floors are made.

## How it works

1. **A WMO's floors** (`CPathMapObj::MakeFloors`), once per WMO, in its own space: the walkable faces are merged, cut by
   what is less than 2 yards over them, merged again and linked. A floor that nothing leads to goes.
2. **A tile's floors** (`CPathTile::MakeFloors`): the floors of its WMOs and the walkable triangles of its M2s, placed,
   clipped to the tile, and taken through the same steps in one list (`CPathFloorList`).
3. **A tile's file** (`CPathTile::MakeFile`), when the floors of the eight tiles round it are there: the links with their
   portals and lines of sight, the ground's quadtree with what covers it, and the contacts of ground and floors.

| File | Part |
| --- | --- |
| `PathMap` | The tiles of a map, the threads, the log |
| `PathTile` | One tile |
| `PathMapObj`, `PathModel`, `PathResource(s)` | WMOs and M2s, each in memory once for all threads |
| `PathArea`, `PathData`, `PathBuildings` | ADT, WDT, archives, the tables of destructible buildings |
| `PathObjectDef` | Where an object stands |
| `PathFloor`, `PathFloorList`, `PathFloorTree`, `PathVertexPool` | Floors: merge, cut, search, common vertices |
| `PathFloorLinks`, `PathSight` | Links, lines of sight |
| `PathTerrain`, `PathContacts` | The ground and its contacts |
| `PathPolygon`, `PathingRules.h` | Arithmetic, and the numbers of the rules |
| `PathFile` | Reading and writing PM4 and PD4 |

The format itself (chunks, structures, flags, versions) is in `WoW/Common/PathingDefs.h`, shared with WowEdit's Pathing
view. Structures of the ADT, WDT, WMO, M2 and DBC files, vectors, matrices, the ray test and the archives are the
client's own; where the bake adds up a sum in another order than the client's function, the code says so.

**The last bit counts.** A merge or a cut that is one bit off can change a whole floor, so every operation rounds as it
is written (`/fp:precise`, SSE). Two things to keep: `cos` and `sin` of a placement are in double precision, as the
32-bit build's `cosf` was, and searches are cut off at 4096 floors.

**Threads.** A tile's file does not depend on the number of threads or on which other tiles are made. Threads are
`Blizzard::Thread`: with `SThread`, many threads that used archives can hang the end of the program.

## Did Blizzard keep the models' data?

| Claim | How sure |
| --- | --- |
| A WMO's floors were made once and used again, not made anew with every tile | Very likely. The arithmetic and the slope limit in them follow the age of the WMO's files, not the tile's |
| They were kept in files | Follows from it: tiles of one time hold floors of several builds of the tool |
| These files were already `.pd4` in 3.3.5 | Likely, not proven. Only PD4s of 6.0 are known; they hold exactly step 1 for one WMO |
| M2s had such files | No sign of it. Their triangles go into the tile as they are |

So the tool keeps a PD4 per WMO, with a stamp in its MCRC of the WMO's files and the tool's version. Blizzard's two
samples have 0 there.

## Versions

`-v`, or Version in WowEdit's dialog, picks the rules for the whole export:

| `-v` | Steepest floor of a WMO |
| --- | --- |
| `3.3.5` (default) | 53 degrees |
| `1.0` | 50 degrees |

Blizzard's tool had the 50 degrees when the WMOs of the release were made, and went to 53 in a patch of 1.x.

**The older builds' rounding is known, but not in the tool.** The recorded files hold WMOs cut by six builds. Besides the
limit they differ only in which steps of a WMO's cut are rounded to float, which moves last bits and now and then a
floor. The tool rounds as 3.3.5 does in both versions.

| Build, by the WMOs it cut | Slope limit | Rounded to float in the cut | Name in PM4.md |
| --- | --- | --- | --- |
| of the release | 50 degrees | only what is stored (x87, 53 bits) | `'53'` |
| up to the beta of 2.0 | 53 degrees | the same | `'53'` |
| up to 2.4, and the first ones for 3.0 | 53 degrees | every step but the lengths | `'sse'` |
| two WMOs for 3.0 | 53 degrees | as before, and the length of a lone face's normal | the fifth build |
| for 3.0 | 53 degrees | the result of each statement | `'expression'` |
| in the patches after it, and all tiles | 53 degrees | every step | `'24'` |

[PM4.md](PM4.md#three-arithmetics) has the evidence and which steps they are, and `pm4gen.py` (`_BUILDS`) all but the
fifth. In C++ all six were in the tool in commit `93f6959b` (`PathCutMath.cpp`), checked against `pm4gen.py` and the recorded files: with each
WMO cut by its own build 166 of 412 development tiles were the recorded files byte for byte. That commit also has the
list of which build cut which WMO (`Tools/PM4Research/lists/wmo_versions.txt`).

After a change of version the next run makes the tiles with WMOs anew. M2s, ground, links and the format follow 3.3.5 in
both: all recorded tiles were made by the newest tool.

**The formats:** PM4 is 0x3010, that of all known files with this layout, and PD4 is 0x30, as the known ones of 6.0. No
file of another version is known.

## Inferred or missing

No client has a trace of the tool: its name, and those of nearly all structures, fields and classes, are inferred. No
PM4 of another map than `development` is known. For these the files decide nothing, or little:

- **Destructible buildings.** The server's game object names the row of `DestructibleModelData.dbc`. The tool takes the
  first row whose damaged WMO is named like the intact one. That gives 9 of the 10 recorded buildings on 00_00; the
  tenth, a `WG_Wall03` that breaks into `WG_Wall02D`, has no row by name and stays intact. Over all maps 99 placements
  are flagged: 76 have one set of models, 11 several rows, 12 none.
- **Maps that are one WMO.** They are cut into tiles like any other map. The tiles are those the WMO's vertices reach,
  and one without floors gets no file.
- **Tiles without ground** (those, and an ADT without a root file) have 256 covered cells, one per chunk.
- **Floors under a WMO's liquid** are kept to a normal z of 0.25. The files have one of 0.2995 and lack one of 0.1447.
- **Impassable chunks** are covered; one development tile shows it. Under deep liquid their type is a guess.
- **Slime** is treated as lava is. Lava has no rule of its own: in the files deep lava is the same kind of cell as deep
  water (5239 of 5254 cells on 2_1).
- **MCLQ liquid** is read as the client reads it. No development tile has any.

## Comparing with Blizzard's files

The development map has models and scales that changed since. `reference_inputs.py` in `Tools/PM4Research` writes a
directory with the inputs as they were, only for this comparison:

```
python -I reference_inputs.py OUTDIR
MakePathing development -o PROJECT -d OUTDIR -d <PM4_WMO_ROOT> -d <WOW_CLIENT_ROOT>
python -I compare_files.py PROJECT\World\Maps\development
```

The recorded files mix WMOs of all versions, so no single one matches them all. With each WMO in its own version, tried
once (2026-12-31), 166 of the 412 tiles that both have are the recorded files byte for byte, and 107 more differ only in
the ground (MPRL, MPRR, MSHD). The others stand mostly on ADTs that were edited since the files were made.

`compare_files.py --check DIR` tests the files of any map against what all recorded files keep: indices, links and their
counterparts, floors inside the tile, one whole quadtree, contacts on open cells.
