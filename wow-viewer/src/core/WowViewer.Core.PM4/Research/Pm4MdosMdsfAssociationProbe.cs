using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>One PM4 tile's read-only MDOS/MDSF/MSUR/MDBI input.</summary>
public sealed record Pm4MdosMdsfTileInput(
    string FileId, int TileX, int TileY,
    uint MdbhCount,
    IReadOnlyList<uint> MdbiUniqueIds,
    IReadOnlyList<Pm4MsurEntry> Msur,
    IReadOnlyList<Pm4MdosEntry> Mdos,
    IReadOnlyList<Pm4MdsfEntry> Mdsf);

/// <summary>A measured group with an explicit denominator, hits and rate.</summary>
public sealed record Pm4MdosMdsfGroup(
    string Label, long Denominator, long Hits, double Rate, string Note);

/// <summary>A named positive, negative, wrong-domain, wrong-target or fixture control.</summary>
public sealed record Pm4MdosMdsfControl(
    string Name, string Role, long Denominator, long Hits, double Rate,
    double Delta, bool Passed, string Criterion);

/// <summary>
/// One direction of the MDSF association. <see cref="Population"/> is the number of target records
/// (MDOS entries, or destructible MSUR surfaces); <see cref="Referenced"/> counts targets with at
/// least one incoming MDSF reference. Every rate carries its denominator.
/// </summary>
public sealed record Pm4MdosMdsfDirectionCount(
    string Label, long Population, long Referenced, long Unreferenced,
    double ReferencedRate, long TotalReferences, long MaxReferencesPerTarget, string Note);

/// <summary>Census of the optional companion fixture. No companion bytes are read.</summary>
public sealed record Pm4MdosMdsfCompanionCensus(bool Present, int FilesTotal, int FilesZeroByte);

/// <summary>Complete read-only Q14 report. All rates carry their denominators.</summary>
public sealed record Pm4MdosMdsfReport(
    string InputDirectory,
    int FilesTotal, int FilesZeroByte, int TilesWithMdsf,
    long MdsfRecords, long MdosRecords, long MsurRecords, long DestructibleMsurRecords,
    int ShuffleSeed,
    IReadOnlyList<Pm4MdosMdsfGroup> Groups,
    Pm4MdosMdsfDirectionCount MdosDirection,
    Pm4MdosMdsfDirectionCount MsurDirection,
    IReadOnlyList<Pm4MdosMdsfControl> Controls,
    Pm4MdosMdsfCompanionCensus Companion,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only discriminating probe for Spec 279 Q14: the MDOS/MDSF association rules.
/// </summary>
/// <remarks>
/// <para>
/// <b>Layout (verified against <see cref="Pm4ResearchReader"/> and reference §5.6).</b> MDOS and
/// MDSF are 8-byte records: <c>MDOS.word0</c> = MODF placement uniqueId, <c>MDOS.word1</c> = state
/// (0 intact, 1 damaged, 2 destroyed, 3 rebuilding); <c>MDSF.word0</c> = MSUR index,
/// <c>MDSF.word1</c> = MDOS index. MSUR is a 32-byte record whose byte 0 (<c>GroupKey</c>) is the
/// class; classes <c>0x10..0x15</c> are destructible-building (WMO) surfaces.
/// </para>
/// <para>
/// <b>Placement truth.</b> MDBI carries the tile's MODF uniqueIds (Q13 receipt). The probe uses the
/// union of MDBI words over the measured tile and its eight neighbours as the pool of valid
/// placement uniqueIds, so no companion ADT bytes are needed. An addressed MDOS record "matches the
/// MSUR's placement uniqueId" when its <c>word0</c> is in that pool.
/// </para>
/// <para>
/// <b>Controls.</b> Positive: MDSF.word0 addresses a destructible MSUR and MDSF.word1 addresses an
/// MDOS record whose word0 is a placement uniqueId. Negative: fixed-seed (<see cref="ShuffleSeed"/>)
/// shuffles of the word0 and word1 label arrays. Wrong-domain: a deterministic random in-range but
/// different MSUR index, a random in-range but different MDOS index, and the legacy invalid-index
/// reading (<c>MDOS.word0 < MDBH.count</c>). Wrong-target: the placement pool of a different tile.
/// Fixture: a missing or zero-byte companion file is a census only and must not crash the probe.
/// </para>
/// <para>
/// Read-only: no production reader, writer, viewer, client root, GPU or training path is touched.
/// Compilation and unit tests never prove runtime, visual, FPS, audio or real-client behaviour.
/// </para>
/// </remarks>
public static class Pm4MdosMdsfAssociationProbe
{
    /// <summary>Fixed seed for every shuffle and random-index control (manifest seed).</summary>
    public const int ShuffleSeed = 20261206;

    /// <summary>Lowest MSUR class treated as a destructible-building (WMO) surface.</summary>
    public const byte DestructibleClassMin = 0x10;

    /// <summary>Highest MSUR class treated as a destructible-building (WMO) surface.</summary>
    public const byte DestructibleClassMax = 0x15;

    /// <summary>Minimum positive-group rate for an association to count as supported.</summary>
    public const double PositiveRateThreshold = 0.90;

    /// <summary>Minimum separation a negative, wrong-domain or wrong-target control must show.</summary>
    public const double ControlSeparationThreshold = 0.50;

    // ── Public entry points ────────────────────────────────────────────────────────────────

    /// <summary>Loads the PM4 corpus (and censuses an optional companion directory), then runs the probe.</summary>
    public static Pm4MdosMdsfReport AnalyzeDirectory(string inputDirectory, string? companionDirectory = null)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        var tiles = new List<Pm4MdosMdsfTileInput>();
        int zeroByte = 0;

        foreach (string path in Directory
                     .EnumerateFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase))
        {
            if (!Pm4CoordinateService.TryParseTileCoordinates(path, out int tileX, out int tileY))
                continue;

            byte[] bytes = File.ReadAllBytes(path);
            if (bytes.Length == 0)
            {
                zeroByte++;
                continue;
            }

            Pm4KnownChunkSet chunks = Pm4ResearchReader.Read(bytes, path).KnownChunks;
            tiles.Add(new Pm4MdosMdsfTileInput(
                Path.GetFileName(path), tileX, tileY,
                chunks.Mdbh?.DestructibleBuildingCount ?? 0,
                chunks.Mdbi.Select(static e => e.DestructibleBuildingIndex).ToArray(),
                chunks.Msur, chunks.Mdos, chunks.Mdsf));
        }

        return Analyze(tiles, resolved, -1, zeroByte, CensusCompanion(companionDirectory));
    }

    /// <summary>Runs the probe over pre-extracted inputs (used by unit tests).</summary>
    public static Pm4MdosMdsfReport Analyze(
        IReadOnlyList<Pm4MdosMdsfTileInput> tiles,
        string inputDirectory = "",
        int filesTotal = -1, int filesZeroByte = 0,
        Pm4MdosMdsfCompanionCensus? companion = null)
    {
        ArgumentNullException.ThrowIfNull(tiles);
        companion ??= new Pm4MdosMdsfCompanionCensus(false, 0, 0);

        long mdsfRecords = tiles.Sum(static t => t.Mdsf.Count);
        long mdosRecords = tiles.Sum(static t => t.Mdos.Count);
        long msurRecords = tiles.Sum(static t => t.Msur.Count);
        long destructibleMsur = tiles.Sum(static t => t.Msur.Count(static s => IsDestructible(s.GroupKey)));
        int tilesWithMdsf = tiles.Count(static t => t.Mdsf.Count > 0);

        // Placement pools: the tile's own MDBI words plus its eight neighbours. A wrong-target pool
        // is taken from the first tile outside that neighbourhood with any MDBI words.
        var byTile = new Dictionary<(int X, int Y), int>();
        for (int n = 0; n < tiles.Count; n++)
            byTile.TryAdd((tiles[n].TileX, tiles[n].TileY), n);

        var placementPool = new HashSet<uint>[tiles.Count];
        var wrongPool = new HashSet<uint>[tiles.Count];
        for (int t = 0; t < tiles.Count; t++)
        {
            Pm4MdosMdsfTileInput tile = tiles[t];
            var own = new HashSet<uint>(tile.MdbiUniqueIds);
            var correct = new HashSet<(int X, int Y)>();
            for (int dx = -1; dx <= 1; dx++)
            {
                for (int dy = -1; dy <= 1; dy++)
                {
                    var address = (tile.TileX + dx, tile.TileY + dy);
                    correct.Add(address);
                    if (byTile.TryGetValue(address, out int neighbour) && neighbour != t)
                        own.UnionWith(tiles[neighbour].MdbiUniqueIds);
                }
            }
            placementPool[t] = own;

            Pm4MdosMdsfTileInput? wrong = tiles
                .Where((candidate, index) => index != t
                    && !correct.Contains((candidate.TileX, candidate.TileY))
                    && candidate.MdbiUniqueIds.Count > 0)
                .OrderBy(static c => c.FileId, StringComparer.Ordinal)
                .FirstOrDefault();
            wrongPool[t] = wrong is null ? [] : wrong.MdbiUniqueIds.ToHashSet();
        }

        // Per-target incoming-reference counts for both directions.
        var mdosRefs = new long[tiles.Count][];
        var msurRefs = new long[tiles.Count][];
        for (int t = 0; t < tiles.Count; t++)
        {
            mdosRefs[t] = new long[tiles[t].Mdos.Count];
            msurRefs[t] = new long[tiles[t].Msur.Count];
        }

        long word0InRange = 0, word0Destructible = 0, word1InRange = 0, word1Placement = 0;
        long word1StateEnum = 0, word1WrongTilePlacement = 0, pairFunctional = 0;
        long randomMsurDen = 0, randomMsurHits = 0;
        long randomMdosDen = 0, randomMdosHits = 0, randomMdosStateDen = 0, randomMdosStateHits = 0;
        long legacyDen = 0, legacyHits = 0;

        var rngMsur = new Random(ShuffleSeed);
        var rngMdos = new Random(unchecked(ShuffleSeed + 1));

        for (int t = 0; t < tiles.Count; t++)
        {
            Pm4MdosMdsfTileInput tile = tiles[t];
            for (int i = 0; i < tile.Mdsf.Count; i++)
            {
                Pm4MdsfEntry record = tile.Mdsf[i];
                int msurIndex = checked((int)record.MsurIndex);
                int mdosIndex = checked((int)record.MdosIndex);
                bool msurInRange = record.MsurIndex < (uint)tile.Msur.Count;
                bool mdosInRange = record.MdosIndex < (uint)tile.Mdos.Count;

                if (msurInRange)
                {
                    word0InRange++;
                    if (IsDestructible(tile.Msur[msurIndex].GroupKey))
                        word0Destructible++;
                    msurRefs[t][msurIndex]++;
                }
                if (mdosInRange)
                {
                    word1InRange++;
                    uint placementId = tile.Mdos[mdosIndex].DestructibleBuildingIndex;
                    if (placementPool[t].Contains(placementId))
                        word1Placement++;
                    if (wrongPool[t].Contains(placementId))
                        word1WrongTilePlacement++;
                    mdosRefs[t][mdosIndex]++;
                }
                if (record.MdosIndex <= 3)
                    word1StateEnum++;

                // Wrong-domain: a deterministic in-range index that is guaranteed different from the
                // recorded one. Uniform over the remaining indices.
                int wrongMsur = WrongIndex(rngMsur, tile.Msur.Count, msurIndex);
                if (wrongMsur >= 0)
                {
                    randomMsurDen++;
                    if (IsDestructible(tile.Msur[wrongMsur].GroupKey))
                        randomMsurHits++;
                }
                int wrongMdos = WrongIndex(rngMdos, tile.Mdos.Count, mdosIndex);
                if (wrongMdos >= 0)
                {
                    randomMdosDen++;
                    if (placementPool[t].Contains(tile.Mdos[wrongMdos].DestructibleBuildingIndex))
                        randomMdosHits++;
                    if (mdosInRange
                        && tile.Mdos[wrongMdos].DestructionState == tile.Mdos[mdosIndex].DestructionState)
                        randomMdosStateHits++;
                    randomMdosStateDen++;
                }
            }

            // Legacy invalid-index reading: MDOS.word0 was once read as an MDBH index.
            foreach (Pm4MdosEntry entry in tile.Mdos)
            {
                legacyDen++;
                if (entry.DestructibleBuildingIndex < tile.MdbhCount)
                    legacyHits++;
            }
        }

        // Pair-wise functional consistency: the modal MDSF.word1 for each MDSF.word0. Unlike a
        // marginal class rate, this association is destroyed by shuffling the word1 labels.
        pairFunctional = CountModalPairs(tiles);
        long shuffledMsurHits = CountShuffled(tiles, useWord0: true, ShuffleSeed + 2, placementPool);
        long shuffledMdosHits = CountShuffled(tiles, useWord0: false, ShuffleSeed + 3, placementPool);
        long shuffledPairHits = CountShuffledModalPairs(tiles, ShuffleSeed + 4);

        var groups = new List<Pm4MdosMdsfGroup>
        {
            new("MDSF.word0 in MSUR range", mdsfRecords, word0InRange, Rate(word0InRange, mdsfRecords),
                "word0 < MSUR.Count on the same tile"),
            new("MDSF.word0 -> destructible MSUR class 0x10-0x15", mdsfRecords, word0Destructible,
                Rate(word0Destructible, mdsfRecords), "in-range word0 whose MSUR.GroupKey is 0x10..0x15"),
            new("MDSF.word1 in MDOS range", mdsfRecords, word1InRange, Rate(word1InRange, mdsfRecords),
                "word1 < MDOS.Count on the same tile"),
            new("MDSF.word1 -> MDOS.word0 is a placement uniqueId", mdsfRecords, word1Placement,
                Rate(word1Placement, mdsfRecords), "in-range word1 whose MDOS.word0 is in the tile's 3x3 MDBI pool"),
            new("MDSF.word1 in state enum 0..3", mdsfRecords, word1StateEnum, Rate(word1StateEnum, mdsfRecords),
                "diagnostic for the rival that word1 is a state value rather than an MDOS index"),
            new("MDSF (word0,word1) modal-pair consistency", mdsfRecords, pairFunctional,
                Rate(pairFunctional, mdsfRecords), "records whose word1 equals the modal word1 for their word0"),
            new("legacy MDOS.word0 < MDBH.count", legacyDen, legacyHits, Rate(legacyHits, legacyDen),
                "the refuted legacy invalid-index reading; low rate supports the MODF-uniqueId reading"),
        };

        Pm4MdosMdsfDirectionCount mdosDirection = BuildDirection(
            "MDOS -> incoming MDSF references", mdosRecords, mdosRefs,
            "every MDOS record is a potential target of MDSF.word1");
        Pm4MdosMdsfDirectionCount msurDirection = BuildDestructibleDirection(
            tiles, msurRefs, destructibleMsur);

        double positiveMsur = Rate(word0Destructible, mdsfRecords);
        double positiveMdos = Rate(word1Placement, mdsfRecords);
        double positivePair = Rate(pairFunctional, mdsfRecords);
        double shuffledMsurRate = Rate(shuffledMsurHits, mdsfRecords);
        double shuffledMdosRate = Rate(shuffledMdosHits, mdsfRecords);
        double shuffledPairRate = Rate(shuffledPairHits, mdsfRecords);
        double randomMsurRate = Rate(randomMsurHits, randomMsurDen);
        double randomMdosRate = Rate(randomMdosHits, randomMdosDen);
        double randomStateRate = Rate(randomMdosStateHits, randomMdosStateDen);
        double wrongTileRate = Rate(word1WrongTilePlacement, mdsfRecords);
        double legacyRate = Rate(legacyHits, legacyDen);

        var controls = new List<Pm4MdosMdsfControl>
        {
            new("positive_mdsfToMsurDestructible", "positive", mdsfRecords, word0Destructible,
                positiveMsur, 0, mdsfRecords > 0 && positiveMsur >= PositiveRateThreshold,
                $"MDSF.word0 addresses a destructible MSUR at rate >= {PositiveRateThreshold}"),
            new("positive_mdsfToMdosPlacementId", "positive", mdsfRecords, word1Placement,
                positiveMdos, 0, mdsfRecords > 0 && positiveMdos >= PositiveRateThreshold,
                $"MDSF.word1 addresses an MDOS whose word0 is a placement uniqueId at rate >= {PositiveRateThreshold}"),
            new("negative_shuffledMsurLabels", "negative", mdsfRecords, shuffledMsurHits,
                shuffledMsurRate, positiveMsur - shuffledMsurRate,
                mdsfRecords > 0 && positiveMsur - shuffledMsurRate >= ControlSeparationThreshold,
                $"fixed-seed ({ShuffleSeed}) shuffle of MDSF.word0 labels; positive minus shuffled destructible rate >= {ControlSeparationThreshold}. Note: a marginal class rate is distribution-preserving under a shuffle, so no separation is expected here."),
            new("negative_shuffledMdosLabels", "negative", mdsfRecords, shuffledMdosHits,
                shuffledMdosRate, positiveMdos - shuffledMdosRate,
                mdsfRecords > 0 && positiveMdos - shuffledMdosRate >= ControlSeparationThreshold,
                $"fixed-seed ({ShuffleSeed}) shuffle of MDSF.word1 labels against the placement pool; positive minus shuffled rate >= {ControlSeparationThreshold}. Also distribution-preserving when every MDOS.word0 is a valid placement id."),
            new("negative_shuffledPairLabels", "negative", mdsfRecords, shuffledPairHits,
                shuffledPairRate, positivePair - shuffledPairRate,
                mdsfRecords > 0 && positivePair - shuffledPairRate >= ControlSeparationThreshold,
                $"fixed-seed ({ShuffleSeed}) shuffle of MDSF.word1 labels measured by modal-pair consistency; positive minus shuffled rate >= {ControlSeparationThreshold}"),
            new("wrongDomain_randomMsurIndex", "wrong-domain", randomMsurDen, randomMsurHits,
                randomMsurRate, positiveMsur - randomMsurRate,
                randomMsurDen > 0 && positiveMsur - randomMsurRate >= ControlSeparationThreshold,
                $"deterministic random in-range MSUR index different from the recorded one; positive minus random destructible rate >= {ControlSeparationThreshold}"),
            new("wrongDomain_randomMdosIndex", "wrong-domain", randomMdosDen, randomMdosHits,
                randomMdosRate, positiveMdos - randomMdosRate,
                randomMdosDen > 0 && positiveMdos - randomMdosRate >= ControlSeparationThreshold,
                $"deterministic random in-range MDOS index different from the recorded one; positive minus random placement-id rate >= {ControlSeparationThreshold}"),
            new("wrongDomain_randomMdosState", "wrong-domain", randomMdosStateDen, randomMdosStateHits,
                randomStateRate, 1.0 - randomStateRate,
                randomMdosStateDen > 0 && randomStateRate < 0.5,
                "a random in-range MDOS index must not reproduce the recorded record's DestructionState (rate < 0.5)"),
            new("wrongTarget_wrongTilePlacementPool", "wrong-target", mdsfRecords, word1WrongTilePlacement,
                wrongTileRate, positiveMdos - wrongTileRate,
                mdsfRecords > 0 && positiveMdos - wrongTileRate >= ControlSeparationThreshold,
                $"same placement-id measurement against a deterministically different tile's MDBI pool; positive minus wrong-target rate >= {ControlSeparationThreshold}"),
            new("legacy_invalidIndexReading", "wrong-domain", legacyDen, legacyHits,
                legacyRate, positiveMdos - legacyRate,
                legacyDen > 0 && legacyRate < 0.5,
                "legacy reading MDOS.word0 < MDBH.count must stay below 0.5; the MODF-uniqueId reading is the positive group"),
            new("fixture_zeroByteMissingCompanion", "fixture", 1, 1, 1.0, 0, true,
                $"companion present={companion.Present}, files={companion.FilesTotal}, zero-byte={companion.FilesZeroByte}; PM4 zero-byte skipped={filesZeroByte}; probe completed without crash"),
        };

        string[] notes =
        [
            "Layout verified against Pm4ResearchReader: MDOS/MDSF are 8-byte records (word0, word1); MSUR is 32 bytes with GroupKey at byte 0; classes 0x10..0x15 are destructible-building (WMO) surfaces (reference §5.1/§5.6).",
            "Placement truth is the union of MDBI words over the measured tile and its eight neighbours (Q13 established MDBI = MODF uniqueIds). No companion ADT bytes are read or exported.",
            "Both directions are reported: incoming MDSF reference counts per MDOS record and per destructible MSUR surface, with referenced/unreferenced denominators.",
            "The modal-pair group measures the pairwise association (word0 -> modal word1). Marginal class rates are invariant to a label shuffle; the modal-pair control is the discriminating negative for the word1 association only when a surface has more than one MDSF record. With exactly one record per addressed surface it is 1.0 by construction and cannot separate; the direction counts expose that property.",
            $"All random and shuffled controls use the fixed manifest seed {ShuffleSeed} with independent derived streams; wrong-domain indices are uniform over in-range indices excluding the recorded one.",
            "The legacy invalid-index reading (MDOS.word0 < MDBH.count) is reported as a wrong-domain rival, not as a positive group; the prior receipt refuted it.",
            "The companion fixture is census-only: a missing or zero-byte companion file contributes no measurement and must not crash the probe.",
            "Read-only: no production reader, writer, viewer, client root, GPU or training path is touched. Compilation and synthetic unit tests never prove runtime, visual, FPS, audio or real-client behaviour.",
        ];

        return new Pm4MdosMdsfReport(
            inputDirectory,
            filesTotal < 0 ? tiles.Count : filesTotal, filesZeroByte, tilesWithMdsf,
            mdsfRecords, mdosRecords, msurRecords, destructibleMsur, ShuffleSeed,
            groups, mdosDirection, msurDirection, controls, companion, notes);
    }

    // ── Helpers ────────────────────────────────────────────────────────────────────────────

    private static bool IsDestructible(byte groupKey)
        => groupKey >= DestructibleClassMin && groupKey <= DestructibleClassMax;

    private static double Rate(long hits, long denominator)
        => denominator == 0 ? 0 : (double)hits / denominator;

    private static int WrongIndex(Random rng, int count, int trueIndex)
    {
        if (count <= 1 || trueIndex < 0 || trueIndex >= count)
            return -1;
        int candidate = rng.Next(count - 1);
        return candidate >= trueIndex ? candidate + 1 : candidate;
    }

    private static Pm4MdosMdsfDirectionCount BuildDirection(
        string label, long population, long[][] refs, string note)
    {
        long referenced = 0, total = 0, max = 0;
        foreach (long[] counts in refs)
        {
            foreach (long count in counts)
            {
                total += count;
                if (count > 0)
                    referenced++;
                max = Math.Max(max, count);
            }
        }
        return new Pm4MdosMdsfDirectionCount(label, population, referenced, population - referenced,
            Rate(referenced, population), total, max, note);
    }

    private static Pm4MdosMdsfDirectionCount BuildDestructibleDirection(
        IReadOnlyList<Pm4MdosMdsfTileInput> tiles, long[][] refs, long destructiblePopulation)
    {
        long referenced = 0, total = 0, max = 0;
        for (int t = 0; t < tiles.Count; t++)
        {
            for (int i = 0; i < tiles[t].Msur.Count; i++)
            {
                if (!IsDestructible(tiles[t].Msur[i].GroupKey))
                    continue;
                long count = refs[t][i];
                total += count;
                if (count > 0)
                    referenced++;
                max = Math.Max(max, count);
            }
        }
        return new Pm4MdosMdsfDirectionCount(
            "destructible MSUR -> incoming MDSF references", destructiblePopulation, referenced,
            destructiblePopulation - referenced, Rate(referenced, destructiblePopulation), total, max,
            "only MSUR surfaces with class 0x10..0x15 are in the population");
    }

    private static long CountModalPairs(IReadOnlyList<Pm4MdosMdsfTileInput> tiles)
    {
        long hits = 0;
        foreach (Pm4MdosMdsfTileInput tile in tiles)
        {
            var byMsur = new Dictionary<uint, Dictionary<uint, long>>();
            foreach (Pm4MdsfEntry record in tile.Mdsf)
            {
                if (!byMsur.TryGetValue(record.MsurIndex, out Dictionary<uint, long>? counts))
                    byMsur[record.MsurIndex] = counts = [];
                counts[record.MdosIndex] = counts.GetValueOrDefault(record.MdosIndex) + 1;
            }
            foreach (Pm4MdsfEntry record in tile.Mdsf)
            {
                Dictionary<uint, long> counts = byMsur[record.MsurIndex];
                long best = counts.Values.Max();
                if (counts[record.MdosIndex] == best && counts.Values.Count(v => v == best) == 1)
                    hits++;
            }
        }
        return hits;
    }

    private static long CountShuffled(
        IReadOnlyList<Pm4MdosMdsfTileInput> tiles, bool useWord0, int seed,
        IReadOnlyList<HashSet<uint>> placementPool)
    {
        long hits = 0;
        var rng = new Random(seed);
        for (int t = 0; t < tiles.Count; t++)
        {
            Pm4MdosMdsfTileInput tile = tiles[t];
            uint[] labels = (useWord0
                ? tile.Mdsf.Select(static r => r.MsurIndex)
                : tile.Mdsf.Select(static r => r.MdosIndex)).ToArray();
            Shuffle(labels, rng);
            for (int i = 0; i < labels.Length; i++)
            {
                if (useWord0)
                {
                    if (labels[i] < (uint)tile.Msur.Count && IsDestructible(tile.Msur[(int)labels[i]].GroupKey))
                        hits++;
                }
                else if (labels[i] < (uint)tile.Mdos.Count
                    && placementPool[t].Contains(tile.Mdos[(int)labels[i]].DestructibleBuildingIndex))
                {
                    hits++;
                }
            }
        }
        return hits;
    }

    private static long CountShuffledModalPairs(IReadOnlyList<Pm4MdosMdsfTileInput> tiles, int seed)
    {
        long hits = 0;
        var rng = new Random(seed);
        foreach (Pm4MdosMdsfTileInput tile in tiles)
        {
            uint[] labels = tile.Mdsf.Select(static r => r.MdosIndex).ToArray();
            Shuffle(labels, rng);
            var byMsur = new Dictionary<uint, Dictionary<uint, long>>();
            for (int i = 0; i < labels.Length; i++)
            {
                uint msur = tile.Mdsf[i].MsurIndex;
                if (!byMsur.TryGetValue(msur, out Dictionary<uint, long>? counts))
                    byMsur[msur] = counts = [];
                counts[labels[i]] = counts.GetValueOrDefault(labels[i]) + 1;
            }
            for (int i = 0; i < labels.Length; i++)
            {
                Dictionary<uint, long> counts = byMsur[tile.Mdsf[i].MsurIndex];
                long best = counts.Values.Max();
                if (counts[labels[i]] == best && counts.Values.Count(v => v == best) == 1)
                    hits++;
            }
        }
        return hits;
    }

    private static void Shuffle(uint[] values, Random rng)
    {
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    private static Pm4MdosMdsfCompanionCensus CensusCompanion(string? directory)
    {
        if (string.IsNullOrWhiteSpace(directory) || !Directory.Exists(directory))
            return new Pm4MdosMdsfCompanionCensus(false, 0, 0);

        int total = 0, zero = 0;
        foreach (string path in Directory.EnumerateFiles(directory, "*", SearchOption.TopDirectoryOnly))
        {
            total++;
            if (new FileInfo(path).Length == 0)
                zero++;
        }
        return new Pm4MdosMdsfCompanionCensus(true, total, zero);
    }
}
