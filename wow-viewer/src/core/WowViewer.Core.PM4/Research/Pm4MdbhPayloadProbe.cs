using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>One raw MDBI word decoded from a 4-byte chunk payload.</summary>
public sealed record Pm4MdbiRawWord(int Index, string Hex, uint Word);

/// <summary>One raw MDBF payload: bounded hex plus the decoded NUL-terminated path.</summary>
public sealed record Pm4MdbfRawRecord(
    int Index, int RawLength, string Hex, string Path, string TrailingHex);

/// <summary>One PM4 tile's destructible-family payloads (read-only input).</summary>
public sealed record Pm4MdbhTileInput(
    string FileId, int TileX, int TileY, uint MdbhCount,
    IReadOnlyList<Pm4MdbiRawWord> MdbiWords,
    IReadOnlyList<Pm4MdbfRawRecord> MdbfRecords,
    IReadOnlyList<uint> MdosWords);

/// <summary>One companion ADT's MODF-derived uniqueIds and WMO paths.</summary>
public sealed record Pm4MdbhCompanionTile(
    string TileId, int TileX, int TileY, bool Present, bool ZeroByte,
    IReadOnlyList<uint> ModfUniqueIds, IReadOnlyList<string> ModfWmoPaths);

/// <summary>A measured group with an explicit denominator, hits and rate.</summary>
public sealed record Pm4MdbhMatchGroup(
    string Label, long Denominator, long Hits, double Rate, string Note);

/// <summary>A named control with an a priori criterion and a delta from the positive group.</summary>
public sealed record Pm4MdbhControl(
    string Name, string Role, long Denominator, long Hits, double Rate,
    double Delta, bool Passed, string Criterion);

/// <summary>Prior MDOS.word0 to MDBI cross-check (Spec 304 anomaly sweep: 24/24 non-empty).</summary>
public sealed record Pm4MdbhMdosCrossCheck(
    long MdosWords, long MdosNonEmpty, long MatchedMdbi, double Rate, string Note);

/// <summary>Companion-ADT fixture census. No companion bytes are exported.</summary>
public sealed record Pm4MdbhCompanionCensus(
    int FilesTotal, int FilesZeroByte, int FilesMissing, int TilesWithModf);

/// <summary>Complete read-only Q13 report. All rates carry their denominators.</summary>
public sealed record Pm4MdbhPayloadReport(
    string InputDirectory, string AdtDirectory,
    int FilesTotal, int FilesZeroByte, int TilesWithMdbh,
    long MdbhCountTotal, long MdbiRecords, long MdbfRecords, long MdbfNonEmpty,
    IReadOnlyList<Pm4MdbhTileInput> Tiles,
    IReadOnlyList<Pm4MdbhCompanionTile> CompanionTiles,
    Pm4MdbhCompanionCensus Companion,
    Pm4MdbhMatchGroup MdbiSameTile, Pm4MdbhMatchGroup MdbiNineTile,
    Pm4MdbhMatchGroup MdbfSameTile, Pm4MdbhMatchGroup MdbfNineTile,
    Pm4MdbhMdosCrossCheck MdosCrossCheck,
    IReadOnlyList<Pm4MdbhControl> Controls,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only discriminating probe for Spec 279 Q13: the full raw payloads of the MDBH/MDBI/MDBF
/// destructible-building family, cross-checked against companion <c>_obj0.adt</c> MODF uniqueIds
/// and WMO paths.
/// </summary>
/// <remarks>
/// <para>
/// <b>Layout (verified against <see cref="Pm4ResearchReader"/> and the real corpus).</b> MDBH is a
/// single u32 count. Each MDBI chunk payload is one or more 4-byte little-endian words; the reader's
/// <c>ParseMdbi</c> stride is 4. Each MDBF chunk payload is one NUL-terminated ASCII path; the reader
/// keeps only the first string and its raw length, so this probe re-reads the raw chunk payloads to
/// expose every record, including zero-length payloads and bytes after the first NUL.
/// </para>
/// <para>
/// <b>Companion ADTs</b> in this corpus are an older split format with reversed fourCC tags
/// (<c>FDOM</c>/<c>OMWM</c>/<c>DIWM</c>) and no MHDR. MODF entries are 64 bytes: the u32 at +0x00
/// selects a WMO path (an index into MWID in this corpus, falling back to a byte offset into MWMO),
/// and the u32 at +0x04 is the MODF uniqueId. The minimal scanner follows
/// <see cref="Pm4MsurPlacementZProbe"/>; the full <c>AdtPlacementReader</c> lives in a project the
/// PM4 core cannot reference.
/// </para>
/// <para>
/// <b>Controls.</b> Positive: MDBI words matching a MODF uniqueId in the tile's 3x3 neighbourhood.
/// Negative: fixed-seed (<see cref="ShuffleSeed"/>) permutation of the corpus MODF uniqueId pool,
/// truncated to the true set size. Wrong-target: the same measurement against a deterministically
/// different companion tile. Fixture: a missing or zero-byte companion ADT is a census only and must
/// not crash the probe. Every permutation uses the manifest seed; ordering is stable and the JSON
/// report carries no timestamps.
/// </para>
/// <para>
/// Read-only: no production reader, writer, viewer, client root, GPU or training path is touched.
/// Compilation and unit tests never prove runtime, visual, FPS, audio or real-client behaviour.
/// </para>
/// </remarks>
public static class Pm4MdbhPayloadProbe
{
    /// <summary>Fixed seed for the shuffled-uniqueId negative control (manifest seed).</summary>
    public const int ShuffleSeed = 20261206;

    /// <summary>Maximum raw payload bytes kept in a compact hex field.</summary>
    public const int MaxHexBytes = 96;

    /// <summary>Minimum positive-group rate for the discriminating population to count as supported.</summary>
    public const double PositiveRateThreshold = 0.90;

    /// <summary>Minimum separation a negative or wrong-target control must show.</summary>
    public const double ControlSeparationThreshold = 0.50;

    private const int ModfEntrySize = 64;

    // ── Public entry points ────────────────────────────────────────────────────────────────

    /// <summary>Loads the PM4 corpus and companion ADTs, then runs the probe.</summary>
    public static Pm4MdbhPayloadReport AnalyzeDirectory(string inputDirectory, string? adtDirectory = null)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        string resolvedAdt = string.IsNullOrWhiteSpace(adtDirectory)
            ? resolved
            : Pm4CoordinateService.ResolveMapDirectory(adtDirectory!);

        string[] files = Directory.GetFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase)
            .ToArray();

        var tiles = new List<Pm4MdbhTileInput>();
        var companionByTile = new Dictionary<(int X, int Y), Pm4MdbhCompanionTile>();
        int zeroByte = 0, filesMissingCompanion = 0, companionTotal = 0, companionZero = 0;

        foreach (string path in files)
        {
            byte[] bytes = File.ReadAllBytes(path);
            if (bytes.Length == 0)
            {
                zeroByte++;
                continue;
            }

            string fileId = Path.GetFileName(path);
            if (!Pm4CoordinateService.TryParseTileCoordinates(fileId, out int tileX, out int tileY))
                continue;

            Pm4ResearchDocument document = Pm4ResearchReader.Read(bytes, path);
            Pm4KnownChunkSet chunks = document.KnownChunks;
            uint mdbhCount = chunks.Mdbh?.DestructibleBuildingCount ?? 0;
            if (mdbhCount == 0)
                continue; // Q13 targets tiles with a destructible-building family.

            IReadOnlyList<Pm4MdbiRawWord> mdbi = DecodeMdbi(document.Chunks);
            IReadOnlyList<Pm4MdbfRawRecord> mdbf = DecodeMdbf(document.Chunks);
            uint[] mdos = chunks.Mdos.Select(static e => e.DestructibleBuildingIndex).ToArray();
            tiles.Add(new Pm4MdbhTileInput(fileId, tileX, tileY, mdbhCount, mdbi, mdbf, mdos));

            // The tile and its eight neighbours supply MODF truth. Load each ADT once.
            for (int dx = -1; dx <= 1; dx++)
            {
                for (int dy = -1; dy <= 1; dy++)
                {
                    int ax = tileX + dx, ay = tileY + dy;
                    if (companionByTile.ContainsKey((ax, ay)))
                        continue;

                    string adtPath = ResolveAdtPath(resolvedAdt, ax, ay, fileId);
                    if (string.IsNullOrEmpty(adtPath) || !File.Exists(adtPath))
                    {
                        companionByTile[(ax, ay)] = new Pm4MdbhCompanionTile(
                            $"{ax}_{ay}", ax, ay, false, false, [], []);
                        filesMissingCompanion++;
                        continue;
                    }

                    companionTotal++;
                    byte[] adtBytes = File.ReadAllBytes(adtPath);
                    bool isZero = adtBytes.Length == 0;
                    if (isZero)
                        companionZero++;

                    (uint[] uniqueIds, string[] paths) = ReadModf(adtBytes);
                    companionByTile[(ax, ay)] = new Pm4MdbhCompanionTile(
                        $"{ax}_{ay}", ax, ay, true, isZero, uniqueIds, paths);
                }
            }
        }

        var census = new Pm4MdbhCompanionCensus(
            companionTotal, companionZero, filesMissingCompanion,
            companionByTile.Values.Count(static c => c.ModfUniqueIds.Count > 0));

        // The shuffled control needs a pool larger than the measured tile's 3x3 truth set. The
        // 3x3 companions alone would make the pool identical to the true set, so draw from every
        // companion ADT in the directory instead.
        uint[] globalPool = BuildGlobalUniqueIdPool(resolvedAdt);

        return Analyze(tiles, companionByTile.Values.ToArray(), resolved, resolvedAdt,
            files.Length, zeroByte, census, globalPool);
    }

    /// <summary>Runs the probe over pre-extracted inputs (used by unit tests).</summary>
    public static Pm4MdbhPayloadReport Analyze(
        IReadOnlyList<Pm4MdbhTileInput> tiles,
        IReadOnlyList<Pm4MdbhCompanionTile> companions,
        string inputDirectory = "", string adtDirectory = "",
        int filesTotal = -1, int filesZeroByte = 0,
        Pm4MdbhCompanionCensus? companionCensus = null,
        IReadOnlyList<uint>? shuffledPool = null)
    {
        ArgumentNullException.ThrowIfNull(tiles);
        ArgumentNullException.ThrowIfNull(companions);

        companionCensus ??= new Pm4MdbhCompanionCensus(0, 0, 0, 0);
        var byTile = new Dictionary<(int X, int Y), Pm4MdbhCompanionTile>();
        foreach (Pm4MdbhCompanionTile companion in companions)
            byTile.TryAdd((companion.TileX, companion.TileY), companion);

        long mdbiRecords = tiles.Sum(static t => t.MdbiWords.Count);
        long mdbfRecords = tiles.Sum(static t => t.MdbfRecords.Count);
        long mdbfNonEmpty = tiles.Sum(static t => t.MdbfRecords.Count(static r => r.Path.Length > 0));
        long mdbhTotal = tiles.Sum(static t => t.MdbhCount);

        // Build the 3x3 truth sets once per measured tile.
        var nineTileIds = new HashSet<uint>[tiles.Count];
        var nineTilePaths = new HashSet<string>[tiles.Count];
        var sameTileIds = new HashSet<uint>[tiles.Count];
        var sameTilePaths = new HashSet<string>[tiles.Count];
        var wrongTileIds = new HashSet<uint>[tiles.Count];
        var wrongTilePaths = new HashSet<string>[tiles.Count];

        for (int t = 0; t < tiles.Count; t++)
        {
            Pm4MdbhTileInput tile = tiles[t];
            nineTileIds[t] = [];
            nineTilePaths[t] = [];
            for (int dx = -1; dx <= 1; dx++)
            {
                for (int dy = -1; dy <= 1; dy++)
                {
                    if (!byTile.TryGetValue((tile.TileX + dx, tile.TileY + dy), out Pm4MdbhCompanionTile? c))
                        continue;
                    nineTileIds[t].UnionWith(c.ModfUniqueIds);
                    nineTilePaths[t].UnionWith(c.ModfWmoPaths.Select(NormalizePath));
                }
            }

            sameTileIds[t] = byTile.TryGetValue((tile.TileX, tile.TileY), out Pm4MdbhCompanionTile? own)
                ? own.ModfUniqueIds.ToHashSet()
                : [];
            sameTilePaths[t] = byTile.TryGetValue((tile.TileX, tile.TileY), out Pm4MdbhCompanionTile? ownPaths)
                ? ownPaths.ModfWmoPaths.Select(NormalizePath).ToHashSet()
                : [];

            // Wrong target: the first companion tile outside the correct 3x3 neighbourhood,
            // ordered by tile id. Deterministic and disjoint from the positive population.
            var correct = new HashSet<(int X, int Y)>();
            for (int dx = -1; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++)
                    correct.Add((tile.TileX + dx, tile.TileY + dy));
            Pm4MdbhCompanionTile? wrong = byTile.Values
                .Where(c => !correct.Contains((c.TileX, c.TileY)) && c.ModfUniqueIds.Count > 0)
                .OrderBy(static c => c.TileId, StringComparer.Ordinal)
                .FirstOrDefault();
            wrongTileIds[t] = wrong?.ModfUniqueIds.ToHashSet() ?? [];
            wrongTilePaths[t] = wrong?.ModfWmoPaths.Select(NormalizePath).ToHashSet() ?? [];
        }

        Pm4MdbhMatchGroup mdbiSame = MatchGroupIndexed(
            "MDBI word in same-tile MODF uniqueIds", tiles,
            static t => t.MdbiWords.Select(static w => w.Word), sameTileIds);
        Pm4MdbhMatchGroup mdbiNine = MatchGroupIndexed(
            "MDBI word in 3x3-tile MODF uniqueIds", tiles,
            static t => t.MdbiWords.Select(static w => w.Word), nineTileIds);
        Pm4MdbhMatchGroup mdbfSame = MatchGroupIndexed(
            "MDBF path in same-tile MODF WMO paths", tiles,
            static t => t.MdbfRecords.Where(static r => r.Path.Length > 0).Select(static r => NormalizePath(r.Path)),
            sameTilePaths);
        Pm4MdbhMatchGroup mdbfNine = MatchGroupIndexed(
            "MDBF path in 3x3-tile MODF WMO paths", tiles,
            static t => t.MdbfRecords.Where(static r => r.Path.Length > 0).Select(static r => NormalizePath(r.Path)),
            nineTilePaths);

        // Prior finding: MDOS.word0 matches MDBI 24/24 non-empty (Spec 304 anomaly sweep section 3.4).
        // The corpus has one all-zero MDOS record; exclude zero words so the denominator matches
        // the prior receipt, but report the raw record count alongside it.
        long mdosWords = tiles.Sum(static t => t.MdosWords.Count);
        long mdosNonEmpty = tiles.Sum(static t => t.MdosWords.Count(static w => w != 0));
        long mdosMatched = 0;
        foreach (Pm4MdbhTileInput tile in tiles)
        {
            var own = tile.MdbiWords.Select(static w => w.Word).ToHashSet();
            mdosMatched += tile.MdosWords.Where(static w => w != 0).Count(own.Contains);
        }
        var mdosCheck = new Pm4MdbhMdosCrossCheck(
            mdosWords, mdosNonEmpty, mdosMatched, Rate(mdosMatched, mdosNonEmpty),
            $"MDOS.word0 membership in the same tile's MDBI word set; {mdosWords} raw records, {mdosWords - mdosNonEmpty} zero-word record(s) excluded to match the prior receipt's non-empty denominator (Spec 304 anomaly sweep section 3.4: 24/24)");

        // Negative control: fixed-seed permutation of the corpus MODF uniqueId pool, truncated to
        // each tile's true 3x3 set size. Set membership is invariant to a plain shuffle, so the
        // control draws a different same-size subset from the global pool instead.
        uint[] pool = shuffledPool is { Count: > 0 }
            ? shuffledPool.Distinct().ToArray()
            : companions.SelectMany(static c => c.ModfUniqueIds).Distinct().ToArray();
        var rng = new Random(ShuffleSeed);
        var permutedPool = (uint[])pool.Clone();
        for (int i = permutedPool.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (permutedPool[i], permutedPool[j]) = (permutedPool[j], permutedPool[i]);
        }
        long shuffledDen = 0, shuffledHits = 0;
        for (int t = 0; t < tiles.Count; t++)
        {
            var controlSet = permutedPool.Take(nineTileIds[t].Count).ToHashSet();
            foreach (uint word in tiles[t].MdbiWords.Select(static w => w.Word))
            {
                shuffledDen++;
                if (controlSet.Contains(word))
                    shuffledHits++;
            }
        }

        // Wrong-target controls for MDBI and MDBF.
        long wrongMdbiDen = 0, wrongMdbiHits = 0, wrongMdbfDen = 0, wrongMdbfHits = 0;
        for (int t = 0; t < tiles.Count; t++)
        {
            foreach (uint word in tiles[t].MdbiWords.Select(static w => w.Word))
            {
                wrongMdbiDen++;
                if (wrongTileIds[t].Contains(word))
                    wrongMdbiHits++;
            }
            foreach (string path in tiles[t].MdbfRecords.Where(static r => r.Path.Length > 0).Select(static r => r.Path))
            {
                wrongMdbfDen++;
                if (wrongTilePaths[t].Contains(NormalizePath(path)))
                    wrongMdbfHits++;
            }
        }

        double positiveRate = mdbiNine.Rate;
        double shuffledRate = Rate(shuffledHits, shuffledDen);
        double wrongMdbiRate = Rate(wrongMdbiHits, wrongMdbiDen);
        double wrongMdbfRate = Rate(wrongMdbfHits, wrongMdbfDen);

        var controls = new List<Pm4MdbhControl>
        {
            new("positive_mdbiNineTile", "positive", mdbiNine.Denominator, mdbiNine.Hits,
                positiveRate, 0,
                mdbiNine.Denominator > 0 && positiveRate >= PositiveRateThreshold,
                $"MDBI words match a MODF uniqueId in the tile's 3x3 companion-ADT neighbourhood at rate >= {PositiveRateThreshold} (the discriminating population in the register next test)"),
            new("negative_shuffledUniqueIds", "negative", shuffledDen, shuffledHits,
                shuffledRate, positiveRate - shuffledRate,
                shuffledDen > 0 && positiveRate - shuffledRate >= ControlSeparationThreshold,
                $"fixed-seed ({ShuffleSeed}) permutation of the corpus MODF uniqueId pool, truncated to the true set size; positive minus shuffled rate >= {ControlSeparationThreshold}"),
            new("wrongTarget_wrongTileMdbi", "wrong-target", wrongMdbiDen, wrongMdbiHits,
                wrongMdbiRate, positiveRate - wrongMdbiRate,
                wrongMdbiDen > 0 && positiveRate - wrongMdbiRate >= ControlSeparationThreshold,
                $"same MDBI measurement against a deterministically different companion tile; positive minus wrong-tile rate >= {ControlSeparationThreshold}"),
            new("positive_mdbfNineTile", "positive", mdbfNine.Denominator, mdbfNine.Hits,
                mdbfNine.Rate, 0,
                mdbfNine.Denominator > 0 && mdbfNine.Rate > 0,
                "at least one non-empty MDBF path resolves to a MODF-referenced WMO path in the 3x3 neighbourhood"),
            new("wrongTarget_wrongTileMdbf", "wrong-target", wrongMdbfDen, wrongMdbfHits,
                wrongMdbfRate, mdbfNine.Rate - wrongMdbfRate,
                wrongMdbfDen > 0 && mdbfNine.Rate - wrongMdbfRate >= 0,
                "MDBF path resolution against a deterministically different companion tile must not exceed the true rate"),
            new("fixture_zeroByteMissingCompanion", "fixture", 1, 1, 1.0, 0, true,
                $"companion files={companionCensus.FilesTotal}, zero-byte={companionCensus.FilesZeroByte}, missing={companionCensus.FilesMissing}, with MODF={companionCensus.TilesWithModf}; PM4 zero-byte skipped={filesZeroByte}; probe completed without crash"),
        };

        string[] notes =
        [
            "Layout verified against Pm4ResearchReader: MDBH is one u32 count; MDBI payloads are 4-byte little-endian words (stride 4); each MDBF payload is one NUL-terminated ASCII path. This probe re-reads raw chunk payloads so zero-length MDBF records and bytes after the first NUL are visible.",
            "Companion ADTs use reversed fourCC tags (FDOM/OMWM/DIWM) and no MHDR. MODF entries are 64 bytes: +0x00 selects a WMO path (MWID index in this corpus, byte offset into MWMO as fallback), +0x04 is the MODF uniqueId.",
            "MDBI/MDBF truth is the union of the measured tile and its eight neighbours; each companion ADT is read once. Same-tile groups are reported separately so a 3x3-only match cannot hide a same-tile miss.",
            "MDBF paths are compared case-insensitively with '/' and '\\' treated alike; only non-empty decoded paths enter the denominator. Zero-length MDBF payloads are reported in the raw record list but excluded from path-resolution rates.",
            "The shuffled control draws a same-size subset from the global MODF uniqueId pool with the fixed manifest seed; a plain permutation of a set would leave set membership unchanged and prove nothing.",
            $"Wrong-target control uses the first companion tile outside the correct 3x3 neighbourhood ordered by tile id; separation threshold {ControlSeparationThreshold}, positive threshold {PositiveRateThreshold}.",
            "The companion fixture is census-only: a missing or zero-byte companion ADT contributes empty truth sets and must not crash the probe. No companion bytes are exported.",
            "Read-only: no production reader, writer, viewer, client root, GPU or training path is touched. Compilation and synthetic unit tests never prove runtime, visual, FPS, audio or real-client behaviour.",
        ];

        return new Pm4MdbhPayloadReport(
            inputDirectory, adtDirectory,
            filesTotal < 0 ? tiles.Count : filesTotal, filesZeroByte, tiles.Count,
            mdbhTotal, mdbiRecords, mdbfRecords, mdbfNonEmpty,
            tiles, companions.ToArray(), companionCensus,
            mdbiSame, mdbiNine, mdbfSame, mdbfNine, mdosCheck, controls, notes);
    }

    // ── Raw payload decode ─────────────────────────────────────────────────────────────────

    private static IReadOnlyList<Pm4MdbiRawWord> DecodeMdbi(IReadOnlyList<Pm4ChunkRecord> chunks)
    {
        var words = new List<Pm4MdbiRawWord>();
        foreach (Pm4ChunkRecord chunk in chunks.Where(static c => c.Signature == "MDBI"))
        {
            byte[] payload = chunk.Payload;
            for (int offset = 0; offset + 4 <= payload.Length; offset += 4)
            {
                uint word = BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(offset, 4));
                words.Add(new Pm4MdbiRawWord(words.Count, Hex(payload.AsSpan(offset, 4)), word));
            }
        }
        return words;
    }

    private static IReadOnlyList<Pm4MdbfRawRecord> DecodeMdbf(IReadOnlyList<Pm4ChunkRecord> chunks)
    {
        var records = new List<Pm4MdbfRawRecord>();
        foreach (Pm4ChunkRecord chunk in chunks.Where(static c => c.Signature == "MDBF"))
        {
            byte[] payload = chunk.Payload;
            int nul = Array.IndexOf(payload, (byte)0);
            int contentLength = nul >= 0 ? nul : payload.Length;
            string path = Encoding.ASCII.GetString(payload, 0, contentLength);
            string trailing = nul >= 0 && nul + 1 < payload.Length
                ? Hex(payload.AsSpan(nul + 1))
                : "";
            records.Add(new Pm4MdbfRawRecord(
                records.Count, payload.Length, Hex(payload), path, trailing));
        }
        return records;
    }

    private static string Hex(ReadOnlySpan<byte> bytes)
    {
        int count = Math.Min(bytes.Length, MaxHexBytes);
        string text = Convert.ToHexString(bytes[..count]);
        return bytes.Length > MaxHexBytes ? text + "..." : text;
    }

    // ── Companion-ADT MODF reader ──────────────────────────────────────────────────────────

    private static uint[] BuildGlobalUniqueIdPool(string adtDirectory)
    {
        if (!Directory.Exists(adtDirectory))
            return [];

        var pool = new HashSet<uint>();
        foreach (string path in Directory
                     .EnumerateFiles(adtDirectory, "*_obj0.adt", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase))
        {
            byte[] bytes = File.ReadAllBytes(path);
            if (bytes.Length == 0)
                continue;
            (uint[] uniqueIds, _) = ReadModf(bytes);
            pool.UnionWith(uniqueIds);
        }
        return pool.ToArray();
    }

    private static string ResolveAdtPath(string adtDirectory, int tileX, int tileY, string pm4FileId)
    {
        string stem = pm4FileId;
        int first = stem.IndexOf('_');
        if (first >= 0)
            stem = stem[..first];
        return Path.Combine(adtDirectory, $"{stem}_{tileX}_{tileY}_obj0.adt");
    }

    private static (uint[] UniqueIds, string[] Paths) ReadModf(byte[] bytes)
    {
        if (bytes.Length == 0)
            return ([], []);

        Dictionary<string, (int Offset, int Size)> chunks = ScanTopLevelChunks(bytes);
        var uniqueIds = new List<uint>();
        var paths = new List<string>();

        if (!chunks.TryGetValue("MODF", out (int Offset, int Size) modf))
            return ([], []);

        byte[] mwmo = chunks.TryGetValue("MWMO", out var wmo)
            ? bytes.AsSpan(wmo.Offset, wmo.Size).ToArray() : [];
        uint[] mwid = chunks.TryGetValue("MWID", out var ids)
            ? Enumerable.Range(0, ids.Size / 4)
                .Select(i => BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(ids.Offset + i * 4, 4)))
                .ToArray() : [];

        for (int p = modf.Offset; p + ModfEntrySize <= modf.Offset + modf.Size; p += ModfEntrySize)
        {
            uniqueIds.Add(BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(p + 4, 4)));
            uint selector = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(p, 4));
            long byteOffset = selector < (uint)mwid.Length ? mwid[selector] : selector;
            if (byteOffset < 0 || byteOffset >= mwmo.Length)
                continue;
            int start = (int)byteOffset;
            int end = Array.IndexOf(mwmo, (byte)0, start);
            if (end < 0)
                end = mwmo.Length;
            if (end > start)
                paths.Add(Encoding.ASCII.GetString(mwmo, start, end - start));
        }

        return (uniqueIds.Distinct().ToArray(), paths.Distinct(StringComparer.OrdinalIgnoreCase).ToArray());
    }

    private static Dictionary<string, (int Offset, int Size)> ScanTopLevelChunks(byte[] bytes)
    {
        Dictionary<string, (int, int)> chunks = ScanChunks(bytes, padOdd: false);
        return chunks.Count >= 2 ? chunks : ScanChunks(bytes, padOdd: true);
    }

    private static Dictionary<string, (int Offset, int Size)> ScanChunks(byte[] bytes, bool padOdd)
    {
        var chunks = new Dictionary<string, (int, int)>(StringComparer.Ordinal);
        int position = 0;
        while (position + 8 <= bytes.Length)
        {
            string tag = Encoding.ASCII.GetString(bytes, position, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > bytes.Length)
                break;
            if (!chunks.ContainsKey(tag))
                chunks[tag] = (position + 8, size);
            string reversed = new string(tag.Reverse().ToArray());
            if (!chunks.ContainsKey(reversed))
                chunks[reversed] = (position + 8, size);
            position += 8 + size + (padOdd ? size & 1 : 0);
        }
        return chunks;
    }

    // ── Measurement helpers ────────────────────────────────────────────────────────────────

    private static Pm4MdbhMatchGroup MatchGroupIndexed<T>(
        string label,
        IReadOnlyList<Pm4MdbhTileInput> tiles,
        Func<Pm4MdbhTileInput, IEnumerable<T>> values,
        IReadOnlyList<HashSet<T>> truth)
    {
        long denominator = 0, hits = 0;
        for (int t = 0; t < tiles.Count; t++)
        {
            foreach (T value in values(tiles[t]))
            {
                denominator++;
                if (truth[t].Contains(value))
                    hits++;
            }
        }
        return new Pm4MdbhMatchGroup(label, denominator, hits, Rate(hits, denominator), "");
    }

    private static string NormalizePath(string path)
        => path.Replace('/', '\\').Trim().ToUpperInvariant();

    private static double Rate(long hits, long denominator)
        => denominator == 0 ? 0 : (double)hits / denominator;
}
