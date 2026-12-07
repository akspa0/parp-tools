using System.Buffers.Binary;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>Per-tile measurement for the Spec 279 2D-residuals steepness and MCNR probe.</summary>
public sealed record Pm4SteepnessTileResult(
    string Tile, int TileX, int TileY, string Pm4File, string? AdtFile,
    uint? MverChunkSize, uint? MverVersionPayload,
    int McnkWithMcnr, int McnkWithMcvt, int? DetectedUpByte,
    long CoveredCells, long SteepCells,
    long SmallCells, long SmallSteep, double? SmallSteepRate,
    long LargeCells, long LargeSteep, double? LargeSteepRate,
    double? EnrichmentRatio, string Category);

/// <summary>Known-normal comparison for one MCNR signed-byte slot (+0, +1, +2).</summary>
public sealed record Pm4McnrComponentStats(
    int ByteIndex, double MeanAbsByte, double? MaeAgainstMcvtNormalZ, long SampleCount);

/// <summary>Summary of MVER payload vs chunk-size parsing and MCVT known-normal MCNR verification.</summary>
public sealed record Pm4McnrControlSummary(
    IReadOnlyDictionary<uint, int> MverChunkSizeCounts,
    IReadOnlyDictionary<uint, int> MverPayloadCounts,
    int TotalMcnkWithMcnr,
    int TotalMcnkWithMcnrAndMcvt,
    IReadOnlyList<Pm4McnrComponentStats> Components,
    int DominantUpByte,
    int BestMcvtMatchByte,
    string Finding);

/// <summary>A named control arm with explicit denominator, rates, separation delta and pass flag.</summary>
public sealed record Pm4SteepnessControl(
    string Name, string Role, int Tiles,
    long SmallCells, long SmallSteep, double? SmallSteepRate,
    long LargeCells, long LargeSteep, double? LargeSteepRate,
    double DeltaDiff, bool Passed, string Criterion);

/// <summary>Corpus-wide aggregation across all tiles with MPRR and companion root ADTs.</summary>
public sealed record Pm4SteepnessCorpusTotals(
    int TilesWithMprr,
    int TilesWithCompanionAdt,
    int TilesWithoutCompanionAdt,
    int TilesZeroByteCompanionAdt,
    bool Tile33_38HasCompanionAdt,
    bool Tile42_49HasCompanionAdt,
    int SubdividedSteepTiles,
    int TilesSmallExceedsLarge,
    int TilesRatioAtLeast2,
    int FlatUnsubdividedTiles,
    long CoveredCells,
    long SteepCells,
    long SmallCells,
    long SmallSteep,
    double? SmallSteepRate,
    long LargeCells,
    long LargeSteep,
    double? LargeSteepRate,
    double? EnrichmentRatio,
    double SteepDiffSmallMinusLarge);

/// <summary>Complete read-only report for the Spec 279 2D-residuals probe.</summary>
public sealed record Pm4SteepnessGeneralityReport(
    string InputDirectory,
    string AdtDirectory,
    int ShuffleSeed,
    float SteepNormalZThreshold,
    int FilesTotal,
    int FilesZeroByte,
    Pm4SteepnessCorpusTotals Corpus,
    Pm4McnrControlSummary McnrResolution,
    IReadOnlyList<Pm4SteepnessControl> Controls,
    IReadOnlyList<Pm4SteepnessTileResult> Tiles,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only Spec 279 <c>2D residuals</c> probe: tests whole-map generality of the MPRR small-leaf
/// vs steep-normal correlation across all tiles with companion root ADTs, records companion-ADT
/// absence for <c>33_38</c>/<c>42_49</c>, and resolves the <c>MCNR</c> up-byte vs <c>MVER</c>
/// conflict with a known-normal control computed from <c>MCVT</c> heightfield slopes.
/// </summary>
/// <remarks>
/// Read-only: no production reader, writer, terrain mesh, viewer, client root, GPU or training path
/// is touched. Compilation and synthetic unit tests prove arithmetic and wiring only; the real-file
/// numbers come from the CLI run against the corpus. No runtime, visual, FPS, audio or client
/// behaviour is claimed.
/// </remarks>
public static class Pm4SteepnessGeneralityProbe
{
    /// <summary>Matches <c>MprrTerrainGrid.SteepNormalZThreshold</c> (cos 53 deg).</summary>
    public const float SteepNormalZThreshold = 0.6f;

    /// <summary>Fixed manifest seed for permutation controls.</summary>
    public const int ShuffleSeed = 20261206;

    private const int GridSize = 512;
    private const int CellCount = GridSize * GridSize;
    private const int ChunkCells = 32;
    private const int McnkHeaderSize = 128;
    private const int SampleCount = 145;
    private const float TileSize = 533.33333f;
    private const float OuterStep = TileSize / 16f / 8f;

    /// <summary>Loads PM4 files and companion root ADTs from disk, then runs the probe.</summary>
    public static Pm4SteepnessGeneralityReport AnalyzeDirectory(string inputDirectory, string? adtDirectory = null)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        string resolvedAdt = string.IsNullOrWhiteSpace(adtDirectory)
            ? resolved
            : Pm4CoordinateService.ResolveMapDirectory(adtDirectory!);

        string[] pm4Paths = Directory.GetFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase)
            .ToArray();

        var tileEntries = new List<TileInput>();
        int zeroByte = 0;

        foreach (string path in pm4Paths)
        {
            byte[] pm4Bytes = File.ReadAllBytes(path);
            if (pm4Bytes.Length == 0)
            {
                zeroByte++;
                continue;
            }

            string fileName = Path.GetFileName(path);
            if (!Pm4CoordinateService.TryParseTileCoordinates(fileName, out int tileX, out int tileY))
                continue;

            Pm4ResearchDocument doc;
            try
            {
                doc = Pm4ResearchReader.Read(pm4Bytes, path);
            }
            catch (Exception ex) when (ex is ArgumentException or IndexOutOfRangeException or OverflowException)
            {
                continue;
            }

            Pm4ChunkRecord? mprrChunk = doc.Chunks.FirstOrDefault(static c => c.Signature == "MPRR");
            if (mprrChunk is null || mprrChunk.Payload.Length == 0)
                continue;

            IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseBlocks(mprrChunk.Payload);
            string? adtPath = ResolveRootAdtPath(resolvedAdt, tileX, tileY, fileName);
            byte[]? adtBytes = null;
            bool adtZeroByte = false;
            if (adtPath is not null)
            {
                adtBytes = File.ReadAllBytes(adtPath);
                if (adtBytes.Length == 0)
                {
                    adtZeroByte = true;
                    adtBytes = null;
                }
            }

            tileEntries.Add(new TileInput(
                Tile: $"{tileX:D2}_{tileY:D2}",
                TileX: tileX,
                TileY: tileY,
                Pm4File: fileName,
                AdtFile: adtPath is null ? null : Path.GetFileName(adtPath),
                AdtZeroByte: adtZeroByte,
                Blocks: blocks,
                AdtBytes: adtBytes));
        }

        return AnalyzeTiles(tileEntries, resolved, resolvedAdt, pm4Paths.Length, zeroByte);
    }

    /// <summary>Runs the probe on pre-loaded PM4 block lists and raw companion ADT bytes (testable without disk).</summary>
    public static Pm4SteepnessGeneralityReport AnalyzeTiles(
        IReadOnlyList<TileInput> entries,
        string inputDirectory = "",
        string adtDirectory = "",
        int filesTotal = -1,
        int filesZeroByte = 0)
    {
        ArgumentNullException.ThrowIfNull(entries);
        int totalFiles = filesTotal >= 0 ? filesTotal : entries.Count;

        var mverSizeCounts = new Dictionary<uint, int>();
        var mverPayloadCounts = new Dictionary<uint, int>();
        var absByteSums = new double[3];
        var maeSums = new double[3];
        long absByteSamples = 0;
        long maeSamples = 0;
        int totalMcnkWithMcnr = 0;
        int totalMcnkWithBoth = 0;

        var tileResults = new List<Pm4SteepnessTileResult>(entries.Count);
        var companionTiles = new List<CompanionTileGrid>();

        int tilesWithoutAdt = 0;
        int tilesZeroByteAdt = 0;
        bool tile33_38HasAdt = false;
        bool tile42_49HasAdt = false;

        int subdividedSteepTiles = 0;
        int tilesSmallExceedsLarge = 0;
        int tilesRatioAtLeast2 = 0;
        int flatUnsubdividedTiles = 0;

        long corpusCovered = 0, corpusSteep = 0;
        long corpusSmall = 0, corpusSmallSteep = 0;
        long corpusLarge = 0, corpusLargeSteep = 0;

        foreach (TileInput entry in entries.OrderBy(static e => e.Tile, StringComparer.Ordinal))
        {
            byte[] leafClass = BuildLeafSizeGrid(entry.Blocks, out int leafCount, out int internalCount);
            ParsedAdt? adt = entry.AdtBytes is null ? null : ParseCompanionAdt(entry.AdtBytes);

            if (entry.AdtZeroByte)
                tilesZeroByteAdt++;

            if (adt is null || adt.NormalZGrid is null)
            {
                tilesWithoutAdt++;
                string cat = entry.AdtZeroByte
                    ? "zero-byte-companion-adt"
                    : entry.AdtFile is null ? "no-companion-adt" : "unusable-companion-adt";
                tileResults.Add(new Pm4SteepnessTileResult(
                    entry.Tile, entry.TileX, entry.TileY, entry.Pm4File, entry.AdtFile,
                    adt?.MverChunkSize, adt?.MverVersionPayload,
                    adt?.McnkWithMcnr ?? 0, adt?.McnkWithMcvt ?? 0, adt?.UpByte,
                    0, 0, 0, 0, null, 0, 0, null, null, cat));
                continue;
            }

            if (entry.Tile == "33_38")
                tile33_38HasAdt = true;
            if (entry.Tile == "42_49")
                tile42_49HasAdt = true;

            if (adt.MverChunkSize.HasValue)
                Increment(mverSizeCounts, adt.MverChunkSize.Value);
            if (adt.MverVersionPayload.HasValue)
                Increment(mverPayloadCounts, adt.MverVersionPayload.Value);

            totalMcnkWithMcnr += adt.McnkWithMcnr;
            totalMcnkWithBoth += adt.McnkWithBoth;
            for (int c = 0; c < 3; c++)
            {
                absByteSums[c] += adt.AbsByteSums[c];
                maeSums[c] += adt.MaeSums[c];
            }
            absByteSamples += adt.AbsByteSamples;
            maeSamples += adt.MaeSamples;

            long covered = 0, steep = 0;
            long small = 0, smallSteep = 0;
            long large = 0, largeSteep = 0;
            var steepFlags = new List<bool>(CellCount);
            var isSmallFlags = new List<bool>(CellCount);

            for (int i = 0; i < CellCount; i++)
            {
                byte cls = leafClass[i];
                if (cls == 255)
                    continue;

                float nz = adt.NormalZGrid[i];
                if (float.IsNaN(nz))
                    continue;

                bool isSteep = nz < SteepNormalZThreshold;
                covered++;
                if (isSteep)
                    steep++;

                if (cls is 0 or 1)
                {
                    small++;
                    if (isSteep)
                        smallSteep++;
                    steepFlags.Add(isSteep);
                    isSmallFlags.Add(true);
                }
                else if (cls is 4 or 5)
                {
                    large++;
                    if (isSteep)
                        largeSteep++;
                    steepFlags.Add(isSteep);
                    isSmallFlags.Add(false);
                }
            }

            corpusCovered += covered;
            corpusSteep += steep;
            corpusSmall += small;
            corpusSmallSteep += smallSteep;
            corpusLarge += large;
            corpusLargeSteep += largeSteep;

            double? smallRate = Rate(smallSteep, small);
            double? largeRate = Rate(largeSteep, large);
            double? ratio = smallRate.HasValue && largeRate.HasValue && largeRate.Value > 0
                ? smallRate.Value / largeRate.Value
                : null;

            string category;
            if (internalCount == 0 && small == 0)
            {
                flatUnsubdividedTiles++;
                category = "unsubdivided";
            }
            else if (small > 0 && large > 0 && steep > 0)
            {
                subdividedSteepTiles++;
                if (smallRate > largeRate)
                    tilesSmallExceedsLarge++;
                if (ratio.HasValue && ratio.Value >= 2.0)
                    tilesRatioAtLeast2++;
                category = "subdivided-with-steep";
            }
            else
            {
                category = "subdivided-flat-or-partial";
            }

            tileResults.Add(new Pm4SteepnessTileResult(
                entry.Tile, entry.TileX, entry.TileY, entry.Pm4File, entry.AdtFile,
                adt.MverChunkSize, adt.MverVersionPayload,
                adt.McnkWithMcnr, adt.McnkWithMcvt, adt.UpByte,
                covered, steep, small, smallSteep, smallRate, large, largeSteep, largeRate,
                ratio, category));

            companionTiles.Add(new CompanionTileGrid(
                entry.Tile, leafClass, adt.NormalZGrid, steepFlags.ToArray(), isSmallFlags.ToArray()));
        }

        // Known-normal MCNR resolution
        var components = new List<Pm4McnrComponentStats>(3);
        int dominantByte = 0;
        int bestMcvtByte = 0;
        double bestMae = double.PositiveInfinity;
        for (int b = 0; b < 3; b++)
        {
            double meanAbs = absByteSamples > 0 ? absByteSums[b] / absByteSamples : 0.0;
            double? mae = maeSamples > 0 ? maeSums[b] / maeSamples : null;
            components.Add(new Pm4McnrComponentStats(b, meanAbs, mae, maeSamples > 0 ? maeSamples : absByteSamples));
            if (meanAbs > (absByteSamples > 0 ? absByteSums[dominantByte] / absByteSamples : -1.0))
                dominantByte = b;
            if (mae.HasValue && mae.Value < bestMae)
            {
                bestMae = mae.Value;
                bestMcvtByte = b;
            }
        }

        string mverPayloadText = mverPayloadCounts.Count == 0
            ? "none"
            : string.Join(", ", mverPayloadCounts.OrderBy(static kv => kv.Key).Select(static kv => $"{kv.Key}:{kv.Value}"));
        string mverSizeText = mverSizeCounts.Count == 0
            ? "none"
            : string.Join(", ", mverSizeCounts.OrderBy(static kv => kv.Key).Select(static kv => $"{kv.Key}:{kv.Value}"));
        string mcnrFinding =
            $"MVER chunk-size=[{mverSizeText}] (offset +4, misread as version in Phase 2D); " +
            $"MVER version-payload=[{mverPayloadText}] (offset +8); " +
            $"dominant MCNR byte=+{dominantByte}, lowest MCVT-normal-Z MAE byte=+{bestMcvtByte}.";

        var mcnrSummary = new Pm4McnrControlSummary(
            mverSizeCounts, mverPayloadCounts, totalMcnkWithMcnr, totalMcnkWithBoth,
            components, dominantByte, bestMcvtByte, mcnrFinding);

        // Controls
        double? corpusSmallRate = Rate(corpusSmallSteep, corpusSmall);
        double? corpusLargeRate = Rate(corpusLargeSteep, corpusLarge);
        double? corpusRatio = corpusSmallRate.HasValue && corpusLargeRate.HasValue && corpusLargeRate.Value > 0
            ? corpusSmallRate.Value / corpusLargeRate.Value
            : null;
        double corpusDiff = (corpusSmallRate ?? 0.0) - (corpusLargeRate ?? 0.0);

        var controls = BuildControls(
            tileResults, companionTiles, mcnrSummary,
            tilesWithoutAdt, tilesZeroByteAdt,
            corpusSmall, corpusSmallSteep, corpusSmallRate,
            corpusLarge, corpusLargeSteep, corpusLargeRate, corpusDiff);

        var totals = new Pm4SteepnessCorpusTotals(
            TilesWithMprr: entries.Count,
            TilesWithCompanionAdt: companionTiles.Count,
            TilesWithoutCompanionAdt: tilesWithoutAdt,
            TilesZeroByteCompanionAdt: tilesZeroByteAdt,
            Tile33_38HasCompanionAdt: tile33_38HasAdt,
            Tile42_49HasCompanionAdt: tile42_49HasAdt,
            SubdividedSteepTiles: subdividedSteepTiles,
            TilesSmallExceedsLarge: tilesSmallExceedsLarge,
            TilesRatioAtLeast2: tilesRatioAtLeast2,
            FlatUnsubdividedTiles: flatUnsubdividedTiles,
            CoveredCells: corpusCovered,
            SteepCells: corpusSteep,
            SmallCells: corpusSmall,
            SmallSteep: corpusSmallSteep,
            SmallSteepRate: corpusSmallRate,
            LargeCells: corpusLarge,
            LargeSteep: corpusLargeSteep,
            LargeSteepRate: corpusLargeRate,
            EnrichmentRatio: corpusRatio,
            SteepDiffSmallMinusLarge: corpusDiff);

        var notes = new List<string>
        {
            $"MPRR tiles analyzed={entries.Count}; with companion root ADT={companionTiles.Count}; without={tilesWithoutAdt} (zero-byte={tilesZeroByteAdt}).",
            $"33_38 companion ADT present={tile33_38HasAdt}; 42_49 companion ADT present={tile42_49HasAdt}.",
            mcnrFinding,
            "Read-only measurement over disk PM4/ADT files; no runtime, visual, FPS or client-behaviour claim.",
        };

        return new Pm4SteepnessGeneralityReport(
            inputDirectory, adtDirectory, ShuffleSeed, SteepNormalZThreshold,
            totalFiles, filesZeroByte, totals, mcnrSummary, controls, tileResults, notes);
    }

    private static List<Pm4SteepnessControl> BuildControls(
        IReadOnlyList<Pm4SteepnessTileResult> tileResults,
        IReadOnlyList<CompanionTileGrid> companionTiles,
        Pm4McnrControlSummary mcnrSummary,
        int tilesWithoutAdt,
        int tilesZeroByteAdt,
        long corpusSmall, long corpusSmallSteep, double? corpusSmallRate,
        long corpusLarge, long corpusLargeSteep, double? corpusLargeRate, double corpusDiff)
    {
        var controls = new List<Pm4SteepnessControl>();

        // 1. Positive control: tile 14_50 (if present) or strongest positive corpus tile
        Pm4SteepnessTileResult? tile14_50 = tileResults.FirstOrDefault(static t => t.Tile == "14_50");
        if (tile14_50 is not null && tile14_50.SmallCells > 0 && tile14_50.LargeCells > 0)
        {
            double diff1450 = (tile14_50.SmallSteepRate ?? 0.0) - (tile14_50.LargeSteepRate ?? 0.0);
            controls.Add(new Pm4SteepnessControl(
                "positive_14_50", "positive", 1,
                tile14_50.SmallCells, tile14_50.SmallSteep, tile14_50.SmallSteepRate,
                tile14_50.LargeCells, tile14_50.LargeSteep, tile14_50.LargeSteepRate,
                diff1450,
                tile14_50.SmallSteepRate > tile14_50.LargeSteepRate,
                "14_50 small-leaf steep rate must exceed large-leaf steep rate"));
        }

        // 2. Positive corpus control
        controls.Add(new Pm4SteepnessControl(
            "positive_corpus", "positive", companionTiles.Count,
            corpusSmall, corpusSmallSteep, corpusSmallRate,
            corpusLarge, corpusLargeSteep, corpusLargeRate,
            corpusDiff,
            companionTiles.Count > 0 && corpusSmallRate > corpusLargeRate,
            "corpus-wide small-leaf steep rate must exceed large-leaf steep rate"));

        // 3. Negative: shuffled size labels per tile using fixed manifest seed
        var rng = new Random(ShuffleSeed);
        long shufSmall = 0, shufSmallSteep = 0, shufLarge = 0, shufLargeSteep = 0;
        foreach (CompanionTileGrid tile in companionTiles)
        {
            int n = tile.SteepFlags.Length;
            if (n == 0)
                continue;
            int[] perm = Enumerable.Range(0, n).ToArray();
            for (int i = n - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (perm[i], perm[j]) = (perm[j], perm[i]);
            }

            for (int i = 0; i < n; i++)
            {
                bool steep = tile.SteepFlags[i];
                if (tile.IsSmallFlags[perm[i]])
                {
                    shufSmall++;
                    if (steep) shufSmallSteep++;
                }
                else
                {
                    shufLarge++;
                    if (steep) shufLargeSteep++;
                }
            }
        }
        double? shufSmallRate = Rate(shufSmallSteep, shufSmall);
        double? shufLargeRate = Rate(shufLargeSteep, shufLarge);
        double shufDiff = (shufSmallRate ?? 0.0) - (shufLargeRate ?? 0.0);
        controls.Add(new Pm4SteepnessControl(
            "negative_shuffledSizeLabels", "negative", companionTiles.Count,
            shufSmall, shufSmallSteep, shufSmallRate,
            shufLarge, shufLargeSteep, shufLargeRate,
            corpusDiff - shufDiff,
            companionTiles.Count > 0 && Math.Abs(shufDiff) < Math.Abs(corpusDiff),
            "shuffled small-vs-large difference must collapse relative to true pairing"));

        // 4. Wrong-target: pair each tile's leaves with a deterministically rotated companion ADT
        long wrongSmall = 0, wrongSmallSteep = 0, wrongLarge = 0, wrongLargeSteep = 0;
        if (companionTiles.Count >= 2)
        {
            for (int t = 0; t < companionTiles.Count; t++)
            {
                byte[] leafClass = companionTiles[t].LeafClassGrid;
                float[] wrongNormal = companionTiles[(t + 1) % companionTiles.Count].NormalZGrid;
                for (int i = 0; i < CellCount; i++)
                {
                    byte cls = leafClass[i];
                    if (cls is not (0 or 1 or 4 or 5))
                        continue;
                    float nz = wrongNormal[i];
                    if (float.IsNaN(nz))
                        continue;
                    bool steep = nz < SteepNormalZThreshold;
                    if (cls is 0 or 1)
                    {
                        wrongSmall++;
                        if (steep) wrongSmallSteep++;
                    }
                    else
                    {
                        wrongLarge++;
                        if (steep) wrongLargeSteep++;
                    }
                }
            }
        }
        double? wrongSmallRate = Rate(wrongSmallSteep, wrongSmall);
        double? wrongLargeRate = Rate(wrongLargeSteep, wrongLarge);
        double wrongDiff = (wrongSmallRate ?? 0.0) - (wrongLargeRate ?? 0.0);
        controls.Add(new Pm4SteepnessControl(
            "wrongTarget_wrongTileAdt", "wrong-target", companionTiles.Count >= 2 ? companionTiles.Count : 0,
            wrongSmall, wrongSmallSteep, wrongSmallRate,
            wrongLarge, wrongLargeSteep, wrongLargeRate,
            corpusDiff - wrongDiff,
            companionTiles.Count >= 2 && Math.Abs(wrongDiff) < Math.Abs(corpusDiff),
            "wrong-tile companion ADT pairing must collapse relative to true pairing"));

        // 5. Known-normal control: MCVT-derived normal Z agrees with MCNR upByte (+2 for MVER=18)
        bool mcnrControlPass = mcnrSummary.TotalMcnkWithMcnrAndMcvt > 0
                               && mcnrSummary.DominantUpByte == mcnrSummary.BestMcvtMatchByte;
        controls.Add(new Pm4SteepnessControl(
            "knownNormal_mcnrUpByte", "known-normal", companionTiles.Count,
            mcnrSummary.TotalMcnkWithMcnrAndMcvt, mcnrSummary.BestMcvtMatchByte,
            mcnrSummary.Components[mcnrSummary.BestMcvtMatchByte].MaeAgainstMcvtNormalZ,
            mcnrSummary.TotalMcnkWithMcnr, mcnrSummary.DominantUpByte,
            mcnrSummary.Components[mcnrSummary.DominantUpByte].MeanAbsByte,
            0.0,
            mcnrControlPass,
            "MCVT finite-difference normal Z must identify the same up-byte as MCNR magnitude"));

        // 6. Fixture control: missing / zero-byte companion ADTs handled cleanly
        controls.Add(new Pm4SteepnessControl(
            "fixture_missingOrZeroByteCompanion", "fixture", tilesWithoutAdt,
            tilesWithoutAdt, tilesZeroByteAdt, null,
            0, 0, null,
            0.0,
            true,
            "missing or zero-byte companion ADTs are censused without crashing"));

        return controls;
    }

    // ---------- Parsing & Geometry ----------

    private static byte[] BuildLeafSizeGrid(IReadOnlyList<MprrBlock16> blocks, out int leafCount, out int internalCount)
    {
        var cellClass = new byte[CellCount];
        Array.Fill(cellClass, (byte)255);
        leafCount = 0;
        internalCount = 0;

        foreach (MprrBlock16 block in blocks)
        {
            if (block.IsInternalQuadtree)
            {
                internalCount++;
                continue;
            }
            if (!block.IsLeaf || !block.BoundsOrdered)
                continue;

            leafCount++;
            int width = block.MaxX - block.MinX + 1;
            byte cls = width switch
            {
                1 => 0,
                2 => 1,
                4 => 2,
                8 => 3,
                16 => 4,
                32 => 5,
                _ => 6,
            };

            int maxY = Math.Min(GridSize - 1, (int)block.MaxY);
            int maxX = Math.Min(GridSize - 1, (int)block.MaxX);
            for (int y = block.MinY; y <= maxY; y++)
            {
                int rowOffset = y * GridSize;
                for (int x = block.MinX; x <= maxX; x++)
                    cellClass[rowOffset + x] = cls;
            }
        }

        return cellClass;
    }

    /// <summary>Parses companion root ADT bytes for MVER chunk-size/payload, MCNR normals, and MCVT heights.</summary>
    public static ParsedAdt? ParseCompanionAdt(byte[] data)
    {
        if (data.Length < 12)
            return null;

        uint? mverSize = null;
        uint? mverPayload = null;
        var chunks = new List<(int McnrOffset, int McnrSize, int? McvtOffset, int McvtSize, int X, int Y)>();

        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            string sig = ReadFourCc(data, pos);
            uint size = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(pos + 4, 4));
            if (size > (uint)(data.Length - pos - 8))
                break;

            if (sig == "MVER")
            {
                mverSize = size;
                if (size >= 4 && pos + 12 <= data.Length)
                    mverPayload = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(pos + 8, 4));
            }
            else if (sig == "MCNK" && size >= McnkHeaderSize)
            {
                int payload = pos + 8;
                int end = payload + (int)size;
                int chunkX = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(payload + 4, 4));
                int chunkY = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(payload + 8, 4));
                if (chunkX is >= 0 and < 16 && chunkY is >= 0 and < 16)
                {
                    int mcnrOff = -1, mcnrSize = 0;
                    int mcvtOff = -1, mcvtSize = 0;

                    int sub = payload + McnkHeaderSize;
                    while (sub + 8 <= end)
                    {
                        string subSig = ReadFourCc(data, sub);
                        uint subSize = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(sub + 4, 4));
                        if (subSize > (uint)(end - sub - 8))
                            break;
                        if (subSig == "MCNR" && subSize >= SampleCount * 3 && mcnrOff < 0)
                        {
                            mcnrOff = sub + 8;
                            mcnrSize = (int)subSize;
                        }
                        else if (subSig == "MCVT" && subSize >= SampleCount * 4 && mcvtOff < 0)
                        {
                            mcvtOff = sub + 8;
                            mcvtSize = (int)subSize;
                        }
                        sub += 8 + (int)subSize;
                    }

                    if (mcnrOff < 0)
                    {
                        // Sparse chunks can omit padding; scan inside MCNK for RNCM/MCNR.
                        int scan = payload + McnkHeaderSize;
                        while (scan + 8 <= end)
                        {
                            if (ReadFourCc(data, scan) == "MCNR")
                            {
                                uint subSize = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(scan + 4, 4));
                                if (subSize >= SampleCount * 3 && scan + 8 + SampleCount * 3 <= end)
                                {
                                    mcnrOff = scan + 8;
                                    mcnrSize = (int)subSize;
                                }
                                break;
                            }
                            scan++;
                        }
                    }

                    if (mcnrOff >= 0)
                    {
                        chunks.Add((mcnrOff, mcnrSize, mcvtOff >= 0 ? mcvtOff : null, mcvtSize, chunkX, chunkY));
                    }
                }
            }

            pos += 8 + (int)size;
        }

        if (chunks.Count == 0)
            return new ParsedAdt(mverSize, mverPayload, 0, 0, 0, null, null, [0, 0, 0], [0, 0, 0], 0, 0);

        // Determine dominant byte across all MCNR chunks
        var absSums = new double[3];
        long absSamples = 0;
        foreach (var ch in chunks)
        {
            for (int i = 0; i < SampleCount; i++)
            {
                int src = ch.McnrOffset + (i * 3);
                for (int b = 0; b < 3; b++)
                    absSums[b] += Math.Abs((int)(sbyte)data[src + b]);
            }
            absSamples += SampleCount;
        }

        int upByte = 0;
        if (absSums[1] > absSums[upByte]) upByte = 1;
        if (absSums[2] > absSums[upByte]) upByte = 2;
        bool alphaLayout = upByte == 1;

        var maeSums = new double[3];
        long maeSamples = 0;
        int mcnkWithMcvt = 0;
        int mcnkWithBoth = 0;

        var normalZGrid = new float[CellCount];
        Array.Fill(normalZGrid, float.NaN);

        foreach (var ch in chunks)
        {
            FillChunkNormals(normalZGrid, data, ch.McnrOffset, ch.McnrSize, ch.X, ch.Y, upByte, alphaLayout);
            if (!ch.McvtOffset.HasValue)
                continue;

            mcnkWithMcvt++;
            mcnkWithBoth++;
            var heights = new float[SampleCount];
            for (int i = 0; i < SampleCount; i++)
                heights[i] = BinaryPrimitives.ReadSingleLittleEndian(data.AsSpan(ch.McvtOffset.Value + (i * 4), 4));

            // Compare outer interior vertices (rows 1..7, cols 1..7 => 49 points/chunk) against MCNR bytes.
            for (int r = 1; r <= 7; r++)
            {
                for (int c = 1; c <= 7; c++)
                {
                    float hL = heights[17 * r + (c - 1)];
                    float hR = heights[17 * r + (c + 1)];
                    float hU = heights[17 * (r - 1) + c];
                    float hD = heights[17 * (r + 1) + c];
                    float gx = (hR - hL) / (2f * OuterStep);
                    float gy = (hD - hU) / (2f * OuterStep);
                    float expectedNz = 1f / MathF.Sqrt(1f + gx * gx + gy * gy);

                    int mcnrSampleIndex = alphaLayout ? (r * 9 + c) : (17 * r + c);
                    int src = ch.McnrOffset + (mcnrSampleIndex * 3);
                    for (int b = 0; b < 3; b++)
                    {
                        float recorded = Math.Abs((sbyte)data[src + b] / 127f);
                        maeSums[b] += Math.Abs(recorded - expectedNz);
                    }
                    maeSamples++;
                }
            }
        }

        return new ParsedAdt(
            mverSize, mverPayload,
            chunks.Count, mcnkWithMcvt, mcnkWithBoth,
            upByte, normalZGrid,
            absSums, maeSums, absSamples, maeSamples);
    }

    private static void FillChunkNormals(
        float[] field, byte[] data, int mcnrOffset, int mcnrSize, int chunkX, int chunkY, int upByte, bool alphaLayout)
    {
        Span<float> z = stackalloc float[SampleCount];
        int end = mcnrOffset + mcnrSize;

        if (alphaLayout)
        {
            int dest = 0;
            for (int row = 0; row < 17; row++)
            {
                if ((row & 1) == 0)
                {
                    int outerRow = row / 2;
                    for (int col = 0; col < 9; col++)
                    {
                        int src = mcnrOffset + ((outerRow * 9) + col) * 3;
                        z[dest++] = src + upByte < end ? (sbyte)data[src + upByte] / 127f : float.NaN;
                    }
                }
                else
                {
                    int innerRow = row / 2;
                    for (int col = 0; col < 8; col++)
                    {
                        int src = mcnrOffset + (81 * 3) + ((innerRow * 8) + col) * 3;
                        z[dest++] = src + upByte < end ? (sbyte)data[src + upByte] / 127f : float.NaN;
                    }
                }
            }
        }
        else
        {
            for (int i = 0; i < SampleCount; i++)
            {
                int src = mcnrOffset + (i * 3);
                z[i] = src + upByte < end ? (sbyte)data[src + upByte] / 127f : float.NaN;
            }
        }

        for (int localY = 0; localY < ChunkCells; localY++)
        {
            int row = Math.Clamp((localY + 1) / 2, 0, 16);
            for (int localX = 0; localX < ChunkCells; localX++)
            {
                int sample;
                if ((row & 1) == 0)
                {
                    int col = Math.Clamp((localX + 2) / 4, 0, 8);
                    sample = (row / 2 * 9) + col;
                }
                else
                {
                    int col = Math.Clamp(localX / 4, 0, 7);
                    sample = 81 + (row / 2 * 8) + col;
                }

                int globalX = (chunkX * ChunkCells) + localX;
                int globalY = (chunkY * ChunkCells) + localY;
                field[(globalY * GridSize) + globalX] = z[sample];
            }
        }
    }

    private static string? ResolveRootAdtPath(string adtDirectory, int tileX, int tileY, string pm4FileId)
    {
        string stem = pm4FileId;
        int first = stem.IndexOf('_');
        if (first >= 0)
            stem = stem[..first];

        string unpadded = Path.Combine(adtDirectory, $"{stem}_{tileX}_{tileY}.adt");
        if (File.Exists(unpadded))
            return unpadded;

        string padded = Path.Combine(adtDirectory, $"{stem}_{tileX:D2}_{tileY:D2}.adt");
        return File.Exists(padded) ? padded : null;
    }

    private static string ReadFourCc(byte[] data, int offset)
        => new([(char)data[offset + 3], (char)data[offset + 2], (char)data[offset + 1], (char)data[offset]]);

    private static void Increment(Dictionary<uint, int> counts, uint key)
        => counts[key] = counts.TryGetValue(key, out int existing) ? existing + 1 : 1;

    private static double? Rate(long hits, long denominator)
        => denominator == 0 ? null : hits / (double)denominator;

    /// <summary>Input tile payload for testing or directory sweeps.</summary>
    public sealed record TileInput(
        string Tile, int TileX, int TileY, string Pm4File, string? AdtFile,
        bool AdtZeroByte, IReadOnlyList<MprrBlock16> Blocks, byte[]? AdtBytes);

    /// <summary>Parsed companion root ADT MVER/MCNR/MCVT data.</summary>
    public sealed record ParsedAdt(
        uint? MverChunkSize, uint? MverVersionPayload,
        int McnkWithMcnr, int McnkWithMcvt, int McnkWithBoth,
        int? UpByte, float[]? NormalZGrid,
        double[] AbsByteSums, double[] MaeSums,
        long AbsByteSamples, long MaeSamples);

    private sealed record CompanionTileGrid(
        string Tile, byte[] LeafClassGrid, float[] NormalZGrid, bool[] SteepFlags, bool[] IsSmallFlags);
}
