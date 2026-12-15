using System.Globalization;
using System.Text.Json;
using Parquet;
using Parquet.Schema;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// <c>inspect development-ab</c>: Spec 317 T044 / Amendment A5. Compares the rebuilt development
/// tiles against the Museum ADTs on the same tile: height MAE/RMS, roughness/curvature, chunk-boundary
/// discontinuity, tile-to-tile seam continuity, per-chunk detail-class agreement and coverage.
/// With <c>--manifest</c> the report is split into the <c>rebuilt</c> and <c>preserved</c> groups.
/// Read-only; every path is a runtime argument.
/// </summary>
internal static class DevelopmentAbSupport
{
    private const int DenseSize = 257;
    private const int ChunkCells = 16;
    private const int ChunkGrid = 16;
    private const int Chunks = ChunkGrid * ChunkGrid;

    // Same per-chunk height-std thresholds as harvester.v317.detail.detail_from_height.
    private const float HeightLowStd = 0.5f;
    private const float HeightMediumStd = 2.0f;
    private const float HeightHighStd = 8.0f;

    private const string Usage =
        "development-ab --rebuilt-dir <adt-dir> --museum-dir <adt-dir> [--detail <detail.parquet>] " +
        "[--manifest <manifest.parquet>] [--out <report.json>] [--tiles x_y,...] [--dump-dir <dir>]";

    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
    };

    public static int Run(string[] args)
    {
        if (!TryParseArgs(args, out Options? options, out string? error))
        {
            Console.Error.WriteLine(error);
            Console.Error.WriteLine(Usage);
            return 2;
        }

        try
        {
            Dictionary<(int X, int Y), string> rebuilt = EnumerateTiles(options!.RebuiltDir!);
            Dictionary<(int X, int Y), string> museum = EnumerateTiles(options.MuseumDir!);
            var wanted = options.Tiles is null ? null : new HashSet<(int X, int Y)>(options.Tiles);
            var compared = rebuilt.Keys
                .Where(museum.ContainsKey)
                .Where(t => wanted is null || wanted.Contains(t))
                .OrderBy(t => t.Y)
                .ThenBy(t => t.X)
                .ToList();

            Dictionary<(int X, int Y), int[]>? targetDetail = options.Detail is null
                ? null
                : ReadDetail(options.Detail);
            Dictionary<(int X, int Y), string>? actions = options.Manifest is null
                ? null
                : ReadManifestActions(options.Manifest);

            var rows = new List<TileAbRow>(compared.Count);
            var lattices = new Dictionary<(int X, int Y), (float[,] Rebuilt, float[,] Museum)>();
            if (!string.IsNullOrWhiteSpace(options.DumpDir))
                Directory.CreateDirectory(options.DumpDir!);
            foreach ((int x, int y) in compared)
            {
                float[,] r = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(rebuilt[(x, y)]);
                float[,] m = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(museum[(x, y)]);
                lattices[(x, y)] = (r, m);
                if (!string.IsNullOrWhiteSpace(options.DumpDir))
                {
                    DumpLattice(Path.Combine(options.DumpDir!, $"rebuilt_{x}_{y}.f32"), r);
                    DumpLattice(Path.Combine(options.DumpDir!, $"museum_{x}_{y}.f32"), m);
                }
                string action = actions is not null && actions.TryGetValue((x, y), out string? a) ? a : "unknown";
                rows.Add(CompareTile(x, y, action, r, m, targetDetail));
            }

            AbGroupSummary all = Summarize(rows, CompareSeams(lattices));
            AbGroupSummary? rebuiltSummary = null;
            AbGroupSummary? preservedSummary = null;
            if (actions is not null)
            {
                rebuiltSummary = Summarize(
                    rows.Where(static r => r.Action == "rebuilt").ToList(),
                    CompareSeams(FilterLattices(lattices, actions, "rebuilt")));
                preservedSummary = Summarize(
                    rows.Where(static r => r.Action == "preserved").ToList(),
                    CompareSeams(FilterLattices(lattices, actions, "preserved")));
            }

            var report = new AbReport(
                rebuilt.Count,
                museum.Count,
                compared.Count,
                rebuilt.Keys.Count(k => !museum.ContainsKey(k)),
                museum.Keys.Count(k => !rebuilt.ContainsKey(k)),
                all,
                rebuiltSummary,
                preservedSummary,
                rows);

            string outPath = string.IsNullOrWhiteSpace(options.Out)
                ? Path.Combine(options.RebuiltDir!, "development-ab.json")
                : options.Out!;
            string? directory = Path.GetDirectoryName(Path.GetFullPath(outPath));
            if (!string.IsNullOrWhiteSpace(directory))
                Directory.CreateDirectory(directory);
            File.WriteAllText(outPath, JsonSerializer.Serialize(report, Json));

            PrintSummary(report, outPath);
            return 0;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"development-ab: {ex.Message}");
            Console.Error.WriteLine(ex.StackTrace);
            return 3;
        }
    }

    private static void DumpLattice(string path, float[,] lattice)
    {
        var bytes = new byte[DenseSize * DenseSize * sizeof(float)];
        int offset = 0;
        for (int row = 0; row < DenseSize; row++)
        for (int col = 0; col < DenseSize; col++)
        {
            BitConverter.TryWriteBytes(bytes.AsSpan(offset, sizeof(float)), lattice[row, col]);
            offset += sizeof(float);
        }
        File.WriteAllBytes(path, bytes);
    }

    private static Dictionary<(int X, int Y), (float[,] Rebuilt, float[,] Museum)> FilterLattices(
        Dictionary<(int X, int Y), (float[,] Rebuilt, float[,] Museum)> lattices,
        Dictionary<(int X, int Y), string> actions,
        string action)
    {
        var result = new Dictionary<(int X, int Y), (float[,] Rebuilt, float[,] Museum)>();
        foreach (var (key, value) in lattices)
        {
            if (actions.TryGetValue(key, out string? a) && a == action)
                result[key] = value;
        }
        return result;
    }

    private static TileAbRow CompareTile(
        int x,
        int y,
        string action,
        float[,] rebuilt,
        float[,] museum,
        Dictionary<(int X, int Y), int[]>? targetDetail)
    {
        double sumAbs = 0, sumSq = 0, sumSigned = 0;
        for (int row = 0; row < DenseSize; row++)
        for (int col = 0; col < DenseSize; col++)
        {
            double d = rebuilt[row, col] - museum[row, col];
            sumAbs += Math.Abs(d);
            sumSq += d * d;
            sumSigned += d;
        }

        int cells = DenseSize * DenseSize;
        float mae = (float)(sumAbs / cells);
        float rms = (float)Math.Sqrt(sumSq / cells);
        float bias = (float)(sumSigned / cells);

        (float rRough, float rSlope, float rBoundary, float rInterior) = SurfaceStats(rebuilt);
        (float mRough, float mSlope, float mBoundary, float mInterior) = SurfaceStats(museum);

        int[] rebuiltDetail = DetailFromHeight(rebuilt);
        int[] museumDetail = DetailFromHeight(museum);
        int agree = 0;
        for (int i = 0; i < Chunks; i++)
        {
            if (rebuiltDetail[i] == museumDetail[i])
                agree++;
        }
        float detailAgreement = agree / (float)Chunks;

        float? targetAgreement = null;
        float? museumTargetAgreement = null;
        if (targetDetail is not null && targetDetail.TryGetValue((x, y), out int[]? target))
        {
            int rebuiltMatches = 0, museumMatches = 0;
            for (int i = 0; i < Chunks; i++)
            {
                if (rebuiltDetail[i] == target[i])
                    rebuiltMatches++;
                if (museumDetail[i] == target[i])
                    museumMatches++;
            }
            targetAgreement = rebuiltMatches / (float)Chunks;
            museumTargetAgreement = museumMatches / (float)Chunks;
        }

        float anchorMaxError = 0f;
        for (int ay = 0; ay < 17; ay++)
        for (int ax = 0; ax < 17; ax++)
            anchorMaxError = MathF.Max(anchorMaxError,
                MathF.Abs(rebuilt[ay * 16, ax * 16] - museum[ay * 16, ax * 16]));
        for (int ay = 0; ay < 16; ay++)
        for (int ax = 0; ax < 16; ax++)
            anchorMaxError = MathF.Max(anchorMaxError,
                MathF.Abs(rebuilt[(ay * 16) + 8, (ax * 16) + 8] - museum[(ay * 16) + 8, (ax * 16) + 8]));

        return new TileAbRow(
            x, y, action, mae, rms, bias,
            rRough, mRough, rSlope, mSlope,
            rBoundary, rInterior, rInterior > 1e-6f ? rBoundary / rInterior : 0f,
            mBoundary, mInterior, mInterior > 1e-6f ? mBoundary / mInterior : 0f,
            detailAgreement, targetAgreement, museumTargetAgreement, anchorMaxError);
    }

    /// <summary>
    /// Mean absolute Laplacian (roughness/curvature), mean gradient magnitude (slope), and the
    /// Laplacian split between chunk-boundary cells (col or row a multiple of 16) and interior cells.
    /// A per-chunk paste shows up as a boundary curvature far above the interior curvature.
    /// </summary>
    private static (float Roughness, float Slope, float BoundaryCurvature, float InteriorCurvature)
        SurfaceStats(float[,] lattice)
    {
        double roughSum = 0, slopeSum = 0;
        double boundarySum = 0, interiorSum = 0;
        int roughCount = 0, boundaryCount = 0, interiorCount = 0;
        for (int row = 1; row < DenseSize - 1; row++)
        for (int col = 1; col < DenseSize - 1; col++)
        {
            float z = lattice[row, col];
            float lap = MathF.Abs(
                (4f * z) - lattice[row - 1, col] - lattice[row + 1, col]
                - lattice[row, col - 1] - lattice[row, col + 1]);
            float dzdx = 0.5f * (lattice[row, col + 1] - lattice[row, col - 1]);
            float dzdy = 0.5f * (lattice[row + 1, col] - lattice[row - 1, col]);
            float slope = MathF.Sqrt((dzdx * dzdx) + (dzdy * dzdy));
            roughSum += lap;
            slopeSum += slope;
            roughCount++;
            bool boundary = (col % ChunkCells == 0) || (row % ChunkCells == 0);
            if (boundary)
            {
                boundarySum += lap;
                boundaryCount++;
            }
            else
            {
                interiorSum += lap;
                interiorCount++;
            }
        }

        return (
            (float)(roughSum / Math.Max(1, roughCount)),
            (float)(slopeSum / Math.Max(1, roughCount)),
            (float)(boundarySum / Math.Max(1, boundaryCount)),
            (float)(interiorSum / Math.Max(1, interiorCount)));
    }

    /// <summary>Per-chunk detail class from the 17x17 chunk window's height std (detail_from_height).</summary>
    private static int[] DetailFromHeight(float[,] lattice)
    {
        var grid = new int[Chunks];
        for (int row = 0; row < ChunkGrid; row++)
        for (int col = 0; col < ChunkGrid; col++)
        {
            double sum = 0, sumSq = 0;
            int count = 0;
            for (int ly = 0; ly <= ChunkCells; ly++)
            for (int lx = 0; lx <= ChunkCells; lx++)
            {
                double v = lattice[(row * ChunkCells) + ly, (col * ChunkCells) + lx];
                sum += v;
                sumSq += v * v;
                count++;
            }
            double mean = sum / count;
            double variance = Math.Max(0, (sumSq / count) - (mean * mean));
            float std = (float)Math.Sqrt(variance);
            grid[(row * ChunkGrid) + col] = std < HeightLowStd ? 0
                : std < HeightMediumStd ? 1
                : std < HeightHighStd ? 2
                : 3;
        }
        return grid;
    }

    /// <summary>
    /// Shared-edge delta between adjacent tiles: tile (x,y) col 256 vs (x+1,y) col 0, and
    /// tile (x,y) row 256 vs (x,y+1) row 0. Computed for both the rebuilt and the Museum lattices.
    /// </summary>
    private static SeamStats CompareSeams(
        Dictionary<(int X, int Y), (float[,] Rebuilt, float[,] Museum)> lattices)
    {
        double rebuiltSum = 0, museumSum = 0;
        float rebuiltMax = 0, museumMax = 0;
        int pairs = 0;
        foreach (var ((x, y), (r, m)) in lattices)
        {
            if (lattices.TryGetValue((x + 1, y), out var right))
            {
                for (int row = 0; row < DenseSize; row++)
                {
                    float rd = MathF.Abs(r[row, DenseSize - 1] - right.Rebuilt[row, 0]);
                    float md = MathF.Abs(m[row, DenseSize - 1] - right.Museum[row, 0]);
                    rebuiltSum += rd;
                    museumSum += md;
                    if (rd > rebuiltMax) rebuiltMax = rd;
                    if (md > museumMax) museumMax = md;
                }
                pairs++;
            }

            if (lattices.TryGetValue((x, y + 1), out var below))
            {
                for (int col = 0; col < DenseSize; col++)
                {
                    float rd = MathF.Abs(r[DenseSize - 1, col] - below.Rebuilt[0, col]);
                    float md = MathF.Abs(m[DenseSize - 1, col] - below.Museum[0, col]);
                    rebuiltSum += rd;
                    museumSum += md;
                    if (rd > rebuiltMax) rebuiltMax = rd;
                    if (md > museumMax) museumMax = md;
                }
                pairs++;
            }
        }

        int samples = Math.Max(1, pairs * DenseSize);
        return new SeamStats(
            pairs,
            (float)(rebuiltSum / samples),
            rebuiltMax,
            (float)(museumSum / samples),
            museumMax);
    }

    private static AbGroupSummary Summarize(IReadOnlyList<TileAbRow> rows, SeamStats seams)
    {
        var maes = rows.Select(static r => r.HeightMaeYd).OrderBy(static v => v).ToList();
        float median = maes.Count == 0 ? 0f : maes[maes.Count / 2];
        float Mean(Func<TileAbRow, float> selector) => rows.Count == 0 ? 0f : rows.Average(selector);
        float? MeanNullable(Func<TileAbRow, float?> selector)
        {
            var values = rows.Select(selector).Where(static v => v.HasValue).Select(static v => v!.Value).ToList();
            return values.Count == 0 ? null : values.Average();
        }

        float rebuiltRough = Mean(static r => r.RebuiltRoughness);
        float museumRough = Mean(static r => r.MuseumRoughness);
        return new AbGroupSummary(
            rows.Count,
            Mean(static r => r.HeightMaeYd),
            median,
            maes.Count == 0 ? 0f : maes[^1],
            Mean(static r => r.HeightRmsYd),
            Mean(static r => r.HeightBiasYd),
            rebuiltRough,
            museumRough,
            museumRough > 1e-6f ? rebuiltRough / museumRough : 0f,
            Mean(static r => r.RebuiltSlope),
            Mean(static r => r.MuseumSlope),
            Mean(static r => r.RebuiltBoundaryCurvature),
            Mean(static r => r.RebuiltInteriorCurvature),
            Mean(static r => r.RebuiltBoundaryRatio),
            Mean(static r => r.MuseumBoundaryCurvature),
            Mean(static r => r.MuseumInteriorCurvature),
            Mean(static r => r.MuseumBoundaryRatio),
            seams.Pairs,
            seams.RebuiltMeanAbsDelta,
            seams.RebuiltMaxAbsDelta,
            seams.MuseumMeanAbsDelta,
            seams.MuseumMaxAbsDelta,
            Mean(static r => r.DetailAgreement),
            MeanNullable(static r => r.TargetAgreement),
            MeanNullable(static r => r.MuseumTargetAgreement),
            Mean(static r => r.AnchorMaxErrorYd),
            rows.Count == 0 ? 0f : rows.Max(static r => r.AnchorMaxErrorYd));
    }

    private static void PrintSummary(AbReport report, string outPath)
    {
        Console.WriteLine(
            $"development-ab: compared={report.TilesCompared} rebuilt={report.TilesRebuilt} " +
            $"museum={report.TilesMuseum} only_rebuilt={report.TilesOnlyRebuilt} " +
            $"only_museum={report.TilesOnlyMuseum}");
        PrintGroup("all", report.All);
        if (report.Rebuilt is not null)
            PrintGroup("rebuilt", report.Rebuilt);
        if (report.Preserved is not null)
            PrintGroup("preserved", report.Preserved);
        Console.WriteLine($"  out={outPath}");
    }

    private static void PrintGroup(string label, AbGroupSummary g)
    {
        Console.WriteLine(
            $"  [{label}] tiles={g.Tiles} height: mae_mean={g.HeightMaeMeanYd:F2} yd " +
            $"mae_median={g.HeightMaeMedianYd:F2} mae_max={g.HeightMaeMaxYd:F2} " +
            $"rms_mean={g.HeightRmsMeanYd:F2} bias_mean={g.HeightBiasMeanYd:F2}");
        Console.WriteLine(
            $"  [{label}] roughness: rebuilt={g.RebuiltRoughnessMean:F4} museum={g.MuseumRoughnessMean:F4} " +
            $"ratio={g.RoughnessRatio:F2} slope: rebuilt={g.RebuiltSlopeMean:F3} museum={g.MuseumSlopeMean:F3}");
        Console.WriteLine(
            $"  [{label}] chunk_boundary: rebuilt_ratio={g.RebuiltBoundaryRatioMean:F2} " +
            $"museum_ratio={g.MuseumBoundaryRatioMean:F2} " +
            $"(rebuilt boundary={g.RebuiltBoundaryCurvatureMean:F4} interior={g.RebuiltInteriorCurvatureMean:F4}; " +
            $"museum boundary={g.MuseumBoundaryCurvatureMean:F4} interior={g.MuseumInteriorCurvatureMean:F4})");
        Console.WriteLine(
            $"  [{label}] seams: pairs={g.SeamPairs} rebuilt_mean={g.RebuiltSeamMeanAbsDelta:F2} " +
            $"rebuilt_max={g.RebuiltSeamMaxAbsDelta:F2} museum_mean={g.MuseumSeamMeanAbsDelta:F2} " +
            $"museum_max={g.MuseumSeamMaxAbsDelta:F2}");
        Console.WriteLine(
            $"  [{label}] detail: agreement={g.DetailAgreementMean:F3}" +
            (g.TargetAgreementMean.HasValue
                ? $" target_agreement={g.TargetAgreementMean:F3} " +
                  $"museum_target_agreement={g.MuseumTargetAgreementMean:F3}"
                : ""));
        Console.WriteLine(
            $"  [{label}] anchor_max_error: mean={g.AnchorMaxErrorMeanYd:F4} max={g.AnchorMaxErrorMaxYd:F4}");
    }

    private static Dictionary<(int X, int Y), int[]> ReadDetail(string path)
    {
        var result = new Dictionary<(int X, int Y), int[]>();
        using FileStream stream = File.OpenRead(path);
        using ParquetReader reader = ParquetReader.CreateAsync(stream).GetAwaiter().GetResult();
        DataField[] fields = reader.Schema.GetDataFields();
        DataField tileXField = fields.First(static f => f.Name == "tile_x");
        DataField tileYField = fields.First(static f => f.Name == "tile_y");
        DataField chunkField = fields.First(static f => f.Name == "chunk");
        DataField classField = fields.First(static f => f.Name == "detail_class");
        for (int rg = 0; rg < reader.RowGroupCount; rg++)
        {
            using ParquetRowGroupReader group = reader.OpenRowGroupReader(rg);
            int?[] tileX = ToNullableInts(group.ReadColumnAsync(tileXField).GetAwaiter().GetResult().Data);
            int?[] tileY = ToNullableInts(group.ReadColumnAsync(tileYField).GetAwaiter().GetResult().Data);
            int?[] chunk = ToNullableInts(group.ReadColumnAsync(chunkField).GetAwaiter().GetResult().Data);
            int?[] detailClass = ToNullableInts(group.ReadColumnAsync(classField).GetAwaiter().GetResult().Data);
            for (int i = 0; i < tileX.Length; i++)
            {
                if (tileX[i] is not int tx || tileY[i] is not int ty ||
                    chunk[i] is not int ch || detailClass[i] is not int dc)
                {
                    continue;
                }
                if (!result.TryGetValue((tx, ty), out int[]? grid))
                {
                    grid = new int[Chunks];
                    result[(tx, ty)] = grid;
                }
                if ((uint)ch < (uint)Chunks)
                    grid[ch] = dc;
            }
        }
        return result;
    }

    private static Dictionary<(int X, int Y), string> ReadManifestActions(string path)
    {
        var result = new Dictionary<(int X, int Y), string>();
        using FileStream stream = File.OpenRead(path);
        using ParquetReader reader = ParquetReader.CreateAsync(stream).GetAwaiter().GetResult();
        DataField[] fields = reader.Schema.GetDataFields();
        DataField tileXField = fields.First(static f => f.Name == "tile_x");
        DataField tileYField = fields.First(static f => f.Name == "tile_y");
        DataField actionField = fields.First(static f => f.Name == "action");
        for (int rg = 0; rg < reader.RowGroupCount; rg++)
        {
            using ParquetRowGroupReader group = reader.OpenRowGroupReader(rg);
            int?[] tileX = ToNullableInts(group.ReadColumnAsync(tileXField).GetAwaiter().GetResult().Data);
            int?[] tileY = ToNullableInts(group.ReadColumnAsync(tileYField).GetAwaiter().GetResult().Data);
            string?[] action = ToNullableStrings(group.ReadColumnAsync(actionField).GetAwaiter().GetResult().Data);
            for (int i = 0; i < tileX.Length; i++)
            {
                if (tileX[i] is int tx && tileY[i] is int ty && action[i] is string a)
                    result[(tx, ty)] = a;
            }
        }
        return result;
    }

    private static int?[] ToNullableInts(Array data) => data switch
    {
        int[] plain => plain.Select(static v => (int?)v).ToArray(),
        int?[] nullable => nullable,
        _ => throw new InvalidOperationException($"unexpected int column type: {data.GetType().Name}"),
    };

    private static string?[] ToNullableStrings(Array data) => data switch
    {
        string[] plain => plain,
        _ => throw new InvalidOperationException($"unexpected string column type: {data.GetType().Name}"),
    };

    private static Dictionary<(int X, int Y), string> EnumerateTiles(string directory)
    {
        var tiles = new Dictionary<(int X, int Y), string>();
        foreach (string path in Directory.EnumerateFiles(directory, "development_*.adt", SearchOption.TopDirectoryOnly))
        {
            string stem = Path.GetFileNameWithoutExtension(path);
            if (stem.EndsWith("_tex0", StringComparison.OrdinalIgnoreCase) ||
                stem.EndsWith("_obj0", StringComparison.OrdinalIgnoreCase) ||
                stem.EndsWith("_tex1", StringComparison.OrdinalIgnoreCase) ||
                stem.EndsWith("_obj1", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }
            if (!TryParseTile(stem, out int x, out int y))
                continue;
            tiles[(x, y)] = path;
        }
        return tiles;
    }

    private static bool TryParseTile(string stem, out int tileX, out int tileY)
    {
        tileX = 0;
        tileY = 0;
        string[] parts = stem.Split('_');
        if (parts.Length != 3 || !string.Equals(parts[0], "development", StringComparison.OrdinalIgnoreCase))
            return false;
        return int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out tileX)
            && int.TryParse(parts[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out tileY);
    }

    private static bool TryParseArgs(string[] args, out Options? options, out string? error)
    {
        options = null;
        error = null;
        string? rebuiltDir = null, museumDir = null, detail = null, manifest = null, outPath = null;
        string? dumpDir = null;
        List<(int X, int Y)>? tiles = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--rebuilt-dir":
                    rebuiltDir = Next(args, ref i);
                    break;
                case "--museum-dir":
                    museumDir = Next(args, ref i);
                    break;
                case "--detail":
                    detail = Next(args, ref i);
                    break;
                case "--manifest":
                    manifest = Next(args, ref i);
                    break;
                case "--out":
                    outPath = Next(args, ref i);
                    break;
                case "--dump-dir":
                    dumpDir = Next(args, ref i);
                    break;
                case "--tiles":
                    tiles = ParseTiles(Next(args, ref i));
                    break;
                default:
                    error = $"unknown argument: {args[i]}";
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(rebuiltDir) || string.IsNullOrWhiteSpace(museumDir))
        {
            error = "missing required argument (--rebuilt-dir, --museum-dir)";
            return false;
        }

        options = new Options(rebuiltDir!, museumDir!, detail, manifest, outPath, dumpDir, tiles);
        return true;
    }

    private static string? Next(string[] args, ref int index)
    {
        if (index + 1 >= args.Length)
            return null;
        index++;
        return args[index];
    }

    private static List<(int X, int Y)> ParseTiles(string? text)
    {
        var tiles = new List<(int X, int Y)>();
        if (string.IsNullOrWhiteSpace(text))
            return tiles;
        foreach (string part in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string[] pieces = part.Split('_');
            if (pieces.Length != 2 ||
                !int.TryParse(pieces[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out int x) ||
                !int.TryParse(pieces[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int y))
            {
                throw new FormatException($"bad tile id: {part}");
            }
            tiles.Add((x, y));
        }
        return tiles;
    }

    private sealed record Options(
        string? RebuiltDir,
        string? MuseumDir,
        string? Detail,
        string? Manifest,
        string? Out,
        string? DumpDir,
        IReadOnlyList<(int X, int Y)>? Tiles);

    private sealed record TileAbRow(
        int TileX,
        int TileY,
        string Action,
        float HeightMaeYd,
        float HeightRmsYd,
        float HeightBiasYd,
        float RebuiltRoughness,
        float MuseumRoughness,
        float RebuiltSlope,
        float MuseumSlope,
        float RebuiltBoundaryCurvature,
        float RebuiltInteriorCurvature,
        float RebuiltBoundaryRatio,
        float MuseumBoundaryCurvature,
        float MuseumInteriorCurvature,
        float MuseumBoundaryRatio,
        float DetailAgreement,
        float? TargetAgreement,
        float? MuseumTargetAgreement,
        float AnchorMaxErrorYd);

    private sealed record SeamStats(
        int Pairs,
        float RebuiltMeanAbsDelta,
        float RebuiltMaxAbsDelta,
        float MuseumMeanAbsDelta,
        float MuseumMaxAbsDelta);

    private sealed record AbGroupSummary(
        int Tiles,
        float HeightMaeMeanYd,
        float HeightMaeMedianYd,
        float HeightMaeMaxYd,
        float HeightRmsMeanYd,
        float HeightBiasMeanYd,
        float RebuiltRoughnessMean,
        float MuseumRoughnessMean,
        float RoughnessRatio,
        float RebuiltSlopeMean,
        float MuseumSlopeMean,
        float RebuiltBoundaryCurvatureMean,
        float RebuiltInteriorCurvatureMean,
        float RebuiltBoundaryRatioMean,
        float MuseumBoundaryCurvatureMean,
        float MuseumInteriorCurvatureMean,
        float MuseumBoundaryRatioMean,
        int SeamPairs,
        float RebuiltSeamMeanAbsDelta,
        float RebuiltSeamMaxAbsDelta,
        float MuseumSeamMeanAbsDelta,
        float MuseumSeamMaxAbsDelta,
        float DetailAgreementMean,
        float? TargetAgreementMean,
        float? MuseumTargetAgreementMean,
        float AnchorMaxErrorMeanYd,
        float AnchorMaxErrorMaxYd);

    private sealed record AbReport(
        int TilesRebuilt,
        int TilesMuseum,
        int TilesCompared,
        int TilesOnlyRebuilt,
        int TilesOnlyMuseum,
        AbGroupSummary All,
        AbGroupSummary? Rebuilt,
        AbGroupSummary? Preserved,
        IReadOnlyList<TileAbRow> Tiles);
}
