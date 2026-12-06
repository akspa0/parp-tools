using System.Globalization;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Footprint;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Read-only probe for the operator's M2-placement-reconstruction hypothesis: do PM4 MPRR
/// object-covered cells (Titi 0x11/0x19/0x29) spatially align with the footprints of MDDF/MODF
/// placements in the companion <c>_obj0.adt</c>, and do walkable cells (0x03) avoid those footprints?
/// </summary>
/// <remarks>
/// No production reader, terrain grid, mesh or placement service is modified. The grid is built
/// with <see cref="MprrTerrainGrid.Build"/> from <see cref="Pm4MprrAnalyzer.ParseFile"/>; placements
/// are read with <see cref="AdtPlacementReader.Read"/>; M2 footprints use
/// <see cref="PlacementAlignmentService.ProjectFootprintCells"/>; WMO footprints use the MODF world
/// bounds. Two deterministic controls are reported: a shuffled-placement control (randomly offset
/// footprints) and a shuffled-cell-label control (randomly relocated covered cells).
/// </remarks>
internal static class Pm4M2TerrainFootprintSupport
{
    private const int GridSize = 512;
    private const int ShuffleSeed = 20261206;
    private const int ShuffleOffsetCells = 128;

    private static readonly string[] DefaultTiles =
    [
        "10_18", "10_19", "11_18", "11_19", "13_29", "13_31", "14_28", "14_30", "14_32", "15_28"
    ];

    public static void Run(string[] args)
    {
        if (args.Length == 0 || args.Contains("--help", StringComparer.OrdinalIgnoreCase))
        {
            PrintUsage();
            return;
        }

        string? input = Option(args, "--input", "-i") ?? args.FirstOrDefault(static a => !a.StartsWith('-'));
        if (string.IsNullOrWhiteSpace(input))
        {
            Console.Error.WriteLine("Error: --input <pm4 directory> is required.");
            Environment.ExitCode = 1;
            return;
        }

        string resolved = Pm4CoordinateService.ResolveMapDirectory(input);
        if (!Directory.Exists(resolved))
        {
            Console.Error.WriteLine($"Error: input directory not found: {resolved}");
            Environment.ExitCode = 1;
            return;
        }

        HashSet<string> tiles = ParseTiles(Option(args, "--tiles")) ?? new HashSet<string>(DefaultTiles, StringComparer.OrdinalIgnoreCase);
        string? output = Option(args, "--output");

        var files = Directory.GetFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
            .Where(p => tiles.Contains(TileOf(p)))
            .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase)
            .ToList();

        if (files.Count == 0)
        {
            Console.Error.WriteLine($"Error: no PM4 files matched the requested tiles in {resolved}.");
            Environment.ExitCode = 1;
            return;
        }

        Console.WriteLine("PM4 M2 terrain-footprint probe (read-only; operator hypothesis)");
        Console.WriteLine($"grid: {GridSize}x{GridSize}; covered types: 0x11/0x19/0x29; walkable type: 0x03");
        Console.WriteLine($"shuffle seed: {ShuffleSeed}; placement offset: +/-{ShuffleOffsetCells} cells");
        Console.WriteLine($"files: {files.Count}");
        Console.WriteLine();

        var perTile = new List<TileMetrics>();
        foreach (string file in files)
        {
            TileMetrics? m = AnalyzeFile(file, resolved);
            if (m is null)
            {
                Console.WriteLine($"--- {Path.GetFileName(file)}: SKIPPED (missing companion _obj0.adt or parse failure)");
                Console.WriteLine();
                continue;
            }
            perTile.Add(m);
            PrintTile(m);
        }

        if (perTile.Count == 0)
        {
            Console.Error.WriteLine("Error: no tiles analysed.");
            Environment.ExitCode = 1;
            return;
        }

        Aggregate agg = Aggregate.From(perTile);
        PrintAggregate(agg);

        if (!string.IsNullOrWhiteSpace(output))
            WriteJson(output, perTile, agg);
    }

    private static TileMetrics? AnalyzeFile(string pm4Path, string directory)
    {
        string tile = TileOf(pm4Path);
        string? adtPath = Pm4CoordinateService.TryGetObj0PathForPm4(pm4Path);
        if (adtPath is null || !File.Exists(adtPath))
            return null;

        string pm4Sha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(pm4Path)));
        string adtSha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(adtPath)));

        IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseFile(pm4Path);
        MprrTerrainGrid grid = MprrTerrainGrid.Build(blocks);

        // Covered mask: leaves whose Type is 0x11/0x19/0x29 (MprrLeaf.IsCoveredByObject).
        var covered = new bool[GridSize, GridSize];
        foreach (MprrLeaf leaf in grid.Leaves)
        {
            if (!leaf.IsCoveredByObject)
                continue;
            for (int y = leaf.FirstCellY; y <= leaf.LastCellY; y++)
                for (int x = leaf.FirstCellX; x <= leaf.LastCellX; x++)
                    covered[y, x] = true;
        }

        // Walkable mask: cell type 0x03 exactly. MprrTerrainCell.IsWalkable uses
        // (TypeFlags & 0x03) != 0, which is true for every Titi type (0x03/0x05/0x09/0x11/0x19/0x29
        // all carry bit 0x01), so it cannot be used here. MprrLeaf.IsWalkable (Type == 0x03) is the
        // correct semantic; check the raw type flags directly.
        var walkable = new bool[GridSize, GridSize];
        for (int y = 0; y < GridSize; y++)
            for (int x = 0; x < GridSize; x++)
                walkable[y, x] = grid[x, y].TypeFlags == 0x03;

        // Placements from companion _obj0.adt.
        AdtPlacementCatalog catalog = AdtPlacementReader.Read(adtPath);
        (int tileFirst, int tileSecond) = ParseTileNumbers(tile);

        var footprint = new bool[GridSize, GridSize];

        foreach (AdtModelPlacement m in catalog.ModelPlacements)
        {
            Vector2 local = ToTileLocal(m.Position, tileFirst, tileSecond);
            var placement = new AuthenticatedPlacement(
                $"m2-{m.UniqueId}", local, MathF.Max(0.01f, m.Scale), false, PlacementCase.Isolated);
            IReadOnlyList<(int X, int Y)> cells = PlacementAlignmentService.ProjectFootprintCells(placement);
            foreach ((int x, int y) in cells)
                Set(y, x, footprint);
        }

        foreach (AdtWorldModelPlacement w in catalog.WorldModelPlacements)
        {
            IReadOnlyList<(int X, int Y)> cells = ProjectWmoCells(w, tileFirst, tileSecond);
            foreach ((int x, int y) in cells)
                Set(y, x, footprint);
        }

        // Shuffled-placement control: a single toroidal translation of the WHOLE footprint mask.
        // This preserves the exact footprint cell count (per-placement offsets inflate it by
        // de-overlapping), so recall/precision compare against an identical denominator.
        var rng = new Random(ShuffleSeed);
        int shiftX = rng.Next(1, GridSize);
        int shiftY = rng.Next(1, GridSize);
        var shuffledFootprint = new bool[GridSize, GridSize];
        for (int y = 0; y < GridSize; y++)
            for (int x = 0; x < GridSize; x++)
                shuffledFootprint[y, x] = footprint[(y - shiftY + GridSize) % GridSize, (x - shiftX + GridSize) % GridSize];

        // Transposed-axis diagnostic: swaps grid X/Y of the footprint mask. Before the 2026-12-06
        // axis-convention fix this exposed the broken projection (transposed recall 0.6191 vs as-is
        // 0.2862); after the fix the as-is projection follows the MPRR cell-axis convention and this
        // diagnostic scores the transposed (wrong) convention as a regression guard.
        var transposedFootprint = new bool[GridSize, GridSize];
        for (int y = 0; y < GridSize; y++)
            for (int x = 0; x < GridSize; x++)
                transposedFootprint[y, x] = footprint[x, y];

        int coveredCount = Count(covered);

        // Shuffled-cell-label control: draw coveredCount DISTINCT random positions from the whole
        // grid. Permuting the existing covered positions would be a no-op (same set).
        var shuffledLabel = new bool[GridSize, GridSize];
        var labelRng = new Random(ShuffleSeed ^ 0x5A5A);
        int placed = 0;
        while (placed < coveredCount)
        {
            int idx = labelRng.Next(GridSize * GridSize);
            int ly = idx / GridSize, lx = idx % GridSize;
            if (shuffledLabel[ly, lx])
                continue;
            shuffledLabel[ly, lx] = true;
            placed++;
        }

        int walkableCount = Count(walkable);
        int footprintCount = Count(footprint);
        int coveredInFootprint = IntersectCount(covered, footprint);
        int walkableInFootprint = IntersectCount(walkable, footprint);
        int shuffledCoveredInFootprint = IntersectCount(covered, shuffledFootprint);
        int shuffledWalkableInFootprint = IntersectCount(walkable, shuffledFootprint);
        int labelCoveredInFootprint = IntersectCount(shuffledLabel, footprint);
        int transposedCoveredInFootprint = IntersectCount(covered, transposedFootprint);
        int transposedWalkableInFootprint = IntersectCount(walkable, transposedFootprint);

        return new TileMetrics(
            tile, pm4Sha, adtSha,
            catalog.ModelPlacements.Count, catalog.WorldModelPlacements.Count,
            coveredCount, walkableCount, footprintCount,
            coveredInFootprint, walkableInFootprint,
            Count(shuffledFootprint), shuffledCoveredInFootprint, shuffledWalkableInFootprint,
            labelCoveredInFootprint, transposedCoveredInFootprint, transposedWalkableInFootprint,
            Rate(coveredInFootprint, coveredCount),
            Rate(coveredInFootprint, footprintCount),
            Rate(walkableInFootprint, walkableCount),
            Rate(shuffledCoveredInFootprint, coveredCount),
            Rate(shuffledCoveredInFootprint, Count(shuffledFootprint)),
            Rate(shuffledWalkableInFootprint, walkableCount),
            Rate(labelCoveredInFootprint, coveredCount),
            Rate(labelCoveredInFootprint, footprintCount),
            Rate(transposedCoveredInFootprint, coveredCount),
            Rate(transposedWalkableInFootprint, walkableCount));
    }

    private static IReadOnlyList<(int X, int Y)> ProjectWmoCells(AdtWorldModelPlacement w, int tileFirst, int tileSecond)
    {
        float tileMinX = Pm4CoordinateService.MapOrigin - (tileSecond + 1) * Pm4CoordinateService.TileSize;
        float tileMinY = Pm4CoordinateService.MapOrigin - (tileFirst + 1) * Pm4CoordinateService.TileSize;
        float ypc = Pm4CoordinateService.TileSize / GridSize;

        float localMinX = w.BoundsMin.X - tileMinX;
        float localMaxX = w.BoundsMax.X - tileMinX;
        float localMinY = w.BoundsMin.Y - tileMinY;
        float localMaxY = w.BoundsMax.Y - tileMinY;

        // MPRR cell x runs along world −Y and cell y along world −X (Titi PM4.md §Coordinates), so
        // the grid x range derives from the local Y bounds and the grid y range from the local X
        // bounds — the same corrected convention as PlacementAlignmentService.ProjectFootprintCells
        // (2026-12-06 axis-convention fix; see the phase-2f receipt correction section).
        int x0 = ClampCell((int)MathF.Floor((Pm4CoordinateService.TileSize - localMaxY) / ypc));
        int x1 = ClampCell((int)MathF.Ceiling((Pm4CoordinateService.TileSize - localMinY) / ypc));
        int y0 = ClampCell((int)MathF.Floor((Pm4CoordinateService.TileSize - localMaxX) / ypc));
        int y1 = ClampCell((int)MathF.Ceiling((Pm4CoordinateService.TileSize - localMinX) / ypc));

        var cells = new List<(int, int)>();
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++)
                cells.Add((x, y));
        return cells;
    }

    private static Vector2 ToTileLocal(Vector3 world, int tileFirst, int tileSecond)
    {
        float minX = Pm4CoordinateService.MapOrigin - (tileSecond + 1) * Pm4CoordinateService.TileSize;
        float minY = Pm4CoordinateService.MapOrigin - (tileFirst + 1) * Pm4CoordinateService.TileSize;
        return new Vector2(world.X - minX, world.Y - minY);
    }

    private static void Set(int y, int x, bool[,] mask)
    {
        if ((uint)x < GridSize && (uint)y < GridSize)
            mask[y, x] = true;
    }

    private static int ClampCell(int v) => v < 0 ? 0 : v >= GridSize ? GridSize - 1 : v;

    private static int Count(bool[,] mask)
    {
        int n = 0;
        foreach (bool b in mask)
            if (b) n++;
        return n;
    }

    private static int IntersectCount(bool[,] a, bool[,] b)
    {
        int n = 0;
        for (int y = 0; y < GridSize; y++)
            for (int x = 0; x < GridSize; x++)
                if (a[y, x] && b[y, x]) n++;
        return n;
    }

    private static double Rate(int numerator, int denominator)
        => denominator == 0 ? 0d : (double)numerator / denominator;

    private static void PrintTile(TileMetrics m)
    {
        Console.WriteLine($"--- {m.Tile}  m2={m.M2Count} wmo={m.WmoCount}  covered={m.CoveredCells} walkable={m.WalkableCells} footprint={m.FootprintCells}");
        Console.WriteLine($"    covered-in-footprint recall : {m.CoveredRecall:F4}  ({m.CoveredInFootprint}/{m.CoveredCells})");
        Console.WriteLine($"    footprint object-covered    : {m.FootprintPrecision:F4}  ({m.CoveredInFootprint}/{m.FootprintCells})");
        Console.WriteLine($"    walkable-in-footprint       : {m.WalkableInFootprintRate:F4}  ({m.WalkableInFootprint}/{m.WalkableCells})");
        Console.WriteLine($"    CONTROL shuffled-placement  : recall={m.ShuffledRecall:F4} precision={m.ShuffledPrecision:F4} walkable={m.ShuffledWalkableRate:F4}");
        Console.WriteLine($"    CONTROL shuffled-label      : recall={m.LabelShuffledRecall:F4} precision={m.LabelShuffledPrecision:F4}");
        Console.WriteLine($"    DIAGNOSTIC transposed-axis  : recall={m.TransposedRecall:F4} precision={m.TransposedPrecision:F4} walkable={m.TransposedWalkableRate:F4}");
        Console.WriteLine($"    sha256 pm4={m.Pm4Sha256} adt={m.AdtSha256}");
        Console.WriteLine();
    }

    private static void PrintAggregate(Aggregate a)
    {
        Console.WriteLine("=== AGGREGATE (micro = summed counts, macro = mean of per-tile rates)");
        Console.WriteLine($"tiles analysed: {a.TileCount}");
        Console.WriteLine($"covered cells: {a.CoveredCells}; walkable cells: {a.WalkableCells}; footprint cells: {a.FootprintCells}");
        Console.WriteLine($"covered-in-footprint recall : micro={a.MicroCoveredRecall:F4} macro={a.MacroCoveredRecall:F4}");
        Console.WriteLine($"footprint object-covered    : micro={a.MicroFootprintPrecision:F4} macro={a.MacroFootprintPrecision:F4}");
        Console.WriteLine($"walkable-in-footprint       : micro={a.MicroWalkableRate:F4} macro={a.MacroWalkableRate:F4}");
        Console.WriteLine($"CONTROL shuffled-placement  : recall micro={a.MicroShuffledRecall:F4} precision micro={a.MicroShuffledPrecision:F4} walkable micro={a.MicroShuffledWalkableRate:F4}");
        Console.WriteLine($"CONTROL shuffled-label      : recall micro={a.MicroLabelRecall:F4} precision micro={a.MicroLabelPrecision:F4}");
        Console.WriteLine($"DIAGNOSTIC transposed-axis  : recall micro={a.MicroTransposedRecall:F4} walkable micro={a.MicroTransposedWalkableRate:F4}");
    }

    private static void WriteJson(string path, List<TileMetrics> tiles, Aggregate agg)
    {
        var payload = new
        {
            generatedAt = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            gridSize = GridSize,
            shuffleSeed = ShuffleSeed,
            shuffleOffsetCells = ShuffleOffsetCells,
            tiles = tiles,
            aggregate = agg
        };
        string json = JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true });
        string dir = Path.GetDirectoryName(Path.GetFullPath(path)) ?? ".";
        Directory.CreateDirectory(dir);
        File.WriteAllText(path, json);
        Console.WriteLine($"JSON written: {path}");
    }

    private static HashSet<string>? ParseTiles(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
            return null;
        return new HashSet<string>(
            value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
            StringComparer.OrdinalIgnoreCase);
    }

    private static string TileOf(string path)
    {
        string name = Path.GetFileNameWithoutExtension(path);
        string[] parts = name.Split('_');
        return parts.Length >= 2 ? $"{parts[^2]}_{parts[^1]}" : name;
    }

    private static (int First, int Second) ParseTileNumbers(string tile)
    {
        string[] p = tile.Split('_');
        return (int.Parse(p[0], CultureInfo.InvariantCulture), int.Parse(p[1], CultureInfo.InvariantCulture));
    }

    private static string? Option(string[] args, params string[] names)
    {
        for (int i = 0; i < args.Length - 1; i++)
            foreach (string n in names)
                if (string.Equals(args[i], n, StringComparison.OrdinalIgnoreCase))
                    return args[i + 1];
        return null;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: wowviewer-inspect pm4 m2-terrain-footprint --input <pm4 directory> [--tiles x_y,x_y,...] [--output <report.json>]");
        Console.WriteLine("Read-only probe: MPRR object-covered cells vs MDDF/MODF placement footprints, with shuffled controls.");
    }

    private sealed record TileMetrics(
        string Tile,
        string Pm4Sha256,
        string AdtSha256,
        int M2Count,
        int WmoCount,
        int CoveredCells,
        int WalkableCells,
        int FootprintCells,
        int CoveredInFootprint,
        int WalkableInFootprint,
        int ShuffledFootprintCells,
        int ShuffledCoveredInFootprint,
        int ShuffledWalkableInFootprint,
        int LabelCoveredInFootprint,
        int TransposedCoveredInFootprint,
        int TransposedWalkableInFootprint,
        double CoveredRecall,
        double FootprintPrecision,
        double WalkableInFootprintRate,
        double ShuffledRecall,
        double ShuffledPrecision,
        double ShuffledWalkableRate,
        double LabelShuffledRecall,
        double LabelShuffledPrecision,
        double TransposedRecall,
        double TransposedWalkableRate)
    {
        public double TransposedPrecision => FootprintCells == 0 ? 0d : (double)TransposedCoveredInFootprint / FootprintCells;
    }

    private sealed record Aggregate(
        int TileCount,
        int CoveredCells,
        int WalkableCells,
        int FootprintCells,
        int CoveredInFootprint,
        int WalkableInFootprint,
        double MicroCoveredRecall,
        double MacroCoveredRecall,
        double MicroFootprintPrecision,
        double MacroFootprintPrecision,
        double MicroWalkableRate,
        double MacroWalkableRate,
        double MicroShuffledRecall,
        double MicroShuffledPrecision,
        double MicroShuffledWalkableRate,
        double MicroLabelRecall,
        double MicroLabelPrecision,
        double MicroTransposedRecall,
        double MicroTransposedWalkableRate)
    {
        public static Aggregate From(List<TileMetrics> t)
        {
            int covered = t.Sum(static x => x.CoveredCells);
            int walkable = t.Sum(static x => x.WalkableCells);
            int footprint = t.Sum(static x => x.FootprintCells);
            int both = t.Sum(static x => x.CoveredInFootprint);
            int walkBoth = t.Sum(static x => x.WalkableInFootprint);
            int shuffledFootprint = t.Sum(static x => x.ShuffledFootprintCells);
            int shuffledBoth = t.Sum(static x => x.ShuffledCoveredInFootprint);
            int shuffledWalkBoth = t.Sum(static x => x.ShuffledWalkableInFootprint);
            int labelBoth = t.Sum(static x => x.LabelCoveredInFootprint);
            int transposedBoth = t.Sum(static x => x.TransposedCoveredInFootprint);
            int transposedWalkBoth = t.Sum(static x => x.TransposedWalkableInFootprint);
            return new Aggregate(
                t.Count, covered, walkable, footprint, both, walkBoth,
                Rate(both, covered), t.Average(static x => x.CoveredRecall),
                Rate(both, footprint), t.Average(static x => x.FootprintPrecision),
                Rate(walkBoth, walkable), t.Average(static x => x.WalkableInFootprintRate),
                Rate(shuffledBoth, shuffledFootprint), Rate(shuffledBoth, shuffledFootprint),
                Rate(shuffledWalkBoth, walkable),
                Rate(labelBoth, covered), Rate(labelBoth, footprint),
                Rate(transposedBoth, covered), Rate(transposedWalkBoth, walkable));
        }
    }
}
