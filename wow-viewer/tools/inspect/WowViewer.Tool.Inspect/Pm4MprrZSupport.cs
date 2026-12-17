using System.Globalization;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.Inspect;

internal sealed record ResidualSummary(
    double? Mean,
    double? MeanAbs,
    double? MedianAbs,
    double? MaxAbs,
    int Count,
    int WithinTolerance);

internal sealed record LeafTypeSignal(
    string LeafType,
    int Count,
    double? MeanTerrainZ,
    double? Corr,
    double? ShuffledCorr);

internal sealed record MprrZReport(
    string Tile,
    string File,
    string? AdtFile,
    IReadOnlyDictionary<string, int> MprrLeafTypes,
    IReadOnlyList<float> LiquidHeights,
    int MprlCount,
    ResidualSummary? MprlZResidual,
    ResidualSummary? PlacementZResidual,
    ResidualSummary? MprlVsPlacementResidual,
    IReadOnlyDictionary<string, LeafTypeSignal> LeafHeightSignal,
    double? LiquidHeightVsTerrainCorr,
    double? LiquidHeightVsTerrainShuffledCorr,
    string Disposition);

internal sealed record MprrZSummary(
    string InputDirectory,
    string AdtDirectory,
    int FilesTotal,
    int FilesWithMprr,
    int FilesWithMprl,
    int TilesWithCompanionAdt,
    int TilesNoCompanionAdt,
    ResidualSummary? CorpusMprlZResidual,
    ResidualSummary? CorpusPlacementZResidual,
    ResidualSummary? CorpusMprlVsPlacementResidual,
    ResidualSummary? ShuffledMprlZResidual,
    ResidualSummary? WrongTileMprlZResidual,
    IReadOnlyDictionary<string, LeafTypeSignal> CorpusLeafHeightSignal,
    double? CorpusLiquidHeightVsTerrainCorr,
    double? CorpusLiquidHeightVsTerrainShuffledCorr,
    IReadOnlyList<MprrZReport> Tiles,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only Spec 324 US3 probe: tests whether MPRR carries any terrain Z beyond the liquid height,
/// whether MPRL position Z plus the ADT terrain Z reconstructs the placement Z, and whether leaf
/// types 0x19/0x29/0x20 encode a height-like signal.
/// </summary>
internal static class Pm4MprrZSupport
{
    private const double ToleranceYards = 0.1;
    private static readonly byte[] TestedLeafTypes = [0x19, 0x29, 0x20];

    public static void Run(string[] args)
    {
        if (args.Length == 0 || args.Contains("--help", StringComparer.OrdinalIgnoreCase))
        {
            PrintUsage();
            return;
        }

        string? input = Pm4AuditProbeCommon.Option(args, "--input", "-i") ?? args.FirstOrDefault(static a => !a.StartsWith('-'));
        if (string.IsNullOrWhiteSpace(input))
        {
            Console.Error.WriteLine("Error: --input <directory> is required.");
            Environment.ExitCode = 1;
            return;
        }

        string? adtDir = Pm4AuditProbeCommon.Option(args, "--adt-dir");
        string? output = Pm4AuditProbeCommon.Option(args, "--output", "-o");
        MprrZSummary summary = AnalyzeDirectory(input, adtDir);

        Console.WriteLine("PM4 MPRR-Z audit (read-only; Spec 324 US3)");
        Console.WriteLine($"input: {summary.InputDirectory}");
        Console.WriteLine($"adt:   {summary.AdtDirectory}");
        Console.WriteLine(Invariant($"files: {summary.FilesTotal} (with MPRR {summary.FilesWithMprr}, with MPRL {summary.FilesWithMprl}, companion ADT {summary.TilesWithCompanionAdt}, no ADT {summary.TilesNoCompanionAdt})"));
        Console.WriteLine();
        Console.WriteLine("=== RESIDUALS (yards)");
        PrintResidual("MPRL Z - ADT terrain Z", summary.CorpusMprlZResidual);
        PrintResidual("placement Z - ADT terrain Z", summary.CorpusPlacementZResidual);
        PrintResidual("MPRL Z - placement Z", summary.CorpusMprlVsPlacementResidual);
        PrintResidual("shuffled MPRL Z - ADT terrain Z", summary.ShuffledMprlZResidual);
        PrintResidual("wrong-tile MPRL Z - ADT terrain Z", summary.WrongTileMprlZResidual);
        Console.WriteLine();
        Console.WriteLine("=== LEAF-TYPE HEIGHT SIGNAL (type count meanTerrainZ corr shuffledCorr)");
        foreach (var pair in summary.CorpusLeafHeightSignal.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
        {
            LeafTypeSignal s = pair.Value;
            Console.WriteLine(Invariant(
                $"{s.LeafType,-6} count={s.Count,8} meanZ={F(s.MeanTerrainZ)} corr={F(s.Corr)} shuffled={F(s.ShuffledCorr)}"));
        }
        Console.WriteLine(Invariant($"liquid height vs terrain Z: corr={F(summary.CorpusLiquidHeightVsTerrainCorr)} shuffled={F(summary.CorpusLiquidHeightVsTerrainShuffledCorr)}"));

        Pm4AuditProbeCommon.WriteJson(output, summary);
    }

    public static MprrZSummary AnalyzeDirectory(string inputDirectory, string? adtDirectory = null)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        string resolvedAdt = string.IsNullOrWhiteSpace(adtDirectory)
            ? resolved
            : Pm4CoordinateService.ResolveMapDirectory(adtDirectory!);

        IReadOnlyList<Pm4AuditFile> files = Pm4AuditProbeCommon.EnumerateFiles(resolved);

        var tileInputs = new List<TileInput>();
        int withMprr = 0, withMprl = 0, withAdt = 0, noAdt = 0;

        foreach (Pm4AuditFile file in files)
        {
            byte[] bytes = File.ReadAllBytes(file.Path);
            if (bytes.Length == 0)
                continue;

            Pm4ResearchDocument document;
            try
            {
                document = Pm4ResearchReader.Read(bytes, file.Path);
            }
            catch (Exception ex) when (ex is ArgumentException or IndexOutOfRangeException or OverflowException)
            {
                continue;
            }

            Pm4ChunkRecord? mprrChunk = document.Chunks.FirstOrDefault(static c => c.Signature == "MPRR");
            if (mprrChunk is null || mprrChunk.Payload.Length == 0)
                continue;

            withMprr++;
            IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseBlocks(mprrChunk.Payload);
            IReadOnlyList<Pm4MprlEntry> mprl = document.KnownChunks.Mprl;
            if (mprl.Count > 0)
                withMprl++;

            string? adtPath = Pm4AuditProbeCommon.ResolveRootAdtPath(resolvedAdt, file.TileX, file.TileY, file.FileName);
            byte[]? adtBytes = null;
            if (adtPath is not null)
            {
                adtBytes = File.ReadAllBytes(adtPath);
                if (adtBytes.Length == 0)
                    adtBytes = null;
            }

            Pm4CompanionAdtTerrain? terrain = adtBytes is null ? null : Pm4CompanionAdtTerrain.Read(adtBytes, file.TileX, file.TileY);
            if (terrain is not null && terrain.HasGround)
                withAdt++;
            else
                noAdt++;

            tileInputs.Add(new TileInput(
                file.TileLabel, file.TileX, file.TileY, file.FileName,
                adtPath is null ? null : Path.GetFileName(adtPath),
                blocks, mprl, document.KnownChunks.Msur, terrain));
        }

        return AnalyzeTiles(tileInputs, resolved, resolvedAdt, files.Count, withMprr, withMprl, withAdt, noAdt);
    }

    public static MprrZSummary AnalyzeTiles(
        IReadOnlyList<TileInput> tiles,
        string inputDirectory = "",
        string adtDirectory = "",
        int filesTotal = -1,
        int filesWithMprr = -1,
        int filesWithMprl = -1,
        int tilesWithAdt = -1,
        int tilesNoAdt = -1)
    {
        var reports = new List<MprrZReport>(tiles.Count);
        var mprlResiduals = new List<double>();
        var placementResiduals = new List<double>();
        var mprlVsPlacementResiduals = new List<double>();
        var shuffledResiduals = new List<double>();
        var wrongTileResiduals = new List<double>();

        var leafPairs = new List<(byte Type, float TerrainZ)>();
        var liquidPairs = new List<(float LiquidYards, float TerrainZ)>();

        // Deterministic wrong-tile map: next tile in sorted order.
        TileInput[] ordered = tiles.OrderBy(static t => t.Tile, StringComparer.Ordinal).ToArray();
        var nextTile = new Dictionary<string, TileInput>(StringComparer.Ordinal);
        for (int i = 0; i < ordered.Length; i++)
            nextTile[ordered[i].Tile] = ordered[(i + 1) % ordered.Length];

        foreach (TileInput tile in ordered)
        {
            var leafTypes = new Dictionary<string, int>(StringComparer.Ordinal);
            var liquidHeights = new SortedSet<float>();
            var tileMprlResiduals = new List<double>();
            var tilePlacementResiduals = new List<double>();
            var tileMprlVsPlacement = new List<double>();
            var tileLeafPairs = new List<(byte Type, float TerrainZ)>();
            var tileLiquidPairs = new List<(float LiquidYards, float TerrainZ)>();

            foreach (MprrBlock16 block in tile.Blocks)
            {
                if (!block.IsLeaf)
                    continue;
                string key = $"0x{block.HighFlags:X2}";
                leafTypes[key] = leafTypes.TryGetValue(key, out int existing) ? existing + 1 : 1;
                if (block.IsLiquid && block.LiquidHeightQuarterYards != -1)
                    liquidHeights.Add(block.LiquidHeightQuarterYards / 4f);
            }

            if (tile.Terrain is not null && tile.Terrain.HasGround)
            {
                // MPRL Z vs ADT terrain Z at the contact, and placement Z vs terrain Z.
                foreach (Pm4MprlEntry contact in tile.Mprl)
                {
                    var placement = Pm4CoordinateService.MprlToAdtPlacement(contact.Position);
                    if (!float.IsFinite(placement.X) || !float.IsFinite(placement.Y) || !float.IsFinite(placement.Z))
                        continue;
                    if (!tile.Terrain.TrySampleGround(placement.X, placement.Y, out float groundZ))
                        continue;

                    double residual = placement.Z - groundZ;
                    tileMprlResiduals.Add(residual);
                    mprlResiduals.Add(residual);

                    if (contact.TouchedMsurIndex < tile.Msur.Count)
                    {
                        float placementZ = tile.Msur[contact.TouchedMsurIndex].PlacementZ;
                        if (placementZ != 0f && float.IsFinite(placementZ))
                        {
                            double pResidual = placementZ - groundZ;
                            tilePlacementResiduals.Add(pResidual);
                            placementResiduals.Add(pResidual);

                            double vs = placement.Z - placementZ;
                            tileMprlVsPlacement.Add(vs);
                            mprlVsPlacementResiduals.Add(vs);
                        }
                    }
                }

                // Leaf-type height signal: leaf centre terrain Z per leaf type.
                foreach (MprrBlock16 block in tile.Blocks)
                {
                    if (!block.IsLeaf || !block.BoundsOrdered)
                        continue;
                    int cx = (block.MinX + block.MaxX) / 2;
                    int cy = (block.MinY + block.MaxY) / 2;
                    var (px, py) = Pm4AuditProbeCommon.MprrCellToPlacement(cx, cy, tile.TileX, tile.TileY);
                    if (!tile.Terrain.TrySampleGround(px, py, out float groundZ))
                        continue;

                    tileLeafPairs.Add((block.HighFlags, groundZ));
                    leafPairs.Add((block.HighFlags, groundZ));

                    if (block.IsLiquid && block.LiquidHeightQuarterYards != -1)
                    {
                        float liquidYards = block.LiquidHeightQuarterYards / 4f;
                        tileLiquidPairs.Add((liquidYards, groundZ));
                        liquidPairs.Add((liquidYards, groundZ));
                    }
                }

                // Shuffled MPRL Z control (within tile).
                if (tileMprlResiduals.Count > 0)
                {
                    float[] zs = tile.Mprl
                        .Select(static c => Pm4CoordinateService.MprlToAdtPlacement(c.Position).Z)
                        .ToArray();
                    Pm4AuditProbeCommon.Shuffle(zs, Pm4AuditProbeCommon.ShuffleSeed);
                    int index = 0;
                    foreach (Pm4MprlEntry contact in tile.Mprl)
                    {
                        var placement = Pm4CoordinateService.MprlToAdtPlacement(contact.Position);
                        if (!float.IsFinite(placement.X) || !float.IsFinite(placement.Y))
                            continue;
                        if (!tile.Terrain.TrySampleGround(placement.X, placement.Y, out float groundZ))
                            continue;
                        if (index < zs.Length)
                            shuffledResiduals.Add(zs[index] - groundZ);
                        index++;
                    }
                }

                // Wrong-tile control: same local position in the next tile's ADT.
                if (nextTile.TryGetValue(tile.Tile, out TileInput? wrong) && wrong.Terrain is not null && wrong.Terrain.HasGround)
                {
                    foreach (Pm4MprlEntry contact in tile.Mprl)
                    {
                        var placement = Pm4CoordinateService.MprlToAdtPlacement(contact.Position);
                        if (!float.IsFinite(placement.X) || !float.IsFinite(placement.Y) || !float.IsFinite(placement.Z))
                            continue;
                        float wrongX = placement.X - (wrong.TileY - tile.TileY) * Pm4AuditProbeCommon.TileSize;
                        float wrongY = placement.Y - (wrong.TileX - tile.TileX) * Pm4AuditProbeCommon.TileSize;
                        if (wrong.Terrain.TrySampleGround(wrongX, wrongY, out float groundZ))
                            wrongTileResiduals.Add(placement.Z - groundZ);
                    }
                }
            }

            var tileLeafSignal = BuildLeafSignal(tileLeafPairs);
            double? tileLiquidCorr = null, tileLiquidShuffled = null;
            if (tileLiquidPairs.Count >= 2)
            {
                float[] liquid = tileLiquidPairs.Select(static p => p.LiquidYards).ToArray();
                float[] terrain = tileLiquidPairs.Select(static p => p.TerrainZ).ToArray();
                tileLiquidCorr = Pm4AuditProbeCommon.Pearson(liquid, terrain);
                float[] shuffledLiquid = (float[])liquid.Clone();
                Pm4AuditProbeCommon.Shuffle(shuffledLiquid, Pm4AuditProbeCommon.ShuffleSeed);
                tileLiquidShuffled = Pm4AuditProbeCommon.Pearson(shuffledLiquid, terrain);
            }

            string disposition;
            if (tile.Terrain is null || !tile.Terrain.HasGround)
                disposition = "no-companion-adt";
            else if (HasSignal(tileLeafSignal, tileLiquidCorr, tileLiquidShuffled))
                disposition = "z-signal";
            else
                disposition = "no-z";

            reports.Add(new MprrZReport(
                tile.Tile, tile.File, tile.AdtFile,
                leafTypes,
                liquidHeights.ToList(),
                tile.Mprl.Count,
                Summarize(tileMprlResiduals),
                Summarize(tilePlacementResiduals),
                Summarize(tileMprlVsPlacement),
                tileLeafSignal,
                tileLiquidCorr,
                tileLiquidShuffled,
                disposition));
        }

        var corpusLeafSignal = BuildLeafSignal(leafPairs);
        double? corpusLiquidCorr = null, corpusLiquidShuffled = null;
        if (liquidPairs.Count >= 2)
        {
            float[] liquid = liquidPairs.Select(static p => p.LiquidYards).ToArray();
            float[] terrain = liquidPairs.Select(static p => p.TerrainZ).ToArray();
            corpusLiquidCorr = Pm4AuditProbeCommon.Pearson(liquid, terrain);
            float[] shuffledLiquid = (float[])liquid.Clone();
            Pm4AuditProbeCommon.Shuffle(shuffledLiquid, Pm4AuditProbeCommon.ShuffleSeed);
            corpusLiquidShuffled = Pm4AuditProbeCommon.Pearson(shuffledLiquid, terrain);
        }

        return new MprrZSummary(
            inputDirectory,
            adtDirectory,
            filesTotal >= 0 ? filesTotal : tiles.Count,
            filesWithMprr >= 0 ? filesWithMprr : tiles.Count,
            filesWithMprl >= 0 ? filesWithMprl : tiles.Count(static t => t.Mprl.Count > 0),
            tilesWithAdt >= 0 ? tilesWithAdt : tiles.Count(static t => t.Terrain is not null && t.Terrain.HasGround),
            tilesNoAdt >= 0 ? tilesNoAdt : tiles.Count(static t => t.Terrain is null || !t.Terrain.HasGround),
            Summarize(mprlResiduals),
            Summarize(placementResiduals),
            Summarize(mprlVsPlacementResiduals),
            Summarize(shuffledResiduals),
            Summarize(wrongTileResiduals),
            corpusLeafSignal,
            corpusLiquidCorr,
            corpusLiquidShuffled,
            reports,
            [
                "Read-only MPRR-Z audit; no production reader or writer is changed.",
                "MPRL position is converted with Pm4CoordinateService.MprlToAdtPlacement; terrain Z is the companion ADT MCVT ground height.",
                "Placement Z is MSUR.0x1C (the WMO MODF position[1] / liquid surface height) of the MPRL's touched polygon.",
                "Leaf types 0x19/0x29/0x20 are tested for a terrain-Z signal with a shuffled-label control; a correlation without a control is not a claim.",
                "Tiles without a companion ADT are reported as no-companion-adt, not silently dropped.",
            ]);
    }

    private static Dictionary<string, LeafTypeSignal> BuildLeafSignal(List<(byte Type, float TerrainZ)> pairs)
    {
        var result = new Dictionary<string, LeafTypeSignal>(StringComparer.Ordinal);
        if (pairs.Count == 0)
            return result;

        float[] terrain = pairs.Select(static p => p.TerrainZ).ToArray();
        byte[] types = pairs.Select(static p => p.Type).ToArray();
        byte[] shuffledTypes = (byte[])types.Clone();
        Pm4AuditProbeCommon.Shuffle(shuffledTypes, Pm4AuditProbeCommon.ShuffleSeed);

        foreach (byte type in TestedLeafTypes)
        {
            int count = 0;
            double sumZ = 0;
            var indicator = new double[pairs.Count];
            var shuffledIndicator = new double[pairs.Count];
            for (int i = 0; i < pairs.Count; i++)
            {
                bool match = types[i] == type;
                if (match)
                {
                    count++;
                    sumZ += terrain[i];
                }
                indicator[i] = match ? 1.0 : 0.0;
                shuffledIndicator[i] = shuffledTypes[i] == type ? 1.0 : 0.0;
            }

            double? corr = count > 0 && count < pairs.Count
                ? Pm4AuditProbeCommon.Pearson(indicator, terrain.Select(static z => (double)z).ToArray())
                : null;
            double? shuffledCorr = count > 0 && count < pairs.Count
                ? Pm4AuditProbeCommon.Pearson(shuffledIndicator, terrain.Select(static z => (double)z).ToArray())
                : null;

            result[$"0x{type:X2}"] = new LeafTypeSignal(
                $"0x{type:X2}", count, count > 0 ? sumZ / count : null, corr, shuffledCorr);
        }

        return result;
    }

    private static bool HasSignal(
        IReadOnlyDictionary<string, LeafTypeSignal> leafSignal,
        double? liquidCorr,
        double? liquidShuffled)
    {
        foreach (LeafTypeSignal signal in leafSignal.Values)
        {
            if (signal.Corr.HasValue && Math.Abs(signal.Corr.Value) > 0.1
                && (!signal.ShuffledCorr.HasValue || Math.Abs(signal.Corr.Value) > Math.Abs(signal.ShuffledCorr.Value) + 0.05))
                return true;
        }

        return liquidCorr.HasValue && Math.Abs(liquidCorr.Value) > 0.1
            && (!liquidShuffled.HasValue || Math.Abs(liquidCorr.Value) > Math.Abs(liquidShuffled.Value) + 0.05);
    }

    private static ResidualSummary? Summarize(List<double> residuals)
    {
        if (residuals.Count == 0)
            return null;

        double mean = residuals.Average();
        double[] abs = residuals.Select(Math.Abs).OrderBy(static v => v).ToArray();
        double meanAbs = abs.Average();
        double medianAbs = abs.Length % 2 == 1 ? abs[abs.Length / 2] : (abs[(abs.Length / 2) - 1] + abs[abs.Length / 2]) / 2.0;
        double maxAbs = abs[^1];
        int within = abs.Count(v => v <= ToleranceYards);
        return new ResidualSummary(mean, meanAbs, medianAbs, maxAbs, residuals.Count, within);
    }

    private static void PrintResidual(string name, ResidualSummary? summary)
    {
        if (summary is null)
        {
            Console.WriteLine($"{name,-34} count=0");
            return;
        }

        Console.WriteLine(Invariant(
            $"{name,-34} count={summary.Count,7} mean={F(summary.Mean)} meanAbs={F(summary.MeanAbs)} medianAbs={F(summary.MedianAbs)} maxAbs={F(summary.MaxAbs)} withinTol={summary.WithinTolerance}"));
    }

    private static string F(double? value)
        => value.HasValue ? value.Value.ToString("0.0000", CultureInfo.InvariantCulture) : "-";

    private static string Invariant(FormattableString value) => value.ToString(CultureInfo.InvariantCulture);

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: wowviewer-inspect pm4 mprr-z --input <directory> [--adt-dir <dir>] [--output <json>]");
        Console.WriteLine("  Read-only Spec 324 US3: MPRR Z, MPRL/placement Z residuals and leaf-type height test.");
    }

    public sealed record TileInput(
        string Tile,
        int TileX,
        int TileY,
        string File,
        string? AdtFile,
        IReadOnlyList<MprrBlock16> Blocks,
        IReadOnlyList<Pm4MprlEntry> Mprl,
        IReadOnlyList<Pm4MsurEntry> Msur,
        Pm4CompanionAdtTerrain? Terrain);
}
