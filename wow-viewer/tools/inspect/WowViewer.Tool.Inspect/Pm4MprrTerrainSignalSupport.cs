using System.Globalization;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.Inspect;

internal sealed record CorrelationResult(double? Corr, double? Shuffled, double? WrongTile, int Samples);

internal sealed record SteepDisagreement(
    int Count,
    int MprrHigher,
    int WdlHigher,
    int MprrSteepCells,
    int WdlSteepCells,
    int CoveredCells,
    double? MprrSteepPct,
    double? WdlSteepPct,
    double? DeltaPct);

internal sealed record MprrTerrainSignalReport(
    string Tile,
    string File,
    string? AdtFile,
    IReadOnlyDictionary<string, int> MprrCellTypes,
    CorrelationResult McalMclyCorr,
    CorrelationResult MinimapCorr,
    CorrelationResult McnrCorr,
    CorrelationResult TerrainMeshCorr,
    SteepDisagreement? SteepDisagreement,
    string Rival,
    string Disposition);

internal sealed record MprrTerrainSignalSummary(
    string InputDirectory,
    string AdtDirectory,
    string? WdlPath,
    string? MinimapDirectory,
    int FilesTotal,
    int FilesWithMprr,
    int TilesWithCompanionAdt,
    int TilesNoCompanionAdt,
    int TilesWithMinimap,
    int TilesWithWdl,
    CorrelationResult CorpusMcalMclyCorr,
    CorrelationResult CorpusMinimapCorr,
    CorrelationResult CorpusMcnrCorr,
    CorrelationResult CorpusTerrainMeshCorr,
    SteepDisagreement? CorpusSteepDisagreement,
    IReadOnlyList<MprrTerrainSignalReport> Tiles,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only Spec 324 US7 probe: compares the MPRR cell-type mask against MCAL/MCLY layer masks,
/// minimap luminance/gradient, MCNR normal Z and the ADT terrain mesh, and quantifies the
/// MPRR-vs-WDL steep disagreement. Every correlation carries shuffled and wrong-tile controls.
/// </summary>
internal static class Pm4MprrTerrainSignalSupport
{
    private const int GridSize = Pm4AuditProbeCommon.GridSize;
    private const int CellCount = Pm4AuditProbeCommon.CellCount;
    private const float CellSize = Pm4AuditProbeCommon.TileSize / GridSize;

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
        string? wdl = Pm4AuditProbeCommon.Option(args, "--wdl");
        string? minimapDir = Pm4AuditProbeCommon.Option(args, "--minimap-dir");
        string? output = Pm4AuditProbeCommon.Option(args, "--output", "-o");

        MprrTerrainSignalSummary summary = AnalyzeDirectory(input, adtDir, wdl, minimapDir);

        Console.WriteLine("PM4 MPRR terrain-signal audit (read-only; Spec 324 US7)");
        Console.WriteLine($"input:   {summary.InputDirectory}");
        Console.WriteLine($"adt:     {summary.AdtDirectory}");
        Console.WriteLine($"wdl:     {summary.WdlPath ?? "(none)"}");
        Console.WriteLine($"minimap: {summary.MinimapDirectory ?? "(none)"}");
        Console.WriteLine(Invariant($"files: {summary.FilesTotal} (with MPRR {summary.FilesWithMprr}, companion ADT {summary.TilesWithCompanionAdt}, no ADT {summary.TilesNoCompanionAdt}, minimap {summary.TilesWithMinimap}, WDL {summary.TilesWithWdl})"));
        Console.WriteLine();
        Console.WriteLine("=== CORRELATIONS (corr / shuffled / wrong-tile / samples)");
        PrintCorrelation("MPRR steep ~ MCNR normal Z", summary.CorpusMcnrCorr);
        PrintCorrelation("MPRR walkable ~ MCAL/MCLY", summary.CorpusMcalMclyCorr);
        PrintCorrelation("MPRR steep ~ minimap gradient", summary.CorpusMinimapCorr);
        PrintCorrelation("MPRR steep ~ ADT terrain mesh", summary.CorpusTerrainMeshCorr);
        Console.WriteLine();
        Console.WriteLine("=== MPRR vs WDL STEEP DISAGREEMENT");
        PrintDisagreement(summary.CorpusSteepDisagreement);

        Pm4AuditProbeCommon.WriteJson(output, summary);
    }

    public static MprrTerrainSignalSummary AnalyzeDirectory(
        string inputDirectory, string? adtDirectory = null, string? wdlPath = null, string? minimapDirectory = null)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        string resolvedAdt = string.IsNullOrWhiteSpace(adtDirectory)
            ? resolved
            : Pm4CoordinateService.ResolveMapDirectory(adtDirectory!);
        string? resolvedMinimap = string.IsNullOrWhiteSpace(minimapDirectory)
            ? null
            : Pm4CoordinateService.ResolveMapDirectory(minimapDirectory!);

        WdlSummary? wdl = null;
        if (!string.IsNullOrWhiteSpace(wdlPath) && File.Exists(wdlPath))
        {
            try
            {
                wdl = WdlSummaryReader.Read(wdlPath);
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException)
            {
                wdl = null;
            }
        }

        IReadOnlyList<Pm4AuditFile> files = Pm4AuditProbeCommon.EnumerateFiles(resolved);
        var tileInputs = new List<TileInput>();
        int withMprr = 0, withAdt = 0, noAdt = 0, withMinimap = 0, withWdl = 0;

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
            MprrTerrainGrid grid = MprrTerrainGrid.Build(blocks);

            string? adtPath = Pm4AuditProbeCommon.ResolveRootAdtPath(resolvedAdt, file.TileX, file.TileY, file.FileName);
            byte[]? adtBytes = adtPath is null ? null : File.ReadAllBytes(adtPath);
            if (adtBytes is { Length: 0 })
                adtBytes = null;
            Pm4AuditProbeCommon.AdtGrids? adtGrids = adtBytes is null ? null : Pm4AuditProbeCommon.ParseAdtGrids(adtBytes);
            if (adtGrids is not null)
                withAdt++;
            else
                noAdt++;

            string? minimapPath = resolvedMinimap is null
                ? null
                : Pm4AuditProbeCommon.ResolveMinimapPath(resolvedMinimap, file.TileX, file.TileY, file.FileName);
            float[]? minimapLuminance = null;
            float[]? minimapGradient = null;
            int minimapWidth = 0, minimapHeight = 0;
            if (minimapPath is not null)
            {
                (minimapLuminance, minimapGradient, minimapWidth, minimapHeight) = LoadMinimap(minimapPath);
                if (minimapLuminance is not null)
                    withMinimap++;
            }

            bool[]? wdlSteep = null;
            if (wdl is not null)
            {
                WdlTileSummary? tile = wdl.Tiles.FirstOrDefault(t => t is not null && t.TileX == file.TileX && t.TileY == file.TileY);
                if (tile is not null)
                {
                    wdlSteep = Pm4AuditProbeCommon.BuildWdlSteepMask(tile.OuterHeights, file.TileX, file.TileY);
                    if (wdlSteep is not null)
                        withWdl++;
                }
            }

            tileInputs.Add(new TileInput(
                file.TileLabel, file.TileX, file.TileY, file.FileName,
                adtPath is null ? null : Path.GetFileName(adtPath),
                grid, adtGrids, minimapLuminance, minimapGradient, minimapWidth, minimapHeight, wdlSteep));
        }

        return AnalyzeTiles(tileInputs, resolved, resolvedAdt, wdlPath, resolvedMinimap,
            files.Count, withMprr, withAdt, noAdt, withMinimap, withWdl);
    }

    public static MprrTerrainSignalSummary AnalyzeTiles(
        IReadOnlyList<TileInput> tiles,
        string inputDirectory = "",
        string adtDirectory = "",
        string? wdlPath = null,
        string? minimapDirectory = null,
        int filesTotal = -1,
        int filesWithMprr = -1,
        int tilesWithAdt = -1,
        int tilesNoAdt = -1,
        int tilesWithMinimap = -1,
        int tilesWithWdl = -1)
    {
        TileInput[] ordered = tiles.OrderBy(static t => t.Tile, StringComparer.Ordinal).ToArray();
        var nextTile = new Dictionary<string, TileInput>(StringComparer.Ordinal);
        for (int i = 0; i < ordered.Length; i++)
            nextTile[ordered[i].Tile] = ordered[(i + 1) % ordered.Length];

        var reports = new List<MprrTerrainSignalReport>(ordered.Length);

        var mcnrResults = new List<CorrelationResult>();
        var mcalResults = new List<CorrelationResult>();
        var minimapResults = new List<CorrelationResult>();
        var meshResults = new List<CorrelationResult>();

        int corpusDisagree = 0, corpusMprrHigher = 0, corpusWdlHigher = 0;
        int corpusMprrSteep = 0, corpusWdlSteep = 0, corpusCovered = 0;

        foreach (TileInput tile in ordered)
        {
            var cellTypes = new Dictionary<string, int>(StringComparer.Ordinal);
            int walkable = 0, steep = 0, covered = 0, liquid = 0, other = 0;
            for (int y = 0; y < GridSize; y++)
            {
                for (int x = 0; x < GridSize; x++)
                {
                    MprrTerrainCell cell = tile.Grid[x, y];
                    if (cell.TypeFlags == 0 && !cell.HasLiquid)
                        continue;
                    switch (cell.TypeFlags)
                    {
                        case 0x03: walkable++; break;
                        case 0x05: steep++; break;
                        case 0x11: covered++; break;
                        case 0x09:
                        case 0x19:
                        case 0x29: liquid++; break;
                        default: other++; break;
                    }
                }
            }
            cellTypes["walkable"] = walkable;
            cellTypes["steep"] = steep;
            cellTypes["covered"] = covered;
            cellTypes["liquid"] = liquid;
            cellTypes["other"] = other;

            CorrelationResult mcnrCorr = default!;
            CorrelationResult mcalCorr = default!;
            CorrelationResult minimapCorr = default!;
            CorrelationResult meshCorr = default!;
            SteepDisagreement? disagreement = null;

            if (tile.Adt is not null)
            {
                // MCNR normal Z steep mask.
                var mcnrFeature = new double[CellCount];
                var mcnrValid = new bool[CellCount];
                for (int cy = 0; cy < GridSize; cy++)
                {
                    for (int cx = 0; cx < GridSize; cx++)
                    {
                        var (gx, gy) = Pm4AuditProbeCommon.MprrCellToAdtGrid(cx, cy);
                        float nz = tile.Adt.NormalZ[(gy * GridSize) + gx];
                        if (float.IsNaN(nz))
                            continue;
                        int index = (cy * GridSize) + cx;
                        mcnrFeature[index] = nz < Pm4AuditProbeCommon.SteepNormalZThreshold ? 1.0 : 0.0;
                        mcnrValid[index] = true;
                    }
                }

                mcnrCorr = Correlate(tile, mcnrFeature, mcnrValid, static c => c.IsSteep ? 1.0 : 0.0,
                    nextTile, static t => t.Adt is not null, static (t, cx, cy) =>
                    {
                        var (gx, gy) = Pm4AuditProbeCommon.MprrCellToAdtGrid(cx, cy);
                        float nz = t.Adt!.NormalZ[(gy * GridSize) + gx];
                        return float.IsNaN(nz) ? (double?)null : nz < Pm4AuditProbeCommon.SteepNormalZThreshold ? 1.0 : 0.0;
                    });

                // MCAL/MCLY layer-1 alpha vs MPRR walkable.
                if (tile.Adt.McnkWithMcal > 0)
                {
                    var mcalFeature = new double[CellCount];
                    var mcalValid = new bool[CellCount];
                    for (int cy = 0; cy < GridSize; cy++)
                    {
                        for (int cx = 0; cx < GridSize; cx++)
                        {
                            var (gx, gy) = Pm4AuditProbeCommon.MprrCellToAdtGrid(cx, cy);
                            int index = (cy * GridSize) + cx;
                            mcalFeature[index] = tile.Adt.Alpha1[(gy * GridSize) + gx] / 255.0;
                            mcalValid[index] = true;
                        }
                    }

                    mcalCorr = Correlate(tile, mcalFeature, mcalValid, static c => c.TypeFlags == 0x03 ? 1.0 : 0.0,
                        nextTile, static t => t.Adt is not null && t.Adt.McnkWithMcal > 0, static (t, cx, cy) =>
                        {
                            if (t.Adt is null || t.Adt.McnkWithMcal == 0)
                                return null;
                            var (gx, gy) = Pm4AuditProbeCommon.MprrCellToAdtGrid(cx, cy);
                            return t.Adt.Alpha1[(gy * GridSize) + gx] / 255.0;
                        });
                }
                else
                {
                    mcalCorr = new CorrelationResult(null, null, null, 0);
                }

                // ADT terrain mesh steep mask from MCVT heights.
                var meshFeature = new double[CellCount];
                var meshValid = new bool[CellCount];
                for (int cy = 0; cy < GridSize; cy++)
                {
                    for (int cx = 0; cx < GridSize; cx++)
                    {
                        var (gx, gy) = Pm4AuditProbeCommon.MprrCellToAdtGrid(cx, cy);
                        if (gx <= 0 || gx >= GridSize - 1 || gy <= 0 || gy >= GridSize - 1)
                            continue;
                        float hL = tile.Adt.Height[(gy * GridSize) + gx - 1];
                        float hR = tile.Adt.Height[(gy * GridSize) + gx + 1];
                        float hU = tile.Adt.Height[((gy - 1) * GridSize) + gx];
                        float hD = tile.Adt.Height[((gy + 1) * GridSize) + gx];
                        if (float.IsNaN(hL) || float.IsNaN(hR) || float.IsNaN(hU) || float.IsNaN(hD))
                            continue;
                        float dx = (hR - hL) / (2f * CellSize);
                        float dy = (hD - hU) / (2f * CellSize);
                        float nz = 1f / MathF.Sqrt(1f + dx * dx + dy * dy);
                        int index = (cy * GridSize) + cx;
                        meshFeature[index] = nz < Pm4AuditProbeCommon.SteepNormalZThreshold ? 1.0 : 0.0;
                        meshValid[index] = true;
                    }
                }

                meshCorr = Correlate(tile, meshFeature, meshValid, static c => c.IsSteep ? 1.0 : 0.0,
                    nextTile, static t => t.Adt is not null, static (t, cx, cy) =>
                    {
                        if (t.Adt is null)
                            return null;
                        var (gx, gy) = Pm4AuditProbeCommon.MprrCellToAdtGrid(cx, cy);
                        if (gx <= 0 || gx >= GridSize - 1 || gy <= 0 || gy >= GridSize - 1)
                            return null;
                        float hL = t.Adt.Height[(gy * GridSize) + gx - 1];
                        float hR = t.Adt.Height[(gy * GridSize) + gx + 1];
                        float hU = t.Adt.Height[((gy - 1) * GridSize) + gx];
                        float hD = t.Adt.Height[((gy + 1) * GridSize) + gx];
                        if (float.IsNaN(hL) || float.IsNaN(hR) || float.IsNaN(hU) || float.IsNaN(hD))
                            return null;
                        float dx = (hR - hL) / (2f * CellSize);
                        float dy = (hD - hU) / (2f * CellSize);
                        float nz = 1f / MathF.Sqrt(1f + dx * dx + dy * dy);
                        return nz < Pm4AuditProbeCommon.SteepNormalZThreshold ? 1.0 : 0.0;
                    });
            }
            else
            {
                mcnrCorr = new CorrelationResult(null, null, null, 0);
                mcalCorr = new CorrelationResult(null, null, null, 0);
                meshCorr = new CorrelationResult(null, null, null, 0);
            }

            // Minimap luminance gradient vs MPRR steep.
            if (tile.MinimapGradient is not null && tile.MinimapWidth > 0 && tile.MinimapHeight > 0)
            {
                var minimapFeature = new double[CellCount];
                var minimapValid = new bool[CellCount];
                for (int cy = 0; cy < GridSize; cy++)
                {
                    for (int cx = 0; cx < GridSize; cx++)
                    {
                        int px = Math.Min(tile.MinimapWidth - 1, cx * tile.MinimapWidth / GridSize);
                        int py = Math.Min(tile.MinimapHeight - 1, cy * tile.MinimapHeight / GridSize);
                        int index = (cy * GridSize) + cx;
                        minimapFeature[index] = tile.MinimapGradient[(py * tile.MinimapWidth) + px];
                        minimapValid[index] = true;
                    }
                }

                minimapCorr = Correlate(tile, minimapFeature, minimapValid, static c => c.IsSteep ? 1.0 : 0.0,
                    nextTile, static t => t.MinimapGradient is not null, static (t, cx, cy) =>
                    {
                        if (t.MinimapGradient is null || t.MinimapWidth <= 0 || t.MinimapHeight <= 0)
                            return null;
                        int px = Math.Min(t.MinimapWidth - 1, cx * t.MinimapWidth / GridSize);
                        int py = Math.Min(t.MinimapHeight - 1, cy * t.MinimapHeight / GridSize);
                        return t.MinimapGradient[(py * t.MinimapWidth) + px];
                    });
            }
            else
            {
                minimapCorr = new CorrelationResult(null, null, null, 0);
            }

            // MPRR vs WDL steep disagreement.
            if (tile.WdlSteep is not null)
            {
                int disagree = 0, mprrHigher = 0, wdlHigher = 0, mprrSteepCells = 0, wdlSteepCells = 0, coveredCells = 0;
                for (int cy = 0; cy < GridSize; cy++)
                {
                    for (int cx = 0; cx < GridSize; cx++)
                    {
                        MprrTerrainCell cell = tile.Grid[cx, cy];
                        if (cell.TypeFlags == 0 && !cell.HasLiquid)
                            continue;
                        coveredCells++;
                        bool mprrSteep = cell.IsSteep;
                        bool wdlSteep = tile.WdlSteep[(cy * GridSize) + cx];
                        if (mprrSteep) mprrSteepCells++;
                        if (wdlSteep) wdlSteepCells++;
                        if (mprrSteep != wdlSteep)
                        {
                            disagree++;
                            if (mprrSteep) mprrHigher++;
                            else wdlHigher++;
                        }
                    }
                }

                disagreement = new SteepDisagreement(
                    disagree, mprrHigher, wdlHigher, mprrSteepCells, wdlSteepCells, coveredCells,
                    coveredCells > 0 ? 100.0 * mprrSteepCells / coveredCells : null,
                    coveredCells > 0 ? 100.0 * wdlSteepCells / coveredCells : null,
                    coveredCells > 0 ? 100.0 * (mprrSteepCells - wdlSteepCells) / coveredCells : null);

                corpusDisagree += disagree;
                corpusMprrHigher += mprrHigher;
                corpusWdlHigher += wdlHigher;
                corpusMprrSteep += mprrSteepCells;
                corpusWdlSteep += wdlSteepCells;
                corpusCovered += coveredCells;
            }

            string disposition;
            if (tile.Adt is null)
                disposition = "no-companion-adt";
            else if (mcnrCorr.Corr.HasValue && mcnrCorr.Corr.Value > 0.1
                && (!mcnrCorr.Shuffled.HasValue || mcnrCorr.Corr.Value > mcnrCorr.Shuffled.Value + 0.05))
                disposition = "correlated";
            else
                disposition = "not-correlated";

            mcnrResults.Add(mcnrCorr);
            mcalResults.Add(mcalCorr);
            minimapResults.Add(minimapCorr);
            meshResults.Add(meshCorr);

            reports.Add(new MprrTerrainSignalReport(
                tile.Tile, tile.File, tile.AdtFile, cellTypes,
                mcalCorr, minimapCorr, mcnrCorr, meshCorr, disagreement,
                "both derive from the same ADT normals",
                disposition));
        }

        SteepDisagreement? corpusDisagreement = corpusCovered > 0
            ? new SteepDisagreement(
                corpusDisagree, corpusMprrHigher, corpusWdlHigher, corpusMprrSteep, corpusWdlSteep, corpusCovered,
                100.0 * corpusMprrSteep / corpusCovered,
                100.0 * corpusWdlSteep / corpusCovered,
                100.0 * (corpusMprrSteep - corpusWdlSteep) / corpusCovered)
            : null;

        return new MprrTerrainSignalSummary(
            inputDirectory, adtDirectory, wdlPath, minimapDirectory,
            filesTotal >= 0 ? filesTotal : tiles.Count,
            filesWithMprr >= 0 ? filesWithMprr : tiles.Count,
            tilesWithAdt >= 0 ? tilesWithAdt : tiles.Count(static t => t.Adt is not null),
            tilesNoAdt >= 0 ? tilesNoAdt : tiles.Count(static t => t.Adt is null),
            tilesWithMinimap >= 0 ? tilesWithMinimap : tiles.Count(static t => t.MinimapGradient is not null),
            tilesWithWdl >= 0 ? tilesWithWdl : tiles.Count(static t => t.WdlSteep is not null),
            SummarizeResults(mcalResults),
            SummarizeResults(minimapResults),
            SummarizeResults(mcnrResults),
            SummarizeResults(meshResults),
            corpusDisagreement,
            reports,
            [
                "Read-only MPRR terrain-signal audit; no production reader or writer is changed.",
                "MPRR steep is the leaf type 0x05 mask; the ADT steep mask is MCNR normal Z < 0.6018 (Titi 53 deg).",
                "MPRR cell (x, y) maps to the ADT 512x512 grid as (511-x, 511-y); the minimap is sampled at (x*width/512, y*height/512).",
                "Corpus correlations are the mean of per-tile correlations; the shuffled control is the mean of per-tile shuffled correlations (seed 20261206), so the control is comparable to the true arm.",
                "Every correlation carries a shuffled-label control and a wrong-tile control (next tile's ADT/minimap).",
                "Rival: both MPRR steep and the ADT normal mask may derive from the same ADT normals; a correlation is not a causal claim.",
                "The WDL-derived steep mask uses the 17x17 outer WDL heights with the same 0.6018 normal-Z threshold.",
                "The development ADTs carry no MCLY/MCAL subchunks (0 occurrences), so the MCAL/MCLY correlation is structurally unavailable on this corpus.",
            ]);
    }

    private static CorrelationResult SummarizeResults(List<CorrelationResult> results)
    {
        var corr = results.Where(static r => r.Corr.HasValue).Select(static r => r.Corr!.Value).ToList();
        var shuffled = results.Where(static r => r.Shuffled.HasValue).Select(static r => r.Shuffled!.Value).ToList();
        var wrong = results.Where(static r => r.WrongTile.HasValue).Select(static r => r.WrongTile!.Value).ToList();
        long samples = results.Sum(static r => (long)r.Samples);
        return new CorrelationResult(
            corr.Count > 0 ? corr.Average() : null,
            shuffled.Count > 0 ? shuffled.Average() : null,
            wrong.Count > 0 ? wrong.Average() : null,
            (int)Math.Min(int.MaxValue, samples));
    }

    private static CorrelationResult Correlate(
        TileInput tile,
        double[] feature,
        bool[] valid,
        Func<MprrTerrainCell, double> mprrSelector,
        Dictionary<string, TileInput> nextTile,
        Func<TileInput, bool> wrongHasFeatureSelector,
        Func<TileInput, int, int, double?> wrongFeatureAt)
    {
        var mprr = new List<double>();
        var feat = new List<double>();
        var mprrWrong = new List<double>();
        var featWrong = new List<double>();

        nextTile.TryGetValue(tile.Tile, out TileInput? wrong);
        bool wrongHasFeature = wrong is not null && wrongHasFeatureSelector(wrong);

        for (int cy = 0; cy < GridSize; cy++)
        {
            for (int cx = 0; cx < GridSize; cx++)
            {
                int index = (cy * GridSize) + cx;
                if (!valid[index])
                    continue;
                double m = mprrSelector(tile.Grid[cx, cy]);
                mprr.Add(m);
                feat.Add(feature[index]);

                if (wrongHasFeature)
                {
                    double? wf = wrongFeatureAt(wrong!, cx, cy);
                    if (wf.HasValue)
                    {
                        mprrWrong.Add(m);
                        featWrong.Add(wf.Value);
                    }
                }
            }
        }

        double[] shuffled = mprr.ToArray();
        Pm4AuditProbeCommon.Shuffle(shuffled, Pm4AuditProbeCommon.ShuffleSeed);

        double? corr = Pm4AuditProbeCommon.Pearson(mprr, feat);
        double? shuffledCorr = Pm4AuditProbeCommon.Pearson(shuffled.ToList(), feat);
        double? wrongCorr = mprrWrong.Count >= 2 ? Pm4AuditProbeCommon.Pearson(mprrWrong, featWrong) : null;
        return new CorrelationResult(corr, shuffledCorr, wrongCorr, mprr.Count);
    }

    private static (float[]? Luminance, float[]? Gradient, int Width, int Height) LoadMinimap(string path)
    {
        try
        {
            using Image<Rgba32> image = Image.Load<Rgba32>(path);
            int width = image.Width;
            int height = image.Height;
            if (width <= 0 || height <= 0)
                return (null, null, 0, 0);

            var luminance = new float[width * height];
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    Rgba32 p = image[x, y];
                    luminance[(y * width) + x] = (0.299f * p.R + 0.587f * p.G + 0.114f * p.B) / 255f;
                }
            }

            var gradient = new float[width * height];
            for (int y = 1; y < height - 1; y++)
            {
                for (int x = 1; x < width - 1; x++)
                {
                    float gx = luminance[(y * width) + x + 1] - luminance[(y * width) + x - 1];
                    float gy = luminance[((y + 1) * width) + x] - luminance[((y - 1) * width) + x];
                    gradient[(y * width) + x] = MathF.Sqrt(gx * gx + gy * gy);
                }
            }

            return (luminance, gradient, width, height);
        }
        catch (Exception ex) when (ex is IOException or InvalidImageContentException or UnknownImageFormatException)
        {
            return (null, null, 0, 0);
        }
    }

    private static void PrintCorrelation(string name, CorrelationResult result)
    {
        Console.WriteLine(Invariant(
            $"{name,-34} corr={F(result.Corr)} shuffled={F(result.Shuffled)} wrongTile={F(result.WrongTile)} samples={result.Samples}"));
    }

    private static void PrintDisagreement(SteepDisagreement? d)
    {
        if (d is null)
        {
            Console.WriteLine("  (no WDL tiles matched)");
            return;
        }

        Console.WriteLine(Invariant(
            $"  covered={d.CoveredCells} disagree={d.Count} mprrHigher={d.MprrHigher} wdlHigher={d.WdlHigher} mprrSteep={d.MprrSteepCells} ({F(d.MprrSteepPct)}%) wdlSteep={d.WdlSteepCells} ({F(d.WdlSteepPct)}%) delta={F(d.DeltaPct)}pp"));
    }

    private static string F(double? value)
        => value.HasValue ? value.Value.ToString("0.0000", CultureInfo.InvariantCulture) : "-";

    private static string Invariant(FormattableString value) => value.ToString(CultureInfo.InvariantCulture);

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: wowviewer-inspect pm4 mprr-terrain-signal --input <directory> [--adt-dir <dir>] [--wdl <file>] [--minimap-dir <dir>] [--output <json>]");
        Console.WriteLine("  Read-only Spec 324 US7: MPRR vs MCAL/MCLY, minimap, MCNR, terrain mesh and WDL steep disagreement.");
    }

    public sealed record TileInput(
        string Tile,
        int TileX,
        int TileY,
        string File,
        string? AdtFile,
        MprrTerrainGrid Grid,
        Pm4AuditProbeCommon.AdtGrids? Adt,
        float[]? MinimapLuminance,
        float[]? MinimapGradient,
        int MinimapWidth,
        int MinimapHeight,
        bool[]? WdlSteep);
}
