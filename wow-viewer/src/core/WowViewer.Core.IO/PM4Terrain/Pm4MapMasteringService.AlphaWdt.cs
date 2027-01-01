using System.Diagnostics;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Mastering;

namespace WowViewer.Core.IO.PM4Terrain;

public static partial class Pm4MapMasteringService
{
    /// <summary>
    /// Masters tiles directly from a monolithic Alpha 0.5.3 WDT using
    /// <see cref="AlphaWdtReader.TryReadTile(byte[], int, int, string, out AlphaTileData?)"/> and
    /// <see cref="AlphaToLkConverter.ConvertTile"/>, writing zero-padded
    /// <c>{mapName}_{x:D2}_{y:D2}.pm4</c> tiles into <paramref name="outputDirectory"/>.
    /// </summary>
    public static Pm4MapMasteringReport MasterMapFromAlphaWdt(
        byte[] wdtBytes,
        string mapName,
        string outputDirectory,
        Pm4MasteringOptions options,
        IReadOnlyCollection<(int X, int Y)>? tileFilter = null,
        bool writeProvenanceJson = false,
        bool skipExisting = false,
        int maxDegreeOfParallelism = 1,
        Action<Pm4TileMasteringProgress>? onTileProgress = null)
        => MasterMapFromAlphaWdtCore(
            wdtBytes, mapName, outputDirectory, options, tileFilter, writeProvenanceJson,
            skipExisting, maxDegreeOfParallelism, onTileProgress, archiveCatalog: null);

    /// <summary>
    /// Alpha WDT mastering with an optional <see cref="IArchiveCatalog"/> for resolving placed
    /// <c>MODF</c> WMO and <c>MDDF</c> M2/MDX collision geometry.
    /// </summary>
    public static Pm4MapMasteringReport MasterMapFromAlphaWdt(
        byte[] wdtBytes,
        string mapName,
        string outputDirectory,
        Pm4MasteringOptions options,
        IReadOnlyCollection<(int X, int Y)>? tileFilter,
        bool writeProvenanceJson,
        bool skipExisting,
        int maxDegreeOfParallelism,
        Action<Pm4TileMasteringProgress>? onTileProgress,
        IArchiveCatalog? archiveCatalog)
        => MasterMapFromAlphaWdtCore(
            wdtBytes, mapName, outputDirectory, options, tileFilter, writeProvenanceJson,
            skipExisting, maxDegreeOfParallelism, onTileProgress, archiveCatalog);

    private static Pm4MapMasteringReport MasterMapFromAlphaWdtCore(
        byte[] wdtBytes,
        string mapName,
        string outputDirectory,
        Pm4MasteringOptions options,
        IReadOnlyCollection<(int X, int Y)>? tileFilter,
        bool writeProvenanceJson,
        bool skipExisting,
        int maxDegreeOfParallelism,
        Action<Pm4TileMasteringProgress>? onTileProgress,
        IArchiveCatalog? archiveCatalog)
    {
        ArgumentNullException.ThrowIfNull(wdtBytes);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);
        ArgumentNullException.ThrowIfNull(options);

        Directory.CreateDirectory(outputDirectory);
        string? pd4OutputDir = options.GeneratePd4 ? Path.Combine(outputDirectory, "pd4") : null;

        List<string> warnings = [];
        AssetCache cache = new(options.AssetCacheBudgetBytes);
        HashSet<string> writtenPd4Stems = new(StringComparer.OrdinalIgnoreCase);
        object syncLock = new();
        int skipped = 0;
        int pd4Written = 0;

        string wdtVirtual = $"World\\Maps\\{mapName}\\{mapName}.wdt";
        List<(int X, int Y)> candidateList = tileFilter is not null
            ? tileFilter.OrderBy(static c => c.Y).ThenBy(static c => c.X).ToList()
            : AlphaWdtReader.ReadExistingTiles(wdtBytes).OrderBy(static t => t.Y).ThenBy(static t => t.X).ToList();

        Pm4TileMasteringResult?[] slotResults = new Pm4TileMasteringResult?[candidateList.Count];
        int totalCount = candidateList.Count;
        int completedCount = 0;
        int dop = Math.Max(1, maxDegreeOfParallelism);

        void ProcessCandidate(int index)
        {
            (int tileX, int tileY) = candidateList[index];
            Stopwatch sw = Stopwatch.StartNew();

            if ((uint)tileX >= 64u || (uint)tileY >= 64u)
            {
                if (dop > 1)
                {
                    lock (syncLock)
                        warnings.Add($"Skipped out-of-range tile coordinate ({tileX}, {tileY}).");
                }
                else
                {
                    warnings.Add($"Skipped out-of-range tile coordinate ({tileX}, {tileY}).");
                }
                Interlocked.Increment(ref skipped);
                int done = Interlocked.Increment(ref completedCount);
                onTileProgress?.Invoke(new Pm4TileMasteringProgress(
                    mapName, tileX, tileY, done, totalCount, Skipped: true, 0, 0, 0, sw.ElapsedMilliseconds));
                return;
            }

            string outputPm4Path = Path.Combine(outputDirectory, $"{mapName}_{tileX:D2}_{tileY:D2}.pm4");
            if (skipExisting && HasExistingOutput(outputPm4Path, writeProvenanceJson))
            {
                sw.Stop();
                Interlocked.Increment(ref skipped);
                int done = Interlocked.Increment(ref completedCount);
                onTileProgress?.Invoke(new Pm4TileMasteringProgress(
                    mapName, tileX, tileY, done, totalCount, Skipped: true, 0, 0, 0, sw.ElapsedMilliseconds));
                return;
            }

            if (!AlphaWdtReader.TryReadTile(wdtBytes, tileX, tileY, wdtVirtual, out AlphaTileData? alphaTile)
                || alphaTile is null)
            {
                string missing = $"Alpha WDT tile not found: '{wdtVirtual}#alpha-tile({tileX},{tileY})'.";
                if (dop > 1)
                {
                    lock (syncLock)
                        warnings.Add(missing);
                }
                else
                {
                    warnings.Add(missing);
                }
                Interlocked.Increment(ref skipped);
                int done = Interlocked.Increment(ref completedCount);
                onTileProgress?.Invoke(new Pm4TileMasteringProgress(
                    mapName, tileX, tileY, done, totalCount, Skipped: true, 0, 0, 0, sw.ElapsedMilliseconds));
                return;
            }

            try
            {
                LkAdtData adt = AlphaToLkConverter.ConvertTile(alphaTile, tileX, tileY);
                List<string> localWarnings = dop > 1 ? [] : warnings;
                Pm4TerrainTileInput terrain = BuildTerrainTileInput(adt, rootAdtBytes: [], tileX, tileY, localWarnings);
                if (dop > 1 && localWarnings.Count > 0)
                {
                    lock (syncLock)
                        warnings.AddRange(localWarnings);
                }

                (List<Pm4WmoPlacementInput> wmos, List<Pm4M2PlacementInput> m2s) = BuildPlacementsFromLkAdt(
                    adt,
                    archiveCatalog,
                    options.IncludeM2Hulls,
                    cache,
                    warnings,
                    dop > 1 ? syncLock : null);

                Pm4TileMasteringResult tileResult = MasterTileCore(
                    terrain,
                    wmos,
                    m2s,
                    destructibles: [],
                    options,
                    outputPm4Path,
                    pd4OutputDir,
                    writtenPd4Stems,
                    writeProvenanceJson,
                    dop > 1 ? syncLock : null,
                    cache: cache,
                    clearProvenanceAfterWrite: true);

                slotResults[index] = tileResult;
                if (tileResult.WrittenPd4Paths.Count > 0)
                    Interlocked.Add(ref pd4Written, tileResult.WrittenPd4Paths.Count);

                sw.Stop();
                int done = Interlocked.Increment(ref completedCount);
                onTileProgress?.Invoke(new Pm4TileMasteringProgress(
                    mapName, tileX, tileY, done, totalCount, Skipped: false,
                    tileResult.MprrNodeCount, tileResult.WmoCount, tileResult.M2Count, sw.ElapsedMilliseconds));
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or NotSupportedException or ArgumentException)
            {
                sw.Stop();
                string failure = $"Failed to master alpha WDT tile ({tileX}, {tileY}) from '{wdtVirtual}': {ex.Message}";
                if (dop > 1)
                {
                    lock (syncLock)
                        warnings.Add(failure);
                }
                else
                {
                    warnings.Add(failure);
                }
                Interlocked.Increment(ref skipped);
                int done = Interlocked.Increment(ref completedCount);
                onTileProgress?.Invoke(new Pm4TileMasteringProgress(
                    mapName, tileX, tileY, done, totalCount, Skipped: true, 0, 0, 0, sw.ElapsedMilliseconds));
            }
        }

        if (dop > 1 && candidateList.Count > 1)
            Parallel.For(0, candidateList.Count, new ParallelOptions { MaxDegreeOfParallelism = dop }, ProcessCandidate);
        else
        {
            for (int i = 0; i < candidateList.Count; i++)
                ProcessCandidate(i);
        }

        List<Pm4TileMasteringResult> results = new(slotResults.Length);
        for (int i = 0; i < slotResults.Length; i++)
        {
            if (slotResults[i] is { } r)
                results.Add(r);
        }

        return new Pm4MapMasteringReport(
            MapName: mapName,
            OutputDirectory: outputDirectory,
            MprrOnly: options.MprrOnly,
            TilesMastered: results.Count,
            TilesSkipped: skipped,
            Pd4Written: pd4Written,
            Tiles: results,
            Warnings: warnings);
    }
}
