using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>Summary of one PM4 → LK ADT/WDT/WDL folder regeneration.</summary>
public sealed record Pm4FolderExportResult(
    string OutputDirectory,
    int TilesExported,
    int TilesPatched,
    int TilesInferred,
    string WdtPath,
    string WdlPath,
    string ManifestPath);

/// <summary>
/// Regenerates a complete LK ADT + WDT + WDL folder from PM4 terrain, including tiles the source
/// WDT does not contain. Existing companion ADTs are used to patch gaps; missing ones are inferred
/// from PM4 and labelled as such in the manifest.
/// </summary>
public sealed class Pm4TerrainFolderExporter
{
    private readonly Pm4AdtTerrainExporter _adtExporter = new();

    public Pm4FolderExportResult Export(
        string pm4Directory,
        string outputDirectory,
        string mapName,
        string? donorDirectory = null,
        string? wdlPath = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pm4Directory);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        if (!Directory.Exists(pm4Directory))
            throw new DirectoryNotFoundException(pm4Directory);

        Directory.CreateDirectory(outputDirectory);
        var tiles = new HashSet<(int X, int Y)>();
        var wdlTiles = new List<WdlHeightTile>();
        var entries = new List<object>();
        int patched = 0, inferred = 0;

        foreach (string pm4 in Directory.EnumerateFiles(pm4Directory, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(Path.GetFileName, StringComparer.Ordinal))
        {
            if (!Pm4CoordinateService.TryParseTileCoordinates(pm4, out int tileX, out int tileY))
                continue;

            string? donor = null;
            if (!string.IsNullOrWhiteSpace(donorDirectory))
            {
                string candidate = Path.Combine(donorDirectory, $"{mapName}_{tileX}_{tileY}.adt");
                if (File.Exists(candidate)) donor = candidate;
            }

            Pm4AdtExportResult adt = _adtExporter.Export(pm4, outputDirectory, mapName, tileX, tileY, donor, wdlPath);
            tiles.Add((tileX, tileY));

            bool usedDonor = adt.DonorChunks > 0;
            if (usedDonor) patched++; else inferred++;

            var resolver = HybridTerrainHeightResolver.FromDonor(adt.AdtPath, tileX, tileY);
            var outer = new short[17 * 17];
            for (int y = 0; y < 17; y++)
                for (int x = 0; x < 17; x++)
                    outer[(y * 17) + x] = (short)MathF.Round(resolver.SampleDense(x * 16, y * 16));

            var inner = new short[16 * 16];
            for (int y = 0; y < 16; y++)
                for (int x = 0; x < 16; x++)
                    inner[(y * 16) + x] = (short)MathF.Round(resolver.SampleDense((x * 16) + 8, (y * 16) + 8));

            wdlTiles.Add(new WdlHeightTile(tileX, tileY, outer, inner));
            entries.Add(new
            {
                tileX, tileY,
                sourcePm4 = Path.GetFileName(pm4),
                donorAdt = donor is null ? null : Path.GetFileName(donor),
                zSource = usedDonor ? "DonorMcvt" : "Pm4Fallback",
                adt = Path.GetFileName(adt.AdtPath),
                manifest = Path.GetFileName(adt.ManifestPath)
            });
        }

        string wdtPath = Path.Combine(outputDirectory, $"{mapName}.wdt");
        string wdlOut = Path.Combine(outputDirectory, $"{mapName}.wdl");
        string manifestPath = Path.Combine(outputDirectory, $"{mapName}.regeneration-manifest.json");

        LkWdtWriter.Write(wdtPath, tiles);
        WdlWriter.Write(wdlOut, wdlTiles);

        var manifest = new
        {
            spec = "305-A2",
            mapName,
            sourcePm4Directory = pm4Directory,
            donorDirectory,
            sourceWdl = wdlPath is null ? null : wdlPath,
            tilesExported = tiles.Count,
            tilesPatched = patched,
            tilesInferred = inferred,
            tiles = entries
        };
        File.WriteAllText(manifestPath, JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true }));

        return new Pm4FolderExportResult(outputDirectory, tiles.Count, patched, inferred, wdtPath, wdlOut, manifestPath);
    }
}
