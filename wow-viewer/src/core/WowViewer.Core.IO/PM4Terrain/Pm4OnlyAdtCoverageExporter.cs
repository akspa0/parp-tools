using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>Per-tile outcome of one PM4-only coverage run.</summary>
public sealed record Pm4OnlyCoverageTile(
    string Tile,
    int TileX,
    int TileY,
    string AdtFile,
    string SourcePm4,
    int DonorChunks,
    int FallbackChunks,
    int LiquidChunks,
    bool Baked,
    int MccvInsertedChunks,
    int MccvOverwrittenChunks,
    string? Sha256,
    string? MccvSource = null); // "museum" (byte-copied) | "minimap" (baked) | null (none)

/// <summary>Summary of one PM4-only ADT coverage generation run.</summary>
public sealed record Pm4OnlyCoverageResult(
    string OutputDirectory,
    string MapName,
    int Pm4Tiles,
    int BaseCoveredTiles,
    int GeneratedTiles,
    int BakedTiles,
    int TextureOverlayTiles,
    int MuseumMccvTiles,
    int MinimapMccvTiles,
    IReadOnlyList<string> GeneratedTileIds,
    IReadOnlyList<string> BakedTileIds,
    IReadOnlyList<string> MissingMinimapTileIds,
    string? WdtPath,
    int WdtTileCount,
    string ManifestPath,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Epic 311 Slice F: generates terrain ADTs (via <see cref="Pm4AdtTerrainExporter"/>, reused — no
/// second generator) for exactly the PM4 tiles that have no base ADT in a given base folder, and
/// optionally bakes minimap MCCV onto the freshly generated ADTs in the same pass via the
/// byte-level <see cref="MccvMinimapBaker"/>. The generated ADTs are terrain-only by design: 256
/// MCNKs of PM4-derived heights, no MMDX/MWMO placements, no MDDF/MODF references.
///
/// Height source (documented, per the Slice F constraint "no MPRR-derived heights"): the WDL macro
/// lattice supplies the initial Z field; MPRL ground contacts add a bounded ±1.6/+1.5 yd residual
/// and the MPRR grid only adds a bounded local relief prior on top of that WDL initial field
/// (<see cref="HybridTerrainHeightResolver.FromFallback"/> + <c>RefineWithMprr</c>). No donor ADT
/// is used, so every generated chunk reports <c>TerrainHeightSource.WdlMprl</c>.
/// Deterministic: identical inputs produce byte-identical ADTs, manifests and WDT.
/// </summary>
public sealed class Pm4OnlyAdtCoverageExporter
{
    private readonly Pm4AdtTerrainExporter _adtExporter = new();

    public Pm4OnlyCoverageResult Export(
        string pm4Directory,
        string baseAdtDirectory,
        string outputDirectory,
        string mapName,
        string? minimapDirectory = null,
        IReadOnlyList<string>? bakeTileFilter = null,
        string? wdlPath = null,
        bool writeWdt = false,
        string? museumAdtDirectory = null,
        MccvBakeFilter? mccvFilter = null,
        bool copyMuseumMccv = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pm4Directory);
        ArgumentException.ThrowIfNullOrWhiteSpace(baseAdtDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        if (!Directory.Exists(pm4Directory))
            throw new DirectoryNotFoundException($"pm4-src: {pm4Directory}");
        if (!Directory.Exists(baseAdtDirectory))
            throw new DirectoryNotFoundException($"base: {baseAdtDirectory}");

        HashSet<(int X, int Y)> baseTiles = ScanAdtTiles(baseAdtDirectory, mapName);

        var warnings = new List<string>();
        var generated = new List<Pm4OnlyCoverageTile>();
        var generatedIds = new List<string>();
        var missingMinimap = new List<string>();
        int pm4Tiles = 0, baseCovered = 0, textureOverlayTiles = 0;

        foreach (string pm4 in Directory.EnumerateFiles(pm4Directory, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(Path.GetFileName, StringComparer.Ordinal))
        {
            if (!Pm4CoordinateService.TryParseTileCoordinates(pm4, out int tileX, out int tileY))
            {
                warnings.Add($"{Path.GetFileName(pm4)}: unparseable tile coordinates, skipped");
                continue;
            }

            pm4Tiles++;
            if (baseTiles.Contains((tileX, tileY)))
            {
                baseCovered++;
                continue;
            }

            // No donor ADT by definition (the tile has no base ADT); heights come from the WDL
            // lattice + bounded PM4 contact refinement inside the exporter. Museum texturing is
            // overlaid at write time when a Museum ADT exists for the tile (Slice F amendment).
            string? museumOverlay = null;
            if (!string.IsNullOrWhiteSpace(museumAdtDirectory))
            {
                string candidate = Path.Combine(museumAdtDirectory, $"{mapName}_{tileX}_{tileY}.adt");
                if (File.Exists(candidate)) museumOverlay = candidate;
            }

            Pm4AdtExportResult exported = _adtExporter.Export(
                pm4, outputDirectory, mapName, tileX, tileY,
                donorAdtPath: null, wdlPath, textureOverlayAdtPath: museumOverlay);
            if (exported.TextureOverlayApplied)
                textureOverlayTiles++;

            string tileId = $"{tileX}_{tileY}";
            bool baked = false;
            int inserted = 0, overwritten = 0;
            string? sha256 = null;
            string? mccvSource = null;

            // Slice H amendment (operator 2026-12-09): prefer byte-faithful Museum MCCV over the
            // minimap bake, which the operator reported as muddy. Only tiles with a Museum ADT
            // are copied; the rest fall back to the deterministic minimap bake (no sharpen by
            // default). Never fabricate colours for a tile with neither source.
            if (copyMuseumMccv && museumOverlay is not null)
            {
                MccvBakeTileResult copy = MccvMinimapBaker.CopyMccvFromFile(
                    museumOverlay, exported.AdtPath, exported.AdtPath, warnings);
                baked = copy.Baked;
                inserted = copy.InsertedChunks;
                overwritten = copy.OverwrittenChunks;
                sha256 = copy.Sha256;
                if (baked) mccvSource = "museum";
                else warnings.Add($"{tileId}: Museum MCCV copy refused; ADT left unbaked");
            }

            if (!baked && minimapDirectory is not null)
            {
                bool selected = bakeTileFilter is null || bakeTileFilter.Contains(tileId, StringComparer.Ordinal);
                string png = Path.Combine(minimapDirectory, $"{mapName}_{tileId}.png");
                if (!File.Exists(png))
                {
                    missingMinimap.Add(tileId);
                    if (selected)
                        warnings.Add($"{tileId}: minimap PNG missing ({png}); tile generated without MCCV");
                }
                else if (selected)
                {
                    // BakeTileFile reads the whole base file before writing, so in-place baking of
                    // the freshly generated ADT is safe and byte-deterministic. mccvFilter is the
                    // opt-in Slice F amendment sharpening/contrast pass; null keeps Slice E bytes.
                    // Operator directive 2026-12-11: output MCCV must be full brightness
                    // (the viewer renders MCCV without a 2x multiply; Halved baked dark).
                    MccvBakeTileResult bake = MccvMinimapBaker.BakeTileFile(
                        exported.AdtPath, png, exported.AdtPath, MccvBrightnessMode.Full, warnings, mccvFilter);
                    baked = bake.Baked;
                    inserted = bake.InsertedChunks;
                    overwritten = bake.OverwrittenChunks;
                    sha256 = bake.Sha256;
                    if (baked) mccvSource = "minimap";
                    if (!baked)
                        warnings.Add($"{tileId}: bake refused (see baker warnings); ADT left unbaked");
                }
            }

            generated.Add(new Pm4OnlyCoverageTile(
                tileId, tileX, tileY, Path.GetFileName(exported.AdtPath), Path.GetFileName(pm4),
                exported.DonorChunks, exported.FallbackChunks, exported.LiquidChunks,
                baked, inserted, overwritten, sha256, mccvSource));
            generatedIds.Add(tileId);
        }

        int wdtTileCount = 0;
        string? wdtPath = null;
        if (writeWdt)
        {
            var union = new HashSet<(int X, int Y)>(baseTiles);
            union.UnionWith(generated.Select(static t => (t.TileX, t.TileY)));
            wdtPath = Path.Combine(outputDirectory, $"{mapName}.wdt");
            // HasMccv whenever any generated tile was baked; base ADTs keep their own payloads.
            LkWdtWriter.Write(wdtPath, union, new LkWdtWriteOptions { HasMccv = generated.Any(static t => t.Baked) });
            wdtTileCount = union.Count;
        }

        Directory.CreateDirectory(outputDirectory);
        string manifestPath = Path.Combine(outputDirectory, $"{mapName}.pm4-only-coverage.json");
        var manifest = new
        {
            spec = "311-F",
            mapName,
            pm4Directory,
            baseAdtDirectory,
            minimapDirectory,
            museumAdtDirectory,
            wdlPath,
            mccvFilter = mccvFilter is null
                ? null
                : $"sharpen={mccvFilter.SharpenAmount},contrast={mccvFilter.Contrast}",
            pm4Tiles,
            baseCoveredTiles = baseCovered,
            generatedTiles = generated.Count,
            bakedTiles = generated.Count(static t => t.Baked),
            museumMccvTiles = generated.Count(static t => t.MccvSource == "museum"),
            minimapMccvTiles = generated.Count(static t => t.MccvSource == "minimap"),
            textureOverlayTiles,
            missingMinimapTileIds = missingMinimap,
            wdt = wdtPath is null ? null : Path.GetFileName(wdtPath),
            wdtTileCount,
            heightSource = "WdlMprl (WDL lattice initial Z; MPRL bounded residual; MPRR bounded relief prior; no donor ADT, no MPRR-derived heights)",
            placements = "none (terrain-only by design)",
            tiles = generated
        };
        File.WriteAllText(manifestPath, JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true }));

        return new Pm4OnlyCoverageResult(
            outputDirectory, mapName, pm4Tiles, baseCovered, generated.Count,
            generated.Count(static t => t.Baked), textureOverlayTiles,
            generated.Count(static t => t.MccvSource == "museum"),
            generated.Count(static t => t.MccvSource == "minimap"),
            generatedIds,
            generated.Where(static t => t.Baked).Select(static t => t.Tile).ToList(),
            missingMinimap, wdtPath, wdtTileCount, manifestPath, warnings);
    }

    /// <summary>Parses <c>{map}_{x}_{y}.adt</c> file names in a directory into a tile set.</summary>
    public static HashSet<(int X, int Y)> ScanAdtTiles(string directory, string mapName)
    {
        var tiles = new HashSet<(int X, int Y)>();
        string prefix = $"{mapName}_";
        foreach (string file in Directory.EnumerateFiles(directory, $"{prefix}*.adt", SearchOption.TopDirectoryOnly))
        {
            string stem = Path.GetFileNameWithoutExtension(file);
            string rest = stem[prefix.Length..];
            string[] parts = rest.Split('_');
            if (parts.Length == 2 && int.TryParse(parts[0], out int x) && int.TryParse(parts[1], out int y))
                tiles.Add((x, y));
        }

        return tiles;
    }
}
