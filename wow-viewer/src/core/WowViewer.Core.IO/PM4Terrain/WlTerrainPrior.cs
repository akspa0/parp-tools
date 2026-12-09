using System.Text.Json;
using System.Text.Json.Serialization;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// One tile that carries a <c>WLW</c>/<c>WLM</c>/<c>WLL</c> liquid body, with the body's mean plane Z
/// used as a terrain prior. <see cref="TerrainSource"/> records which precedence level won:
/// <c>development</c> (real development ADT terrain), <c>ghost</c> (rebuilt from PM4 portal links),
/// or <c>wl-prior</c> (flat prior-only plane). A tile with any real terrain signal is never
/// <see cref="PriorOnly"/>.
/// </summary>
public sealed record WlTerrainPriorTile(
    int TileX,
    int TileY,
    float PlaneZ,
    float BandLow,
    float BandHigh,
    string TerrainSource,
    bool PriorOnly,
    bool PriorWritten);

/// <summary>
/// Machine-readable WL* terrain-prior manifest written next to the clean map. The counts keep
/// prior-only tiles hard-separated from real-terrain tiles (Epic 311 invariant 3: prior != terrain).
/// </summary>
public sealed record WlTerrainPriorManifest(
    float PriorBandYd,
    int WlFiles,
    int TilesWithBody,
    int TilesWithRealTerrain,
    int TilesGhostRebuilt,
    int PriorOnlyTiles,
    int PriorOnlyWritten,
    IReadOnlyList<WlTerrainPriorTile> Tiles)
{
    /// <summary>File name written under the clean-map output directory.</summary>
    public const string FileName = "wl_terrain_prior_manifest.json";

    /// <summary>By map design, terrain sits within about +/-2.7 yd of the water plane.</summary>
    public const float BandYd = 2.7f;
}

/// <summary>Reads and writes <see cref="WlTerrainPriorManifest"/> as deterministic JSON.</summary>
public static class WlTerrainPriorManifestFile
{
    private static readonly JsonSerializerOptions Options = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
    };

    public static string Write(string outputDirectory, WlTerrainPriorManifest manifest)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);
        ArgumentNullException.ThrowIfNull(manifest);
        string path = Path.Combine(outputDirectory, WlTerrainPriorManifest.FileName);
        File.WriteAllText(path, JsonSerializer.Serialize(manifest, Options));
        return path;
    }

    public static WlTerrainPriorManifest Read(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        WlTerrainPriorManifest? manifest =
            JsonSerializer.Deserialize<WlTerrainPriorManifest>(File.ReadAllText(path), Options);
        return manifest ?? throw new InvalidDataException($"empty WL* prior manifest: {path}");
    }
}

/// <summary>One prior-only tile as verified by <see cref="WlTerrainPriorProbe"/>.</summary>
public sealed record WlTerrainPriorProbeTile(
    int TileX,
    int TileY,
    float PlaneZ,
    float BandLow,
    float BandHigh,
    string TerrainSource,
    bool PriorOnly,
    bool Flat,
    float MaxDeviationYd,
    bool InBand,
    string? Error);

/// <summary>Read-only verification report for a clean-map output root.</summary>
public sealed record WlTerrainPriorProbeReport(
    string OutputDirectory,
    string ManifestPath,
    int TilesWithBody,
    int RealTerrainTiles,
    int GhostTiles,
    int PriorOnlyTiles,
    int PriorOnlyWritten,
    int PriorOnlyVerified,
    int Overlap,
    int Failures,
    IReadOnlyList<WlTerrainPriorProbeTile> Tiles);

/// <summary>
/// Read-only probe (Spec 308 T052): reads the WL* prior manifest, then checks every prior-only tile's
/// output ADT is flat at the recorded plane Z and inside the +/-2.7 yd band. It also reports the
/// prior-only and real-terrain counts separately and asserts they never overlap.
/// </summary>
public static class WlTerrainPriorProbe
{
    private const int TileCount = 256;
    private const int McvtFloatCount = 145;
    private const float FlatToleranceYd = 1e-3f;

    public static WlTerrainPriorProbeReport Run(string outputDirectory, string? manifestPath = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);
        string path = string.IsNullOrWhiteSpace(manifestPath)
            ? Path.Combine(outputDirectory, WlTerrainPriorManifest.FileName)
            : manifestPath;
        WlTerrainPriorManifest manifest = WlTerrainPriorManifestFile.Read(path);

        var tiles = new List<WlTerrainPriorProbeTile>(manifest.Tiles.Count);
        int realTerrain = 0, ghost = 0, priorOnly = 0, priorWritten = 0, verified = 0, overlap = 0, failures = 0;

        foreach (WlTerrainPriorTile tile in manifest.Tiles)
        {
            bool isReal = string.Equals(tile.TerrainSource, "development", StringComparison.Ordinal);
            bool isGhost = string.Equals(tile.TerrainSource, "ghost", StringComparison.Ordinal);
            if (isReal) realTerrain++;
            if (isGhost) ghost++;
            if (tile.PriorOnly) priorOnly++;
            if (tile.PriorWritten) priorWritten++;

            bool flat = false, inBand = false;
            float maxDeviation = float.NaN;
            string? error = null;

            if (tile.PriorOnly)
            {
                if (isReal || isGhost)
                {
                    overlap++;
                    error = "prior-only tile also carries a real/ghost terrain source";
                }

                string adtPath = Path.Combine(
                    outputDirectory, $"development_{tile.TileX}_{tile.TileY}.adt");
                (bool adtFlat, float adtMaxDeviation, string? adtError) = CheckFlat(adtPath, tile.PlaneZ);
                flat = adtFlat;
                maxDeviation = adtMaxDeviation;
                error ??= adtError;
                inBand = !float.IsNaN(maxDeviation) && maxDeviation <= WlTerrainPriorManifest.BandYd;

                if (flat && inBand && error is null) verified++;
                else failures++;
            }

            tiles.Add(new WlTerrainPriorProbeTile(
                tile.TileX,
                tile.TileY,
                tile.PlaneZ,
                tile.BandLow,
                tile.BandHigh,
                tile.TerrainSource,
                tile.PriorOnly,
                flat,
                maxDeviation,
                inBand,
                error));
        }

        return new WlTerrainPriorProbeReport(
            outputDirectory,
            path,
            manifest.TilesWithBody,
            realTerrain,
            ghost,
            priorOnly,
            priorWritten,
            verified,
            overlap,
            failures,
            tiles);
    }

    /// <summary>
    /// Reads the output ADT's MCVT and returns the largest |absolute Z - plane Z| across all chunks.
    /// A flat prior has a deviation of 0; a real-terrain tile would not.
    /// </summary>
    private static (bool Flat, float MaxDeviationYd, string? Error) CheckFlat(string adtPath, float planeZ)
    {
        if (!File.Exists(adtPath))
            return (false, float.NaN, "output ADT missing");

        byte[] adt = File.ReadAllBytes(adtPath);
        int mcin = MuseumPm4MapMerger.FindChunkData(adt, "MCIN");
        if (mcin < 0)
            return (false, float.NaN, "no MCIN");

        float maxDeviation = 0f;
        int chunks = 0;
        for (int i = 0; i < TileCount; i++)
        {
            int mcnk = MuseumPm4MapMerger.ReadI32(adt, mcin + (i * 16));
            if (mcnk <= 0) continue;
            int ofsHeight = MuseumPm4MapMerger.ReadI32(adt, mcnk + 8 + 0x14);
            float baseHeight = MuseumPm4MapMerger.ReadF32(adt, mcnk + 8 + 0x70);
            if (ofsHeight <= 0) continue;
            int mcvt = mcnk + ofsHeight;
            if (mcvt + 8 + (McvtFloatCount * 4) > adt.Length) continue;
            for (int v = 0; v < McvtFloatCount; v++)
            {
                float absolute = baseHeight + MuseumPm4MapMerger.ReadF32(adt, mcvt + 8 + (v * 4));
                maxDeviation = Math.Max(maxDeviation, Math.Abs(absolute - planeZ));
            }
            chunks++;
        }

        if (chunks == 0)
            return (false, float.NaN, "no MCVT chunks");
        return (maxDeviation <= FlatToleranceYd, maxDeviation, null);
    }
}
