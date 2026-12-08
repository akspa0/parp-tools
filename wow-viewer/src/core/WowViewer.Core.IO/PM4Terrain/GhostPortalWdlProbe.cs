using System.Numerics;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.PM4Terrain;

public sealed record GhostPortalWdlTile(
    int TileX,
    int TileY,
    int PortalSamples,
    double PortalMinZ,
    double PortalMaxZ,
    double PortalMeanZ,
    double WdlMinZ,
    double WdlMaxZ,
    double WdlMeanZ,
    double MeanAbsDelta,
    double Correlation,
    double MinDelta);

public sealed record GhostPortalWdlReport(
    int ReferencedAbsentTiles,
    int TilesWithGeometry,
    int TilesWithoutGeometry,
    int TilesWithin5Yd,
    int TilesCorrelated,
    int TilesMinWithin5Yd,
    IReadOnlyList<GhostPortalWdlTile> Tiles);

/// <summary>
/// Compares the ghost-tile portal ground samples (recovered from neighbouring PM4 cross-tile
/// links) against the WDL heights for the same tiles.
///
/// The question: the portal points are the only real 3D data we hold for an absent tile. Are they
/// enough to anchor that tile's Z, and do they agree with the WDL? If they agree, the WDL is a
/// usable base for the tile; if they disagree, the portal points are the better anchor.
/// </summary>
public static class GhostPortalWdlProbe
{
    private const float TileSize = 533.33333f;
    private const float MapOrigin = 17066.666f;
    private const int DenseSize = 257;

    public static GhostPortalWdlReport Run(string pm4Directory, string wdlPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pm4Directory);
        ArgumentException.ThrowIfNullOrWhiteSpace(wdlPath);

        var present = new HashSet<(int, int)>();
        foreach (string path in Directory.EnumerateFiles(pm4Directory, "*.pm4"))
        {
            if (TryParseTile(Path.GetFileNameWithoutExtension(path), out int x, out int y))
                present.Add((x, y));
        }

        var (samples, referenced) = MuseumPm4MapMerger.CollectGhostSamples(
            pm4Directory, present, new List<string>());
        WdlSummary wdl = WdlSummaryReader.Read(wdlPath);

        var tiles = new List<GhostPortalWdlTile>();
        foreach (var ((tileX, tileY), list) in samples.OrderBy(static kv => kv.Key))
        {
            if (list.Count == 0) continue;
            if (!wdl.TryGetTile(tileX, tileY, out WdlTileSummary? wdlTile) || wdlTile is null)
                continue;

            HybridTerrainHeightResolver field = HybridTerrainHeightResolver.FromFallback(
                wdlTile, Array.Empty<Vector3>(), tileX, tileY);

            var portalZ = new List<double>();
            var wdlZ = new List<double>();
            foreach ((float px, float py, float pz) in list)
            {
                int dy = (int)MathF.Round(((MapOrigin - (tileY * TileSize)) - px) * 256f / TileSize);
                int dx = (int)MathF.Round(((MapOrigin - (tileX * TileSize)) - py) * 256f / TileSize);
                if (dx < 0 || dx >= DenseSize || dy < 0 || dy >= DenseSize) continue;
                portalZ.Add(pz);
                wdlZ.Add(field.SampleDense(dx, dy));
            }
            if (portalZ.Count == 0) continue;

            double meanAbs = 0;
            for (int i = 0; i < portalZ.Count; i++)
                meanAbs += Math.Abs(portalZ[i] - wdlZ[i]);
            meanAbs /= portalZ.Count;

            double portalMin = portalZ.Min();
            double wdlMin = wdlZ.Min();
            tiles.Add(new GhostPortalWdlTile(
                tileX, tileY, portalZ.Count,
                portalMin, portalZ.Max(), portalZ.Average(),
                wdlMin, wdlZ.Max(), wdlZ.Average(),
                meanAbs, Correlation(portalZ, wdlZ), Math.Abs(portalMin - wdlMin)));
        }

        int within5 = tiles.Count(static t => t.MeanAbsDelta <= 5.0);
        int correlated = tiles.Count(static t => t.Correlation >= 0.5);
        int minWithin5 = tiles.Count(static t => t.MinDelta <= 5.0);
        return new GhostPortalWdlReport(
            referenced.Count,
            samples.Count,
            referenced.Count - samples.Count,
            within5,
            correlated,
            minWithin5,
            tiles);
    }

    private static double Correlation(List<double> a, List<double> b)
    {
        if (a.Count < 2) return 0;
        double ma = a.Average(), mb = b.Average();
        double cov = 0, va = 0, vb = 0;
        for (int i = 0; i < a.Count; i++)
        {
            double da = a[i] - ma, db = b[i] - mb;
            cov += da * db;
            va += da * da;
            vb += db * db;
        }
        if (va <= 0 || vb <= 0) return 0;
        return cov / Math.Sqrt(va * vb);
    }

    private static bool TryParseTile(string stem, out int x, out int y)
    {
        x = y = 0;
        int last = stem.LastIndexOf('_');
        if (last <= 0) return false;
        int prev = stem.LastIndexOf('_', last - 1);
        if (prev < 0) return false;
        return int.TryParse(stem.AsSpan(prev + 1, last - prev - 1), out x)
            && int.TryParse(stem.AsSpan(last + 1), out y);
    }
}
