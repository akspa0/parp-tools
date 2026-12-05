using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Core.IO.PM4Investigation;

/// <summary>
/// Captures one isolated source/topology pass for a tile. Reads only through existing frozen
/// readers and never mutates inputs (Spec 305 FR-001, SC-001).
/// </summary>
public sealed class PassCaptureService
{
    private readonly SourceResolver _resolver;

    public PassCaptureService(SourceResolver resolver)
    {
        _resolver = resolver ?? throw new ArgumentNullException(nameof(resolver));
    }

    public TileWitness Capture(string tileLabel, string cameraState, string layerState)
    {
        if (!TileCoordinateMap.TryParse(tileLabel, out int fileX, out int fileY, out int viewerX, out int viewerY))
            throw new ArgumentException($"Invalid tile label '{tileLabel}'.", nameof(tileLabel));

        IReadOnlyList<SourceAsset> sources = _resolver.ResolveTile(tileLabel);
        bool hasPm4 = IsPresent(sources, SourceRole.Pm4Classification);
        bool hasAdt = IsPresent(sources, SourceRole.NativeAdtHeight);
        MeshTopology topology = TopologyIdentifier.Identify(hasPm4, hasAdt);

        int classificationCoverage = 0;
        if (hasPm4)
        {
            string pm4Path = SourceResolver.Pm4Path(
                _resolver.RootDirectory, _resolver.MapName, tileLabel);
            var grid = MprrTerrainGrid.Build(Pm4MprrAnalyzer.ParseFile(pm4Path));
            classificationCoverage = grid.CoveredCellCount;
        }

        int mcnkCount = 0;
        if (hasAdt)
        {
            string adtPath = SourceResolver.AdtPath(
                _resolver.RootDirectory, _resolver.MapName, tileLabel);
            var adt = LkAdtReader.Read(File.ReadAllBytes(adtPath), null, null, viewerX, viewerY);
            mcnkCount = adt.Chunks.Count;
        }

        (int nativeSamples, int fallbackSamples) = SampleDensityReporter.Counts(topology, mcnkCount);
        IReadOnlyList<string> missing = SampleDensityReporter.MissingHeights(sources);
        string holeDigest = sources.FirstOrDefault(s => s.Role == SourceRole.NativeAdtHeight)?.Sha256 ?? string.Empty;

        return new TileWitness(
            tileLabel, viewerX, viewerY, cameraState, layerState, sources, topology,
            TopologyIdentifier.TriangleCount(topology), classificationCoverage,
            nativeSamples, fallbackSamples, missing, holeDigest);
    }

    private static bool IsPresent(IReadOnlyList<SourceAsset> sources, SourceRole role)
        => sources.Any(s => s.Role == role && s.Availability == SourceAvailability.Present);
}
