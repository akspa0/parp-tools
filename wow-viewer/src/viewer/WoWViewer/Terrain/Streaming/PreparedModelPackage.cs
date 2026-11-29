using WowViewer.Core.IO.Converters;
using WowViewer.Core.IO.Mdx;
using WowViewer.Core.Runtime.M2;
using WowViewer.Core.Runtime.World;
using WoWViewer.Rendering;

namespace WoWViewer.Terrain.Streaming;

/// <summary>
/// Spec 275 Phase 3: CPU-decoded M2/MDX or WMO model payload produced off the render thread by
/// <see cref="WorldAssetDecodeWorker"/> so the render thread only allocates OpenGL buffers.
/// </summary>
internal sealed class PreparedModelPackage
{
    public required string NormalizedKey { get; init; }
    public required bool IsMdx { get; init; }
    public string ResolvedModelPath { get; init; } = string.Empty;
    public double DecodeDurationMs { get; init; }

    // M2 / MDX payload variants (at most one populated on success)
    public M2StaticRenderModel? RuntimeM2 { get; init; }
    public MdxFile? AdaptedMdx { get; init; }
    public MdxFile? DirectMdx { get; init; }
    public bool ConvertedM2Fallback { get; init; }
    public string[]? ExplicitTextures { get; init; }
    public M2RouteDecision? RouteDecision { get; init; }
    public bool MissingCompanionSkin { get; init; }

    // WMO payload
    public WmoV14ToV17Converter.WmoV14Data? WmoData { get; init; }
    public WmoMeshSummary? WmoSummary { get; init; }
    public bool UnloadableWmo { get; init; }

    public Exception? Error { get; init; }
}
