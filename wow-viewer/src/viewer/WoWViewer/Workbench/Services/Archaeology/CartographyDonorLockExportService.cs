using WoWViewer.Terrain;
using WowViewer.Core.Maps;

namespace WoWViewer;

/// <summary>
/// Spec 328 T004 (FR-001/FR-002): exports locked donor placements from the saved Cartography
/// layer project as a deterministic v1 <see cref="DonorLockManifest"/>. Pure file/model logic so
/// the headless core test project can exercise the exact service the viewer button calls.
/// <para>
/// Only placements on enabled layers with <c>Locked == true && Included == true</c> are
/// exported. Layer and per-placement Z adjustments are combined with the same affine rule as
/// <c>PhaseLayerZ</c>: <c>z' = z * (layerScale * tileScale) + (layerOffset * tileScale + tileOffset)</c>.
/// </para>
/// <para>
/// <c>PhaseLayerProjectFile.Save</c> uses <c>WhenWritingDefault</c>, which omits
/// <c>Enabled = false</c> and <c>Included = false</c> so those flags reload as <c>true</c>.
/// The viewer therefore passes its live <see cref="PhaseLayerSettings"/> stack, and this service
/// uses it to reconcile the gating flags (<c>Enabled</c>, <c>Locked</c>, <c>Included</c>) while
/// taking all other fields from the saved project.
/// </para>
/// </summary>
internal sealed class CartographyDonorLockExportService
{
    /// <summary>Project-managed output root (exe-relative <c>output/</c>, matching <see cref="CartographyProjectStore"/>).</summary>
    public static string DefaultOutputDirectory { get; set; } =
        Path.Combine(AppContext.BaseDirectory, "output");

    public static string DefaultOutputPath(string mapName, string? outputDirectory = null)
        => Path.Combine(outputDirectory ?? DefaultOutputDirectory, $"{SanitizeFileName(mapName)}.donor-locks.json");

    /// <summary>Builds the v1 manifest from a saved layer project, preserving stack order.</summary>
    public static DonorLockManifest BuildManifest(
        PhaseLayerProjectFile project, IList<PhaseLayerSettings>? liveLayers = null)
    {
        ArgumentNullException.ThrowIfNull(project);

        var manifest = new DonorLockManifest
        {
            SchemaVersion = DonorLockManifest.CurrentSchemaVersion,
            MapName = project.BaseMap,
        };

        bool useLive = CanUseLiveLayers(project, liveLayers);

        for (int layerIndex = 0; layerIndex < project.Layers.Count; layerIndex++)
        {
            PhaseLayerProjectEntry layer = project.Layers[layerIndex];
            PhaseLayerSettings? liveLayer = useLive ? liveLayers![layerIndex] : null;
            if (liveLayer is not null ? !liveLayer.Enabled : !layer.Enabled)
                continue;

            foreach (PhaseTilePlacementDto placement in layer.TilePlacements)
            {
                PhaseTilePlacement? livePlacement = FindLivePlacement(liveLayer, placement);
                bool isLocked = livePlacement?.Locked ?? placement.Locked;
                bool isIncluded = livePlacement?.Included ?? placement.Included;
                if (!isLocked || !isIncluded)
                    continue;

                manifest.Locks.Add(new DonorLockEntry
                {
                    LayerIndex = layerIndex,
                    LayerName = layer.MapName,
                    DonorTileX = placement.DonorTileX,
                    DonorTileY = placement.DonorTileY,
                    TargetTileX = placement.TargetTileX,
                    TargetTileY = placement.TargetTileY,
                    Channels = (int)layer.Channels,
                    ChunkMaskHex = string.IsNullOrWhiteSpace(placement.ChunkMask) ? null : placement.ChunkMask,
                    Locked = true,
                    Included = true,
                    ZOffset = (layer.ZOffset * placement.ZScale) + placement.ZOffset,
                    ZScale = layer.ZScale * placement.ZScale,
                    RotationDegrees = layer.RotationDegrees,
                    MirrorHorizontal = layer.MirrorHorizontal,
                    MirrorVertical = layer.MirrorVertical,
                    TileOffsetX = layer.TileOffsetX,
                    TileOffsetY = layer.TileOffsetY,
                    UsePlacedTilesOnly = layer.UsePlacedTilesOnly,
                    GroupTransform = layer.GroupTransform,
                });
            }
        }

        return manifest;
    }

    /// <summary>
    /// Reads the saved layer project for <paramref name="mapName"/> through
    /// <see cref="CartographyProjectStore"/> and writes the v1 lock manifest.
    /// </summary>
    public static CartographyDonorLockExportResult Export(
        string mapName, string? projectPath = null, string? outputPath = null,
        IList<PhaseLayerSettings>? liveLayers = null)
    {
        if (string.IsNullOrWhiteSpace(mapName))
            return CartographyDonorLockExportResult.Failed("No map is loaded; cannot export locked donors.");

        string resolvedProjectPath = projectPath ?? CartographyProjectStore.ProjectPath(mapName);
        if (!File.Exists(resolvedProjectPath))
        {
            return CartographyDonorLockExportResult.Failed(
                $"No saved layer project for '{mapName}'. Save the layer project before exporting locked donors.");
        }

        PhaseLayerProjectFile project = PhaseLayerProjectFile.Load(resolvedProjectPath);
        DonorLockManifest manifest = BuildManifest(project, liveLayers);
        string resolvedOutputPath = outputPath ?? DefaultOutputPath(manifest.MapName);
        manifest.Save(resolvedOutputPath);

        string message = manifest.Locks.Count == 0
            ? $"Exported an empty lock set (0 locked donor placements): {resolvedOutputPath}"
            : $"Exported {manifest.Locks.Count} locked donor placement(s): {resolvedOutputPath}";
        return CartographyDonorLockExportResult.Ok(resolvedOutputPath, manifest.Locks.Count, message);
    }

    private static bool CanUseLiveLayers(PhaseLayerProjectFile project, IList<PhaseLayerSettings>? liveLayers)
    {
        if (liveLayers is null || liveLayers.Count != project.Layers.Count)
            return false;

        for (int i = 0; i < project.Layers.Count; i++)
        {
            if (!string.Equals(project.Layers[i].MapName, liveLayers[i].MapName, StringComparison.Ordinal))
                return false;
        }

        return true;
    }

    private static PhaseTilePlacement? FindLivePlacement(
        PhaseLayerSettings? liveLayer, PhaseTilePlacementDto savedPlacement)
    {
        if (liveLayer is null)
            return null;

        foreach (PhaseTilePlacement placement in liveLayer.TilePlacements)
        {
            if (placement.DonorTileX == savedPlacement.DonorTileX
                && placement.DonorTileY == savedPlacement.DonorTileY
                && placement.TargetTileX == savedPlacement.TargetTileX
                && placement.TargetTileY == savedPlacement.TargetTileY)
            {
                return placement;
            }
        }

        return null;
    }

    private static string SanitizeFileName(string value)
    {
        char[] invalid = Path.GetInvalidFileNameChars();
        var builder = new System.Text.StringBuilder(value.Trim().Length);
        foreach (char c in value.Trim())
            builder.Append(Array.IndexOf(invalid, c) >= 0 || char.IsControl(c) ? '_' : c);
        string sanitized = builder.ToString().Trim('.', ' ');
        return string.IsNullOrWhiteSpace(sanitized) ? "map" : sanitized;
    }
}

/// <summary>Outcome of a "Export Locked Donors" action, suitable for inline status reporting.</summary>
public sealed record CartographyDonorLockExportResult(
    bool Success, string? OutputPath, int LockCount, string StatusMessage)
{
    public static CartographyDonorLockExportResult Ok(string outputPath, int lockCount, string statusMessage)
        => new(true, outputPath, lockCount, statusMessage);

    public static CartographyDonorLockExportResult Failed(string statusMessage)
        => new(false, null, 0, statusMessage);
}
