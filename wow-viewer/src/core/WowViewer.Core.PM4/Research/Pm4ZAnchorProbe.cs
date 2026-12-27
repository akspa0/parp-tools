using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>
/// One absolute-Z anchor extracted from a PM4 file, in ADT placement (world) space.
/// </summary>
public sealed record Pm4ZAnchor(
    Vector3 WorldPosition,
    string Source,
    float Z,
    string? TileKey = null,
    string? Identity = null);

/// <summary>
/// Extracts absolute-Z anchors from PM4 using Titi's 2026-12-27 walkable threshold
/// (<c>normal.Z >= cos 53 deg</c>) and coordinate frame. Pure functions over a parsed
/// <see cref="Pm4ResearchDocument"/>; the CLI owns corpus enumeration and statistics.
/// </summary>
public static class Pm4ZAnchorProbe
{
    public const byte MsurClassWmoBit = 0x10;
    public const byte MsurClassUnderLiquidBit = 0x04;
    public const byte MsurClassM2 = 0x03;
    public const int HeightGridSize = 257;

    /// <summary>
    /// Walkable MSUR surface vertices. MSVT stores placed vertices in the stored frame;
    /// <see cref="Pm4CoordinateService.Pm4LocalToAdtPlacement(Vector3)"/> preserves Z and
    /// converts X/Y to world space. Under-WMO-liquid floors (0x04) are excluded because their
    /// surface is liquid, not a walkable object floor.
    /// </summary>
    public static List<Pm4ZAnchor> ExtractWalkableSurfaceAnchors(Pm4ResearchDocument document)
    {
        ArgumentNullException.ThrowIfNull(document);
        Pm4KnownChunkSet chunks = document.KnownChunks;
        List<Pm4ZAnchor> anchors = [];
        if (chunks.Msvt.Count == 0 || chunks.Msvi.Count == 0 || chunks.Msur.Count == 0)
            return anchors;

        for (int s = 0; s < chunks.Msur.Count; s++)
        {
            Pm4MsurEntry surface = chunks.Msur[s];
            if (surface.IndexCount < 3)
                continue;
            if ((surface.GroupKey & MsurClassUnderLiquidBit) != 0)
                continue;
            if (surface.Normal.Z < Pm4TitiPlacementMath.WalkableNormalZ)
                continue;

            long first = surface.MsviFirstIndex;
            if (first < 0 || first + surface.IndexCount > chunks.Msvi.Count)
                continue;

            string source = (surface.GroupKey & MsurClassWmoBit) != 0
                ? "walkable_wmo_surface"
                : surface.GroupKey == MsurClassM2 ? "walkable_m2_surface" : "walkable_surface";

            for (int i = 0; i < surface.IndexCount; i++)
            {
                uint vertexIndex = chunks.Msvi[(int)(first + i)];
                if (vertexIndex >= (uint)chunks.Msvt.Count)
                    continue;
                Vector3 world = Pm4CoordinateService.Pm4LocalToAdtPlacement(chunks.Msvt[(int)vertexIndex]);
                if (float.IsFinite(world.Z))
                    anchors.Add(new Pm4ZAnchor(world, source, world.Z));
            }
        }

        return anchors;
    }

    /// <summary>
    /// MPRL ground-contact points: <c>MprlToAdtPlacement</c> puts height in component Y and
    /// converts horizontal components from the ADT placement frame to world space.
    /// </summary>
    public static List<Pm4ZAnchor> ExtractMprlAnchors(Pm4ResearchDocument document)
    {
        ArgumentNullException.ThrowIfNull(document);
        List<Pm4ZAnchor> anchors = new(document.KnownChunks.Mprl.Count);
        foreach (Pm4MprlEntry entry in document.KnownChunks.Mprl)
        {
            Vector3 world = Pm4CoordinateService.MprlToAdtPlacement(entry.Position);
            if (float.IsFinite(world.Z))
                anchors.Add(new Pm4ZAnchor(world, "mprl", world.Z));
        }
        return anchors;
    }

    /// <summary>
    /// Samples a 257x257 height lattice at a world-space XY position, using the exact inverse
    /// of <c>AdtTensorPackBuilder.AssembleHeightmap</c>: row (sampleY) runs along decreasing
    /// world X within tile <paramref name="tileY"/>, column (sampleX) along decreasing world Y
    /// within tile <paramref name="tileX"/>. Returns NaN when the position is outside the tile.
    /// </summary>
    public static float SampleHeight257(float[,] height257, int tileX, int tileY, Vector3 worldPosition)
    {
        ArgumentNullException.ThrowIfNull(height257);
        if (height257.GetLength(0) != HeightGridSize || height257.GetLength(1) != HeightGridSize)
            throw new ArgumentException($"Expected a {HeightGridSize}x{HeightGridSize} lattice.", nameof(height257));

        const float tileSize = Pm4CoordinateService.TileSize;
        float localFromOriginX = Pm4CoordinateService.MapOrigin - worldPosition.X - tileY * tileSize;
        float localFromOriginY = Pm4CoordinateService.MapOrigin - worldPosition.Y - tileX * tileSize;
        if (localFromOriginX < -0.5f || localFromOriginX > tileSize + 0.5f
            || localFromOriginY < -0.5f || localFromOriginY > tileSize + 0.5f)
            return float.NaN;

        float step = tileSize / (HeightGridSize - 1);
        int sampleY = Math.Clamp((int)MathF.Round(localFromOriginX / step), 0, HeightGridSize - 1);
        int sampleX = Math.Clamp((int)MathF.Round(localFromOriginY / step), 0, HeightGridSize - 1);
        return height257[sampleY, sampleX];
    }
}
