using System.Numerics;

namespace WowViewer.Core.IO.Maps;

/// <summary>World placement convention for WL* project planes.</summary>
public enum WlCoordinateMode
{
/// <summary>Place at renderer coordinates <c>(v.X, v.Y, v.Z)</c> — raw WL* X/Y are already viewer-ordered.</summary>
WowWorldAligned,

    /// <summary>Legacy diagnostic mode: keep raw X/Y (and any viewer rotation/translation).</summary>
    LegacyUnswapped
}

/// <summary>Non-destructive display modes for WL* project planes against loaded terrain.</summary>
public enum WlDisplayMode
{
    /// <summary>Full unclipped 3x3 quad meshes.</summary>
    RawProjectPlanes,

    /// <summary>Flatten vertices below terrain onto the terrain surface (skirt dimming).</summary>
    SkirtDimmed,

    /// <summary>Drop fully submerged triangles and lift partially submerged vertices to terrain.</summary>
    ClippedAboveTerrain
}

/// <summary>
/// Pure geometry helpers shared by the WL* loader and its tests. Display modes never mutate the
/// underlying <c>WlFileDocument</c>; they only transform the render copy of a body's geometry.
/// </summary>
public static class WlDisplayProcessor
{
    public const float MapOrigin = 17066.666f;

    /// <summary>
    /// Maps a raw WL* vertex into renderer space for the selected coordinate mode.
    /// Raw WL* X/Y are already viewer-ordered renderer coordinates in [-MapOrigin, +MapOrigin]:
    /// tile X derives from raw X and tile Y from raw Y, matching the terrain adapter and the
    /// development_{viewerY}_{viewerX}.adt filenames. Neither subtracting MapOrigin nor swapping
    /// axes is correct — both were tried on 2026-12-05 and both misplaced every body.
    /// </summary>
    public static Vector3 ToWorld(Vector3 raw, WlCoordinateMode mode) => raw;

    /// <summary>
    /// Applies a display mode to a render copy of WL* geometry.
    /// </summary>
    /// <returns>True when any vertex or triangle was changed.</returns>
    public static bool Apply(
        IReadOnlyList<Vector3> vertices,
        IReadOnlyList<int> indices,
        WlDisplayMode mode,
        Func<float, float, float>? terrainHeight,
        out Vector3[] outputVertices,
        out int[] outputIndices)
    {
        ArgumentNullException.ThrowIfNull(vertices);
        ArgumentNullException.ThrowIfNull(indices);

        outputVertices = vertices.ToArray();
        outputIndices = indices.ToArray();
        if (mode == WlDisplayMode.RawProjectPlanes || terrainHeight is null || outputVertices.Length == 0)
            return false;

        bool changed = false;
        for (int i = 0; i < outputVertices.Length; i++)
        {
            Vector3 vertex = outputVertices[i];
            float ground = terrainHeight(vertex.X, vertex.Y);
            if (!float.IsFinite(ground) || vertex.Z >= ground)
                continue;

            outputVertices[i] = new Vector3(vertex.X, vertex.Y, ground);
            changed = true;
        }

        if (mode != WlDisplayMode.ClippedAboveTerrain || outputIndices.Length == 0)
            return changed;

        var kept = new List<int>(outputIndices.Length);
        for (int i = 0; i + 2 < outputIndices.Length; i += 3)
        {
            int a = outputIndices[i], b = outputIndices[i + 1], c = outputIndices[i + 2];
            if ((uint)a >= (uint)outputVertices.Length
                || (uint)b >= (uint)outputVertices.Length
                || (uint)c >= (uint)outputVertices.Length)
            {
                continue;
            }

            // A triangle whose three original vertices were all below terrain is fully submerged;
            // the lifted vertices would form a flat sheet on the terrain, so drop it entirely.
            bool submergedA = IsBelowOriginal(vertices[a], terrainHeight);
            bool submergedB = IsBelowOriginal(vertices[b], terrainHeight);
            bool submergedC = IsBelowOriginal(vertices[c], terrainHeight);
            if (submergedA && submergedB && submergedC)
            {
                changed = true;
                continue;
            }

            kept.Add(a);
            kept.Add(b);
            kept.Add(c);
        }

        if (kept.Count != outputIndices.Length)
        {
            outputIndices = kept.ToArray();
            changed = true;
        }

        return changed;
    }

    private static bool IsBelowOriginal(Vector3 vertex, Func<float, float, float> terrainHeight)
    {
        float ground = terrainHeight(vertex.X, vertex.Y);
        return float.IsFinite(ground) && vertex.Z < ground;
    }
}
