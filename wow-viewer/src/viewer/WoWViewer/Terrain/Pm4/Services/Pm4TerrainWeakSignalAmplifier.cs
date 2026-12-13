using System;
using System.Collections.Generic;
using System.Numerics;
using WowViewer.Core.IO.PM4Terrain;

namespace WoWViewer.Terrain.Pm4;

internal enum Pm4TerrainBandAnchorMode
{
    TileMinZ = 0,
    SeaLevelZero = 1,
    LiquidMedianZ = 2,
    ManualZ = 3,
}

internal enum Pm4TerrainBandPlacement
{
    CenteredAroundAnchor = 0,
    AboveAnchorFloor = 1,
}

internal enum Pm4TerrainBandBoundaryMode
{
    ContinuousPiecewise = 0,
    IsolateBandOnly = 1,
    WholeTile = 2,
}

/// <summary>
/// Experiment settings for amplifying subtle height relief inside a narrow Z band around a
/// tile floor / ocean / liquid datum on the PM4 terrain overlay.
/// </summary>
internal sealed class Pm4TerrainWeakSignalSettings
{
    public const float PresetHalfWidth2778 = 2.778f;          // ~533.333 / 192 (5.556 yd full span)
    public const float PresetHalfWidth5333 = 5.333333f * 0.5f; // ~533.333 / 100 (5.333 yd full span)
    public const float PresetHalfWidth5400 = 2.700f;          // 5.400 yd full span

    public bool Enabled { get; set; }
    public float Gain { get; set; } = 33.334f;
    public Pm4TerrainBandAnchorMode AnchorMode { get; set; } = Pm4TerrainBandAnchorMode.TileMinZ;
    public float ManualAnchorZ { get; set; }
    public Pm4TerrainBandPlacement BandPlacement { get; set; } = Pm4TerrainBandPlacement.CenteredAroundAnchor;
    public float BandHalfWidth { get; set; } = PresetHalfWidth2778;
    public Pm4TerrainBandBoundaryMode BoundaryMode { get; set; } = Pm4TerrainBandBoundaryMode.ContinuousPiecewise;
    public bool HighlightBandFootprint { get; set; } = true;
    public bool MaskOutsideBand { get; set; }
    public bool AmplifyMprlMarkers { get; set; } = true;
}

internal readonly record struct Pm4TerrainHeightStats(
    float MinZ,
    float MaxZ,
    float MedianZ,
    float? LiquidMinZ,
    float? LiquidMaxZ,
    float? LiquidMedianZ,
    int MprlCount,
    float? MprlMinZ,
    float? MprlMaxZ,
    bool IsDonorBacked);

internal readonly record struct Pm4TerrainBandWindow(
    float AnchorZ,
    float BandMinZ,
    float BandMaxZ);

internal readonly record struct Pm4TerrainBandMetrics(
    int TotalVertices,
    int InBandVertices,
    float InBandMinZ,
    float InBandMaxZ,
    int TotalMprl,
    int InBandMprl);

/// <summary>
/// Pure math and telemetry helper shared between the PM4 terrain GPU shader, MPRL markers, UI,
/// and unit tests. Keeps vertex amplification deterministic and C0-continuous across band edges.
/// </summary>
internal static class Pm4TerrainWeakSignalAmplifier
{
    public static Pm4TerrainHeightStats ComputeHeightStats(
        ReadOnlySpan<Vector3> vertices,
        MprrTerrainGrid? grid,
        ReadOnlySpan<Vector3> mprlContacts,
        bool isDonorBacked)
    {
        var zs = new List<float>(vertices.Length);
        float minZ = float.MaxValue;
        float maxZ = float.MinValue;
        for (int i = 0; i < vertices.Length; i++)
        {
            float z = vertices[i].Z;
            if (!float.IsFinite(z))
                continue;
            zs.Add(z);
            if (z < minZ) minZ = z;
            if (z > maxZ) maxZ = z;
        }

        float medianZ = 0f;
        if (zs.Count == 0)
        {
            minZ = 0f;
            maxZ = 0f;
        }
        else
        {
            zs.Sort();
            medianZ = zs[zs.Count / 2];
        }

        float? liqMin = null;
        float? liqMax = null;
        float? liqMed = null;
        if (grid is not null)
        {
            var liq = new List<float>();
            foreach (MprrLeaf leaf in grid.Leaves)
            {
                if ((leaf.Type & 0x08) == 0 || leaf.LiquidHeightQuarterYards == -1)
                    continue;
                liq.Add(leaf.LiquidHeightQuarterYards / 4f);
            }

            if (liq.Count > 0)
            {
                liq.Sort();
                liqMin = liq[0];
                liqMax = liq[^1];
                liqMed = liq[liq.Count / 2];
            }
        }

        int mprlCount = 0;
        float? mprlMin = null;
        float? mprlMax = null;
        for (int i = 0; i < mprlContacts.Length; i++)
        {
            float z = mprlContacts[i].Z;
            if (!float.IsFinite(z))
                continue;
            mprlCount++;
            if (!mprlMin.HasValue || z < mprlMin.Value) mprlMin = z;
            if (!mprlMax.HasValue || z > mprlMax.Value) mprlMax = z;
        }

        return new Pm4TerrainHeightStats(
            MinZ: minZ,
            MaxZ: maxZ,
            MedianZ: medianZ,
            LiquidMinZ: liqMin,
            LiquidMaxZ: liqMax,
            LiquidMedianZ: liqMed,
            MprlCount: mprlCount,
            MprlMinZ: mprlMin,
            MprlMaxZ: mprlMax,
            IsDonorBacked: isDonorBacked);
    }

    public static Pm4TerrainBandWindow ResolveWindow(
        Pm4TerrainWeakSignalSettings settings,
        in Pm4TerrainHeightStats stats)
    {
        ArgumentNullException.ThrowIfNull(settings);

        float anchorZ = settings.AnchorMode switch
        {
            Pm4TerrainBandAnchorMode.SeaLevelZero => 0f,
            Pm4TerrainBandAnchorMode.LiquidMedianZ => stats.LiquidMedianZ ?? stats.MinZ,
            Pm4TerrainBandAnchorMode.ManualZ => float.IsFinite(settings.ManualAnchorZ) ? settings.ManualAnchorZ : 0f,
            _ => stats.MinZ,
        };

        float half = Math.Clamp(
            float.IsFinite(settings.BandHalfWidth) ? settings.BandHalfWidth : Pm4TerrainWeakSignalSettings.PresetHalfWidth2778,
            0.05f,
            256f);

        return settings.BandPlacement == Pm4TerrainBandPlacement.AboveAnchorFloor
            ? new Pm4TerrainBandWindow(anchorZ, anchorZ, anchorZ + half * 2f)
            : new Pm4TerrainBandWindow(anchorZ, anchorZ - half, anchorZ + half);
    }

    public static float TransformZ(
        float z,
        Pm4TerrainWeakSignalSettings settings,
        in Pm4TerrainBandWindow window)
    {
        ArgumentNullException.ThrowIfNull(settings);

        if (!settings.Enabled || MathF.Abs(settings.Gain - 1f) < 1e-4f || !float.IsFinite(z))
            return z;

        float gain = Math.Clamp(settings.Gain, 1f, 512f);

        return settings.BoundaryMode switch
        {
            Pm4TerrainBandBoundaryMode.WholeTile =>
                window.AnchorZ + (z - window.AnchorZ) * gain,

            Pm4TerrainBandBoundaryMode.IsolateBandOnly =>
                z >= window.BandMinZ && z <= window.BandMaxZ
                    ? window.AnchorZ + (z - window.AnchorZ) * gain
                    : z,

            _ => TransformContinuousPiecewise(z, gain, in window),
        };
    }

    public static Pm4TerrainBandMetrics MeasureBandCoverage(
        ReadOnlySpan<Vector3> vertices,
        ReadOnlySpan<Vector3> mprlContacts,
        in Pm4TerrainBandWindow window)
    {
        int inBandVertices = 0;
        float minIn = float.MaxValue;
        float maxIn = float.MinValue;
        for (int i = 0; i < vertices.Length; i++)
        {
            float z = vertices[i].Z;
            if (!float.IsFinite(z) || z < window.BandMinZ || z > window.BandMaxZ)
                continue;
            inBandVertices++;
            if (z < minIn) minIn = z;
            if (z > maxIn) maxIn = z;
        }

        int totalMprl = 0;
        int inBandMprl = 0;
        for (int i = 0; i < mprlContacts.Length; i++)
        {
            float z = mprlContacts[i].Z;
            if (!float.IsFinite(z))
                continue;
            totalMprl++;
            if (z >= window.BandMinZ && z <= window.BandMaxZ)
                inBandMprl++;
        }

        return new Pm4TerrainBandMetrics(
            TotalVertices: vertices.Length,
            InBandVertices: inBandVertices,
            InBandMinZ: inBandVertices > 0 ? minIn : 0f,
            InBandMaxZ: inBandVertices > 0 ? maxIn : 0f,
            TotalMprl: totalMprl,
            InBandMprl: inBandMprl);
    }

    private static float TransformContinuousPiecewise(
        float z,
        float gain,
        in Pm4TerrainBandWindow window)
    {
        if (z < window.BandMinZ)
            return window.AnchorZ + (window.BandMinZ - window.AnchorZ) * gain + (z - window.BandMinZ);
        if (z > window.BandMaxZ)
            return window.AnchorZ + (window.BandMaxZ - window.AnchorZ) * gain + (z - window.BandMaxZ);
        return window.AnchorZ + (z - window.AnchorZ) * gain;
    }
}
