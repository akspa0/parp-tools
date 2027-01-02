using System.Numerics;
using System.Text;
using WowViewer.Core.IO.PM4Terrain;

namespace WoWViewer.Terrain.Pm4;

/// <summary>
/// Authoritative PM4 human-readable semantic labels and bitfield decoders derived from
/// Titi's PM4 documentation (2027-01-01 delta) and verified local Spec 279 / Spec 304 receipts.
/// <para>
/// <c>PATHCELL_FLAGS</c> (MPRR leaf type byte) and <c>PATHSURFACE_FLAGS</c> (MSUR class byte)
/// are distinct bit sets: MPRR 0x02/0x04 are walkable/steep and 0x10/0x20 are closed/obstructed,
/// while MSUR 0x02/0x04 are outdoor/floor-under-WMO-liquid and 0x01 tracks MOGP 0x8000.
/// </para>
/// </summary>
internal static class Pm4SemanticLabels
{
    internal static readonly byte[] KnownSurfaceClasses = [0x03, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15];

    internal static readonly byte[] KnownMprrLeafTypes = [0x03, 0x05, 0x09, 0x11, 0x19, 0x29];

    public static string DescribeSurfaceClass(byte groupKey) => groupKey switch
    {
        0x03 => "M2 Doodad Floor (key 0; 0x1C = 0)",
        0x10 => "WMO Interior Surface (0x10)",
        0x11 => "WMO Interior Surface + MOGP 0x8000 (0x10 + 0x01; counts as outdoors, inferred)",
        0x12 => "WMO Exterior Surface (0x10 + 0x02)",
        0x13 => "WMO Exterior Surface + MOGP 0x8000 (0x10 + 0x02 + 0x01; counts as outdoors, inferred)",
        0x14 => "WMO Floor Under Liquid (WMO liquid only; 0x10 + 0x04; 0x1C = liquid surface)",
        0x15 => "WMO Floor Under Liquid + MOGP 0x8000 (WMO liquid only; 0x10 + 0x04 + 0x01; counts as outdoors, inferred)",
        _ => DecodeSurfaceClassFlags(groupKey),
    };

    public static string DescribeSurfaceClassShort(byte groupKey) => groupKey switch
    {
        0x03 => "M2 Doodad",
        0x10 => "WMO Interior",
        0x11 => "WMO Interior (+0x01)",
        0x12 => "WMO Exterior",
        0x13 => "WMO Exterior (+0x01)",
        0x14 => "WMO Under-Liquid",
        0x15 => "WMO Under-Liquid (+0x01)",
        _ => $"Class 0x{groupKey:X2}",
    };

    private static string DecodeSurfaceClassFlags(byte groupKey)
    {
        var parts = new List<string>(4);
        if ((groupKey & 0x10) != 0) parts.Add("WMO 0x10");
        if ((groupKey & 0x04) != 0) parts.Add("Under-Liquid 0x04 (WMO liquid only)");
        if ((groupKey & 0x02) != 0) parts.Add("Outdoor 0x02");
        if ((groupKey & 0x01) != 0) parts.Add("MOGP 0x8000 0x01 (counts as outdoors, inferred)");
        byte unclassified = (byte)(groupKey & ~0x17);
        if (unclassified != 0) parts.Add($"Unclassified 0x{unclassified:X2}");
        return parts.Count == 0 ? "Unflagged (0x00)" : string.Join(" + ", parts);
    }

    public static int ToTerrainShaderClass(byte mprrLeafType) => mprrLeafType switch
    {
        0x03 => 1,
        0x05 => 2,
        0x09 => 3,
        0x11 => 4,
        0x19 => 5,
        0x29 => 6,
        _ => 0,
    };

    /// <summary>
    /// Describes an MPRR leaf type byte as <c>PATHCELL_FLAGS</c> bits (distinct from MSUR's
    /// <c>PATHSURFACE_FLAGS</c>): 0x01 every cell, 0x02 walkable, 0x04 steep, 0x08 deep liquid
    /// (then neither 0x02 nor 0x04), 0x10 closed, 0x20 with 0x08 alone = M2 obstacle in water
    /// where the cell stays open.
    /// </summary>
    public static string DescribeMprrLeafType(byte mprrLeafType) => mprrLeafType switch
    {
        0x03 => "0x03 Walkable (0x01 | 0x02)",
        0x05 => "0x05 Too Steep (>53 deg; 0x01 | 0x04)",
        0x09 => "0x09 Deep Liquid (>1.5 yd; 0x01 | 0x08)",
        0x11 => "0x11 Closed (0x01 | 0x10; WMO / hole / impassable / dry M2)",
        0x19 => "0x19 Deep Liquid + Closed (0x01 | 0x08 | 0x10; hole / WMO / impassable)",
        0x29 => "0x29 Deep Liquid + M2 Obstacle (0x01 | 0x08 | 0x20; cell stays open)",
        _ => $"0x{mprrLeafType:X2} Other",
    };

    public static string DescribeMprrLeafTypeByShaderClass(int shaderClass) => shaderClass switch
    {
        1 => DescribeMprrLeafType(0x03),
        2 => DescribeMprrLeafType(0x05),
        3 => DescribeMprrLeafType(0x09),
        4 => DescribeMprrLeafType(0x11),
        5 => DescribeMprrLeafType(0x19),
        6 => DescribeMprrLeafType(0x29),
        _ => "Other",
    };

    public static byte[] BuildMprrTerrainClassification(MprrTerrainGrid grid)
    {
        ArgumentNullException.ThrowIfNull(grid);

        const int edge = MprrTerrainGrid.GridSize;
        var classes = new byte[edge * edge];
        for (int y = 0; y < edge; y++)
        {
            for (int x = 0; x < edge; x++)
            {
                MprrLeaf? leaf = grid.LeafAt(x, y);
                if (leaf is not null)
                {
                    int mapped = ToTerrainShaderClass(leaf.Type);
                    classes[y * edge + x] = mapped != 0
                        ? (byte)mapped
                        : FallbackShaderClass(grid[x, y]);
                }
                else
                {
                    classes[y * edge + x] = FallbackShaderClass(grid[x, y]);
                }
            }
        }
        return classes;

        static byte FallbackShaderClass(MprrTerrainCell cell) => cell switch
        {
            { HasLiquid: true } => 3,
            { IsSteep: true } => 2,
            { IsObjectCovered: true } => 4,
            { IsWalkable: true } => 1,
            _ => 0,
        };
    }

    public static Vector4 GetMprrLeafColor(int shaderClass) => shaderClass switch
    {
        1 => new Vector4(0.25f, 0.85f, 0.40f, 1.0f), // 0x03 Walkable (green)
        2 => new Vector4(0.95f, 0.25f, 0.25f, 1.0f), // 0x05 Too Steep (red)
        3 => new Vector4(0.20f, 0.55f, 1.00f, 1.0f), // 0x09 Swim Liquid (blue)
        4 => new Vector4(0.95f, 0.70f, 0.20f, 1.0f), // 0x11 Closed (amber)
        5 => new Vector4(0.15f, 0.88f, 0.92f, 1.0f), // 0x19 Deep Liquid + Closed (cyan)
        6 => new Vector4(0.75f, 0.40f, 0.95f, 1.0f), // 0x29 Deep Liquid + M2 Obstacle, open (violet)
        _ => new Vector4(0.55f, 0.60f, 0.68f, 1.0f), // Other (slate)
    };

    /// <summary>
    /// MSLK connection-role bits: 0x01/0x02/0x04 mutually exclusive, 0x08 only with 0x02 or
    /// 0x04, 0x10 with any (all 9,458 intra-tile links with both ends in MDSF, none of the
    /// other 1,248,104).
    /// </summary>
    public static string DescribeMslkFlags(byte flags)
    {
        if (flags == 0)
            return "none";

        var sb = new StringBuilder();
        if ((flags & 0x01) != 0) Append(sb, "0x01 Full Edge (shared, no portal)");
        if ((flags & 0x02) != 0) Append(sb, "0x02 Portal Quad (partly shared, collinear)");
        if ((flags & 0x04) != 0) Append(sb, "0x04 Non-Collinear Gap (portal)");
        if ((flags & 0x08) != 0) Append(sb, "0x08 Height Step (>2/3 yd at portal; with 0x02 or 0x04)");
        if ((flags & 0x10) != 0) Append(sb, "0x10 Destructible Building (MDSF; both ends in MDSF)");
        byte extra = (byte)(flags & ~0x1F);
        if (extra != 0) Append(sb, $"0x{extra:X2} Unclassified");
        return sb.ToString();

        static void Append(StringBuilder builder, string label)
        {
            if (builder.Length > 0)
                builder.Append(" | ");
            builder.Append(label);
        }
    }
}
