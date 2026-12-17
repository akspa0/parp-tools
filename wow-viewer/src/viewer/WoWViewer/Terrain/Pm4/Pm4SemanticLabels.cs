using System.Numerics;
using System.Text;
using WowViewer.Core.IO.PM4Terrain;

namespace WoWViewer.Terrain.Pm4;

/// <summary>
/// Authoritative PM4 human-readable semantic labels and bitfield decoders derived from
/// Titi's PM4 documentation and verified local Spec 279 / Spec 304 receipts.
/// </summary>
internal static class Pm4SemanticLabels
{
    internal static readonly byte[] KnownSurfaceClasses = [0x03, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15];

    internal static readonly byte[] KnownMprrLeafTypes = [0x03, 0x05, 0x09, 0x11, 0x19, 0x29];

    public static string DescribeSurfaceClass(byte groupKey) => groupKey switch
    {
        0x03 => "M2 Doodad Floor (key 0; 0x1C = 0)",
        0x10 => "WMO Surface (0x10)",
        0x11 => "WMO Surface + 0x01 (0x10 + 0x01)",
        0x12 => "WMO Outdoor Surface (0x10 + 0x02)",
        0x13 => "WMO Outdoor Surface + 0x01 (0x10 + 0x02 + 0x01)",
        0x14 => "WMO Floor Under Liquid (0x10 + 0x04)",
        0x15 => "WMO Floor Under Liquid + 0x01 (0x10 + 0x04 + 0x01)",
        _ => DecodeSurfaceClassFlags(groupKey),
    };

    public static string DescribeSurfaceClassShort(byte groupKey) => groupKey switch
    {
        0x03 => "M2 Doodad",
        0x10 => "WMO Surface",
        0x11 => "WMO Surface (+0x01)",
        0x12 => "WMO Outdoor",
        0x13 => "WMO Outdoor (+0x01)",
        0x14 => "WMO Under-Liquid",
        0x15 => "WMO Under-Liquid (+0x01)",
        _ => $"Class 0x{groupKey:X2}",
    };

    private static string DecodeSurfaceClassFlags(byte groupKey)
    {
        var parts = new List<string>(4);
        if ((groupKey & 0x10) != 0) parts.Add("WMO 0x10");
        if ((groupKey & 0x04) != 0) parts.Add("Under-Liquid 0x04");
        if ((groupKey & 0x02) != 0) parts.Add("Outdoor 0x02");
        if ((groupKey & 0x01) != 0) parts.Add("Working 0x01");
        byte unknown = (byte)(groupKey & ~0x17);
        if (unknown != 0) parts.Add($"Unk 0x{unknown:X2}");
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

    public static string DescribeMprrLeafType(byte mprrLeafType) => mprrLeafType switch
    {
        0x03 => "0x03 Walkable",
        0x05 => "0x05 Too Steep",
        0x09 => "0x09 Swim Liquid",
        0x11 => "0x11 Object-Covered",
        0x19 => "0x19 Liquid Under Object Floor",
        0x29 => "0x29 Liquid + Object (M2 in Water)",
        _ => $"0x{mprrLeafType:X2} Other",
    };

    public static string DescribeMprrLeafTypeByShaderClass(int shaderClass) => shaderClass switch
    {
        1 => "0x03 Walkable",
        2 => "0x05 Too Steep",
        3 => "0x09 Swim Liquid",
        4 => "0x11 Object-Covered",
        5 => "0x19 Liquid Under Object Floor",
        6 => "0x29 Liquid + Object (M2 in Water)",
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
        4 => new Vector4(0.95f, 0.70f, 0.20f, 1.0f), // 0x11 Object-Covered (amber)
        5 => new Vector4(0.15f, 0.88f, 0.92f, 1.0f), // 0x19 Liquid Under Object Floor (cyan)
        6 => new Vector4(0.75f, 0.40f, 0.95f, 1.0f), // 0x29 Liquid + Object (violet)
        _ => new Vector4(0.55f, 0.60f, 0.68f, 1.0f), // Other (slate)
    };

    public static string DescribeMslkFlags(byte flags)
    {
        if (flags == 0)
            return "none";

        var sb = new StringBuilder();
        if ((flags & 0x01) != 0) Append(sb, "0x01 Fully Shared Edge");
        if ((flags & 0x02) != 0) Append(sb, "0x02 Partly Shared (Portal Quad)");
        if ((flags & 0x04) != 0) Append(sb, "0x04 Non-Collinear (Gap)");
        if ((flags & 0x08) != 0) Append(sb, "0x08 Target Higher (>0.5 yd)");
        if ((flags & 0x10) != 0) Append(sb, "0x10 WMO-Only (Open)");
        byte extra = (byte)(flags & ~0x1F);
        if (extra != 0) Append(sb, $"0x{extra:X2}");
        return sb.ToString();

        static void Append(StringBuilder builder, string label)
        {
            if (builder.Length > 0)
                builder.Append(" | ");
            builder.Append(label);
        }
    }
}
