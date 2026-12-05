using System.Numerics;

namespace WowViewer.Core.Maps;

/// <summary>
/// Canonical model for WL* files (WLW, WLM, WLQ, WLL).
/// These are loose "Water Level" files containing liquid heightmaps.
/// Each block is 360 bytes with a 4x4 vertex grid.
/// </summary>
/// <remarks>
/// This is the single owner of the WL* document model. The former duplicate
/// <c>WowViewer.Core.IO.Liquids.WlFile</c> type was removed; <c>WlFileReader</c> and
/// <c>WlFileWriter</c> in <c>WowViewer.Core.IO</c> read and write this document.
/// </remarks>
public sealed class WlFileDocument
{
    /// <summary>Container family (WLW, WLM, WLQ, WLL).</summary>
    public WlFileType Format { get; set; }

    /// <summary>Raw four-byte magic exactly as stored on disk.</summary>
    public byte[] Magic { get; set; } = [];

    /// <summary>Header version (0, 1, or 2 for WLW/WLM/WLL).</summary>
    public ushort Version { get; set; }

    /// <summary>Unknown header word at <c>+0x06</c> (observed as 1).</summary>
    public ushort Unk06 { get; set; }

    /// <summary>Raw liquid-type field exactly as stored on disk.</summary>
    public ushort RawLiquidType { get; set; }

    /// <summary>Header padding word at <c>+0x0A</c>.</summary>
    public ushort Padding0A { get; set; }

    /// <summary>WLQ-only 32-bit liquid-type field.</summary>
    public uint RawLiquidType32 { get; set; }

    /// <summary>WLQ-only unknown four bytes at <c>+0x08</c>.</summary>
    public byte[] WlqUnk08 { get; set; } = new byte[4];

    /// <summary>WLQ-only unknown nine words at <c>+0x10</c>.</summary>
    public ushort[] WlqUnk10 { get; set; } = new ushort[9];

    /// <summary>Decoded blocks in file order.</summary>
    public List<WlBlockRecord> Blocks { get; } = [];

    /// <summary>Trailing <c>block2Count</c> value (0 in every measured corpus file).</summary>
    public uint Block2Count { get; set; }

    /// <summary>Trailing block2 entries when <see cref="Block2Count"/> is non-zero.</summary>
    public List<byte[]> Block2Entries { get; } = [];

    /// <summary>Raw trailing bytes after the block2 count/flag, preserved for byte-exact round-trip.</summary>
    public byte[] Block2RawTail { get; set; } = [];

    /// <summary>Trailing flag byte present when <see cref="Version"/> is 1 or 2.</summary>
    public byte? TrailingFlagByte { get; set; }

    /// <summary>Number of blocks in the document.</summary>
    public uint BlockCount => (uint)Blocks.Count;

    /// <summary>Resolved liquid type for rendering and conversion.</summary>
    public WlLiquidType LiquidType => ResolveLiquidType();

    /// <summary>Resolves the canonical liquid type from the container family and raw field.</summary>
    public WlLiquidType ResolveLiquidType() => Format switch
    {
        WlFileType.WLM => WlLiquidType.Magma,
        WlFileType.WLL => WlLiquidType.Magma,
        WlFileType.WLQ => MapWlqLiquidType(RawLiquidType),
        _ => MapWlwLiquidType(RawLiquidType)
    };

    /// <summary>Maps a WLW/WLM raw liquid type to the canonical palette.</summary>
    public static WlLiquidType MapWlwLiquidType(ushort raw) => raw switch
    {
        0 => WlLiquidType.StillWater,
        1 => WlLiquidType.Ocean,
        3 => WlLiquidType.Slime,
        4 => WlLiquidType.River,
        6 => WlLiquidType.Magma,
        8 => WlLiquidType.FastWater,
        _ => WlLiquidType.StillWater
    };

    /// <summary>Maps a WLQ raw liquid type to the canonical palette.</summary>
    public static WlLiquidType MapWlqLiquidType(ushort raw) => raw switch
    {
        0 => WlLiquidType.River,
        1 => WlLiquidType.Ocean,
        2 => WlLiquidType.Magma,
        3 => WlLiquidType.Slime,
        _ => WlLiquidType.River
    };
}

public enum WlFileType
{
    WLW,  // Water Level Water
    WLM,  // Water Level Magma (always magma)
    WLQ,  // Water Level (alternate format, WMO-style types)
    WLL   // Water Level Lava (canonical terrain palette uses Magma)
}

public enum WlLiquidType
{
    StillWater = 0,
    Ocean = 1,
    River = 2,
    Magma = 3,
    Slime = 4,
    FastWater = 5
}

/// <summary>
/// One 8-byte weld record from <c>Data[0..63]</c>: <c>{ int32 neighborBlockIndex, uint32 subIndex }</c>.
/// </summary>
public readonly record struct WlWeldLink(int NeighborBlockIndex, uint SubIndex)
{
    /// <summary>True when the slot is not welded (<c>neighborBlockIndex < 0</c>).</summary>
    public bool IsUnwelded => NeighborBlockIndex < 0;

    /// <summary>The canonical unwelded slot value <c>(-1, 0)</c>.</summary>
    public static WlWeldLink Unwelded => new(-1, 0);
}

/// <summary>
/// One WL* block: 16 vertices in a 4x4 grid, internal grid coordinates, 16 weld links, and
/// 16 words of trailing padding.
/// </summary>
public sealed class WlBlockRecord
{
    /// <summary>16 vertices in 4x4 grid (z-up). Layout starts at lower-right corner.</summary>
    public Vector3[] Vertices { get; set; } = new Vector3[16];

    /// <summary>Internal grid X coordinate.</summary>
    public float CoordX { get; set; }

    /// <summary>Internal grid Y coordinate.</summary>
    public float CoordY { get; set; }

    /// <summary>
    /// Decoded <c>Data[0..63]</c> weld table: 16 records of
    /// <c>{ int32 neighborBlockIndex, uint32 subIndex }</c>.
    /// </summary>
    public WlWeldLink[] WeldLinks { get; set; } = CreateUnweldedLinks();

    /// <summary>Raw <c>Data[64..79]</c> trailing words (zero in every measured corpus block).</summary>
    public ushort[] TailPadding { get; set; } = new ushort[16];

    /// <summary>Gets heights in standard row-major order (reversed from file layout).</summary>
    public float[] GetHeights4x4()
    {
        var heights = new float[16];
        for (int i = 0; i < 16; i++)
            heights[15 - i] = Vertices[i].Z;
        return heights;
    }

    /// <summary>Gets the world position from the first vertex.</summary>
    public Vector3 WorldPosition => Vertices[0];

    /// <summary>
    /// Reconstructs the raw 80-word <c>Data</c> array from <see cref="WeldLinks"/> and
    /// <see cref="TailPadding"/>.
    /// </summary>
    public ushort[] ToDataWords()
    {
        var data = new ushort[80];
        for (int slot = 0; slot < 16; slot++)
        {
            WlWeldLink link = WeldLinks[slot];
            uint neighbor = unchecked((uint)link.NeighborBlockIndex);
            data[slot * 4] = (ushort)(neighbor & 0xFFFF);
            data[slot * 4 + 1] = (ushort)(neighbor >> 16);
            data[slot * 4 + 2] = (ushort)(link.SubIndex & 0xFFFF);
            data[slot * 4 + 3] = (ushort)(link.SubIndex >> 16);
        }

        for (int i = 0; i < 16; i++)
            data[64 + i] = TailPadding.Length > i ? TailPadding[i] : (ushort)0;

        return data;
    }

    /// <summary>Creates a weld table with every slot unwelded.</summary>
    public static WlWeldLink[] CreateUnweldedLinks()
    {
        var links = new WlWeldLink[16];
        Array.Fill(links, WlWeldLink.Unwelded);
        return links;
    }
}
