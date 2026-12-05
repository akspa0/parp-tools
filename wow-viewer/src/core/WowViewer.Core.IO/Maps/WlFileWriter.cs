using System.Numerics;
using System.Text;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Byte-accurate writer for the canonical <see cref="WlFileDocument"/> model.
/// </summary>
/// <remarks>
/// Reconstructs <c>Data[0..63]</c> from <see cref="WlBlockRecord.WeldLinks"/> and
/// <c>Data[64..79]</c> from <see cref="WlBlockRecord.TailPadding"/>, then writes the 4/5-byte
/// trailing footer. An unmodified document read by <see cref="WlFileReader"/> round-trips
/// byte-for-byte.
/// </remarks>
public static class WlFileWriter
{
    public static void Write(string path, WlFileDocument document)
    {
        using FileStream fs = File.Create(path);
        Write(fs, document);
    }

    public static void Write(Stream stream, WlFileDocument document)
    {
        using BinaryWriter bw = new(stream, Encoding.UTF8, leaveOpen: true);
        Write(bw, document);
    }

    public static void Write(BinaryWriter bw, WlFileDocument document)
    {
        ArgumentNullException.ThrowIfNull(document);

        byte[] magic = document.Magic.Length == 4 ? document.Magic : DefaultMagic(document.Format);
        bw.Write(magic);

        if (document.Format == WlFileType.WLQ)
        {
            bw.Write(document.Version);
            bw.Write(document.Unk06);
            bw.Write(document.WlqUnk08.Length == 4 ? document.WlqUnk08 : new byte[4]);
            bw.Write(document.RawLiquidType32);
            for (int i = 0; i < 9; i++)
                bw.Write(document.WlqUnk10.Length > i ? document.WlqUnk10[i] : (ushort)0);
            bw.Write((uint)document.Blocks.Count);
        }
        else
        {
            bw.Write(document.Version);
            bw.Write(document.Unk06);
            bw.Write(document.RawLiquidType);
            bw.Write(document.Padding0A);
            bw.Write((uint)document.Blocks.Count);
        }

        foreach (WlBlockRecord block in document.Blocks)
            WriteBlock(bw, block);

        bw.Write(document.Block2Count);
        if (document.Version >= 1)
            bw.Write(document.TrailingFlagByte ?? 1);

        if (document.Block2RawTail.Length > 0)
        {
            bw.Write(document.Block2RawTail);
        }
        else
        {
            foreach (byte[] entry in document.Block2Entries)
                bw.Write(entry);
        }
    }

    private static void WriteBlock(BinaryWriter bw, WlBlockRecord block)
    {
        for (int v = 0; v < 16; v++)
        {
            Vector3 vertex = block.Vertices[v];
            bw.Write(vertex.X);
            bw.Write(vertex.Y);
            bw.Write(vertex.Z);
        }

        bw.Write(block.CoordX);
        bw.Write(block.CoordY);

        ushort[] data = block.ToDataWords();
        for (int d = 0; d < data.Length; d++)
            bw.Write(data[d]);
    }

    private static byte[] DefaultMagic(WlFileType format) => format switch
    {
        WlFileType.WLQ => "2QIL"u8.ToArray(),
        _ => "*QIL"u8.ToArray()
    };
}
