using System.Numerics;
using System.Text;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Unified reader for WL* files (WLW, WLM, WLQ, WLL).
/// </summary>
/// <remarks>
/// Reads the canonical <see cref="WlFileDocument"/> model, including the decoded
/// <c>Data[0..63]</c> weld table (<see cref="WlWeldLink"/>), the <c>Data[64..79]</c> trailing
/// padding, and the 4/5-byte trailing footer (<c>block2Count</c> plus the version 1/2 flag byte).
/// </remarks>
public static class WlFileReader
{
    public static WlFileDocument Read(string path)
    {
        using FileStream fs = File.OpenRead(path);
        return Read(fs, path);
    }

    public static WlFileDocument Read(Stream stream, string? fileName = null)
    {
        using BinaryReader br = new(stream, Encoding.UTF8, leaveOpen: true);
        return Read(br, fileName);
    }

    public static WlFileDocument Read(BinaryReader br, string? fileName = null)
    {
        byte[] magic = br.ReadBytes(4);
        string magicStr = Encoding.ASCII.GetString(magic);

        var document = new WlFileDocument { Magic = magic };

        if (magicStr == "*QIL" || magicStr == "LIQ*")
        {
            document.Format = ResolveWlwFamily(fileName);
            document.Version = br.ReadUInt16();
            document.Unk06 = br.ReadUInt16();
            document.RawLiquidType = br.ReadUInt16();
            document.Padding0A = br.ReadUInt16();
            uint blockCount = br.ReadUInt32();
            for (uint i = 0; i < blockCount; i++)
                document.Blocks.Add(ReadBlock(br));
        }
        else if (magicStr == "2QIL")
        {
            document.Format = WlFileType.WLQ;
            document.Version = br.ReadUInt16();
            document.Unk06 = br.ReadUInt16();
            document.WlqUnk08 = br.ReadBytes(4);
            document.RawLiquidType32 = br.ReadUInt32();
            document.RawLiquidType = (ushort)document.RawLiquidType32;
            document.WlqUnk10 = new ushort[9];
            for (int i = 0; i < 9; i++)
                document.WlqUnk10[i] = br.ReadUInt16();
            uint blockCount = br.ReadUInt32();
            for (uint i = 0; i < blockCount; i++)
                document.Blocks.Add(ReadBlock(br));
        }
        else
        {
            throw new InvalidDataException($"Unknown WL* magic: {magicStr} (0x{BitConverter.ToUInt32(magic):X8})");
        }

        ReadTrailer(br, document);
        return document;
    }

    private static WlFileType ResolveWlwFamily(string? fileName)
    {
        if (fileName?.EndsWith(".wlm", StringComparison.OrdinalIgnoreCase) == true)
            return WlFileType.WLM;
        if (fileName?.EndsWith(".wll", StringComparison.OrdinalIgnoreCase) == true)
            return WlFileType.WLL;
        return WlFileType.WLW;
    }

    private static WlBlockRecord ReadBlock(BinaryReader br)
    {
        var block = new WlBlockRecord();

        for (int v = 0; v < 16; v++)
        {
            float x = br.ReadSingle();
            float y = br.ReadSingle();
            float z = br.ReadSingle();
            block.Vertices[v] = new Vector3(x, y, z);
        }

        block.CoordX = br.ReadSingle();
        block.CoordY = br.ReadSingle();

        var data = new ushort[80];
        for (int d = 0; d < 80; d++)
            data[d] = br.ReadUInt16();

        for (int slot = 0; slot < 16; slot++)
        {
            int neighbor = unchecked((int)((uint)data[slot * 4] | ((uint)data[slot * 4 + 1] << 16)));
            uint subIndex = (uint)data[slot * 4 + 2] | ((uint)data[slot * 4 + 3] << 16);
            block.WeldLinks[slot] = new WlWeldLink(neighbor, subIndex);
        }

        Array.Copy(data, 64, block.TailPadding, 0, 16);
        return block;
    }

    private static void ReadTrailer(BinaryReader br, WlFileDocument document)
    {
        Stream stream = br.BaseStream;
        long remaining = stream.Length - stream.Position;
        if (remaining <= 0)
            return;

        if (remaining < 4)
        {
            document.Block2RawTail = br.ReadBytes((int)remaining);
            return;
        }

        document.Block2Count = br.ReadUInt32();
        remaining = stream.Length - stream.Position;

        if (document.Version >= 1 && remaining >= 1)
        {
            document.TrailingFlagByte = br.ReadByte();
            remaining--;
        }

        if (remaining > 0)
            document.Block2RawTail = br.ReadBytes((int)remaining);
    }
}
