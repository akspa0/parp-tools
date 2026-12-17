using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using WowViewer.Core.PM4.Models;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic PM4/MPRR builders for the Spec 324 audit probe tests. These build in-memory bytes
/// only; they are not evidence of real-file semantics.
/// </summary>
internal static class Pm4AuditTestFixtures
{
    public static byte[] Chunk(string signature, byte[] payload)
    {
        byte[] result = new byte[8 + payload.Length];
        // PM4 chunk ids are byte-reversed on disk.
        for (int i = 0; i < 4; i++)
            result[i] = (byte)signature[3 - i];
        BinaryPrimitives.WriteUInt32LittleEndian(result.AsSpan(4, 4), (uint)payload.Length);
        payload.CopyTo(result, 8);
        return result;
    }

    public static byte[] Concat(params byte[][] parts)
    {
        int total = parts.Sum(static p => p.Length);
        byte[] result = new byte[total];
        int offset = 0;
        foreach (byte[] part in parts)
        {
            part.CopyTo(result, offset);
            offset += part.Length;
        }
        return result;
    }

    public static byte[] Mver(uint version = 12304)
    {
        byte[] payload = new byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(payload, version);
        return Chunk("MVER", payload);
    }

    public static byte[] Mshd(uint a = 1, uint b = 2, uint c = 3, uint zero0 = 0, uint zero1 = 0, uint zero2 = 0, uint zero3 = 0, uint zero4 = 0)
    {
        byte[] payload = new byte[32];
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(0, 4), a);
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(4, 4), b);
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(8, 4), c);
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(0x0C, 4), zero0);
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(0x10, 4), zero1);
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(0x14, 4), zero2);
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(0x18, 4), zero3);
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(0x1C, 4), zero4);
        return Chunk("MSHD", payload);
    }

    public static byte[] Mslk(ushort padding = 0, uint connectionId = 0, ushort refIndex = 0)
    {
        byte[] payload = new byte[20];
        payload[0] = 0x01;
        payload[1] = 0x00;
        BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(2, 2), padding);
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(4, 4), connectionId);
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(12, 4), 0);
        BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(16, 2), refIndex);
        BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(18, 2), 0x8000);
        return Chunk("MSLK", payload);
    }

    public static byte[] Mprl(short unk02 = -1, ushort unk06 = 0x8000, Vector3? position = null, ushort touchedMsur = 0)
    {
        byte[] payload = new byte[24];
        BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(0, 2), 0);
        BinaryPrimitives.WriteInt16LittleEndian(payload.AsSpan(2, 2), unk02);
        BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(4, 2), touchedMsur);
        BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(6, 2), unk06);
        Vector3 p = position ?? Vector3.Zero;
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(8, 4), p.X);
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(12, 4), p.Y);
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(16, 4), p.Z);
        BinaryPrimitives.WriteInt16LittleEndian(payload.AsSpan(20, 2), -1);
        BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(22, 2), 0x3FFF);
        return Chunk("MPRL", payload);
    }

    public static byte[] Msur(byte padding = 0, uint msviFirstIndex = 0, byte indexCount = 3, uint mslkFirstIndex = 0, byte mslkCount = 1, float placementZ = 0f)
    {
        byte[] payload = new byte[32];
        payload[0] = 0x03;
        payload[1] = indexCount;
        payload[2] = mslkCount;
        payload[3] = padding;
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(4, 4), 0f);
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(8, 4), 0f);
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(12, 4), 1f);
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(16, 4), 0f);
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(20, 4), msviFirstIndex);
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(24, 4), mslkFirstIndex);
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(28, 4), BitConverter.SingleToUInt32Bits(placementZ));
        return Chunk("MSUR", payload);
    }

    public static byte[] Msvi(params uint[] indices)
    {
        byte[] payload = new byte[indices.Length * 4];
        for (int i = 0; i < indices.Length; i++)
            BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(i * 4, 4), indices[i]);
        return Chunk("MSVI", payload);
    }

    public static byte[] Msvt(int count)
    {
        byte[] payload = new byte[count * 12];
        for (int i = 0; i < count; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(i * 12, 4), i);
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan((i * 12) + 4, 4), i);
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan((i * 12) + 8, 4), 0f);
        }
        return Chunk("MSVT", payload);
    }

    public static byte[] Mprr(params MprrBlock16[] blocks)
    {
        byte[] payload = new byte[blocks.Length * 16];
        for (int i = 0; i < blocks.Length; i++)
        {
            MprrBlock16 b = blocks[i];
            int o = i * 16;
            BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(o, 2), b.Pair0Low);
            BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(o + 2, 2), b.Pair0High);
            BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(o + 4, 2), b.Pair1Low);
            BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(o + 6, 2), b.Pair1High);
            BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(o + 8, 2), b.MinX);
            BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(o + 10, 2), b.MinY);
            BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(o + 12, 2), b.MaxX);
            BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(o + 14, 2), b.MaxY);
        }
        return Chunk("MPRR", payload);
    }

    public static MprrBlock16 Leaf(int index, byte type, ushort minX, ushort minY, ushort maxX, ushort maxY, short liquidQuarterYards = -1, byte mprlCount = 0, ushort mprlFirst = 0)
    {
        bool liquid = (type & 0x08) != 0;
        ushort pair1Low = liquid ? unchecked((ushort)liquidQuarterYards) : (ushort)0xFFFF;
        ushort pair1High = 0;
        MprrBlockKind kind = liquid ? MprrBlockKind.FlaggedVariant : MprrBlockKind.Leaf;
        return new MprrBlock16(
            index,
            mprlFirst,
            (ushort)((type << 8) | mprlCount),
            pair1Low,
            pair1High,
            minX, minY, maxX, maxY,
            kind);
    }

    public static string WriteFile(string directory, string name, byte[] bytes)
    {
        Directory.CreateDirectory(directory);
        string path = Path.Combine(directory, name);
        File.WriteAllBytes(path, bytes);
        return path;
    }
}
