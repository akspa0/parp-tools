using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.IO.Liquids;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 311 T026 contract tests. No real MCLQ-bearing tile exists in the bounded 2-tile merged
/// corpus (both PM4 files have no grounded liquid), so the MCLQ input is a synthetic byte-level
/// fixture built with the production <see cref="MclqChunk"/> serializer and framed with the
/// production <see cref="LiquidHarvestLane.Serialize"/>. The conversion itself uses the real
/// <see cref="LiquidConverter"/>; nothing here fabricates a surface into the real output.
/// </summary>
public sealed class EraLiquidResolverTests
{
    [Fact]
    public void ParseReadsNativeMclqCandidate()
    {
        byte[] raw = BuildMclqPayload();
        byte[] framed = LiquidHarvestLane.Serialize(
            new LiquidHarvestLane.LiquidSignal("MCLQ", null, [(0, raw)], 0, 1));
        var warnings = new List<string>();

        LiquidCandidate candidate = EraLiquidResolver.Parse(framed, warnings);

        Assert.Equal(EraLiquidResolver.EraMclq, candidate.Era);
        Assert.True(candidate.HasSignal);
        Assert.Single(candidate.MclqBlobs);
        Assert.Equal(0, candidate.MclqBlobs[0].Index);
        Assert.Equal(raw, candidate.MclqBlobs[0].Bytes);
        Assert.Empty(warnings);
    }

    [Fact]
    public void NativeMh2oIsPreservedWhenTargetIsMh2o()
    {
        byte[] mh2o = BuildMh2oPayload();
        byte[] framed = LiquidHarvestLane.Serialize(
            new LiquidHarvestLane.LiquidSignal("MH2O", mh2o, [], 1, 0));
        var warnings = new List<string>();
        LiquidCandidate candidate = EraLiquidResolver.Parse(framed, warnings);

        LiquidResolution resolution = EraLiquidResolver.Resolve(candidate, EraLiquidResolver.EraMh2o, warnings);

        Assert.False(resolution.Converted);
        Assert.Equal(EraLiquidResolver.EraMh2o, resolution.NativeFormat);
        Assert.Equal(mh2o, resolution.Mh2oPayload);
        Assert.Contains("no conversion required", resolution.Reason, StringComparison.Ordinal);
    }

    [Fact]
    public void NativeMclqIsPreservedWhenTargetIsMclq()
    {
        byte[] raw = BuildMclqPayload();
        byte[] framed = LiquidHarvestLane.Serialize(
            new LiquidHarvestLane.LiquidSignal("MCLQ", null, [(0, raw)], 0, 1));
        var warnings = new List<string>();
        LiquidCandidate candidate = EraLiquidResolver.Parse(framed, warnings);

        LiquidResolution resolution = EraLiquidResolver.Resolve(candidate, EraLiquidResolver.EraMclq, warnings);

        Assert.False(resolution.Converted);
        Assert.Equal(raw, resolution.MclqBlobs[0].Bytes);
        Assert.Null(resolution.Mh2oPayload);
    }

    [Fact]
    public void MclqConvertsToMh2oOnlyWhenTargetRequiresIt()
    {
        byte[] raw = BuildMclqPayload();
        byte[] framed = LiquidHarvestLane.Serialize(
            new LiquidHarvestLane.LiquidSignal("MCLQ", null, [(0, raw)], 0, 1));
        var warnings = new List<string>();
        LiquidCandidate candidate = EraLiquidResolver.Parse(framed, warnings);

        LiquidResolution resolution = EraLiquidResolver.Resolve(candidate, EraLiquidResolver.EraMh2o, warnings);

        Assert.True(resolution.Converted);
        Assert.NotNull(resolution.Mh2oPayload);
        Assert.Empty(resolution.MclqBlobs);
        Assert.Contains("LiquidConverter.MclqToMh2o", resolution.Reason, StringComparison.Ordinal);

        Mh2oChunk parsed = Mh2oChunk.Parse(resolution.Mh2oPayload!);
        Mh2oInstance instance = Assert.Single(parsed.Instances);
        Assert.Equal(0, instance.ChunkIndex);
        Assert.Equal(3, instance.LiquidTypeId); // river
        Assert.Equal(0, instance.XOffset);
        Assert.Equal(8, instance.Width);
        Assert.Equal(8, instance.Height);
        Assert.Equal(81, instance.HeightMap!.Length);
    }

    [Fact]
    public void EmptyCandidateWritesNothing()
    {
        byte[] framed = LiquidHarvestLane.Serialize(LiquidHarvestLane.LiquidSignal.Empty);
        var warnings = new List<string>();
        LiquidCandidate candidate = EraLiquidResolver.Parse(framed, warnings);

        LiquidResolution resolution = EraLiquidResolver.Resolve(candidate, EraLiquidResolver.EraMh2o, warnings);

        Assert.False(candidate.HasSignal);
        Assert.Null(resolution.Mh2oPayload);
        Assert.Empty(resolution.MclqBlobs);
        Assert.False(resolution.Converted);
    }

    [Fact]
    public void DetectTargetFormatHonoursNativeLiquidAndDefaultsToMh2o()
    {
        byte[] mh2oAdt = BuildAdt(includeMh2o: true, includeMclq: false);
        byte[] mclqAdt = BuildAdt(includeMh2o: false, includeMclq: true);
        byte[] bareAdt = BuildAdt(includeMh2o: false, includeMclq: false);

        Assert.Equal(EraLiquidResolver.EraMh2o, EraLiquidResolver.DetectTargetFormat(mh2oAdt));
        Assert.Equal(EraLiquidResolver.EraMclq, EraLiquidResolver.DetectTargetFormat(mclqAdt));
        Assert.Equal(EraLiquidResolver.EraMh2o, EraLiquidResolver.DetectTargetFormat(bareAdt));
    }

    [Fact]
    public void ApplyToAdtAppendsMh2oAndPointsMhdrAtIt()
    {
        byte[] adt = BuildAdt(includeMh2o: false, includeMclq: false);
        byte[] raw = BuildMclqPayload();
        byte[] framed = LiquidHarvestLane.Serialize(
            new LiquidHarvestLane.LiquidSignal("MCLQ", null, [(0, raw)], 0, 1));
        var warnings = new List<string>();
        LiquidResolution resolution = EraLiquidResolver.Resolve(
            EraLiquidResolver.Parse(framed, warnings), EraLiquidResolver.EraMh2o, warnings);

        byte[] patched = EraLiquidResolver.ApplyToAdt(adt, resolution, warnings);

        int mhdr = FindChunk(patched, "MHDR");
        int mh2o = FindChunk(patched, "MH2O");
        Assert.True(mhdr > 0);
        Assert.True(mh2o > 0, $"warnings=[{string.Join(" | ", warnings)}] patchedLen={patched.Length} payloadLen={resolution.Mh2oPayload?.Length}");
        // MHDR.ofsMH2O is relative to the MHDR data start and points at the MH2O chunk header,
        // matching MuseumPm4MapMerger.AppendMh2o (the test's FindChunk returns the data offset).
        Assert.Equal(mh2o - 8 - mhdr, BinaryPrimitives.ReadInt32LittleEndian(patched.AsSpan(mhdr + 40, 4)));
        Assert.Equal(resolution.Mh2oPayload!.Length,
            BinaryPrimitives.ReadInt32LittleEndian(patched.AsSpan(mh2o - 4, 4)));
        Assert.Equal(adt.Length + 8 + resolution.Mh2oPayload.Length, patched.Length);
    }

    // ---------------------------------------------------------------- fixtures

    private static byte[] BuildMclqPayload()
    {
        var mclq = new MclqChunk { MinHeight = 10f, MaxHeight = 20f, FlowCount = 0 };
        for (int i = 0; i < MclqChunk.VertexCount; i++)
            mclq.Vertices[i] = new MclqVertex { Height = 10f + (i * 0.1f), Depth = (byte)(i % 256) };
        for (int i = 0; i < MclqChunk.TileCount; i++)
            mclq.Tiles[i] = MclqTile.Create(MclqLiquidType.River);
        return mclq.ToBytes(MclqLiquidType.River);
    }

    private static byte[] BuildMh2oPayload()
    {
        byte[] payload = new byte[(256 * 12) + 24];
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(0, 4), 256 * 12);
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(4, 4), 1);
        int instance = 256 * 12;
        BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(instance, 2), 3); // river
        BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(instance + 2, 2), 0); // HeightDepth
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(instance + 4, 4), 10f);
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(instance + 8, 4), 20f);
        payload[instance + 12] = 0;
        payload[instance + 13] = 0;
        payload[instance + 14] = 8;
        payload[instance + 15] = 8;
        return payload;
    }

    private static byte[] BuildAdt(bool includeMh2o, bool includeMclq)
    {
        using var stream = new MemoryStream();
        WriteChunk(stream, "MVER", [17, 0, 0, 0]);
        WriteChunk(stream, "MHDR", new byte[64]);
        var mcnk = new MemoryStream();
        byte[] header = new byte[0x80];
        if (includeMclq)
        {
            byte[] mclq = BuildMclqPayload();
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x60), 0x80 + 8);
            BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(0x64), mclq.Length);
            mcnk.Write(header);
            WriteChunk(mcnk, "MCLQ", mclq);
        }
        else
        {
            mcnk.Write(header);
            WriteChunk(mcnk, "MCVT", new byte[145 * 4]);
        }
        WriteChunk(stream, "MCNK", mcnk.ToArray());
        if (includeMh2o)
            WriteChunk(stream, "MH2O", BuildMh2oPayload());
        return stream.ToArray();
    }

    private static int FindChunk(byte[] data, string tag)
    {
        int position = 0;
        while (position + 8 <= data.Length)
        {
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > data.Length)
                return -1;
            string found = Encoding.ASCII.GetString(data, position, 4);
            if (found == tag || found == new string(tag.ToCharArray().Reverse().ToArray()))
                return position + 8;
            position += 8 + size;
        }
        return -1;
    }

    private static void WriteChunk(Stream stream, string tag, byte[] payload)
    {
        stream.Write(Encoding.ASCII.GetBytes(new string(tag.ToCharArray().Reverse().ToArray())));
        Span<byte> size = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(size, payload.Length);
        stream.Write(size);
        stream.Write(payload);
    }
}
