using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Slice D2: the approved-client ADT adapter's window/transform sampling, provenance surface, the
/// masked non-mesh byte-identity helper, and sampling determinism. No client MPQ or machine-local
/// corpus is read; all lattices and ADT bytes are synthetic.
/// </summary>
public sealed class ApprovedClientAdtAdapterTests
{
    private const int Dense = DonorHeight257Sampler.DenseSize; // 257

    private static float[,] Ramp()
    {
        var grid = new float[Dense, Dense];
        for (int y = 0; y < Dense; y++)
            for (int x = 0; x < Dense; x++)
                grid[y, x] = x + (y * 300f);
        return grid;
    }

    private static Dictionary<(int TileX, int TileY), float[,]> SingleTile(float[,] grid)
        => new() { [(0, 0)] = grid };

    // --- Transform / window sampling -----------------------------------------------------------

    [Theory]
    [InlineData("identity")]
    [InlineData("rot90")]
    [InlineData("mirrorH")]
    [InlineData("transpose")]
    public void SampleWindow_InverseTransform_RecoversDevelopment(string transformName)
    {
        float[,] dev = Ramp();
        DonorDihedralTransform t = DonorHeight257Sampler.ParseTransform(transformName);
        // Ledger convention: donor_window ~= T(development). Recovering development Z from donor Z
        // therefore needs the inverse transform (invertLedgerTransform defaults to true).
        float[,] donor = DonorHeight257Sampler.ApplyTransform(dev, t);

        float[,] result = ApprovedClientAdtAdapter.SampleWindowFromNeighborhood(
            SingleTile(donor), 0, 0, windowX: 0, windowY: 0, transformName, invertLedgerTransform: true);

        for (int y = 0; y < Dense; y++)
            for (int x = 0; x < Dense; x++)
                Assert.Equal(dev[y, x], result[y, x], precision: 3);
    }

    [Fact]
    public void SampleWindow_StraddlingWindow_ReadsAcrossTiles()
    {
        // Two continuous tiles: tileB is tileA shifted by one tile pitch, so the shared edge matches.
        var tileA = new float[Dense, Dense];
        var tileB = new float[Dense, Dense];
        for (int y = 0; y < Dense; y++)
        {
            for (int x = 0; x < Dense; x++)
            {
                tileA[y, x] = x + (y * 300f);
                tileB[y, x] = (DonorHeight257Sampler.TilePitch + x) + (y * 300f);
            }
        }

        var neighborhood = new Dictionary<(int TileX, int TileY), float[,]>
        {
            [(0, 0)] = tileA,
            [(1, 0)] = tileB,
        };

        // windowX=15 -> offsetCellX = 15*16 = 240; the 17-cell window spans global x in [240, 496],
        // shared edge at x=256 between tile (0,0) and tile (1,0).
        float[,] result = ApprovedClientAdtAdapter.SampleWindowFromNeighborhood(
            neighborhood, 0, 0, windowX: 15, windowY: 0, "identity", invertLedgerTransform: true);

        for (int y = 0; y < Dense; y++)
            for (int x = 0; x < Dense; x++)
                Assert.Equal((240 + x) + (y * 300f), result[y, x], precision: 3);
    }

    // --- Self-donor anchor regression (Epic 311 T007/T008) -------------------------------------

    [Fact]
    public void ResolveAndSample_SelfDonorCrossTileWindow_SamplesWindowTileNotDevelopmentTile()
    {
        // The real ledger row for development tile 16_40 has windowX=257, windowY=630. FloorDiv by
        // 16 gives donor tile (16,39), which is NOT the development tile (16,40). The old code forced
        // the anchor to the development tile for self-donor rows, so it sampled the wrong ADT.
        const int devX = 16, devY = 40;
        const int windowX = 257, windowY = 630;
        int expectedAnchorX = windowX / 16; // 16
        int expectedAnchorY = windowY / 16; // 39

        string work = Path.Combine(
            AppContext.BaseDirectory, "test-work", "spec311-t008-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(work);
        try
        {
            string mapDir = Path.Combine(work, "World", "Maps", "development");
            Directory.CreateDirectory(mapDir);
            // A 3x3 neighborhood around the window tile covers every tile the straddling window
            // reads. Each tile carries one globally continuous linear height function, so a wrong
            // anchor produces a measurably different lattice rather than a missing-tile fallback.
            for (int ty = expectedAnchorY - 1; ty <= expectedAnchorY + 1; ty++)
                for (int tx = expectedAnchorX - 1; tx <= expectedAnchorX + 1; tx++)
                    File.WriteAllBytes(
                        Path.Combine(mapDir, $"development_{tx}_{ty}.adt"), BuildDevelopmentAdt(tx, ty));

            var row = new DonorLedgerRow(
                DevelopmentTile: $"{devX}_{devY}",
                WindowY: windowY,
                WindowX: windowX,
                Ssd: 0d,
                MeanAbsZd: 0d,
                WdlDeltaYd: 0d,
                Transform: "identity",
                Exact: true,
                DonorMap: "development",
                DonorBuild: "original-development");

            DonorAdtSample sample = ApprovedClientAdtAdapter.ResolveAndSample(
                row,
                clientRoot: Path.Combine(work, "unused-client-root"), // self-donor rows never read the client
                baseDirectory: work,
                invertLedgerTransform: true,
                cacheDirectory: Path.Combine(work, "cache"));

            // Provenance names the WINDOW tile, not the development tile.
            Assert.Equal(
                $@"World\Maps\development\development_{expectedAnchorX}_{expectedAnchorY}.adt",
                sample.VirtualPath);

            // The sampled lattice carries the window tile's heights. With the old development-tile
            // anchor this point would be 128 yards higher (one tile pitch in Y at 0.5 yd/cell).
            int offsetX = (windowX % 16) * 16; // 16
            int offsetY = (windowY % 16) * 16; // 224
            float expected = HeightAt((expectedAnchorX * 256) + offsetX, (expectedAnchorY * 256) + offsetY);
            Assert.Equal(expected, sample.Height257[0, 0], precision: 3);
        }
        finally
        {
            if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
        }
    }

    // --- Provenance ----------------------------------------------------------------------------

    [Fact]
    public void DonorAdtSample_ProvenanceFields_RoundTrip()
    {
        var lattice = new float[Dense, Dense];
        var sample = new DonorAdtSample(
            Tile: "0_62",
            DonorMap: "Expansion01",
            DonorBuild: "3.0.1.8303",
            VirtualPath: @"World\Maps\Expansion01\Expansion01_48_15.adt",
            ArchivePath: @"C:\fake\client-root\Data\common.MPQ",
            Transform: "identity",
            WindowX: 768,
            WindowY: 241,
            Height257: lattice,
            ClientRoot: @"C:\fake\client-root",
            StagedAdtPath: @"output\tmp\donor-adt-cache\3.0.1.8303_Expansion01_48_15.adt");

        Assert.Equal("0_62", sample.Tile);
        Assert.Equal("Expansion01", sample.DonorMap);
        Assert.Equal("3.0.1.8303", sample.DonorBuild);
        Assert.Equal(@"World\Maps\Expansion01\Expansion01_48_15.adt", sample.VirtualPath);
        Assert.Equal(@"C:\fake\client-root\Data\common.MPQ", sample.ArchivePath);
        Assert.Equal("identity", sample.Transform);
        Assert.Equal(768, sample.WindowX);
        Assert.Equal(241, sample.WindowY);
        Assert.Same(lattice, sample.Height257);
        Assert.Equal(@"C:\fake\client-root", sample.ClientRoot);
        Assert.Equal(@"output\tmp\donor-adt-cache\3.0.1.8303_Expansion01_48_15.adt", sample.StagedAdtPath);
    }

    // --- Byte-level non-mesh identity (masked comparison) --------------------------------------

    [Fact]
    public void MaskedNonMeshComparison_IdenticalWhenOnlyMeshDiffers()
    {
        byte[] a = BuildSyntheticAdt(10f);
        byte[] b = BuildSyntheticAdt(20f); // differs only in MCVT floats

        MaskedComparison cmp = CompareMasked(a, b);
        Assert.True(cmp.NonMeshIdentical);
        Assert.True(cmp.MeshChanged);
    }

    [Fact]
    public void MaskedNonMeshComparison_DetectsMeshByteFlip()
    {
        byte[] a = BuildSyntheticAdt(10f);
        byte[] b = (byte[])a.Clone();
        b[FirstMcvtPayloadOffset(b)] ^= 0x01; // flip one MCVT byte

        MaskedComparison cmp = CompareMasked(a, b);
        Assert.True(cmp.NonMeshIdentical); // the mask confines the change to the mesh region
        Assert.True(cmp.MeshChanged);
    }

    [Fact]
    public void MaskedNonMeshComparison_DetectsNonMeshByteFlip()
    {
        byte[] a = BuildSyntheticAdt(10f);
        byte[] b = (byte[])a.Clone();
        b[0] ^= 0x01; // flip a byte in the MVER chunk (non-mesh)

        MaskedComparison cmp = CompareMasked(a, b);
        Assert.False(cmp.NonMeshIdentical);
    }

    // --- Determinism ---------------------------------------------------------------------------

    [Fact]
    public void Sampling_IsDeterministic()
    {
        float[,] donor = DonorHeight257Sampler.ApplyTransform(Ramp(), DonorDihedralTransform.Rot90);
        var neighborhood = SingleTile(donor);

        float[,] first = ApprovedClientAdtAdapter.SampleWindowFromNeighborhood(
            neighborhood, 0, 0, 0, 0, "rot90", invertLedgerTransform: true);
        float[,] second = ApprovedClientAdtAdapter.SampleWindowFromNeighborhood(
            neighborhood, 0, 0, 0, 0, "rot90", invertLedgerTransform: true);

        Assert.Equal(Sha256(LatticeToBytes(first)), Sha256(LatticeToBytes(second)));
    }

    // --- Helpers -------------------------------------------------------------------------------

    private static float HeightAt(int globalX, int globalY) => 1000f + globalX + (0.5f * globalY);

    /// <summary>
    /// A development root ADT with 256 KNCM chunks carrying a globally continuous linear height
    /// field. Mirrors DonorMeshTransferTests.BuildDevelopmentAdt so ReadDevelopmentAdtHeight257 can
    /// reconstruct the exact 257x257 lattice for any tile coordinate.
    /// </summary>
    private static byte[] BuildDevelopmentAdt(int tileX, int tileY)
    {
        const int mcvtFloats = 145;
        const int mcnrBytes = 448;
        const int mcvtOffset = 0x80 + 8; // 136, payload-relative (points at MCVT data)
        const int mcnrOffset = mcvtOffset + (mcvtFloats * 4) + 8;
        int mcnkSize = 0x80 + 8 + (mcvtFloats * 4) + 8 + mcnrBytes;

        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms);
        WriteChunk(bw, "REVM", 4, () => bw.Write(0));
        WriteChunk(bw, "RDHM", 64, () => bw.Write(new byte[64]));
        for (int i = 0; i < 256; i++)
        {
            int cx = i % 16, cy = i / 16;
            var payload = new byte[mcnkSize];
            BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x04, 4), cx);
            BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x08, 4), cy);
            BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x14, 4), mcvtOffset);
            BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x18, 4), mcnrOffset);
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(0x70, 4), 0f); // base height
            Encoding.ASCII.GetBytes("TVCM").CopyTo(payload, 0x80);
            BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x84, 4), mcvtFloats * 4);
            for (int v = 0; v < mcvtFloats; v++)
            {
                (int lx, int ly) = DonorHeight257Sampler.McvtToLocalDense(v);
                float h = HeightAt((tileX * 256) + (cx * 16) + lx, (tileY * 256) + (cy * 16) + ly);
                BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(mcvtOffset + (v * 4), 4), h);
            }
            Encoding.ASCII.GetBytes("RNCM").CopyTo(payload, mcnrOffset - 8);
            BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(mcnrOffset - 4, 4), mcnrBytes);
            WriteChunk(bw, "KNCM", payload.Length, () => bw.Write(payload));
        }
        return ms.ToArray();
    }

    private sealed record MaskedComparison(
        bool NonMeshIdentical, bool MeshChanged, string MaskedHashA, string MaskedHashB,
        string FullHashA, string FullHashB);

    private static MaskedComparison CompareMasked(byte[] a, byte[] b)
    {
        byte[] ma = (byte[])a.Clone();
        byte[] mb = (byte[])b.Clone();
        ZeroMeshRanges(ma);
        ZeroMeshRanges(mb);
        return new MaskedComparison(
            Sha256(ma) == Sha256(mb),
            Sha256(a) != Sha256(b),
            Sha256(ma), Sha256(mb), Sha256(a), Sha256(b));
    }

    private static void ZeroMeshRanges(byte[] adt)
    {
        foreach ((int mcnk, int ofsMcvt, int ofsMcnr) in FindMcnkMeshOffsets(adt))
        {
            Zero(adt, mcnk + ofsMcvt + 8, 580); // MCVT payload
            Zero(adt, mcnk + ofsMcnr + 8, 448); // MCNR payload
        }
    }

    private static void Zero(byte[] adt, int offset, int length)
    {
        for (int i = offset; i < offset + length && i < adt.Length; i++)
            adt[i] = 0;
    }

    private static IEnumerable<(int Mcnk, int OfsMcvt, int OfsMcnr)> FindMcnkMeshOffsets(byte[] adt)
    {
        int pos = 0;
        while (pos + 8 <= adt.Length)
        {
            string tag = Encoding.ASCII.GetString(adt, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > adt.Length) break;
            if (tag is "MCNK" or "KNCM" && size >= 0x80)
            {
                int off = pos + 8;
                int ofsMcvt = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(off + 0x14, 4));
                int ofsMcnr = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(off + 0x18, 4));
                yield return (pos, ofsMcvt, ofsMcnr);
            }
            pos += 8 + size;
        }
    }

    private static int FirstMcvtPayloadOffset(byte[] adt)
    {
        foreach ((int mcnk, int ofsMcvt, _) in FindMcnkMeshOffsets(adt))
            return mcnk + ofsMcvt + 8;
        throw new InvalidOperationException("no MCNK found in synthetic ADT");
    }

    private static byte[] BuildSyntheticAdt(float fill)
    {
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms);
        WriteChunk(bw, "MVER", 4, () => bw.Write(18));
        WriteChunk(bw, "MHDR", 64, () => bw.Write(new byte[64]));
        WriteMcnk(bw, 0, 0, fill);
        WriteMcnk(bw, 1, 0, fill);
        return ms.ToArray();
    }

    private static void WriteChunk(BinaryWriter bw, string tag, int payloadSize, Action writePayload)
    {
        bw.Write(Encoding.ASCII.GetBytes(tag));
        bw.Write(payloadSize);
        writePayload();
    }

    private static void WriteMcnk(BinaryWriter bw, int cx, int cy, float fill)
    {
        const int headerSize = 0x80;
        const int mcvtPayload = 145 * 4; // 580
        const int mcnrPayload = 448;
        int ofsMcvt = 8 + headerSize; // MCVT subchunk header sits right after the 128-byte MCNK header
        int ofsMcnr = 8 + headerSize + 8 + mcvtPayload;
        int payloadSize = headerSize + 8 + mcvtPayload + 8 + mcnrPayload;

        var body = new byte[payloadSize];
        BinaryPrimitives.WriteInt32LittleEndian(body.AsSpan(0x04, 4), cx);
        BinaryPrimitives.WriteInt32LittleEndian(body.AsSpan(0x08, 4), cy);
        BinaryPrimitives.WriteInt32LittleEndian(body.AsSpan(0x14, 4), ofsMcvt);
        BinaryPrimitives.WriteInt32LittleEndian(body.AsSpan(0x18, 4), ofsMcnr);
        BinaryPrimitives.WriteSingleLittleEndian(body.AsSpan(0x70, 4), 0f); // constant base height

        Encoding.ASCII.GetBytes("MCVT").CopyTo(body, headerSize);
        BinaryPrimitives.WriteInt32LittleEndian(body.AsSpan(headerSize + 4, 4), mcvtPayload);
        for (int v = 0; v < 145; v++)
            BinaryPrimitives.WriteSingleLittleEndian(body.AsSpan(headerSize + 8 + (v * 4), 4), fill);

        int mcnrHeader = headerSize + 8 + mcvtPayload;
        Encoding.ASCII.GetBytes("MCNR").CopyTo(body, mcnrHeader);
        BinaryPrimitives.WriteInt32LittleEndian(body.AsSpan(mcnrHeader + 4, 4), mcnrPayload);

        WriteChunk(bw, "MCNK", payloadSize, () => bw.Write(body));
    }

    private static byte[] LatticeToBytes(float[,] grid)
    {
        var bytes = new byte[grid.GetLength(0) * grid.GetLength(1) * 4];
        int i = 0;
        for (int y = 0; y < grid.GetLength(0); y++)
            for (int x = 0; x < grid.GetLength(1); x++)
            {
                BitConverter.GetBytes(grid[y, x]).CopyTo(bytes, i);
                i += 4;
            }
        return bytes;
    }

    private static string Sha256(byte[] data)
        => Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();
}