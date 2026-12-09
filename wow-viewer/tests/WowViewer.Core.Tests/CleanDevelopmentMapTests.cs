using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Spec 308 clean development rebuild: the development root ADT's MCVT is interleaved and stored
/// RELATIVE to the MCNK base height (not the grouped/absolute alpha layout), and the byte-level
/// patch must write <c>devAbsolute - museumBase</c> while preserving every non-mesh byte.
/// </summary>
public sealed class CleanDevelopmentMapTests
{
    private const int McvtFloats = 145;
    private const int McnrBytes = 448;
    private const int McnkSize = 0x80 + 8 + (McvtFloats * 4) + 8 + McnrBytes; // 1172
    private const int McvtOffset = 0x80 + 8;   // 136, relative to the MCNK payload
    private const int McnrOffset = McvtOffset + (McvtFloats * 4) + 8; // 724

    [Fact]
    public void MergeWritesDevelopmentAbsoluteHeightsAndPreservesNonMeshBytes()
    {
        string work = Path.Combine(Path.GetTempPath(), "spec308-" + Guid.NewGuid().ToString("N"));
        string museum = Path.Combine(work, "museum");
        string dev = Path.Combine(work, "dev");
        string pm4 = Path.Combine(work, "pm4");
        string output = Path.Combine(work, "out");
        Directory.CreateDirectory(museum);
        Directory.CreateDirectory(dev);
        Directory.CreateDirectory(pm4);

        try
        {
            // Museum: base 10, relative 0 -> absolute 10. Development: base 20, relative 5 -> 25.
            File.WriteAllBytes(Path.Combine(museum, "development_0_0.adt"),
                BuildAdt(museum: true, baseHeight: 10f, relative: 0f, trailingZeros: 16));
            File.WriteAllBytes(Path.Combine(dev, "development_0_0.adt"),
                BuildAdt(museum: false, baseHeight: 20f, relative: 5f, trailingZeros: 0));

            var merger = new MuseumPm4MapMerger();
            CleanDevelopmentMapResult result = merger.MergeWithDevelopmentTerrain(
                museum, dev, pm4, null, output, "development");

            Assert.Equal(1, result.MuseumTiles);
            Assert.Equal(1, result.DevelopmentTiles);
            Assert.Equal(1, result.TilesDevelopmentPatched);

            byte[] outBytes = File.ReadAllBytes(Path.Combine(output, "development_0_0.adt"));
            byte[] museumBytes = File.ReadAllBytes(Path.Combine(museum, "development_0_0.adt"));

            // Trailing zero padding is stripped.
            Assert.Equal(museumBytes.Length - 16, outBytes.Length);

            // Every chunk's MCVT absolute height is the development absolute (25 yd).
            int mcnk = FindChunk(outBytes, "KNCM");
            Assert.True(mcnk > 0);
            float baseHeight = BinaryPrimitives.ReadSingleLittleEndian(outBytes.AsSpan(mcnk + 8 + 0x70, 4));
            Assert.Equal(10f, baseHeight);
            for (int v = 0; v < McvtFloats; v++)
            {
                float relative = BinaryPrimitives.ReadSingleLittleEndian(
                    outBytes.AsSpan(mcnk + 8 + McvtOffset + (v * 4), 4));
                Assert.Equal(25f, baseHeight + relative, 3);
            }

            // The MCNK header (0x00..0x80) is byte-identical to the Museum.
            for (int i = 0; i < 0x80; i++)
                Assert.Equal(museumBytes[mcnk + 8 + i], outBytes[mcnk + 8 + i]);

            // The MTEX chunk payload is byte-identical to the Museum.
            int mtex = FindChunk(outBytes, "XETM");
            int museumMtex = FindChunk(museumBytes, "XETM");
            Assert.True(mtex > 0 && museumMtex > 0);
            int mtexSize = BinaryPrimitives.ReadInt32LittleEndian(outBytes.AsSpan(mtex + 4, 4));
            for (int i = 0; i < mtexSize; i++)
                Assert.Equal(museumBytes[museumMtex + 8 + i], outBytes[mtex + 8 + i]);
        }
        finally
        {
            if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void WlPriorOnlyTileGetsFlatMcvtAtPlaneZ()
    {
        string work = Path.Combine(Path.GetTempPath(), "spec308-wlprior-" + Guid.NewGuid().ToString("N"));
        string museum = Path.Combine(work, "museum");
        string dev = Path.Combine(work, "dev");
        string pm4 = Path.Combine(work, "pm4");
        string output = Path.Combine(work, "out");
        Directory.CreateDirectory(museum);
        Directory.CreateDirectory(dev);
        Directory.CreateDirectory(pm4);

        try
        {
            // Museum base 10, relative 0 -> absolute 10. No development ADT: no real terrain signal.
            File.WriteAllBytes(Path.Combine(museum, "development_0_0.adt"),
                BuildAdt(museum: true, baseHeight: 10f, relative: 0f, trailingZeros: 0));
            File.WriteAllBytes(Path.Combine(pm4, "development.wlw"),
                BuildWlFile((PlaneZ: 5f, X: 16800f, Y: 16800f)));

            var merger = new MuseumPm4MapMerger();
            CleanDevelopmentMapResult result = merger.MergeWithDevelopmentTerrain(
                museum, dev, pm4, null, output, "development");

            Assert.Equal(1, result.WlTerrainPrior.WlFiles);
            Assert.Equal(1, result.WlTerrainPrior.TilesWithBody);
            Assert.Equal(0, result.WlTerrainPrior.TilesWithRealTerrain);
            Assert.Equal(1, result.WlTerrainPrior.PriorOnlyTiles);
            Assert.Equal(1, result.WlTerrainPrior.PriorOnlyWritten);

            // The prior is a flat MCVT at the plane Z, written relative to the Museum base height.
            byte[] outBytes = File.ReadAllBytes(Path.Combine(output, "development_0_0.adt"));
            int mcnk = FindChunk(outBytes, "KNCM");
            Assert.True(mcnk > 0);
            float baseHeight = BinaryPrimitives.ReadSingleLittleEndian(outBytes.AsSpan(mcnk + 8 + 0x70, 4));
            Assert.Equal(10f, baseHeight);
            for (int v = 0; v < McvtFloats; v++)
            {
                float relative = BinaryPrimitives.ReadSingleLittleEndian(
                    outBytes.AsSpan(mcnk + 8 + McvtOffset + (v * 4), 4));
                Assert.Equal(5f, baseHeight + relative, 3);
            }

            // The manifest records the tile as prior-only with its plane Z and band.
            string manifestPath = Path.Combine(output, WlTerrainPriorManifest.FileName);
            Assert.True(File.Exists(manifestPath));
            WlTerrainPriorManifest manifest = WlTerrainPriorManifestFile.Read(manifestPath);
            WlTerrainPriorTile tile = Assert.Single(manifest.Tiles);
            Assert.True(tile.PriorOnly);
            Assert.True(tile.PriorWritten);
            Assert.Equal("wl-prior", tile.TerrainSource);
            Assert.Equal(5f, tile.PlaneZ, 3);
            Assert.Equal(5f - WlTerrainPriorManifest.BandYd, tile.BandLow, 3);
            Assert.Equal(5f + WlTerrainPriorManifest.BandYd, tile.BandHigh, 3);

            // The read-only probe verifies the prior is flat, inside the band, and not real terrain.
            WlTerrainPriorProbeReport report = WlTerrainPriorProbe.Run(output);
            Assert.Equal(0, report.Failures);
            Assert.Equal(1, report.PriorOnlyVerified);
            Assert.Equal(0, report.RealTerrainTiles);
            Assert.Equal(0, report.Overlap);
        }
        finally
        {
            if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void RealDevelopmentTerrainIsNotPriorOnly()
    {
        string work = Path.Combine(Path.GetTempPath(), "spec308-wlreal-" + Guid.NewGuid().ToString("N"));
        string museum = Path.Combine(work, "museum");
        string dev = Path.Combine(work, "dev");
        string pm4 = Path.Combine(work, "pm4");
        string output = Path.Combine(work, "out");
        Directory.CreateDirectory(museum);
        Directory.CreateDirectory(dev);
        Directory.CreateDirectory(pm4);

        try
        {
            File.WriteAllBytes(Path.Combine(museum, "development_0_0.adt"),
                BuildAdt(museum: true, baseHeight: 10f, relative: 0f, trailingZeros: 0));
            File.WriteAllBytes(Path.Combine(dev, "development_0_0.adt"),
                BuildAdt(museum: false, baseHeight: 20f, relative: 5f, trailingZeros: 0));
            File.WriteAllBytes(Path.Combine(pm4, "development.wlw"),
                BuildWlFile((PlaneZ: 5f, X: 16800f, Y: 16800f)));

            var merger = new MuseumPm4MapMerger();
            CleanDevelopmentMapResult result = merger.MergeWithDevelopmentTerrain(
                museum, dev, pm4, null, output, "development");

            Assert.Equal(1, result.WlTerrainPrior.TilesWithBody);
            Assert.Equal(1, result.WlTerrainPrior.TilesWithRealTerrain);
            Assert.Equal(0, result.WlTerrainPrior.PriorOnlyTiles);
            Assert.Equal(0, result.WlTerrainPrior.PriorOnlyWritten);

            // The real development terrain (absolute 25) wins; the WL* plane does not overwrite it.
            byte[] outBytes = File.ReadAllBytes(Path.Combine(output, "development_0_0.adt"));
            int mcnk = FindChunk(outBytes, "KNCM");
            float baseHeight = BinaryPrimitives.ReadSingleLittleEndian(outBytes.AsSpan(mcnk + 8 + 0x70, 4));
            Assert.Equal(10f, baseHeight);
            for (int v = 0; v < McvtFloats; v++)
            {
                float relative = BinaryPrimitives.ReadSingleLittleEndian(
                    outBytes.AsSpan(mcnk + 8 + McvtOffset + (v * 4), 4));
                Assert.Equal(25f, baseHeight + relative, 3);
            }

            WlTerrainPriorManifest manifest = WlTerrainPriorManifestFile.Read(
                Path.Combine(output, WlTerrainPriorManifest.FileName));
            WlTerrainPriorTile tile = Assert.Single(manifest.Tiles);
            Assert.False(tile.PriorOnly);
            Assert.False(tile.PriorWritten);
            Assert.Equal("development", tile.TerrainSource);
        }
        finally
        {
            if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void ZeroSeaLevelWlwWithRealDevelopmentTerrainIsNotPriorOnly()
    {
        string work = Path.Combine(Path.GetTempPath(), "spec308-wlzero-" + Guid.NewGuid().ToString("N"));
        string museum = Path.Combine(work, "museum");
        string dev = Path.Combine(work, "dev");
        string pm4 = Path.Combine(work, "pm4");
        string output = Path.Combine(work, "out");
        Directory.CreateDirectory(museum);
        Directory.CreateDirectory(dev);
        Directory.CreateDirectory(pm4);

        try
        {
            File.WriteAllBytes(Path.Combine(museum, "development_0_0.adt"),
                BuildAdt(museum: true, baseHeight: 10f, relative: 0f, trailingZeros: 0));
            File.WriteAllBytes(Path.Combine(dev, "development_0_0.adt"),
                BuildAdt(museum: false, baseHeight: 20f, relative: 5f, trailingZeros: 0));
            // A WLW body at 0 sea level is the classic "no terrain signal" hint, but a real dev ADT
            // still wins: the tile must not become prior-only.
            File.WriteAllBytes(Path.Combine(pm4, "development.wlw"),
                BuildWlFile((PlaneZ: 0f, X: 16800f, Y: 16800f)));

            var merger = new MuseumPm4MapMerger();
            CleanDevelopmentMapResult result = merger.MergeWithDevelopmentTerrain(
                museum, dev, pm4, null, output, "development");

            Assert.Equal(1, result.WlTerrainPrior.TilesWithBody);
            Assert.Equal(1, result.WlTerrainPrior.TilesWithRealTerrain);
            Assert.Equal(0, result.WlTerrainPrior.PriorOnlyTiles);

            byte[] outBytes = File.ReadAllBytes(Path.Combine(output, "development_0_0.adt"));
            int mcnk = FindChunk(outBytes, "KNCM");
            float baseHeight = BinaryPrimitives.ReadSingleLittleEndian(outBytes.AsSpan(mcnk + 8 + 0x70, 4));
            for (int v = 0; v < McvtFloats; v++)
            {
                float relative = BinaryPrimitives.ReadSingleLittleEndian(
                    outBytes.AsSpan(mcnk + 8 + McvtOffset + (v * 4), 4));
                Assert.Equal(25f, baseHeight + relative, 3);
            }
        }
        finally
        {
            if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void ManifestSeparatesPriorOnlyFromRealTerrain()
    {
        string work = Path.Combine(Path.GetTempPath(), "spec308-wlcounts-" + Guid.NewGuid().ToString("N"));
        string museum = Path.Combine(work, "museum");
        string dev = Path.Combine(work, "dev");
        string pm4 = Path.Combine(work, "pm4");
        string output = Path.Combine(work, "out");
        Directory.CreateDirectory(museum);
        Directory.CreateDirectory(dev);
        Directory.CreateDirectory(pm4);

        try
        {
            // Two Museum tiles; a real development ADT only for 0_0; a WL* body on both.
            File.WriteAllBytes(Path.Combine(museum, "development_0_0.adt"),
                BuildAdt(museum: true, baseHeight: 10f, relative: 0f, trailingZeros: 0));
            File.WriteAllBytes(Path.Combine(museum, "development_1_0.adt"),
                BuildAdt(museum: true, baseHeight: 10f, relative: 0f, trailingZeros: 0));
            File.WriteAllBytes(Path.Combine(dev, "development_0_0.adt"),
                BuildAdt(museum: false, baseHeight: 20f, relative: 5f, trailingZeros: 0));
            File.WriteAllBytes(Path.Combine(pm4, "development.wlw"),
                BuildWlFile(
                    (PlaneZ: 5f, X: 16800f, Y: 16800f),   // tile 0_0
                    (PlaneZ: 7f, X: 16800f, Y: 16266f))); // tile 1_0 (tileX from Y, tileY from X)

            var merger = new MuseumPm4MapMerger();
            CleanDevelopmentMapResult result = merger.MergeWithDevelopmentTerrain(
                museum, dev, pm4, null, output, "development");

            Assert.Equal(2, result.WlTerrainPrior.TilesWithBody);
            Assert.Equal(1, result.WlTerrainPrior.TilesWithRealTerrain);
            Assert.Equal(1, result.WlTerrainPrior.PriorOnlyTiles);
            Assert.Equal(1, result.WlTerrainPrior.PriorOnlyWritten);

            WlTerrainPriorManifest manifest = WlTerrainPriorManifestFile.Read(
                Path.Combine(output, WlTerrainPriorManifest.FileName));
            Assert.Equal(2, manifest.Tiles.Count);
            WlTerrainPriorTile real = manifest.Tiles.Single(t => t.TileX == 0 && t.TileY == 0);
            WlTerrainPriorTile prior = manifest.Tiles.Single(t => t.TileX == 1 && t.TileY == 0);
            Assert.Equal("development", real.TerrainSource);
            Assert.False(real.PriorOnly);
            Assert.Equal("wl-prior", prior.TerrainSource);
            Assert.True(prior.PriorOnly);
            Assert.Equal(7f, prior.PlaneZ, 3);

            // The prior-only tile is flat at 7 yd; the real-terrain tile keeps the dev terrain (25).
            byte[] priorBytes = File.ReadAllBytes(Path.Combine(output, "development_1_0.adt"));
            int priorMcnk = FindChunk(priorBytes, "KNCM");
            float priorBase = BinaryPrimitives.ReadSingleLittleEndian(
                priorBytes.AsSpan(priorMcnk + 8 + 0x70, 4));
            for (int v = 0; v < McvtFloats; v++)
            {
                float relative = BinaryPrimitives.ReadSingleLittleEndian(
                    priorBytes.AsSpan(priorMcnk + 8 + McvtOffset + (v * 4), 4));
                Assert.Equal(7f, priorBase + relative, 3);
            }

            WlTerrainPriorProbeReport report = WlTerrainPriorProbe.Run(output);
            Assert.Equal(0, report.Failures);
            Assert.Equal(1, report.RealTerrainTiles);
            Assert.Equal(1, report.PriorOnlyTiles);
            Assert.Equal(1, report.PriorOnlyVerified);
            Assert.Equal(0, report.Overlap);
        }
        finally
        {
            if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
        }
    }

    /// <summary>
    /// Builds a WL* file: 16-byte header, block count at +12, then 360-byte blocks of 16 vertices.
    /// Each body is placed at the given world XY so it maps to the intended tile.
    /// </summary>
    private static byte[] BuildWlFile(params (float PlaneZ, float X, float Y)[] bodies)
    {
        var data = new byte[16 + (bodies.Length * 360)];
        BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(12, 4), bodies.Length);
        for (int b = 0; b < bodies.Length; b++)
        {
            int baseOffset = 16 + (b * 360);
            for (int v = 0; v < 16; v++)
            {
                int offset = baseOffset + (v * 12);
                BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(offset, 4), bodies[b].X);
                BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(offset + 4, 4), bodies[b].Y);
                BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(offset + 8, 4), bodies[b].PlaneZ);
            }
        }
        return data;
    }

    private static byte[] BuildAdt(bool museum, float baseHeight, float relative, int trailingZeros)
    {
        var chunks = new List<byte[]>();
        chunks.Add(Chunk("REVM", new byte[4]));
        chunks.Add(Chunk("RDHM", new byte[64]));
        if (museum)
        {
            // MCIN: 256 offsets, filled after layout.
            chunks.Add(Chunk("NICM", new byte[256 * 16]));
            chunks.Add(Chunk("XETM", Encoding.ASCII.GetBytes("tileset\\test.blp\0")));
        }

        int mcnkStart = chunks.Sum(c => c.Length);
        var mcnks = new List<byte[]>();
        for (int i = 0; i < 256; i++)
            mcnks.Add(BuildMcnk(i % 16, i / 16, baseHeight, relative));
        chunks.AddRange(mcnks);
        chunks.Add(Chunk("OBFM", Array.Empty<byte>()));

        byte[] adt = chunks.SelectMany(c => c).ToArray();

        if (museum)
        {
            // MCIN offsets are ABSOLUTE chunk-header offsets (verified on the real Museum ADT:
            // entry 0 == the first KNCM offset).
            int mcin = FindChunk(adt, "NICM");
            for (int i = 0; i < 256; i++)
            {
                int offset = mcnkStart + (i * (8 + McnkSize));
                BinaryPrimitives.WriteInt32LittleEndian(adt.AsSpan(mcin + 8 + (i * 16), 4), offset);
            }
        }

        if (trailingZeros > 0)
        {
            byte[] padded = new byte[adt.Length + trailingZeros];
            Array.Copy(adt, padded, adt.Length);
            return padded;
        }
        return adt;
    }

    private static byte[] BuildMcnk(int cx, int cy, float baseHeight, float relative)
    {
        var payload = new byte[McnkSize];
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x04, 4), cx);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x08, 4), cy);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x14, 4), McvtOffset);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x18, 4), McnrOffset);
        BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(0x70, 4), baseHeight);

        // MCVT subchunk header at 0x80, data at 0x88 (McvtOffset).
        Encoding.ASCII.GetBytes("TVCM").CopyTo(payload, 0x80);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(0x84, 4), McvtFloats * 4);
        for (int v = 0; v < McvtFloats; v++)
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(McvtOffset + (v * 4), 4), relative);

        // MCNR subchunk header at McnrOffset - 8, data at McnrOffset.
        Encoding.ASCII.GetBytes("RNCM").CopyTo(payload, McnrOffset - 8);
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(McnrOffset - 4, 4), McnrBytes);

        return Chunk("KNCM", payload);
    }

    private static byte[] Chunk(string tag, byte[] payload)
    {
        byte[] result = new byte[8 + payload.Length];
        Encoding.ASCII.GetBytes(tag).CopyTo(result, 0);
        BinaryPrimitives.WriteInt32LittleEndian(result.AsSpan(4, 4), payload.Length);
        Array.Copy(payload, 0, result, 8, payload.Length);
        return result;
    }

    private static int FindChunk(byte[] data, string tag)
    {
        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            string current = Encoding.ASCII.GetString(data, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > data.Length) return -1;
            if (current == tag) return pos;
            pos += 8 + size;
        }
        return -1;
    }
}
