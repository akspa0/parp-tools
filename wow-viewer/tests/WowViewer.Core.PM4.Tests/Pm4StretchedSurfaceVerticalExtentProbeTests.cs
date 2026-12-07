using System.Numerics;
using System.Text;
using System.Text.Json;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 Q18 stretched <c>MSUR._0x1C == 0</c> vertical-extent probe.
/// These tests exercise the rival arithmetic, the MCVT/MH2O companion parser and the control wiring
/// only; they are not evidence of real-file semantics (see the phase-2v receipt).
/// </summary>
public sealed class Pm4StretchedSurfaceVerticalExtentProbeTests
{
    private const float MapOrigin = 17066.666f;

    [Fact]
    public void GroundRivalExplainsWhenGroundTracksVertexZ()
    {
        // Ground rises 1 yd per yard of X; the three vertices sit on that ramp.
        bool Ground(float x, float y, out float z)
        {
            z = 100f + (x - 17050f);
            return true;
        }

        Pm4CompanionAdtTerrain terrain = Pm4CompanionAdtTerrain.FromSamplers(Ground, water: null);
        Pm4StretchedSurfaceReport report = AnalyzeSingle(terrain, [100f, 101f, 102f]);

        Pm4StretchedSurfaceRival ground = Rival(report, "ground");
        Assert.Equal(3, ground.Denominator);
        Assert.Equal(3, ground.WithinTolerance);
        Assert.Equal(0.0, ground.MedianAbsResidual!.Value, 6);
        Assert.Equal("supports-ground", ground.Verdict);

        Pm4StretchedSurfaceRival water = Rival(report, "water");
        Assert.Equal(0, water.Denominator);
        Assert.Contains("inconclusive", water.Verdict, StringComparison.Ordinal);
        Assert.Equal("inconclusive", report.BetterRival);
    }

    [Fact]
    public void WaterRivalExplainsWhenWaterTracksVertexZ()
    {
        bool Ground(float x, float y, out float z)
        {
            z = 200f;
            return true;
        }

        bool Water(float x, float y, out float z)
        {
            z = 100f + (x - 17050f);
            return true;
        }

        Pm4CompanionAdtTerrain terrain = Pm4CompanionAdtTerrain.FromSamplers(Ground, Water);
        Pm4StretchedSurfaceReport report = AnalyzeSingle(terrain, [100f, 101f, 102f]);

        Pm4StretchedSurfaceRival water = Rival(report, "water");
        Assert.Equal(3, water.Denominator);
        Assert.Equal(3, water.WithinTolerance);
        Assert.Equal(0.0, water.MedianAbsResidual!.Value, 6);
        Assert.Equal("supports-water", water.Verdict);
        Assert.Equal("water surface height", report.BetterRival);
    }

    [Fact]
    public void ShuffledVertexControlSeparatesFromTruePairing()
    {
        // Eight vertices on a 1-yd-per-yard ramp; the shuffle breaks the XY->Z pairing.
        var zs = new float[8];
        for (int i = 0; i < zs.Length; i++)
            zs[i] = 100f + i;

        bool Ground(float x, float y, out float z)
        {
            z = 100f + (x - 17050f);
            return true;
        }

        Pm4CompanionAdtTerrain terrain = Pm4CompanionAdtTerrain.FromSamplers(Ground, water: null);
        Pm4StretchedSurfaceReport report = AnalyzeSingle(terrain, zs);

        Pm4StretchedSurfaceRival ground = Rival(report, "ground");
        Assert.Equal(8, ground.Denominator);
        Assert.Equal(0.0, ground.MedianAbsResidual!.Value, 6);

        Pm4StretchedSurfaceControl shuffled = Control(report, "control-shuffled-vertex-ground");
        Assert.Equal("shuffled vertex Z (seed 20261206)", shuffled.Role);
        Assert.True(shuffled.MedianAbsResidual > ground.MedianAbsResidual, shuffled.Criterion);
        Assert.True(shuffled.Passed);
    }

    [Fact]
    public void WrongTileControlSeparatesFromOwnTile()
    {
        bool OwnGround(float x, float y, out float z)
        {
            z = 100f + (x - 17050f);
            return true;
        }

        bool WrongGround(float x, float y, out float z)
        {
            z = 200f + (x - 17050f);
            return true;
        }

        var terrains = new Dictionary<(int TileX, int TileY), Pm4CompanionAdtTerrain>
        {
            [(0, 0)] = Pm4CompanionAdtTerrain.FromSamplers(OwnGround, water: null),
            [(1, 0)] = Pm4CompanionAdtTerrain.FromSamplers(WrongGround, water: null),
        };

        Pm4StretchedSurfaceReport report = AnalyzeSingle(terrains, [100f, 101f, 102f]);

        Pm4StretchedSurfaceRival ground = Rival(report, "ground");
        Assert.Equal(0.0, ground.MedianAbsResidual!.Value, 6);

        Pm4StretchedSurfaceControl wrongTile = Control(report, "control-wrong-tile-ground");
        Assert.Equal("wrong-tile companion ADT", wrongTile.Role);
        Assert.True(wrongTile.MedianAbsResidual > ground.MedianAbsResidual, wrongTile.Criterion);
        Assert.True(wrongTile.Passed);
    }

    [Fact]
    public void MissingCompanionIsInconclusiveAndDoesNotCrash()
    {
        Pm4StretchedSurfaceReport report = AnalyzeSingle(
            new Dictionary<(int TileX, int TileY), Pm4CompanionAdtTerrain>(), [100f, 101f, 102f]);

        Assert.Equal(0, Rival(report, "ground").Denominator);
        Assert.Equal(0, Rival(report, "water").Denominator);
        Assert.Equal("inconclusive", report.BetterRival);
        Assert.Equal(3, report.StretchedVertices);

        Pm4StretchedSurfaceControl missing = Control(report, "control-missing-companion");
        Assert.Equal(0, missing.Denominator);
        Assert.True(missing.Passed);
    }

    [Fact]
    public void ShortSurfaceIsNotStretched()
    {
        bool Ground(float x, float y, out float z)
        {
            z = 100f;
            return true;
        }

        Pm4CompanionAdtTerrain terrain = Pm4CompanionAdtTerrain.FromSamplers(Ground, water: null);
        Pm4StretchedSurfaceReport report = AnalyzeSingle(terrain, [100f, 100.5f, 100.9f]);

        Assert.Equal(0, report.StretchedSurfaces);
        Assert.Equal(0, report.StretchedVertices);
        Assert.Equal(0, Rival(report, "ground").Denominator);
    }

    [Fact]
    public void StandardAdtParserReadsMcvtAndMh2o()
    {
        byte[] adt = BuildStandardAdt(groundHeight: 100f, waterHeight: 50f);
        Pm4CompanionAdtTerrain? terrain = Pm4CompanionAdtTerrain.Read(adt, tileFirst: 0, tileSecond: 0);

        Assert.NotNull(terrain);
        Assert.True(terrain!.HasGround);
        Assert.True(terrain.HasWater);
        Assert.True(terrain.TrySampleGround(17050f, 17050f, out float groundZ));
        Assert.Equal(100f, groundZ, 3);
        Assert.True(terrain.TrySampleWater(17050f, 17050f, out float waterZ));
        Assert.Equal(50f, waterZ, 3);
    }

    [Fact]
    public void AlphaAdtParserReordersNonInterleavedMcvt()
    {
        // Outer grid value at (row 4, col 4) is 100 + 4*10 + 4 = 144.
        byte[] adt = BuildAlphaAdt();
        Pm4CompanionAdtTerrain? terrain = Pm4CompanionAdtTerrain.Read(adt, tileFirst: 0, tileSecond: 0);

        Assert.NotNull(terrain);
        Assert.True(terrain!.HasGround);
        Assert.False(terrain.HasWater);
        Assert.True(terrain.TrySampleGround(17050f, 17050f, out float groundZ));
        // The sample lands a hair below the exact grid point, so bilinear blends row 3 and row 4.
        Assert.Equal(144f, groundZ, 2);
    }

    [Fact]
    public void ZeroByteCompanionReturnsNull()
    {
        Assert.Null(Pm4CompanionAdtTerrain.Read([], tileFirst: 0, tileSecond: 0));
        Assert.Null(Pm4CompanionAdtTerrain.Read(new byte[16], tileFirst: 0, tileSecond: 0));
    }

    [Fact]
    public void ReportIsDeterministicAndCarriesNoTimestamp()
    {
        bool Ground(float x, float y, out float z)
        {
            z = 100f + (x - 17050f);
            return true;
        }

        Pm4CompanionAdtTerrain terrain = Pm4CompanionAdtTerrain.FromSamplers(Ground, water: null);
        Pm4StretchedSurfaceReport first = AnalyzeSingle(terrain, [100f, 101f, 102f]);
        Pm4StretchedSurfaceReport second = AnalyzeSingle(terrain, [100f, 101f, 102f]);

        Assert.Equal(JsonSerializer.Serialize(first), JsonSerializer.Serialize(second));
        Assert.DoesNotContain("generatedAt", first.Notes, StringComparer.OrdinalIgnoreCase);
        Assert.Contains(Pm4StretchedSurfaceVerticalExtentProbe.ShuffleSeed.ToString(), first.Notes[1], StringComparison.Ordinal);
    }

    // ---------- helpers ----------

    private static Pm4StretchedSurfaceReport AnalyzeSingle(Pm4CompanionAdtTerrain terrain, float[] zs)
        => AnalyzeSingle(new Dictionary<(int TileX, int TileY), Pm4CompanionAdtTerrain> { [(0, 0)] = terrain }, zs);

    private static Pm4StretchedSurfaceReport AnalyzeSingle(
        IReadOnlyDictionary<(int TileX, int TileY), Pm4CompanionAdtTerrain> terrains, float[] zs)
    {
        var msvt = new List<Vector3>(zs.Length);
        var msvi = new List<uint>(zs.Length);
        for (int i = 0; i < zs.Length; i++)
        {
            // placement.X = MapOrigin - MSVT.X, so MSVT.X = MapOrigin - (17050 + i).
            msvt.Add(new Vector3(MapOrigin - (17050f + i), MapOrigin - 17050f, zs[i]));
            msvi.Add((uint)i);
        }

        var surface = new Pm4MsurEntry(
            GroupKey: 3, IndexCount: (byte)zs.Length, AttributeMask: 0, Padding: 0,
            Normal: Vector3.UnitZ, Height: 0f,
            MsviFirstIndex: 0, _0x18: 0, PackedParams: 0);

        var input = new Pm4StretchedSurfaceInput("development_0_0.pm4", 0, 0, [surface], msvt, msvi);
        return Pm4StretchedSurfaceVerticalExtentProbe.Analyze([input], terrains);
    }

    private static Pm4StretchedSurfaceRival Rival(Pm4StretchedSurfaceReport report, string name)
        => Assert.Single(report.Rivals, r => r.Name == name);

    private static Pm4StretchedSurfaceControl Control(Pm4StretchedSurfaceReport report, string name)
        => Assert.Single(report.Controls, c => c.Name == name);

    private static byte[] BuildStandardAdt(float groundHeight, float? waterHeight)
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        WriteChunk(writer, "MVER", BitConverter.GetBytes(0));
        WriteChunk(writer, "MCNK", BuildMcnk(groundHeight, alpha: false));
        if (waterHeight.HasValue)
            WriteChunk(writer, "MH2O", BuildMh2o(waterHeight.Value));
        return stream.ToArray();
    }

    private static byte[] BuildAlphaAdt()
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        WriteChunk(writer, "REVM", BitConverter.GetBytes(0));
        WriteChunk(writer, "KNCM", BuildMcnk(groundHeight: 0f, alpha: true));
        return stream.ToArray();
    }

    private static void WriteChunk(BinaryWriter writer, string tag, byte[] payload)
    {
        writer.Write(Encoding.ASCII.GetBytes(tag));
        writer.Write(payload.Length);
        writer.Write(payload);
    }

    private static byte[] BuildMcnk(float groundHeight, bool alpha)
    {
        var payload = new byte[128 + 8 + 580];
        Encoding.ASCII.GetBytes(alpha ? "TVCM" : "MCVT").CopyTo(payload, 128);
        BitConverter.GetBytes(580).CopyTo(payload, 132);

        if (alpha)
        {
            // Non-interleaved: 81 outer (9x9 row-major) then 64 inner.
            for (int row = 0; row < 9; row++)
                for (int col = 0; col < 9; col++)
                    BitConverter.GetBytes(100f + row * 10f + col).CopyTo(payload, 136 + (row * 9 + col) * 4);
            for (int i = 0; i < 64; i++)
                BitConverter.GetBytes(0f).CopyTo(payload, 136 + (81 + i) * 4);
        }
        else
        {
            for (int i = 0; i < 145; i++)
                BitConverter.GetBytes(groundHeight).CopyTo(payload, 136 + i * 4);
        }

        return payload;
    }

    private static byte[] BuildMh2o(float waterHeight)
    {
        var payload = new byte[3072 + 24 + 256];
        BitConverter.GetBytes(3072).CopyTo(payload, 0); // ofsInformation
        BitConverter.GetBytes(1).CopyTo(payload, 4);    // layerCount

        const int layer = 3072;
        payload[layer + 12] = 0; // xOffset
        payload[layer + 13] = 0; // yOffset
        payload[layer + 14] = 8; // width
        payload[layer + 15] = 8; // height
        BitConverter.GetBytes(3096).CopyTo(payload, layer + 20); // ofsVertexData

        for (int i = 0; i < 64; i++)
            BitConverter.GetBytes(waterHeight).CopyTo(payload, 3096 + i * 4);

        return payload;
    }
}
