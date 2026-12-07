using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using Xunit;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic coverage for the Spec 279 2D-residuals whole-map steepness generality and MCNR
/// known-normal control probe. Exercises quadtree leaf-steepness correlation, controls and
/// MVER/MCNR/MCVT parsing only; real-file numbers come from the CLI run.
/// </summary>
public sealed class Pm4SteepnessGeneralityProbeTests
{
    private const float OuterStep = 533.33333f / 16f / 8f;

    [Fact]
    public void SubdividedSteepChunkEnrichesSmallLeavesOverLargeLeaves()
    {
        IReadOnlyList<MprrBlock16> blocks = BuildTileLeaves(smallChunkX: 0, smallChunkY: 0);
        byte[] adt = BuildSyntheticAdt(mverPayload: 18u, steepChunkX: 0, steepChunkY: 0, flatSlope: 0f, steepSlope: 2.0f);

        Pm4SteepnessGeneralityReport report = Pm4SteepnessGeneralityProbe.AnalyzeTiles(
            [new Pm4SteepnessGeneralityProbe.TileInput("14_50", 14, 50, "development_14_50.pm4", "development_14_50.adt", false, blocks, adt)]);

        Assert.Equal(1, report.Corpus.TilesWithCompanionAdt);
        Assert.Equal(1, report.Corpus.SubdividedSteepTiles);
        Assert.Equal(1, report.Corpus.TilesSmallExceedsLarge);
        Assert.True(report.Corpus.SmallSteepRate > 0.9);
        Assert.Equal(0.0, report.Corpus.LargeSteepRate!.Value, 6);
        Assert.True(Control(report, "positive_14_50").Passed);
        Assert.True(Control(report, "positive_corpus").Passed);
    }

    [Fact]
    public void ShuffledSizeLabelControlCollapsesAssociation()
    {
        IReadOnlyList<MprrBlock16> blocks = BuildTileLeaves(smallChunkX: 0, smallChunkY: 0);
        byte[] adt = BuildSyntheticAdt(mverPayload: 18u, steepChunkX: 0, steepChunkY: 0, flatSlope: 0f, steepSlope: 2.0f);

        Pm4SteepnessGeneralityReport report = Pm4SteepnessGeneralityProbe.AnalyzeTiles(
            [new Pm4SteepnessGeneralityProbe.TileInput("01_02", 1, 2, "development_01_02.pm4", "development_1_2.adt", false, blocks, adt)]);

        Pm4SteepnessControl shuffled = Control(report, "negative_shuffledSizeLabels");
        Assert.True(shuffled.Passed);
        Assert.True(Math.Abs((shuffled.SmallSteepRate ?? 0) - (shuffled.LargeSteepRate ?? 0)) < 0.05);
    }

    [Fact]
    public void WrongTileAdtControlCollapsesAssociation()
    {
        var t0 = new Pm4SteepnessGeneralityProbe.TileInput(
            "01_01", 1, 1, "development_01_01.pm4", "development_1_1.adt", false,
            BuildTileLeaves(smallChunkX: 0, smallChunkY: 0),
            BuildSyntheticAdt(mverPayload: 18u, steepChunkX: 0, steepChunkY: 0, flatSlope: 0f, steepSlope: 2.0f));

        var t1 = new Pm4SteepnessGeneralityProbe.TileInput(
            "02_02", 2, 2, "development_02_02.pm4", "development_2_2.adt", false,
            BuildTileLeaves(smallChunkX: 5, smallChunkY: 5),
            BuildSyntheticAdt(mverPayload: 18u, steepChunkX: 5, steepChunkY: 5, flatSlope: 0f, steepSlope: 2.0f));

        Pm4SteepnessGeneralityReport report = Pm4SteepnessGeneralityProbe.AnalyzeTiles([t0, t1]);
        Pm4SteepnessControl wrong = Control(report, "wrongTarget_wrongTileAdt");
        Assert.True(wrong.Passed);
        Assert.True(wrong.DeltaDiff > 0.5);
    }

    [Fact]
    public void KnownNormalMcvtControlResolvesMver18VersusChunkSize4AndIdentifiesByte2()
    {
        byte[] adt = BuildSyntheticAdt(mverPayload: 18u, steepChunkX: 0, steepChunkY: 0, flatSlope: 0f, steepSlope: 1.5f);
        IReadOnlyList<MprrBlock16> blocks = BuildTileLeaves(smallChunkX: 0, smallChunkY: 0);

        Pm4SteepnessGeneralityReport report = Pm4SteepnessGeneralityProbe.AnalyzeTiles(
            [new Pm4SteepnessGeneralityProbe.TileInput("03_04", 3, 4, "development_03_04.pm4", "development_3_4.adt", false, blocks, adt)]);

        Assert.Equal(1, report.McnrResolution.MverChunkSizeCounts[4u]);
        Assert.Equal(1, report.McnrResolution.MverPayloadCounts[18u]);
        Assert.Equal(2, report.McnrResolution.DominantUpByte);
        Assert.Equal(2, report.McnrResolution.BestMcvtMatchByte);
        Assert.True(report.McnrResolution.Components[2].MaeAgainstMcvtNormalZ < 0.02);
        Assert.True(Control(report, "knownNormal_mcnrUpByte").Passed);
    }

    [Fact]
    public void MissingAndZeroByteCompanionAdtsAreCensusedWithoutCrash()
    {
        IReadOnlyList<MprrBlock16> blocks = BuildTileLeaves(smallChunkX: 0, smallChunkY: 0);
        var missing33_38 = new Pm4SteepnessGeneralityProbe.TileInput(
            "33_38", 33, 38, "development_33_38.pm4", null, false, blocks, null);
        var zero42_49 = new Pm4SteepnessGeneralityProbe.TileInput(
            "42_49", 42, 49, "development_42_49.pm4", "development_42_49.adt", true, blocks, null);

        Pm4SteepnessGeneralityReport report = Pm4SteepnessGeneralityProbe.AnalyzeTiles([missing33_38, zero42_49]);

        Assert.Equal(2, report.Corpus.TilesWithoutCompanionAdt);
        Assert.Equal(1, report.Corpus.TilesZeroByteCompanionAdt);
        Assert.False(report.Corpus.Tile33_38HasCompanionAdt);
        Assert.False(report.Corpus.Tile42_49HasCompanionAdt);
        Assert.True(Control(report, "fixture_missingOrZeroByteCompanion").Passed);
    }

    [Fact]
    public void ReportSerializesDeterministicallyWithoutNan()
    {
        IReadOnlyList<MprrBlock16> blocks = BuildTileLeaves(smallChunkX: 0, smallChunkY: 0);
        Pm4SteepnessGeneralityReport report = Pm4SteepnessGeneralityProbe.AnalyzeTiles(
            [new Pm4SteepnessGeneralityProbe.TileInput("33_38", 33, 38, "development_33_38.pm4", null, false, blocks, null)]);

        string json = JsonSerializer.Serialize(report);
        Assert.DoesNotContain("NaN", json, StringComparison.Ordinal);
        Assert.Null(report.Corpus.SmallSteepRate);
        Assert.Null(report.Corpus.EnrichmentRatio);
    }

    // ---------- Helpers ----------

    private static Pm4SteepnessControl Control(Pm4SteepnessGeneralityReport report, string name)
        => Assert.Single(report.Controls, c => c.Name == name);

    private static IReadOnlyList<MprrBlock16> BuildTileLeaves(int smallChunkX, int smallChunkY)
    {
        var blocks = new List<MprrBlock16>();
        int idx = 0;
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                int x0 = cx * 32;
                int y0 = cy * 32;
                if (cx == smallChunkX && cy == smallChunkY)
                {
                    // Subdivide into 2x2 leaves (256 leaves) so SmallCells > 0.
                    for (int sy = 0; sy < 32; sy += 2)
                    {
                        for (int sx = 0; sx < 32; sx += 2)
                        {
                            blocks.Add(new MprrBlock16(
                                idx++, 0, 0, 0xFFFF, 0,
                                (ushort)(x0 + sx), (ushort)(y0 + sy),
                                (ushort)(x0 + sx + 1), (ushort)(y0 + sy + 1),
                                MprrBlockKind.Leaf));
                        }
                    }
                }
                else
                {
                    blocks.Add(new MprrBlock16(
                        idx++, 0, 0, 0xFFFF, 0,
                        (ushort)x0, (ushort)y0, (ushort)(x0 + 31), (ushort)(y0 + 31),
                        MprrBlockKind.Leaf));
                }
            }
        }
        return blocks;
    }

    private static byte[] BuildSyntheticAdt(uint mverPayload, int steepChunkX, int steepChunkY, float flatSlope, float steepSlope)
    {
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms, Encoding.ASCII, leaveOpen: true);

        // MVER reversed FourCC = REVM, size = 4, payload = mverPayload
        WriteFourCc(bw, "MVER");
        bw.Write(4u);
        bw.Write(mverPayload);

        // Write 16x16 MCNK chunks (or subset covering 0..5)
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                float slope = (cx == steepChunkX && cy == steepChunkY) ? steepSlope : flatSlope;
                WriteMcnk(bw, cx, cy, slope);
            }
        }

        bw.Flush();
        return ms.ToArray();
    }

    private static void WriteMcnk(BinaryWriter bw, int cx, int cy, float slopeX)
    {
        int subSize = (8 + 145 * 4) + (8 + 145 * 3);
        WriteFourCc(bw, "MCNK");
        bw.Write((uint)(128 + subSize));

        byte[] header = new byte[128];
        BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(4, 4), cx);
        BinaryPrimitives.WriteInt32LittleEndian(header.AsSpan(8, 4), cy);
        bw.Write(header);

        // MCVT interleaved 145 floats: height(row, col) = col * OuterStep * slopeX
        WriteFourCc(bw, "MCVT");
        bw.Write((uint)(145 * 4));
        var heights = new float[145];
        for (int r = 0; r < 9; r++)
        {
            for (int c = 0; c < 9; c++)
                heights[17 * r + c] = c * OuterStep * slopeX;
        }
        foreach (float h in heights)
            bw.Write(h);

        // MCNR interleaved 145x3 signed bytes: (X, Y, Z) with upByte = +2
        float nz = 1f / MathF.Sqrt(1f + slopeX * slopeX);
        float nx = -slopeX * nz;
        sbyte sx = (sbyte)Math.Clamp(MathF.Round(nx * 127f), -127, 127);
        sbyte sy = 0;
        sbyte sz = (sbyte)Math.Clamp(MathF.Round(nz * 127f), -127, 127);

        WriteFourCc(bw, "MCNR");
        bw.Write((uint)(145 * 3));
        for (int i = 0; i < 145; i++)
        {
            bw.Write(sx);
            bw.Write(sy);
            bw.Write(sz);
        }
    }

    private static void WriteFourCc(BinaryWriter bw, string fourCc)
    {
        bw.Write((byte)fourCc[3]);
        bw.Write((byte)fourCc[2]);
        bw.Write((byte)fourCc[1]);
        bw.Write((byte)fourCc[0]);
    }
}
