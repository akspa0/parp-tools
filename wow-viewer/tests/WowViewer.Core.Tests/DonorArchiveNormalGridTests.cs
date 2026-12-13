using WowViewer.Core.Maps;
using WowViewer.Tool.Inspect;

/// <summary>
/// Spec 316 A12 T056: LK/Cata MCNR must decode into a non-flat normal_xyz grid,
/// with validity masks distinguishing real normals from the neutral fallback.
/// </summary>
public sealed class DonorArchiveNormalGridTests
{
    private static LkMcnkData ChunkWithNormals(byte[] normals) =>
        new() { IndexX = 0, IndexY = 0, Normals = normals };

    [Fact]
    public void LkMcnrProducesNonFlatNormalXyzGrid()
    {
        var normals = new byte[145 * 3];
        for (int i = 0; i < 145; i++)
        {
            // Vary the X component across samples; keep a valid up-ish Z.
            normals[i * 3 + 0] = unchecked((byte)(sbyte)((i % 127) - 63));
            normals[i * 3 + 1] = 0;
            normals[i * 3 + 2] = 127;
        }
        var chunks = new Dictionary<int, LkMcnkData> { [0] = ChunkWithNormals(normals) };

        (float[] xyz, byte[] mask) = DonorArchiveExportSupport.BuildLkNormalGrid(chunks);

        Assert.Equal(257 * 257 * 3, xyz.Length);
        Assert.Equal(257 * 257, mask.Length);
        Assert.Equal(145, mask.Count(value => value == 1));

        var distinctX = new HashSet<float>();
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] != 1)
                continue;
            distinctX.Add(xyz[i * 3]);
            Assert.True(xyz[(i * 3) + 2] > 0f, "decoded normals must keep a positive up component");
        }
        Assert.True(distinctX.Count > 1, "normal_xyz must not be flat when MCNR varies");
    }

    [Fact]
    public void RequiredDefaultKindsHasRawAdtButNotWholeWdtCustody()
    {
        HashSet<string> kinds = DonorArchiveExportSupport.RequiredDefaultKinds();

        Assert.Equal(31, kinds.Count); // 33 required minus raw_wdl/raw_wdt
        Assert.Contains("raw_adt", kinds);
        Assert.Contains("minimap_rgb", kinds);
        Assert.Contains("normal_xyz", kinds);
        Assert.Contains("mcnr", kinds);
        Assert.DoesNotContain("raw_wdl", kinds);
        Assert.DoesNotContain("raw_wdt", kinds);
        Assert.DoesNotContain("mcsh", kinds); // deferred by operator
    }

    [Fact]
    public void MissingMcnrLeavesNeutralFallbackUnmasked()
    {
        var chunks = new Dictionary<int, LkMcnkData>
        {
            [0] = ChunkWithNormals([]),
        };

        (float[] xyz, byte[] mask) = DonorArchiveExportSupport.BuildLkNormalGrid(chunks);

        Assert.All(mask, value => Assert.Equal(0, value));
        Assert.All(xyz, value => Assert.Equal(0f, value));
    }

    [Fact]
    public void UnwrittenRequiredKindsAreRecordedAbsentWithNamedReasons()
    {
        using var stream = new MemoryStream();
        var writer = new DonorArchiveExportSupport.FrameWriter(stream, "3_3_5", "lk-monolithic");
        HashSet<string> kinds = DonorArchiveExportSupport.RequiredDefaultKinds();

        // A kind already written for this tile must not be duplicated as absent.
        writer.WriteGrid("Kalimdor", 0, 0, "wdt_flags", "int32", [1],
            BitConverter.GetBytes(1), "p", "s");
        DonorArchiveExportSupport.RecordUnwrittenRequired(
            writer, "Kalimdor", 0, 0, "p", "s", kinds);

        // 33 required kinds = 31 requested + 2 opt-in custody; one already present.
        Assert.Equal(32, writer.Absent);
        Assert.Equal(33, writer.ByKind.Count);
        foreach (string kind in new[] { "height_257", "pm4_provenance", "raw_wdl", "raw_wdt" })
            Assert.True(writer.ByKind.ContainsKey(kind), kind);
    }
}
