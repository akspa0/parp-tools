using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

/// <summary>Spec 305 A2 / Epic 311 Slice H: adjacent MCNK chunks must share identical edge elevations.</summary>
public sealed class Pm4AdtTerrainSeamTests
{
    // LK MCVT is interleaved: outer vertex (row R, col C) is at flat index R*17 + C.
    private static int Outer(int row, int col) => (row * 17) + col;

    [Fact]
    public void ExportedAdjacentChunksShareEdgeElevations()
    {
        string? root = FindRoot();
        if (root is null) return;

        string dir = Path.Combine(root, "test_data", "development", "World", "Maps", "development");
        string pm4 = Path.Combine(dir, "development_14_50.pm4");
        string donor = Path.Combine(dir, "development_14_50.adt");
        if (!File.Exists(pm4) || !File.Exists(donor)) return;

        string work = Path.Combine(root, "specs", "305-pm4-investigation-regeneration", "evidence", "a2-seam-test");
        if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
        Directory.CreateDirectory(work);

        var exporter = new Pm4AdtTerrainExporter();
        exporter.Export(pm4, work, "development", 14, 50, donor, null);

        string adtPath = Path.Combine(work, "development_14_50.adt");
        var data = LkAdtReader.Read(File.ReadAllBytes(adtPath), null, null, 14, 50);
        var source = LkAdtReader.Read(File.ReadAllBytes(donor), null, null, 14, 50);
        Assert.Equal(256, data.Chunks.Count);

        int seamsChecked = 0;
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 15; cx++)
            {
                LkMcnkData left = data.Chunks[(cy * 16) + cx];
                LkMcnkData right = data.Chunks[(cy * 16) + cx + 1];
                LkMcnkData sourceLeft = source.Chunks[(cy * 16) + cx];
                LkMcnkData sourceRight = source.Chunks[(cy * 16) + cx + 1];
                for (int row = 0; row < 9; row++)
                {
                    float leftEdge = left.BaseHeight + left.Heights[Outer(row, 8)];
                    float rightEdge = right.BaseHeight + right.Heights[Outer(row, 0)];
                    float sourceLeftEdge = sourceLeft.BaseHeight + sourceLeft.Heights[Outer(row, 8)];
                    float sourceRightEdge = sourceRight.BaseHeight + sourceRight.Heights[Outer(row, 0)];

                    // The exporter must reproduce the donor's authored seam exactly. A small
                    // non-zero seam in the donor is authored data, not an export defect.
                    Assert.InRange(MathF.Abs(leftEdge - rightEdge), 0f, 0.01f + MathF.Abs(sourceLeftEdge - sourceRightEdge));
                    Assert.InRange(MathF.Abs(leftEdge - sourceLeftEdge), 0f, 0.01f);
                    Assert.InRange(MathF.Abs(rightEdge - sourceRightEdge), 0f, 0.01f);
                    seamsChecked++;
                }
            }

            // Slice H follow-up: cy-adjacent chunks share the row edge (outer row 8 vs row 0).
            for (int yChunk = 0; yChunk < 15; yChunk++)
            for (int cx = 0; cx < 16; cx++)
            for (int col = 0; col < 9; col++)
            {
                LkMcnkData top = data.Chunks[(yChunk * 16) + cx];
                LkMcnkData bottom = data.Chunks[((yChunk + 1) * 16) + cx];
                LkMcnkData sourceTop = source.Chunks[(yChunk * 16) + cx];
                LkMcnkData sourceBottom = source.Chunks[((yChunk + 1) * 16) + cx];
                float topEdge = top.BaseHeight + top.Heights[Outer(8, col)];
                float bottomEdge = bottom.BaseHeight + bottom.Heights[Outer(0, col)];
                float sourceTopEdge = sourceTop.BaseHeight + sourceTop.Heights[Outer(8, col)];
                float sourceBottomEdge = sourceBottom.BaseHeight + sourceBottom.Heights[Outer(0, col)];

                Assert.InRange(MathF.Abs(topEdge - bottomEdge), 0f, 0.01f + MathF.Abs(sourceTopEdge - sourceBottomEdge));
                Assert.InRange(MathF.Abs(topEdge - sourceTopEdge), 0f, 0.01f);
                Assert.InRange(MathF.Abs(bottomEdge - sourceBottomEdge), 0f, 0.01f);
                seamsChecked++;
            }
        }

        Assert.True(seamsChecked > 0);
        Directory.Delete(work, recursive: true);
    }

    [Fact]
    public void InferredChunksShareEdgeElevations()
    {
        string? root = FindRoot();
        if (root is null) return;

        string dir = Path.Combine(root, "test_data", "development", "World", "Maps", "development");
        string pm4 = Path.Combine(dir, "development_33_38.pm4");
        if (!File.Exists(pm4)) return;

        string work = Path.Combine(root, "specs", "305-pm4-investigation-regeneration", "evidence", "a2-seam-inferred");
        if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
        Directory.CreateDirectory(work);

        var exporter = new Pm4AdtTerrainExporter();
        exporter.Export(pm4, work, "development", 33, 38, null, null);

        string adtPath = Path.Combine(work, "development_33_38.adt");
        var data = LkAdtReader.Read(File.ReadAllBytes(adtPath), null, null, 33, 38);
        Assert.Equal(256, data.Chunks.Count);

        int seamsChecked = 0;
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 15; cx++)
            {
                LkMcnkData left = data.Chunks[(cy * 16) + cx];
                LkMcnkData right = data.Chunks[(cy * 16) + cx + 1];
                for (int row = 0; row < 9; row++)
                {
                    float leftEdge = left.BaseHeight + left.Heights[Outer(row, 8)];
                    float rightEdge = right.BaseHeight + right.Heights[Outer(row, 0)];
                    Assert.InRange(MathF.Abs(leftEdge - rightEdge), 0f, 0.01f);
                    seamsChecked++;
                }
            }

            for (int yChunk = 0; yChunk < 15; yChunk++)
            for (int cx = 0; cx < 16; cx++)
            for (int col = 0; col < 9; col++)
            {
                LkMcnkData top = data.Chunks[(yChunk * 16) + cx];
                LkMcnkData bottom = data.Chunks[((yChunk + 1) * 16) + cx];
                float topEdge = top.BaseHeight + top.Heights[Outer(8, col)];
                float bottomEdge = bottom.BaseHeight + bottom.Heights[Outer(0, col)];
                Assert.InRange(MathF.Abs(topEdge - bottomEdge), 0f, 0.01f);
                seamsChecked++;
            }
        }

        Assert.True(seamsChecked > 0);
        Directory.Delete(work, recursive: true);
    }

    [Fact]
    public void CommittedRegenerationFolderHasContiguousSeams()
    {
        string? root = FindRoot();
        if (root is null) return;

        string folder = Path.Combine(root, "specs", "305-pm4-investigation-regeneration", "evidence", "a2-output");
        if (!Directory.Exists(folder)) return;

        string sourceDir = Path.Combine(root, "test_data", "development", "World", "Maps", "development");
        foreach (string adt in Directory.EnumerateFiles(folder, "development_*.adt"))
        {
            var data = LkAdtReader.Read(File.ReadAllBytes(adt), null, null, 0, 0);
            Assert.Equal(256, data.Chunks.Count);

            string donorPath = Path.Combine(sourceDir, Path.GetFileName(adt));
            var donor = File.Exists(donorPath)
                ? LkAdtReader.Read(File.ReadAllBytes(donorPath), null, null, 0, 0)
                : null;

            for (int cy = 0; cy < 16; cy++)
            {
                for (int cx = 0; cx < 15; cx++)
                {
                    LkMcnkData left = data.Chunks[(cy * 16) + cx];
                    LkMcnkData right = data.Chunks[(cy * 16) + cx + 1];
                    for (int row = 0; row < 9; row++)
                    {
                        float leftEdge = left.BaseHeight + left.Heights[Outer(row, 8)];
                        float rightEdge = right.BaseHeight + right.Heights[Outer(row, 0)];
                        float seam = MathF.Abs(leftEdge - rightEdge);

                        // Patched tiles keep the donor's authored seam; inferred tiles must be
                        // contiguous within 0.01 yd.
                        float tolerance = 0.01f;
                        if (donor is not null)
                        {
                            LkMcnkData dl = donor.Chunks[(cy * 16) + cx];
                            LkMcnkData dr = donor.Chunks[(cy * 16) + cx + 1];
                            tolerance += MathF.Abs(
                                (dl.BaseHeight + dl.Heights[Outer(row, 8)]) - (dr.BaseHeight + dr.Heights[Outer(row, 0)]));
                        }

                        Assert.True(seam <= tolerance,
                            $"{Path.GetFileName(adt)} chunk ({cx},{cy}) row {row} seam={seam} tolerance={tolerance}");
                    }
                }
            }

            for (int cy = 0; cy < 15; cy++)
            {
                for (int cx = 0; cx < 16; cx++)
                {
                    LkMcnkData top = data.Chunks[(cy * 16) + cx];
                    LkMcnkData bottom = data.Chunks[((cy + 1) * 16) + cx];
                    for (int col = 0; col < 9; col++)
                    {
                        float topEdge = top.BaseHeight + top.Heights[Outer(8, col)];
                        float bottomEdge = bottom.BaseHeight + bottom.Heights[Outer(0, col)];
                        float seam = MathF.Abs(topEdge - bottomEdge);

                        float tolerance = 0.01f;
                        if (donor is not null)
                        {
                            LkMcnkData dt = donor.Chunks[(cy * 16) + cx];
                            LkMcnkData db = donor.Chunks[((cy + 1) * 16) + cx];
                            tolerance += MathF.Abs(
                                (dt.BaseHeight + dt.Heights[Outer(8, col)]) -
                                (db.BaseHeight + db.Heights[Outer(0, col)]));
                        }

                        Assert.True(seam <= tolerance,
                            $"{Path.GetFileName(adt)} chunk ({cx},{cy}) col {col} seam={seam} tolerance={tolerance}");
                    }
                }
            }
        }
    }

    [Fact]
    public void VerifierDetectsAndStitcherClosesAcrossTileSeams()
    {
        string? root = FindRoot();
        if (root is null) return;

        string dir = Path.Combine(root, "test_data", "development", "World", "Maps", "development");
        string wdl = Path.Combine(root, "test_data", "original_development", "World", "Maps", "development", "development.wdl");
        string work = Path.Combine(root, "output", "tmp", "slice-h-stitch-test");
        if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
        Directory.CreateDirectory(work);

        var exporter = new Pm4AdtTerrainExporter();
        exporter.Export(Path.Combine(dir, "development_33_37.pm4"), work, "development", 33, 37, null, wdl);
        exporter.Export(Path.Combine(dir, "development_33_38.pm4"), work, "development", 33, 38, null, wdl);

        var generated = new HashSet<string>(StringComparer.Ordinal) { "33_37", "33_38" };
        Pm4AdtEdgeContinuityReport before = Pm4AdtEdgeContinuityVerifier.Verify(work, "development", generated);
        Assert.Equal(2, before.GeneratedTiles);
        Assert.True(before.AcrossTotal.Edges > 0);
        Assert.True(before.TilesFailed > 0, "freshly exported neighbours must start with an across-tile seam");

        string[] paths = Directory.GetFiles(work, "development_*.adt").OrderBy(static p => p).ToArray();
        string[] hashesBefore = paths.Select(p => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(p)))).ToArray();

        Pm4TileBoundaryStitchResult dry =
            Pm4TileBoundaryStitcher.StitchDirectory(work, "development", generated, apply: false);
        Assert.True(dry.VerticesChanged > 0);
        string[] hashesAfterDry = paths.Select(p => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(p)))).ToArray();
        Assert.Equal(hashesBefore, hashesAfterDry); // dry run must not touch a single byte

        Pm4TileBoundaryStitchResult applied =
            Pm4TileBoundaryStitcher.StitchDirectory(work, "development", generated, apply: true);
        Assert.Equal(dry.VerticesChanged, applied.VerticesChanged);

        Pm4AdtEdgeContinuityReport after = Pm4AdtEdgeContinuityVerifier.Verify(work, "development", generated);
        Assert.Equal(0, after.TilesFailed);
        Assert.True(after.AcrossTotal.MaxFailDz <= 0.01);
        Assert.True(after.AcrossTotal.MaxFailDz < before.AcrossTotal.MaxFailDz);

        Directory.Delete(work, recursive: true);
    }

    [Fact]
    public void StitcherIsIdempotent()
    {
        string? root = FindRoot();
        if (root is null) return;

        string work = Path.Combine(root, "output", "tmp", "slice-h-idempotence-test");
        if (Directory.Exists(work)) Directory.Delete(work, recursive: true);
        Directory.CreateDirectory(work);

        // Y-edge pair from proof-folder tile (35,29) that drifted across 10+ passes:
        // chunk (0,15) base=0 abs=0.0682235211133957 meets chunk (0,0) base=0.448947
        // abs=0.0682235062122345. The base+relative float round-trip is not idempotent
        // when the two base heights differ, so a naive stitcher converges geometrically.
        float[] topMcvt = new float[145];
        float[] bottomMcvt = new float[145];
        Array.Fill(topMcvt, 0.0682235211133957f);
        Array.Fill(bottomMcvt, -0.3807235f);
        File.WriteAllBytes(Path.Combine(work, "development_0_0.adt"), MakeMinimalAdt(0, 15, 0f, topMcvt));
        File.WriteAllBytes(Path.Combine(work, "development_0_1.adt"), MakeMinimalAdt(0, 0, 0.448947f, bottomMcvt));

        var generated = new HashSet<string>(StringComparer.Ordinal) { "0_0", "0_1" };
        string[] paths = Directory.GetFiles(work, "development_*.adt").OrderBy(static p => p).ToArray();
        Assert.Equal(2, paths.Length);

        Pm4TileBoundaryStitcher.StitchDirectory(work, "development", generated, apply: true);
        string[] afterFirst = paths.Select(p => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(p)))).ToArray();

        Pm4TileBoundaryStitcher.StitchDirectory(work, "development", generated, apply: true);
        string[] afterSecond = paths.Select(p => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(p)))).ToArray();

        Assert.Equal(afterFirst, afterSecond);

        Directory.Delete(work, recursive: true);
    }

    private static byte[] MakeMinimalAdt(int cx, int cy, float baseHeight, float[] mcvt)
    {
        const int chunkSize = 0x80 + (145 * 4);
        byte[] bytes = new byte[8 + chunkSize];
        Encoding.ASCII.GetBytes("MCNK").CopyTo(bytes, 0);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(4, 4), chunkSize);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(8 + 4, 4), cx);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(8 + 8, 4), cy);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(8 + 0x14, 4), 0x80);
        BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(8 + 0x70, 4), baseHeight);
        for (int i = 0; i < mcvt.Length; i++)
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(8 + 0x80 + (i * 4), 4), mcvt[i]);
        return bytes;
    }

    private static string? FindRoot()
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "WowViewer.slnx"))) return current.FullName;
            current = current.Parent;
        }
        return null;
    }
}
