using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

/// <summary>Spec 305 A2: adjacent MCNK chunks must share identical edge elevations.</summary>
public sealed class Pm4AdtTerrainSeamTests
{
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
                    float leftEdge = left.BaseHeight + left.Heights[(row * 9) + 8];
                    float rightEdge = right.BaseHeight + right.Heights[row * 9];
                    float sourceLeftEdge = sourceLeft.BaseHeight + sourceLeft.Heights[(row * 9) + 8];
                    float sourceRightEdge = sourceRight.BaseHeight + sourceRight.Heights[row * 9];

                    // The exporter must reproduce the donor's authored seam exactly. A small
                    // non-zero seam in the donor is authored data, not an export defect.
                    Assert.InRange(MathF.Abs(leftEdge - rightEdge), 0f, 0.01f + MathF.Abs(sourceLeftEdge - sourceRightEdge));
                    Assert.InRange(MathF.Abs(leftEdge - sourceLeftEdge), 0f, 0.01f);
                    Assert.InRange(MathF.Abs(rightEdge - sourceRightEdge), 0f, 0.01f);
                    seamsChecked++;
                }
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
                    float leftEdge = left.BaseHeight + left.Heights[(row * 9) + 8];
                    float rightEdge = right.BaseHeight + right.Heights[row * 9];
                    Assert.InRange(MathF.Abs(leftEdge - rightEdge), 0f, 0.01f);
                    seamsChecked++;
                }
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
                        float leftEdge = left.BaseHeight + left.Heights[(row * 9) + 8];
                        float rightEdge = right.BaseHeight + right.Heights[row * 9];
                        float seam = MathF.Abs(leftEdge - rightEdge);

                        // Patched tiles keep the donor's authored seam; inferred tiles must be
                        // contiguous within 0.01 yd.
                        float tolerance = 0.01f;
                        if (donor is not null)
                        {
                            LkMcnkData dl = donor.Chunks[(cy * 16) + cx];
                            LkMcnkData dr = donor.Chunks[(cy * 16) + cx + 1];
                            tolerance += MathF.Abs(
                                (dl.BaseHeight + dl.Heights[(row * 9) + 8]) - (dr.BaseHeight + dr.Heights[row * 9]));
                        }

                        Assert.True(seam <= tolerance,
                            $"{Path.GetFileName(adt)} chunk ({cx},{cy}) row {row} seam={seam} tolerance={tolerance}");
                    }
                }
            }
        }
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
