using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.IO.Lk;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using Xunit;

namespace WowViewer.Core.Tests;

/// <summary>
/// Runs the viewer's own MCNK parser (<see cref="Mcnk"/>) over ADTs produced by
/// <see cref="LkAdtWriter"/>, so a writer/parser convention mismatch fails here instead of
/// hanging the viewer.
/// </summary>
public sealed class AdtViewerParserReadTests
{
    [Fact]
    public void FreshBlankAdtParsesWithTheViewerMcnkParser()
    {
        LkAdtData blank = BlankAdtFactory.CreateBlank("development", 36, 20);
        byte[] bytes = LkAdtWriter.Build(blank);
        AssertParses(bytes, expectedChunks: 256);
    }

    [Fact]
    public void TransferredNoAdtOutputParsesWithTheViewerMcnkParser()
    {
        string path = Path.Combine(
            FindRepositoryRoot(),
            "wow-viewer", "output", "exports", "donor-brush-matcher",
            "us2b-no-adt-transfer", "development_36_20.adt");
        if (!File.Exists(path))
            return; // bounded run not present in this checkout

        AssertParses(File.ReadAllBytes(path), expectedChunks: 256);
    }

    private static void AssertParses(byte[] bytes, int expectedChunks)
    {
        int parsed = 0;
        for (int i = 0; i + 8 <= bytes.Length;)
        {
            string tag = Encoding.ASCII.GetString(bytes, i, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(i + 4));
            if (size < 0 || i + 8 + size > bytes.Length)
                break;

            if (tag == "KNCM")
            {
                byte[] payload = bytes.AsSpan(i + 8, size).ToArray();
                var mcnk = new Mcnk(payload);

                Assert.True(
                    mcnk.SubchunkWalkConsumedExactly,
                    $"chunk {parsed}: sub-chunk walk did not consume the payload exactly " +
                    $"(rule={mcnk.AdvanceRuleUsed}, unknown=[{string.Join(",", mcnk.UnknownSubchunks)}])");
                Assert.NotNull(mcnk.Heightmap);
                Assert.True(mcnk.Heightmap!.Length >= 145, $"chunk {parsed}: heightmap has {mcnk.Heightmap.Length} floats");
                Assert.NotNull(mcnk.McnrData);
                Assert.Single(mcnk.TextureLayers);
                parsed++;
            }

            i += 8 + size;
        }

        Assert.Equal(expectedChunks, parsed);
    }

    private static string FindRepositoryRoot()
    {
        string? dir = AppContext.BaseDirectory;
        while (!string.IsNullOrEmpty(dir))
        {
            if (Directory.Exists(Path.Combine(dir, "wow-viewer", "src")))
                return dir;
            dir = Path.GetDirectoryName(dir);
        }

        return Directory.GetCurrentDirectory();
    }
}
