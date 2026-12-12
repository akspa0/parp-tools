using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Tool.Inspect;

namespace WowViewer.Core.Tests;

/// <summary>
/// T017: <c>brush-group</c> CLI contract. A synthetic ledger must produce a proposed brush library
/// and a grouped ledger with <c>brushId</c> stamped only on member rows, byte-identical across runs.
/// </summary>
public sealed class DonorBrushGroupSupportTests
{
    [Fact]
    public void GroupEmitsLibraryAndStampsMembersDeterministically()
    {
        string root = Path.Combine(AppContext.BaseDirectory, $"brush-group-{Guid.NewGuid():N}");
        try
        {
            Directory.CreateDirectory(root);
            string ledger = Path.Combine(root, "cell-matches.json");
            File.WriteAllBytes(ledger, BuildLedger());

            string out1 = Path.Combine(root, "out1");
            string out2 = Path.Combine(root, "out2");
            Assert.Equal(0, DonorBrushGroupSupport.Run(["--ledger", ledger, "--out", out1]));
            Assert.Equal(0, DonorBrushGroupSupport.Run(["--ledger", ledger, "--out", out2]));

            byte[] library1 = File.ReadAllBytes(Path.Combine(out1, "brush-library.json"));
            byte[] library2 = File.ReadAllBytes(Path.Combine(out2, "brush-library.json"));
            Assert.Equal(library1, library2);

            byte[] grouped1 = File.ReadAllBytes(Path.Combine(out1, "cell-matches-grouped.json"));
            byte[] grouped2 = File.ReadAllBytes(Path.Combine(out2, "cell-matches-grouped.json"));
            Assert.Equal(grouped1, grouped2);

            using var library = JsonDocument.Parse(library1);
            Assert.Equal("proposed", library.RootElement.GetProperty("state").GetString());
            var brushes = library.RootElement.GetProperty("brushes");
            Assert.Equal(1, brushes.GetArrayLength());
            var brush = brushes[0];
            string brushId = brush.GetProperty("brushId").GetString()!;
            Assert.Equal(3, brush.GetProperty("members").GetArrayLength());
            Assert.True(brush.GetProperty("edgeContinuity").GetBoolean());
            Assert.Equal("donor", brush.GetProperty("provenanceLevel").GetString());

            using var grouped = JsonDocument.Parse(grouped1);
            var rows = grouped.RootElement.GetProperty("rows");
            Assert.Equal(brushId, rows[0].GetProperty("brushId").GetString());
            Assert.Equal(brushId, rows[1].GetProperty("brushId").GetString());
            Assert.Equal(brushId, rows[2].GetProperty("brushId").GetString());
            Assert.Equal(JsonValueKind.Null, rows[3].GetProperty("brushId").ValueKind);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    private static byte[] BuildLedger()
    {
        var rows = new[]
        {
            new DonorBrushMatchSupport.SweepRow(
                "0_0", 0, 0, null, "Donor", "3_5", 0, 0, null,
                "identity", 1f, 0f, 0.1f, null, 0.8f, "unique",
                [10, 20, 30, 40, 25], 1, 1, null),
            new DonorBrushMatchSupport.SweepRow(
                "0_0", 1, 0, null, "Donor", "3_5", 1, 0, null,
                "identity", 1f, 0f, 0.1f, null, 0.8f, "unique",
                [20, 50, 40, 60, 35], 1, 1, null),
            new DonorBrushMatchSupport.SweepRow(
                "0_0", 2, 0, null, null, null, null, null,
                null, null, null, null, null, null, null, "ambiguous",
                [50, 70, 60, 80, 45], 2, 0,
                new[] { new CellCandidate("Donor", 50, 80, DonorDihedralTransform.Identity, 0.1f, 1f, 0f) }),
            new DonorBrushMatchSupport.SweepRow(
                "0_0", 3, 0, null, null, null, null, null,
                null, null, null, null, null, null, null, "absent",
                [0, 0, 0, 0, 0], 0, 0, null),
        };
        var summary = new DonorBrushMatchSupport.SweepSummary(4, 0, 1, 1, 2, 2, 0);
        var histogram = new SortedDictionary<string, int>(StringComparer.Ordinal) { ["identity"] = 2 };
        return DonorBrushMatchSupport.SerializeLedger(
            new DonorBrushMatchSupport.SweepResult(rows, summary, histogram));
    }
}
