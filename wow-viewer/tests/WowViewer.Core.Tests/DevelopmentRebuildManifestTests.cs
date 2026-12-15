using System.Text.Json;
using Parquet;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// T020: the Spec 317 rebuild manifest. <c>run.json</c> carries the header; <c>manifest.parquet</c>
/// carries one row per output tile with the contract's §3 columns.
/// </summary>
public sealed class DevelopmentRebuildManifestTests
{
    [Fact]
    public void NewRunIdIsA26CharCrockfordUlid()
    {
        string id = DevelopmentRebuildManifest.NewRunId();
        Assert.Equal(26, id.Length);
        Assert.All(id, c => Assert.Contains(c, "0123456789ABCDEFGHJKMNPQRSTVWXYZ"));
    }

    [Fact]
    public void DirectoryFingerprintIsStableAndContentSensitive()
    {
        string work = NewWorkDirectory();
        try
        {
            File.WriteAllText(Path.Combine(work, "a.txt"), "one");
            string first = DevelopmentRebuildManifest.DirectoryFingerprint(work);
            string second = DevelopmentRebuildManifest.DirectoryFingerprint(work);
            Assert.Equal(first, second);

            File.WriteAllText(Path.Combine(work, "a.txt"), "longer content");
            Assert.NotEqual(first, DevelopmentRebuildManifest.DirectoryFingerprint(work));
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void ManifestParquetRoundTripsOneRow()
    {
        string work = NewWorkDirectory();
        try
        {
            string path = Path.Combine(work, "manifest.parquet");
            var rows = new[]
            {
                new RebuildManifestRow(
                    0, 0, "rebuilt", null, "depth",
                    "depthanything-v2-comfyui@depth_anything_v2_vitl", 0.9f, "accepted", "",
                    "unavailable", 256, 0, 0, 256, 0, 0f, true, false, new string('a', 64),
                    new string('b', 64)),
            };
            DevelopmentRebuildManifest.WriteManifestParquet(path, rows);

            using FileStream stream = File.OpenRead(path);
            using ParquetReader reader = ParquetReader.CreateAsync(stream).GetAwaiter().GetResult();
            Assert.Equal(1, reader.RowGroupCount);
            using ParquetRowGroupReader group = reader.OpenRowGroupReader(0);
            Assert.Equal(1, (int)group.RowCount);
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void RunJsonCarriesTheHeaderFields()
    {
        string work = NewWorkDirectory();
        try
        {
            string path = Path.Combine(work, "run.json");
            var header = new RebuildRunHeader(
                "01M9SN0GTYZ1AS1Q2WZV6P652Y",
                "2026-12-14T00:00:00Z",
                "2026-12-14T00:00:01Z",
                "minimap",
                "base",
                "",
                "model",
                null,
                "1.0",
                new Dictionary<string, string> { ["out"] = "x" },
                new Dictionary<string, int> { ["written"] = 1 });
            DevelopmentRebuildManifest.WriteRunJson(path, header);

            using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
            Assert.Equal(
                "01M9SN0GTYZ1AS1Q2WZV6P652Y",
                document.RootElement.GetProperty("run_id").GetString());
            Assert.Equal(
                1,
                document.RootElement.GetProperty("counts").GetProperty("written").GetInt32());
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    private static string NewWorkDirectory()
    {
        string path = Path.Combine(
            Path.GetTempPath(), "wowviewer-317-manifest-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }
}
