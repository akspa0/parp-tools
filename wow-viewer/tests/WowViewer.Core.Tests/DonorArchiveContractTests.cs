using System.Buffers.Binary;
using System.Text.Json;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 323 T011: the C# side of the zarr v3 layout + address grammar contract.
/// The contract document is
/// <c>wow-viewer/specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md</c>.
/// </summary>
public sealed class DonorArchiveContractTests
{
    private const string ContractRef =
        "specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md";

    private static string FindWowViewerRoot()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "WowViewer.slnx")))
                return dir.FullName;
            dir = dir.Parent;
        }
        throw new DirectoryNotFoundException("could not locate the wow-viewer root (WowViewer.slnx)");
    }

    [Fact]
    public void ContractDocument_NamesLayoutAndGrammar()
    {
        string root = FindWowViewerRoot();
        string path = Path.Combine(root, ContractRef);
        Assert.True(File.Exists(path), $"contract document missing: {path}");
        string text = File.ReadAllText(path);
        foreach (string token in new[]
        {
            "zarr_format",
            "node_type",
            "chunk_grid",
            "chunk_key_encoding",
            "codecs",
            "fill_value",
            "<build_id>/<map>/<tile_x>_<tile_y>/<chunk>/<kind>[#<cell>]",
            "[64, 64, 256, 256, 4]",
            "33 required",
            "6 derived-optional",
            "26 deferred",
        })
        {
            Assert.Contains(token, text);
        }
    }

    [Fact]
    public void Readers_ReferenceTheContract()
    {
        string root = FindWowViewerRoot();
        string maps = Path.Combine(root, "src", "core", "WowViewer.Core.IO", "Maps");
        string addressCs = File.ReadAllText(Path.Combine(maps, "DonorArchiveAddress.cs"));
        string readerCs = File.ReadAllText(Path.Combine(maps, "DonorArchiveReader.cs"));
        Assert.Contains(ContractRef, addressCs);
        Assert.Contains(ContractRef, readerCs);
    }

    [Fact]
    public void AddressGrammar_MatchesContract()
    {
        DonorArchiveAddress canonical = DonorArchiveAddress.Parse(
            "3_0_1_8303/Northrend/12_28/53/mcvt");
        Assert.Equal("3_0_1_8303/Northrend/12_28/53/mcvt", canonical.ToString());
        Assert.Equal(new[] { 28, 12, 53 }, canonical.ResolveIndex());

        DonorArchiveAddress rowCol = DonorArchiveAddress.Parse(
            "3_0_1_8303/Northrend/12_28/3,5/mcvt");
        Assert.Equal(53, rowCol.Chunk);
        Assert.Equal(canonical.ToString(), rowCol.ToString());

        DonorArchiveAddress tileLevel = DonorArchiveAddress.Parse(
            "3_0_1_8303/Northrend/12_28/-/height_257");
        Assert.Null(tileLevel.Chunk);
        Assert.Equal(new[] { 28, 12 }, tileLevel.ResolveIndex());

        DonorArchiveAddress cell = DonorArchiveAddress.Parse(
            "3_0_1_8303/Northrend/12_28/53/liquid_present#7");
        Assert.Equal(7, cell.Cell);
        Assert.Equal(new[] { 28, 12, 53, 7 }, cell.ResolveIndex());

        foreach (string bad in new[]
        {
            "",
            "3_0_1_8303/Northrend/12_28/mcvt",
            "3_0_1_8303/Northrend/64_28/53/mcvt",
            "3_0_1_8303/Northrend/12_28/256/mcvt",
            "3_0_1_8303/Northrend/12_28/16,0/mcvt",
            "3.0.1.8303/Northrend/12_28/53/mcvt",
            "3_0_1_8303/Northrend/12_28/53/mcvt#81",
        })
        {
            Assert.False(DonorArchiveAddress.TryParse(bad, out _, out _), bad);
        }
    }

    [Fact]
    public void ZarrLayout_ChunkKeyAndMetadata_MatchesContract()
    {
        string root = Path.Combine(Path.GetTempPath(), $"donor-contract-{Guid.NewGuid():N}");
        try
        {
            string path = Path.Combine(root, "alpha_256");
            Directory.CreateDirectory(path);
            var metadata = new
            {
                zarr_format = 3,
                node_type = "array",
                shape = new long[] { 64, 64, 256, 256, 4 },
                chunk_grid = new
                {
                    name = "regular",
                    configuration = new { chunk_shape = new[] { 1, 1, 256, 256, 4 } },
                },
                data_type = "float32",
                chunk_key_encoding = new
                {
                    name = "default",
                    configuration = new { separator = "/" },
                },
                codecs = new object[]
                {
                    new { name = "bytes", configuration = new { endian = "little" } },
                    new { name = "zstd", configuration = new { level = 3 } },
                },
                fill_value = 0,
            };
            File.WriteAllText(
                Path.Combine(path, "zarr.json"),
                JsonSerializer.Serialize(metadata));

            // The contract chunk key is c/<c0>/<c1>/... (one coordinate per array
            // axis, so 5 for alpha_256); write one uncompressed chunk at
            // c/1/2/0/0/0 and read it back through the C# reader.
            string chunkPath = Path.Combine(path, "c", "1", "2", "0", "0", "0");
            Directory.CreateDirectory(Path.GetDirectoryName(chunkPath)!);
            int count = 1 * 1 * 256 * 256 * 4;
            var bytes = new byte[count * 4];
            for (int i = 0; i < count; i++)
                BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4, 4), i + 0.5f);
            File.WriteAllBytes(chunkPath, bytes);

            // Re-open with the bytes-only codec so the raw chunk is read directly.
            metadata = new
            {
                zarr_format = 3,
                node_type = "array",
                shape = new long[] { 64, 64, 256, 256, 4 },
                chunk_grid = new
                {
                    name = "regular",
                    configuration = new { chunk_shape = new[] { 1, 1, 256, 256, 4 } },
                },
                data_type = "float32",
                chunk_key_encoding = new
                {
                    name = "default",
                    configuration = new { separator = "/" },
                },
                codecs = new object[]
                {
                    new { name = "bytes", configuration = new { endian = "little" } },
                },
                fill_value = 0,
            };
            File.WriteAllText(
                Path.Combine(path, "zarr.json"),
                JsonSerializer.Serialize(metadata));

            Assert.True(File.Exists(chunkPath), $"chunk missing: {chunkPath}");
            Assert.Equal(count * 4, new FileInfo(chunkPath).Length);
            DonorZarrArray array = DonorZarrArray.Open(path);
            Assert.Equal(new long[] { 64, 64, 256, 256, 4 }, array.Shape);
            Assert.Equal(new[] { 1, 1, 256, 256, 4 }, array.ChunkShape);
            float[] values = Assert.IsType<float[]>(array.ReadPrefix([1, 2]));
            Assert.Equal(count, values.Length);
            Assert.Equal(0.5f, values[0]);
            Assert.Equal(count - 0.5f, values[count - 1]);
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void BuildIdRegex_MatchesPythonContract()
    {
        string root = FindWowViewerRoot();
        string addressCs = File.ReadAllText(
            Path.Combine(root, "src", "core", "WowViewer.Core.IO", "Maps", "DonorArchiveAddress.cs"));
        string contractsPy = File.ReadAllText(
            Path.Combine(root, "data-harvester", "src", "harvester", "v316", "contracts.py"));
        const string pattern = "^[0-9a-z]+(?:_[0-9a-z]+){2,3}$";
        Assert.Contains(pattern, addressCs);
        Assert.Contains(pattern, contractsPy);
    }
}
