using System.Buffers.Binary;
using System.Text.Json;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.Tests;

public sealed class DonorArchiveReaderTests
{
    private static string WriteArray(string root, long[] shape, int[] chunkShape, string dataType)
    {
        string path = Path.Combine(root, "array");
        Directory.CreateDirectory(path);
        var metadata = new
        {
            zarr_format = 3,
            node_type = "array",
            shape,
            chunk_grid = new
            {
                name = "regular",
                configuration = new { chunk_shape = chunkShape },
            },
            data_type = dataType,
            chunk_key_encoding = new
            {
                name = "default",
                configuration = new { separator = "/" },
            },
            codecs = new[] { new { name = "bytes", configuration = new { endian = "little" } } },
        };
        File.WriteAllText(
            Path.Combine(path, "zarr.json"),
            JsonSerializer.Serialize(metadata));
        return path;
    }

    [Fact]
    public void ReadPrefix_ReturnsChunkValues()
    {
        string root = Path.Combine(Path.GetTempPath(), $"donor-zarr-{Guid.NewGuid():N}");
        try
        {
            string path = WriteArray(root, [4, 4, 4, 4], [1, 1, 4, 4], "float32");
            string chunkPath = Path.Combine(path, "c", "1", "2", "0", "0");
            Directory.CreateDirectory(Path.GetDirectoryName(chunkPath)!);
            var bytes = new byte[16 * 4];
            for (int i = 0; i < 16; i++)
                BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4, 4), i + 0.5f);
            File.WriteAllBytes(chunkPath, bytes);

            DonorZarrArray array = DonorZarrArray.Open(path);
            Assert.Equal([4L, 4L, 4L, 4L], array.Shape);
            Assert.Equal([1, 1, 4, 4], array.ChunkShape);
            float[] values = Assert.IsType<float[]>(array.ReadPrefix([1, 2]));
            Assert.Equal(16, values.Length);
            Assert.Equal(0.5f, values[0]);
            Assert.Equal(15.5f, values[15]);
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void ReadPrefix_MissingChunkReturnsZeros()
    {
        string root = Path.Combine(Path.GetTempPath(), $"donor-zarr-{Guid.NewGuid():N}");
        try
        {
            string path = WriteArray(root, [4, 4, 4, 4], [1, 1, 4, 4], "float32");
            DonorZarrArray array = DonorZarrArray.Open(path);
            float[] values = Assert.IsType<float[]>(array.ReadPrefix([3, 3]));
            Assert.All(values, value => Assert.Equal(0f, value));
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void ReadSignal_ReturnsNullWhenKindAbsent()
    {
        string root = Path.Combine(Path.GetTempPath(), $"donor-archive-{Guid.NewGuid():N}");
        try
        {
            Assert.Null(DonorArchiveReader.ReadSignal(root, "rev", "Map", "mcvt", 1, 2));
            Assert.False(DonorArchiveReader.HasSignal(root, "rev", "Map", "mcvt", 1, 2));
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void ReadRagged_ParsesHeaderAndRows()
    {
        string root = Path.Combine(Path.GetTempPath(), $"donor-ragged-{Guid.NewGuid():N}");
        try
        {
            string path = Path.Combine(
                root, "revisions", "rev", "signals", "Map", "mddf", "tiles", "28_12.bin");
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            var data = new byte[8 + 72];
            BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(0, 4), 2);
            BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(4, 4), 36);
            for (int i = 0; i < 72; i++)
                data[8 + i] = (byte)i;
            File.WriteAllBytes(path, data);

            DonorRaggedPayload? payload = DonorArchiveReader.ReadRagged(
                root, "rev", "Map", "mddf", 12, 28);
            Assert.NotNull(payload);
            Assert.Equal(2, payload!.RowCount);
            Assert.Equal(36, payload.RowBytes);
            Assert.Equal(72, payload.Rows.Length);
            Assert.Equal(0, payload.Rows[0]);
            Assert.Equal(71, payload.Rows[71]);
            Assert.Null(DonorArchiveReader.ReadRagged(root, "rev", "Map", "mddf", 0, 0));
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }
}
