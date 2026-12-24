using System.Buffers.Binary;
using System.Text;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class NpyWriterTests
{
    [Fact]
    public void Write2D_EmitsValidNumPyV10HeaderAndLittleEndianFloat32Payload()
    {
        float[,] data = new float[3, 4]
        {
            { 0.0f, 1.5f, -2.25f, 42.0f },
            { 3.125f, -0.5f, 100.0f, 0.25f },
            { -99.75f, 7.0f, 8.5f, 9.125f },
        };

        using MemoryStream ms = new();
        NpyWriter.Write(ms, data);
        byte[] bytes = ms.ToArray();

        Assert.True(bytes.Length > 64);
        Assert.Equal(new byte[] { 0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y' }, bytes[..6]);
        Assert.Equal(1, bytes[6]); // major version
        Assert.Equal(0, bytes[7]); // minor version

        ushort headerLen = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(8, 2));
        int totalHeaderSize = 10 + headerLen;
        Assert.Equal(0, totalHeaderSize % 64);
        Assert.Equal((byte)'\n', bytes[totalHeaderSize - 1]);

        string headerText = Encoding.ASCII.GetString(bytes, 10, headerLen);
        Assert.Contains("'descr': '<f4'", headerText, StringComparison.Ordinal);
        Assert.Contains("'fortran_order': False", headerText, StringComparison.Ordinal);
        Assert.Contains("'shape': (3, 4)", headerText, StringComparison.Ordinal);

        int expectedPayloadBytes = 3 * 4 * sizeof(float);
        Assert.Equal(totalHeaderSize + expectedPayloadBytes, bytes.Length);

        int offset = totalHeaderSize;
        for (int y = 0; y < 3; y++)
        {
            for (int x = 0; x < 4; x++)
            {
                float actual = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(offset, sizeof(float)));
                Assert.Equal(data[y, x], actual);
                offset += sizeof(float);
            }
        }
    }

    [Fact]
    public void Write3D_EmitsValidNumPyV10HeaderAndLittleEndianFloat32Payload()
    {
        float[,,] data = new float[2, 3, 4];
        float counter = -10.5f;
        for (int y = 0; y < 2; y++)
        {
            for (int x = 0; x < 3; x++)
            {
                for (int c = 0; c < 4; c++)
                {
                    data[y, x, c] = counter;
                    counter += 0.75f;
                }
            }
        }

        using MemoryStream ms = new();
        NpyWriter.Write(ms, data);
        byte[] bytes = ms.ToArray();

        Assert.Equal(new byte[] { 0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y' }, bytes[..6]);
        Assert.Equal(1, bytes[6]);
        Assert.Equal(0, bytes[7]);

        ushort headerLen = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(8, 2));
        int totalHeaderSize = 10 + headerLen;
        Assert.Equal(0, totalHeaderSize % 64);
        Assert.Equal((byte)'\n', bytes[totalHeaderSize - 1]);

        string headerText = Encoding.ASCII.GetString(bytes, 10, headerLen);
        Assert.Contains("'descr': '<f4'", headerText, StringComparison.Ordinal);
        Assert.Contains("'fortran_order': False", headerText, StringComparison.Ordinal);
        Assert.Contains("'shape': (2, 3, 4)", headerText, StringComparison.Ordinal);

        Assert.Equal(totalHeaderSize + (2 * 3 * 4 * sizeof(float)), bytes.Length);

        int offset = totalHeaderSize;
        for (int y = 0; y < 2; y++)
        {
            for (int x = 0; x < 3; x++)
            {
                for (int c = 0; c < 4; c++)
                {
                    float actual = BinaryPrimitives.ReadSingleLittleEndian(bytes.AsSpan(offset, sizeof(float)));
                    Assert.Equal(data[y, x, c], actual);
                    offset += sizeof(float);
                }
            }
        }
    }
}
