using System;

namespace WowViewer.Core.IO.Blp;

/// <summary>
/// 64x64 endpoint-pair field extracted from a 256x256 authored minimap's raw mip-0 DXT1 blocks
/// (Wayfinder T1). Each 4x4 pixel block stores two RGB565 endpoints (c0, c1) and sixteen 2-bit
/// indices; this field exposes the raw endpoint colours, their normalized RGB contrast, and the
/// normalized Shannon entropy of the index distribution without decoding to RGB.
/// </summary>
public sealed class Dxt1EndpointField
{
    public const int BlocksPerAxis = 64;
    public const int BlockBytes = 8;
    public const int ExpectedBlockBytes = BlocksPerAxis * BlocksPerAxis * BlockBytes;

    public ushort[,] C0 { get; }
    public ushort[,] C1 { get; }
    public float[,] Contrast { get; }
    public float[,] IndexEntropy { get; }

    private Dxt1EndpointField(ushort[,] c0, ushort[,] c1, float[,] contrast, float[,] indexEntropy)
    {
        C0 = c0;
        C1 = c1;
        Contrast = contrast;
        IndexEntropy = indexEntropy;
    }

    public static Dxt1EndpointField FromRawBlocks(byte[] blocks)
    {
        ArgumentNullException.ThrowIfNull(blocks);
        if (blocks.Length != ExpectedBlockBytes)
            throw new ArgumentException($"Expected {ExpectedBlockBytes} raw DXT1 block bytes, got {blocks.Length}.", nameof(blocks));

        var c0 = new ushort[BlocksPerAxis, BlocksPerAxis];
        var c1 = new ushort[BlocksPerAxis, BlocksPerAxis];
        var contrast = new float[BlocksPerAxis, BlocksPerAxis];
        var indexEntropy = new float[BlocksPerAxis, BlocksPerAxis];

        for (int by = 0; by < BlocksPerAxis; by++)
        {
            for (int bx = 0; bx < BlocksPerAxis; bx++)
            {
                int o = ((by * BlocksPerAxis) + bx) * BlockBytes;
                ushort hi = (ushort)(blocks[o] | (blocks[o + 1] << 8));
                ushort lo = (ushort)(blocks[o + 2] | (blocks[o + 3] << 8));
                uint indices = (uint)(blocks[o + 4]
                    | (blocks[o + 5] << 8)
                    | (blocks[o + 6] << 16)
                    | (blocks[o + 7] << 24));

                c0[by, bx] = hi;
                c1[by, bx] = lo;

                (int r0, int g0, int b0) = ExpandRgb565(hi);
                (int r1, int g1, int b1) = ExpandRgb565(lo);
                contrast[by, bx] = (Math.Abs(r0 - r1) + Math.Abs(g0 - g1) + Math.Abs(b0 - b1)) / (3f * 255f);

                var counts = new int[4];
                for (int p = 0; p < 16; p++)
                    counts[(int)((indices >> (p * 2)) & 0x3)]++;

                double entropyBits = 0.0;
                for (int k = 0; k < 4; k++)
                {
                    if (counts[k] == 0)
                        continue;
                    double p = counts[k] / 16.0;
                    entropyBits -= p * Math.Log2(p);
                }

                indexEntropy[by, bx] = (float)(entropyBits / 2.0); // max 2 bits per index
            }
        }

        return new Dxt1EndpointField(c0, c1, contrast, indexEntropy);
    }

    private static (int R, int G, int B) ExpandRgb565(ushort c)
    {
        int r = (c >> 11) & 0x1F;
        int g = (c >> 5) & 0x3F;
        int b = c & 0x1F;
        r = (r << 3) | (r >> 2);
        g = (g << 2) | (g >> 4);
        b = (b << 3) | (b >> 2);
        return (r, g, b);
    }
}
