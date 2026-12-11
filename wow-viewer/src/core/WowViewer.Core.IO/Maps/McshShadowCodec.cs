using System;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Converts between the viewer's expanded 64x64 MCSH shadow texels (4096 bytes, 0 = lit,
/// 255 = shadowed) and the on-disk LK MCSH bitmask (64 rows x 8 bytes = 512 bytes, bit set =
/// shadowed). <see cref="AdtTextureChunkReader"/> expands the bitmask for the viewer; the
/// <see cref="LkAdtWriter"/> expects the raw bitmask. Any path that feeds a reader-decoded
/// shadow map back into the writer must pack it first or the MCSH subchunk is written with a
/// 4096-byte payload instead of the canonical 512-byte LK layout.
/// </summary>
public static class McshShadowCodec
{
    public const int ExpandedSize = 64 * 64;   // 4096
    public const int LkBitmaskSize = 64 * 8;   // 512

    /// <summary>
    /// Packs an expanded 4096-byte shadow map into the 512-byte LK bitmask. Returns an empty
    /// array when the input is null or too short (no shadow signal). Bit order matches
    /// <see cref="AdtTextureChunkReader"/>: bit <c>1 << (x % 8)</c> of byte
    /// <c>(y * 8) + (x / 8)</c> is set when the texel is shadowed.
    /// </summary>
    public static byte[] PackToLkBitmask(byte[]? expanded)
    {
        if (expanded is null || expanded.Length < ExpandedSize)
            return Array.Empty<byte>();

        byte[] bitmask = new byte[LkBitmaskSize];
        for (int y = 0; y < 64; y++)
        {
            int rowBase = y * 64;
            int byteBase = y * 8;
            for (int x = 0; x < 64; x++)
            {
                if (expanded[rowBase + x] != 0)
                    bitmask[byteBase + (x / 8)] |= (byte)(1 << (x % 8));
            }
        }
        return bitmask;
    }

    /// <summary>
    /// True when <paramref name="payload"/> is already a canonical LK MCSH bitmask (512 bytes).
    /// Used by the byte-level receipt check.
    /// </summary>
    public static bool IsCanonicalLkBitmask(byte[]? payload)
        => payload is not null && payload.Length == LkBitmaskSize;
}
