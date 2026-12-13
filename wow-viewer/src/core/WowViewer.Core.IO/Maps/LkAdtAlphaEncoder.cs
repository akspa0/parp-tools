using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Spec 316 T035: encode a tile-wide 256x256x4 alpha grid into per-chunk LK big-alpha
/// MCAL bytes and MCLY entries.
/// <para>
/// Layer 0 is the opaque base and carries no alpha map. Every overlay layer (1..n-1)
/// gets one 64x64 big-alpha block (4096 bytes), MCLY flag <c>0x100</c> ("use alpha map")
/// and a cumulative <see cref="LkMclyEntry.AlphaOffset"/>. This is the same encoding
/// <see cref="AlphaToLkConverter"/> and <see cref="DatToLkAdtConverter"/> write, so a
/// tile rebuilt from the donor archive is structurally identical to a converted tile.
/// </para>
/// </summary>
public static class LkAdtAlphaEncoder
{
    /// <summary>Alpha texels per chunk edge (64x64 per MCNK).</summary>
    public const int ChunkAlphaSize = 64;

    /// <summary>Alpha texels per tile edge (256x256 across the tile).</summary>
    public const int TileAlphaSize = 256;

    /// <summary>MCLY flag: this layer has an alpha map in MCAL.</summary>
    public const uint UseAlphaMapFlag = 0x100;

    /// <summary>
    /// Build the MCLY entries and MCAL payload for one chunk.
    /// </summary>
    /// <param name="textureIds">Texture ids for the chunk's layers, base layer first.</param>
    /// <param name="layerSlots">
    /// The source alpha-grid layer index for each entry in <paramref name="textureIds"/>.
    /// Usually <c>0,1,2,3</c>; a gap is preserved when an intermediate slot is empty.
    /// </param>
    /// <param name="tileAlpha">
    /// Flattened <c>[256,256,4]</c> alpha grid (row-major, layer innermost), or null when
    /// the donor carries no MCAL. Values are 0..1.
    /// </param>
    /// <param name="chunkRow">Chunk row 0..15.</param>
    /// <param name="chunkCol">Chunk column 0..15.</param>
    public static (IReadOnlyList<LkMclyEntry> Layers, byte[]? AlphaData) BuildLayers(
        IReadOnlyList<uint> textureIds,
        IReadOnlyList<int> layerSlots,
        float[]? tileAlpha,
        int chunkRow,
        int chunkCol)
    {
        ArgumentNullException.ThrowIfNull(textureIds);
        ArgumentNullException.ThrowIfNull(layerSlots);
        if (textureIds.Count != layerSlots.Count)
            throw new ArgumentException("textureIds and layerSlots must have the same length");
        if (chunkRow is < 0 or > 15)
            throw new ArgumentOutOfRangeException(nameof(chunkRow));
        if (chunkCol is < 0 or > 15)
            throw new ArgumentOutOfRangeException(nameof(chunkCol));

        var layers = new List<LkMclyEntry>(textureIds.Count);
        if (textureIds.Count == 0)
            return (layers, null);

        byte[]? alphaData = null;
        int alphaOffset = 0;
        for (int index = 0; index < textureIds.Count; index++)
        {
            int slot = layerSlots[index];
            if (index == 0 || tileAlpha is null)
            {
                layers.Add(new LkMclyEntry(textureIds[index], 0, 0, 0));
                continue;
            }

            byte[] chunkAlpha = SliceChunkAlpha(tileAlpha, chunkRow, chunkCol, slot);
            layers.Add(new LkMclyEntry(textureIds[index], UseAlphaMapFlag, (uint)alphaOffset, 0));
            alphaOffset += chunkAlpha.Length;
            alphaData = alphaData is null ? chunkAlpha : [.. alphaData, .. chunkAlpha];
        }

        return (layers, alphaData);
    }

    /// <summary>
    /// Slice one 64x64 big-alpha block out of the tile-wide grid.
    /// </summary>
    public static byte[] SliceChunkAlpha(float[] tileAlpha, int chunkRow, int chunkCol, int layer)
    {
        ArgumentNullException.ThrowIfNull(tileAlpha);
        if (tileAlpha.Length < TileAlphaSize * TileAlphaSize * 4)
            throw new ArgumentException(
                $"tile alpha must hold {TileAlphaSize * TileAlphaSize * 4} values, got {tileAlpha.Length}",
                nameof(tileAlpha));
        if (layer is < 0 or > 3)
            throw new ArgumentOutOfRangeException(nameof(layer));
        if (chunkRow is < 0 or > 15)
            throw new ArgumentOutOfRangeException(nameof(chunkRow));
        if (chunkCol is < 0 or > 15)
            throw new ArgumentOutOfRangeException(nameof(chunkCol));

        var alpha = new byte[ChunkAlphaSize * ChunkAlphaSize];
        // The tile grid is 256x256: each chunk owns a 16x16 block, upsampled 4x to
        // the native 64x64 MCAL block.
        const int TilePixelsPerChunk = TileAlphaSize / 16;
        int baseY = chunkRow * TilePixelsPerChunk;
        int baseX = chunkCol * TilePixelsPerChunk;
        for (int y = 0; y < ChunkAlphaSize; y++)
        {
            int srcY = baseY + (y / (ChunkAlphaSize / TilePixelsPerChunk));
            int rowBase = (srcY * TileAlphaSize) + baseX;
            for (int x = 0; x < ChunkAlphaSize; x++)
            {
                int srcX = x / (ChunkAlphaSize / TilePixelsPerChunk);
                float value = tileAlpha[((rowBase + srcX) * 4) + layer];
                alpha[(y * ChunkAlphaSize) + x] =
                    (byte)Math.Clamp((int)MathF.Round(value * 255f), 0, 255);
            }
        }

        return alpha;
    }
}
