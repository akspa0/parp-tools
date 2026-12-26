using System;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Spec 328 (operator directive 2026-12-25): derives MCNK hole masks from the burgundy/maroon
/// pixels that WoW minimaps use to mark caves, tunnels and terrain holes.
/// <para>
/// The 257x257 dense RGB grid produced by <c>MapBuilderCommand.LoadMccvTiles</c> is sampled at
/// its 256x256 cell lattice. Each 16x16-cell chunk is divided into a 4x4 grid of 4x4-cell
/// sub-blocks; a sub-block's bit <c>(subY * 4 + subX)</c> is set when at least
/// <paramref name="minBurgundyFraction"/> of its pixels match the burgundy signature.
/// </para>
/// </summary>
public static class MinimapHoleDetector
{
    public const int GridSize = 257;
    public const int ChunksPerAxis = 16;
    public const int CellsPerChunk = 16;
    public const int SubBlocksPerAxis = 4;
    public const int CellsPerSubBlock = CellsPerChunk / SubBlocksPerAxis;
    public const float DefaultMinBurgundyFraction = 0.25f;

    /// <summary>
    /// True when a normalized minimap RGB pixel matches the dark red-purple "burgundy" hole
    /// signature. Excludes orange desert (blue below green), bright red rock, and near-black
    /// shadow by requiring a purple-leaning red with suppressed green.
    /// </summary>
    public static bool IsBurgundy(float r, float g, float b)
        => r > 0.22f && r < 0.78f
        && g < 0.28f && b < 0.42f
        && r > g * 1.55f
        && r > b * 1.20f
        && b >= g * 0.75f;

    /// <summary>Detects the 16-bit MCNK hole mask for one chunk of a 257x257 dense RGB grid.</summary>
    public static ushort DetectChunkHoleMask(ushort[] dense257Rgb, int chunkX, int chunkY, float minBurgundyFraction = DefaultMinBurgundyFraction)
    {
        ArgumentNullException.ThrowIfNull(dense257Rgb);
        if (dense257Rgb.Length != GridSize * GridSize * 3)
            throw new ArgumentException($"Expected {GridSize * GridSize * 3} RGB ushorts, got {dense257Rgb.Length}.", nameof(dense257Rgb));
        if ((uint)chunkX >= ChunksPerAxis || (uint)chunkY >= ChunksPerAxis)
            throw new ArgumentOutOfRangeException(nameof(chunkX), $"Chunk ({chunkX},{chunkY}) outside [0,15].");
        if (!float.IsFinite(minBurgundyFraction) || minBurgundyFraction is < 0f or > 1f)
            throw new ArgumentOutOfRangeException(nameof(minBurgundyFraction));

        const float invUShort = 1f / 65535f;
        ushort mask = 0;
        int baseX = chunkX * CellsPerChunk;
        int baseY = chunkY * CellsPerChunk;

        for (int subY = 0; subY < SubBlocksPerAxis; subY++)
        {
            for (int subX = 0; subX < SubBlocksPerAxis; subX++)
            {
                int burgundy = 0;
                for (int dy = 0; dy < CellsPerSubBlock; dy++)
                {
                    int y = baseY + (subY * CellsPerSubBlock) + dy;
                    int rowBase = y * GridSize * 3;
                    for (int dx = 0; dx < CellsPerSubBlock; dx++)
                    {
                        int x = baseX + (subX * CellsPerSubBlock) + dx;
                        int off = rowBase + (x * 3);
                        float r = dense257Rgb[off + 0] * invUShort;
                        float g = dense257Rgb[off + 1] * invUShort;
                        float b = dense257Rgb[off + 2] * invUShort;
                        if (IsBurgundy(r, g, b)) burgundy++;
                    }
                }

                if (burgundy >= CellsPerSubBlock * CellsPerSubBlock * minBurgundyFraction)
                    mask |= (ushort)(1 << ((subY * SubBlocksPerAxis) + subX));
            }
        }

        return mask;
    }

    /// <summary>Detects all 256 chunk hole masks for one tile from its 257x257 dense RGB grid.</summary>
    public static ushort[] DetectTileHoleMasks(ushort[] dense257Rgb, float minBurgundyFraction = DefaultMinBurgundyFraction)
    {
        ushort[] masks = new ushort[ChunksPerAxis * ChunksPerAxis];
        for (int chunkY = 0; chunkY < ChunksPerAxis; chunkY++)
            for (int chunkX = 0; chunkX < ChunksPerAxis; chunkX++)
                masks[(chunkY * ChunksPerAxis) + chunkX] =
                    DetectChunkHoleMask(dense257Rgb, chunkX, chunkY, minBurgundyFraction);
        return masks;
    }
}
