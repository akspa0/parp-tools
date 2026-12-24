using System.Numerics;

namespace WoWViewer.Terrain;

/// <summary>
/// GPU-ready terrain data for a single MCNK chunk, extracted from Alpha parsers.
/// </summary>
public class TerrainChunkData
{
    /// <summary>MCIN slot index for this chunk within the tile.</summary>
    public int McinIndex { get; init; } = -1;

    /// <summary>Tile X in the 64×64 grid.</summary>
    public int TileX { get; set; }

    /// <summary>Tile Y in the 64×64 grid.</summary>
    public int TileY { get; set; }

    /// <summary>Chunk X within the tile (0-15).</summary>
    public int ChunkX { get; init; }

    /// <summary>Chunk Y within the tile (0-15).</summary>
    public int ChunkY { get; init; }

    /// <summary>145 height values in interleaved order (9-8-9-8... rows).</summary>
    public float[] Heights { get; init; } = Array.Empty<float>();

    /// <summary>145 normals in interleaved order.</summary>
    public Vector3[] Normals { get; init; } = Array.Empty<Vector3>();

    /// <summary>Hole mask from MCNK header (16-bit, one bit per 2×2 cell group).</summary>
    public int HoleMask { get; set; }

    /// <summary>Full 64-bit hole mask (1 bit per 1x1 cell, row-major cellY * 8 + cellX). Supports modern high_res_holes.</summary>
    public ulong HoleMask64 { get; set; }

    /// <summary>Returns true if the 1x1 cell (0..7, 0..7) is marked as a hole.</summary>
    public bool IsCellHoled(int cellX, int cellY)
    {
        if (HoleMask64 != 0UL)
            return WowViewer.Core.Maps.TerrainHoleMath.IsCellHoled64(HoleMask64, cellX, cellY);
        if (HoleMask != 0)
            return WowViewer.Core.Maps.TerrainHoleMath.IsCellHoled16((ushort)HoleMask, cellX, cellY);
        return false;
    }

    /// <summary>Texture layers for this chunk (all MCLY entries; the tile renderer draws up to 8).</summary>
    public TerrainLayer[] Layers { get; init; } = Array.Empty<TerrainLayer>();

    /// <summary>Alpha map data per layer (layer index → 64×64 byte array). Layer 0 has no alpha.</summary>
    public Dictionary<int, byte[]> AlphaMaps { get; init; } = new();

    /// <summary>MCSH shadow map: 64×64 bytes (expanded from 1-bit-per-cell). 0=lit, 255=shadowed.</summary>
    public byte[]? ShadowMap { get; init; }

    /// <summary>Raw MCCV vertex colors: 145 BGRA entries, one per terrain vertex. Null if no MCCV is present.</summary>
    public byte[]? MccvColors { get; init; }

    /// <summary>Parsed MCLQ liquid data for this chunk. Null if no liquid present.</summary>
    public LiquidChunkData? Liquid { get; set; }

    /// <summary>World-space position of this chunk's corner.</summary>
    public Vector3 WorldPosition { get; set; }

    /// <summary>AreaID from MCNK header (Alpha: Unknown3 at offset 0x38). Used for AreaTable DBC lookup.</summary>
    public int AreaId { get; init; }

    /// <summary>Raw MCNK header flags. Bit 2=Water, Bit 3=Ocean, Bit 4=Magma, Bit 5=Slime, etc.</summary>
    public int McnkFlags { get; init; }

    /// <summary>Raw flags from the chunk that supplied texture-layer and alpha data.</summary>
    public int AlphaSourceFlags { get; init; }

    /// <summary>
    /// True when the owning map's WDT MPHD sets bit 0x04 (adt_has_big_alpha).
    /// Binary-verified in 3.0.1.8303 (0x0072d81c -> terrain*w.bls, 0x0071fe38): big-alpha maps
    /// blend layers with convex weighted sum w0 = max(0, 1 - a1 - a2 - a3) instead of sequential mix().
    /// </summary>
    public bool UseWeightedAlpha { get; init; }

    /// <summary>Cataclysm+/MoP split doodad references from the selected object companion.</summary>
    public int[] McrdReferences { get; init; } = Array.Empty<int>();

    /// <summary>Cataclysm+/MoP split WMO references from the selected object companion.</summary>
    public int[] McrwReferences { get; init; } = Array.Empty<int>();
}

/// <summary>
/// A single texture layer within a terrain chunk.
/// </summary>
public struct TerrainLayer
{
    /// <summary>Index into the tile's MTEX texture name table.</summary>
    public int TextureIndex;

    /// <summary>Layer flags from MCLY.</summary>
    public uint Flags;

    /// <summary>Offset into MCAL for this layer's alpha data.</summary>
    public uint AlphaOffset;

    /// <summary>Ground effect ID.</summary>
    public uint EffectId;
}
