namespace WowViewer.Core.Maps;

/// <summary>
/// Pinned MCNK header flag layout for the development split format and standard LK.
/// </summary>
/// <remarks>
/// <para>
/// Measured 2026-12-08 (Spec 309 T010) on the development corpus
/// (<c>test_data/development/World/Maps/development</c>, 352 tiles / 90,112 chunks)
/// and on LK <c>DeadminesInstance</c> / <c>ExteriorTest</c> extracted from the
/// 3.3.5 client MPQs.
/// </para>
/// <para>
/// Both formats use the same 128-byte MCNK header:
/// <c>+0x00</c> flags, <c>+0x04</c> indexX, <c>+0x08</c> indexY,
/// <c>+0x70</c> base height, <c>+0x80</c> first sub-chunk. The development
/// format only differs in its reversed fourCC tags (<c>REVM</c>/<c>RDHM</c>/
/// <c>KNCM</c>/<c>TVCM</c>).
/// </para>
/// <para>
/// Liquid bits are <c>0x04</c> river, <c>0x08</c> ocean, <c>0x10</c> magma and
/// <c>0x20</c> slime, i.e. mask <c>0x3C</c>. <c>0x40</c> is <b>HasMccv</b>
/// (vertex colours), not water: on the development corpus it matches the
/// presence of an <c>MCCV</c> sub-chunk with precision 1.0 and recall 1.0.
/// <c>0x8000</c> is a constant on every development chunk and is not water.
/// The Phase 0 band probe used <c>0x48</c> (<c>0x08 | 0x40</c>) and therefore
/// counted MCCV chunks as water; that is the false positive this layout pins
/// out.
/// </para>
/// <para>
/// The development split format does not encode liquid in the MCNK flags at
/// all: its 9,135 liquid chunks are carried by the top-level <c>MH2O</c> chunk
/// (reversed <c>O2HM</c> on disk). LK maps may carry liquid in <c>MH2O</c> or in
/// an <c>MCLQ</c> sub-chunk. A band detector must therefore read the flags for
/// the band signal and the liquid chunks for the presence control.
/// </para>
/// </remarks>
public static class McnkFlagLayout
{
    /// <summary>Offset of the 32-bit flag word inside the MCNK payload.</summary>
    public const int FlagsOffset = 0x00;

    /// <summary>Offset of the chunk column index (0..15).</summary>
    public const int IndexXOffset = 0x04;

    /// <summary>Offset of the chunk row index (0..15).</summary>
    public const int IndexYOffset = 0x08;

    /// <summary>Offset of the chunk base height (float).</summary>
    public const int BaseHeightOffset = 0x70;

    /// <summary>Offset of the first MCNK sub-chunk.</summary>
    public const int SubchunkOffset = 0x80;

    /// <summary>River liquid bit.</summary>
    public const uint River = 0x04;

    /// <summary>Ocean liquid bit.</summary>
    public const uint Ocean = 0x08;

    /// <summary>Magma liquid bit.</summary>
    public const uint Magma = 0x10;

    /// <summary>Slime liquid bit.</summary>
    public const uint Slime = 0x20;

    /// <summary>Mask of every liquid bit (<c>0x3C</c>).</summary>
    public const uint LiquidMask = River | Ocean | Magma | Slime;

    /// <summary>HasMccv (vertex colours) bit. Not water.</summary>
    public const uint MccvBit = 0x40;

    /// <summary>Constant bit on every development split-format chunk. Not water.</summary>
    public const uint DevelopmentConstant = 0x8000;

    /// <summary>True when the flag word carries any liquid bit.</summary>
    public static bool HasLiquid(uint flags) => (flags & LiquidMask) != 0;

    /// <summary>True when the flag word carries the MCCV vertex-colour bit.</summary>
    public static bool HasMccv(uint flags) => (flags & MccvBit) != 0;

    /// <summary>True when the flag word carries the development constant bit.</summary>
    public static bool HasDevelopmentConstant(uint flags) => (flags & DevelopmentConstant) != 0;
}
