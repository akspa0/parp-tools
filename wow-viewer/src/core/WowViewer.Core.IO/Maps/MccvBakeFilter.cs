using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Optional pre-sampling filter applied to a minimap image before it is rasterized into MCCV
/// vertex colours. Default is <c>null</c> (no filter) so the Slice E byte contract
/// (<c>stored = png >> 1</c>, no other processing) is preserved bit-for-bit.
/// </summary>
public sealed record MccvBakeFilter(float SharpenAmount, float Contrast);

/// <summary>
/// Preset filters for the MCCV bake. <see cref="MuseumStyle"/> approximates the sharp, high-contrast
/// look the WoWMuseum map achieves when painting textures onto MCCV: an unsharp-mask pass plus a
/// mild contrast stretch, applied before the 145-vertex-per-chunk sampling so edges survive the
/// downsampling. Deterministic (no randomness, no time dependence).
/// </summary>
public static class MccvBakeFilters
{
    /// <summary>Unsharp amount 0.6, contrast 1.15. Opt-in; the default bake stays unfiltered.</summary>
    public static MccvBakeFilter MuseumStyle { get; } = new(0.6f, 1.15f);

    /// <summary>
    /// Applies the filter to a copy of the image. Unsharp mask: <c>out = in + amount * (in - blur)</c>
    /// on the RGB channels, then a contrast stretch around 128. Alpha is preserved unchanged.
    /// </summary>
    public static Image<Rgba32> Apply(Image<Rgba32> source, MccvBakeFilter filter)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(filter);

        var image = source.Clone();
        if (filter.SharpenAmount <= 0f && Math.Abs(filter.Contrast - 1f) < 0.001f)
            return image;

        using Image<Rgba32> blurred = source.Clone(ctx => ctx.GaussianBlur(1.2f));

        image.ProcessPixelRows(blurred, (target, blur) =>
        {
            for (int y = 0; y < target.Height; y++)
            {
                Span<Rgba32> row = target.GetRowSpan(y);
                Span<Rgba32> blurRow = blur.GetRowSpan(y);
                for (int x = 0; x < row.Length; x++)
                {
                    Rgba32 p = row[x];
                    Rgba32 b = blurRow[x];
                    float r = p.R + (filter.SharpenAmount * (p.R - b.R));
                    float g = p.G + (filter.SharpenAmount * (p.G - b.G));
                    float bl = p.B + (filter.SharpenAmount * (p.B - b.B));
                    row[x] = new Rgba32(
                        ClampByte(ContrastStretch(r, filter.Contrast)),
                        ClampByte(ContrastStretch(g, filter.Contrast)),
                        ClampByte(ContrastStretch(bl, filter.Contrast)),
                        p.A);
                }
            }
        });

        return image;
    }

    private static float ContrastStretch(float channel, float contrast)
        => ((channel - 128f) * contrast) + 128f;

    private static byte ClampByte(float value)
        => (byte)Math.Clamp(value, 0f, 255f);
}
