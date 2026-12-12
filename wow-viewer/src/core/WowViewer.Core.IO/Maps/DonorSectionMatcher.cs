using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>Sub-cell window granularity over a WDL cell's 17x17 outer + 16x16 inner lattice.</summary>
public enum BrushSectionGranularity
{
    Cell,
    Half,
    Quarter,
}

/// <summary>
/// A square section window. <see cref="Size"/> is in outer-grid steps: Cell=16, Half=8, Quarter=4.
/// The window covers outer vertices (X0..X0+Size, Y0..Y0+Size) and inner vertices
/// (X0..X0+Size-1, Y0..Y0+Size-1).
/// </summary>
public readonly record struct SectionWindow(int X0, int Y0, int Size);

/// <summary>
/// Section-level matching built entirely on top of <see cref="WdlCellMatcher"/>: no D4 transform
/// or Z-scale fit is reimplemented here.
/// </summary>
public static class DonorSectionMatcher
{
    /// <summary>Enumerates the aligned windows for one granularity, in deterministic row-major order.</summary>
    public static IReadOnlyList<SectionWindow> Enumerate(BrushSectionGranularity g) => g switch
    {
        BrushSectionGranularity.Cell => [new SectionWindow(0, 0, 16)],
        BrushSectionGranularity.Half =>
        [
            new SectionWindow(0, 0, 8), new SectionWindow(8, 0, 8),
            new SectionWindow(0, 8, 8), new SectionWindow(8, 8, 8),
        ],
        BrushSectionGranularity.Quarter => QuarterWindows(),
        _ => throw new ArgumentOutOfRangeException(nameof(g), g, null),
    };

    private static SectionWindow[] QuarterWindows()
    {
        var windows = new SectionWindow[16];
        int n = 0;
        for (int y = 0; y < 16; y += 4)
        for (int x = 0; x < 16; x += 4)
            windows[n++] = new SectionWindow(x, y, 4);
        return windows;
    }

    /// <summary>
    /// Reads the five anchors in the same order as WdlCellMatcher: NW, NE, SW, SE, center.
    /// Outer corners are read with <see cref="WdlTileSummary.GetOuterHeight"/> (even/even dense
    /// vertices) and the center with <see cref="WdlTileSummary.GetInnerHeight"/> (odd/odd dense
    /// vertices). X0 and Size are multiples of 4, so the center index X0+Size/2 always lands in
    /// 0..15 — a mixed-parity position is never read as evidence (spike-fix invariant).
    /// </summary>
    public static (short[] Anchors, bool Flat) ReadSection(WdlTileSummary tile, SectionWindow w)
    {
        ArgumentNullException.ThrowIfNull(tile);
        if (w.Size is not (4 or 8 or 16))
            throw new ArgumentOutOfRangeException(nameof(w), w.Size, "Section size must be 4, 8 or 16.");
        int x1 = w.X0 + w.Size, y1 = w.Y0 + w.Size;
        if ((uint)w.X0 > 16 || (uint)w.Y0 > 16 || (uint)x1 > 16 || (uint)y1 > 16)
            throw new ArgumentOutOfRangeException(nameof(w), w, "Section window exceeds the WDL cell.");

        int cx = w.X0 + (w.Size / 2), cy = w.Y0 + (w.Size / 2);
        short[] anchors =
        [
            tile.GetOuterHeight(w.X0, w.Y0),
            tile.GetOuterHeight(x1, w.Y0),
            tile.GetOuterHeight(w.X0, y1),
            tile.GetOuterHeight(x1, y1),
            tile.GetInnerHeight(cx, cy),
        ];
        bool flat = anchors[0] == anchors[1] && anchors[0] == anchors[2] &&
                    anchors[0] == anchors[3] && anchors[0] == anchors[4];
        return (anchors, flat);
    }

    /// <summary>
    /// Matches one section under all 8 D4 transforms with the shared Z-scale fit.
    ///
    /// <para><b>Projection:</b> the section's five anchors are placed at cell (0,0) of a synthetic
    /// WDL tile — outer corners at (0,0),(1,0),(0,1),(1,1) and the center inner vertex at (0,0).
    /// Every other vertex is zero and is never read. <see cref="WdlCellMatcher.FindScaledCandidates"/>
    /// then performs the identical D4 scatter and <see cref="DonorBrushMatcher.FitZScale"/> fit used
    /// by whole-cell matching, so the two lanes cannot drift apart.</para>
    /// </summary>
    public static IReadOnlyList<CellCandidate> MatchSection(
        WdlCellMatcher matcher, WdlTileSummary target, SectionWindow w, float maxMaeYd,
        out int candidateCount)
    {
        ArgumentNullException.ThrowIfNull(matcher);
        ArgumentNullException.ThrowIfNull(target);
        var (anchors, _) = ReadSection(target, w);

        var outer = new short[WdlTileSummary.OuterHeightCount];
        var inner = new short[WdlTileSummary.InnerHeightCount];
        outer[0] = anchors[0];
        outer[1] = anchors[1];
        outer[WdlTileSummary.OuterGridSize] = anchors[2];
        outer[WdlTileSummary.OuterGridSize + 1] = anchors[3];
        inner[0] = anchors[4];
        var synthetic = new WdlTileSummary(0, 0, outer, inner, 0, 0);
        return matcher.FindScaledCandidates(synthetic, 0, 0, maxMaeYd, out candidateCount);
    }
}
