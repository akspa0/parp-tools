using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>
/// One file's MSHD rectangle evidence. <c>A</c>/<c>B</c>/<c>C</c> are MSHD Field00/Field04/Field08
/// under Titi's naming (<see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/>,
/// MSHD section L488–504). Spans are stored-component ranges, not world-space extents.
/// </summary>
public sealed record Pm4MshdRectangleObservation(
    string FileId, int TileX, int TileY, long Bytes, bool IsZeroByte, bool HasMshd,
    uint A, uint B, uint C,
    double MsvtSpanX, double MsvtSpanY,
    double MscnSpanX, double MscnSpanY,
    double MprlSpanX, double MprlSpanY,
    int Surfaces, long MdbhCount);

/// <summary>One tile's observed vs rectangle-predicted overlap on one axis.</summary>
public sealed record Pm4MshdTileFit(string FileId, int TileIndex, double Observed, double Predicted, double Error);

/// <summary>Shared-rectangle fit for one axis of one <c>B</c> group.</summary>
public sealed record Pm4MshdAxisFit(
    uint B, string Axis, int TileCount, double Lo, double Hi,
    int ExactMatches, double ExactRate, double MeanAbsError, double MaxAbsError,
    IReadOnlyList<Pm4MshdTileFit> Tiles);

/// <summary>Aggregate fit over every fittable group/axis pair.</summary>
public sealed record Pm4MshdFitSummary(
    string Name, int FittableAxes, int TileAxisPairs,
    int ExactMatches, double ExactRate, double MeanAbsError, double MaxAbsError);

/// <summary>One <c>B</c> group and its two axis fits.</summary>
public sealed record Pm4MshdRectangleGroup(
    uint B, int TileCount, int ConnectedComponents,
    IReadOnlyList<string> Tiles, Pm4MshdAxisFit? AFit, Pm4MshdAxisFit? CFit);

/// <summary>Pearson correlation of one MSHD field against one rival metric.</summary>
public sealed record Pm4MshdCorrelation(string Field, string Metric, string Scope, double Pearson, int Samples);

/// <summary>Reproduction of a documented positive group from the upstream claim.</summary>
public sealed record Pm4MshdPositiveGroupCheck(
    string Name, int ExpectedTiles, int FoundTiles, bool AllPresent,
    uint? ExpectedB, bool BMatches,
    string ExpectedA, string FoundA, bool AMatches,
    string ExpectedC, string FoundC, bool CMatches);

/// <summary>The "b = 1 on tiles with no surfaces" arm.</summary>
public sealed record Pm4MshdNoGeometryArm(
    int B1Tiles, int B1WithZeroSurfaces, int ZeroSurfaceTiles, int ZeroSurfaceWithB1,
    int B1WithNonZeroAOrC, double B1MeanA, double B1MeanC);

/// <summary>Complete read-only Q02 report.</summary>
public sealed record Pm4MshdRectangleReport(
    string InputDirectory,
    int FilesTotal, int FilesNonZero, int FilesZeroByte, int FilesWithMshd,
    IReadOnlyList<Pm4MshdRectangleObservation> Observations,
    IReadOnlyList<Pm4MshdRectangleGroup> Groups,
    Pm4MshdFitSummary ObservedFit,
    Pm4MshdFitSummary ObservedFitNoB1,
    Pm4MshdFitSummary ShuffledLabelFit,
    Pm4MshdFitSummary RandomRectangleFit,
    IReadOnlyList<Pm4MshdCorrelation> Correlations,
    IReadOnlyList<Pm4MshdPositiveGroupCheck> PositiveGroups,
    Pm4MshdNoGeometryArm NoGeometryArm,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only discriminating probe for the MSHD multi-tile-rectangle hypothesis (Spec 279 Q02, rank 2).
/// Tests rival (a) shared rectangle overlap against rival (b) clamped geometry spans and rival (c)
/// Mdbh count proxy, with shuffled-group-label, random-rectangle and zero-byte-file controls.
/// </summary>
/// <remarks>
/// <para>
/// Authority: Titi's PM4 document, upstream
/// <see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/> (MSHD section L488–504),
/// fetched 2026-12-06 and diffed in
/// <c>wow-viewer/specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md</c>.
/// The upstream claim is external, not a local receipt; this probe decides nothing by itself.
/// </para>
/// <para>
/// Fit model: tile <c>t</c> occupies <c>[t*534, (t+1)*534]</c> on each stored axis. A group sharing
/// <c>B</c> is fitted with one interval <c>[lo, hi]</c> per axis, derived from the lowest and highest
/// covered tiles; predicted overlap is the clamped intersection with each tile. <c>A</c> uses the
/// stored-Y tile index (<see cref="Pm4MshdRectangleObservation.TileX"/>, the filename's first number)
/// and <c>C</c> the stored-X tile index (<see cref="Pm4MshdRectangleObservation.TileY"/>, the
/// filename's second number), per Titi's "a: stored y, c: stored x" and the measured MSVT band
/// pairing in <see cref="Pm4CoordinateService.Pm4LocalToAdtPlacement"/>. All shuffles use the fixed
/// seed <see cref="ShuffleSeed"/>. No production reader,
/// writer or viewer code is modified.
/// </para>
/// </remarks>
public static class Pm4MshdRectangleProbe
{
    /// <summary>ceil(tile size) — the clamp named in the upstream claim.</summary>
    public const int TileSpan = 534;

    /// <summary>Fixed seed for every permutation control.</summary>
    public const int ShuffleSeed = 20261206;

    private const double ExactTolerance = 0.5;

    /// <summary>Loads every <c>*.pm4</c> in <paramref name="directory"/> and runs the probe.</summary>
    public static Pm4MshdRectangleReport AnalyzeDirectory(string directory)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(directory);
        string[] files = Directory.GetFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase)
            .ToArray();

        var observations = new List<Pm4MshdRectangleObservation>(files.Length);
        foreach (string path in files)
        {
            string fileId = Path.GetFileName(path);
            if (!Pm4CoordinateService.TryParseTileCoordinates(fileId, out int tileX, out int tileY))
                continue;

            byte[] bytes = File.ReadAllBytes(path);
            if (bytes.Length == 0)
            {
                observations.Add(new Pm4MshdRectangleObservation(
                    fileId, tileX, tileY, 0, true, false, 0, 0, 0,
                    0, 0, 0, 0, 0, 0, 0, 0));
                continue;
            }

            Pm4ResearchDocument document = Pm4ResearchReader.Read(bytes, path);
            Pm4KnownChunkSet c = document.KnownChunks;
            Pm4MshdHeader? h = c.Mshd;
            observations.Add(new Pm4MshdRectangleObservation(
                fileId, tileX, tileY, bytes.Length, false, h is not null,
                h?.Field00 ?? 0, h?.Field04 ?? 0, h?.Field08 ?? 0,
                Span(c.Msvt, 0), Span(c.Msvt, 1),
                Span(c.Mscn, 0), Span(c.Mscn, 1),
                Span(c.Mprl.Select(static p => p.Position).ToArray(), 0),
                Span(c.Mprl.Select(static p => p.Position).ToArray(), 1),
                c.Msur.Count, c.Mdbh is null ? 0 : c.Mdbh.DestructibleBuildingCount));
        }

        return Analyze(observations, resolved);
    }

    /// <summary>Runs the fit logic over pre-extracted observations (used by unit tests).</summary>
    public static Pm4MshdRectangleReport Analyze(
        IReadOnlyList<Pm4MshdRectangleObservation> observations,
        string inputDirectory = "")
    {
        ArgumentNullException.ThrowIfNull(observations);

        Pm4MshdRectangleObservation[] eligible = observations
            .Where(static o => !o.IsZeroByte && o.HasMshd)
            .ToArray();

        var groups = new List<Pm4MshdRectangleGroup>();
        var observedFits = new List<Pm4MshdAxisFit>();
        foreach (IGrouping<uint, Pm4MshdRectangleObservation> g in eligible
                     .GroupBy(static o => o.B).OrderBy(static g => g.Key))
        {
            Pm4MshdRectangleObservation[] members = g.OrderBy(static o => o.FileId, StringComparer.Ordinal).ToArray();
            Pm4MshdAxisFit? aFit = BuildAxisFit(members, useA: true, forcedRectangle: null);
            Pm4MshdAxisFit? cFit = BuildAxisFit(members, useA: false, forcedRectangle: null);
            if (aFit is not null) observedFits.Add(aFit);
            if (cFit is not null) observedFits.Add(cFit);
            groups.Add(new Pm4MshdRectangleGroup(
                g.Key, members.Length, ConnectedComponents(members),
                members.Select(static o => o.FileId).ToArray(), aFit, cFit));
        }

        // Control 1: permute B labels across the same tiles. Group sizes and the B multiset are
        // preserved; only the tile-to-group assignment is scrambled.
        uint[] shuffledB = eligible.Select(static o => o.B).ToArray();
        Shuffle(shuffledB, new Random(ShuffleSeed));
        Pm4MshdRectangleObservation[] shuffled = eligible
            .Select((o, i) => o with { B = shuffledB[i] }).ToArray();
        var shuffledFits = new List<Pm4MshdAxisFit>();
        foreach (IGrouping<uint, Pm4MshdRectangleObservation> g in shuffled.GroupBy(static o => o.B))
        {
            Pm4MshdRectangleObservation[] members = g.ToArray();
            Pm4MshdAxisFit? aFit = BuildAxisFit(members, true, null);
            Pm4MshdAxisFit? cFit = BuildAxisFit(members, false, null);
            if (aFit is not null) shuffledFits.Add(aFit);
            if (cFit is not null) shuffledFits.Add(cFit);
        }

        // Control 2: keep each group's tile span but place a random sub-rectangle inside it.
        var randomRng = new Random(ShuffleSeed ^ 0x5A5A);
        var randomFits = new List<Pm4MshdAxisFit>();
        foreach (IGrouping<uint, Pm4MshdRectangleObservation> g in eligible.GroupBy(static o => o.B))
        {
            Pm4MshdRectangleObservation[] members = g.ToArray();
            foreach (bool useA in new[] { true, false })
            {
                (int tMin, int tMax) = CoveredIndexRange(members, useA);
                if (tMin < 0 || tMax <= tMin)
                    continue;
                double lo = (tMin + randomRng.NextDouble()) * TileSpan;
                double hi = (tMax + randomRng.NextDouble()) * TileSpan;
                if (hi <= lo)
                    hi = lo + 1;
                Pm4MshdAxisFit? fit = BuildAxisFit(members, useA, (lo, hi));
                if (fit is not null)
                    randomFits.Add(fit);
            }
        }

        Pm4MshdRectangleObservation[] geometry = eligible.Where(static o => o.Surfaces > 0).ToArray();
        var correlations = new List<Pm4MshdCorrelation>();
        foreach ((string field, Func<Pm4MshdRectangleObservation, double> value) in new (string, Func<Pm4MshdRectangleObservation, double>)[]
                 {
                     ("A", static o => o.A), ("C", static o => o.C),
                 })
        {
            foreach ((string metric, Func<Pm4MshdRectangleObservation, double> measure) in RivalMetrics())
            {
                AddCorrelation(correlations, field, metric, "all", eligible, value, measure);
                AddCorrelation(correlations, field, metric, "geometry", geometry, value, measure);
            }
        }

        // Expectations are transcribed from the FETCHED upstream L499-501, not from the
        // delta receipt's paraphrase (which conflated a and c). Upstream: a = 209 constant,
        // c = 376/534/534/534/440 for (31,38)..(31,42); (30,38) a = 534; (27..29,49..50) b = 3285.
        var positiveGroups = new List<Pm4MshdPositiveGroupCheck>
        {
            CheckGroup(
                "31_38..31_42",
                [(31, 38), (31, 39), (31, 40), (31, 41), (31, 42)],
                974, [209, 209, 209, 209, 209], [376, 534, 534, 534, 440], eligible),
            CheckGroup("30_38", [(30, 38)], 974, [534], [376], eligible),
            CheckGroup(
                "27_29_49_50",
                [(27, 49), (27, 50), (28, 49), (28, 50), (29, 49), (29, 50)],
                3285, null, null, eligible),
        };

        Pm4MshdRectangleObservation[] b1 = eligible.Where(static o => o.B == 1).ToArray();
        Pm4MshdRectangleObservation[] zeroSurface = eligible.Where(static o => o.Surfaces == 0).ToArray();
        var noGeometry = new Pm4MshdNoGeometryArm(
            b1.Length,
            b1.Count(static o => o.Surfaces == 0),
            zeroSurface.Length,
            zeroSurface.Count(static o => o.B == 1),
            b1.Count(static o => o.A != 0 || o.C != 0),
            b1.Length == 0 ? double.NaN : b1.Average(static o => o.A),
            b1.Length == 0 ? double.NaN : b1.Average(static o => o.C));

        string[] notes =
        [
            "Authority: Titi PM4.md MSHD L488-504 (https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md); delta receipt specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md. External claim, not a local receipt.",
            $"Tile span clamp = {TileSpan}; shuffle seed = {ShuffleSeed}; exact tolerance = +/-{ExactTolerance} yd.",
            "A is fitted on the stored-Y tile index (filename first number); C on the stored-X tile index (filename second number).",
            "A group/axis is fittable only when at least two distinct covered tile indices exist and lo <= hi; unfittable pairs are excluded from ALL fit summaries equally.",
            "ObservedFitNoB1 removes the B=1 group, whose A=C=534 on every member gives a trivial all-full fit; compare controls against that summary, not the raw one.",
            "Positive-group expectations are transcribed from fetched upstream L499-501; the delta receipt's L67 paraphrase ('a = 209/534/534/534/440') conflates a and c and is not used.",
            "Zero-byte files carry no MSHD and are excluded from grouping; they are counted in FilesZeroByte as a negative control.",
            "Pearson r is descriptive association, not semantics; compilation and unit tests never prove runtime, visual or client behaviour.",
        ];

        return new Pm4MshdRectangleReport(
            inputDirectory,
            observations.Count,
            observations.Count(static o => !o.IsZeroByte),
            observations.Count(static o => o.IsZeroByte),
            eligible.Length,
            observations.OrderBy(static o => o.FileId, StringComparer.Ordinal).ToArray(),
            groups,
            Summarize("observed", observedFits),
            Summarize("observed-excluding-b1", observedFits.Where(static f => f.B != 1).ToArray()),
            Summarize("shuffled-labels", shuffledFits),
            Summarize("random-rectangles", randomFits),
            correlations.OrderByDescending(static c => Math.Abs(c.Pearson)).ThenBy(static c => c.Field).ThenBy(static c => c.Metric).ToArray(),
            positiveGroups,
            noGeometry,
            notes);
    }

    private static (string, Func<Pm4MshdRectangleObservation, double>)[] RivalMetrics()
        =>
    [
        ("MsvtSpanY", static o => o.MsvtSpanY),
        ("MsvtSpanX", static o => o.MsvtSpanX),
        ("MscnSpanY", static o => o.MscnSpanY),
        ("MscnSpanX", static o => o.MscnSpanX),
        ("MprlSpanY", static o => o.MprlSpanY),
        ("MprlSpanX", static o => o.MprlSpanX),
        ("MdbhCount", static o => o.MdbhCount),
        ("Surfaces", static o => o.Surfaces),
    ];

    private static void AddCorrelation(
        List<Pm4MshdCorrelation> target, string field, string metric, string scope,
        IReadOnlyList<Pm4MshdRectangleObservation> rows,
        Func<Pm4MshdRectangleObservation, double> value,
        Func<Pm4MshdRectangleObservation, double> measure)
    {
        double? r = Pearson(rows.Select(value).ToArray(), rows.Select(measure).ToArray());
        if (r.HasValue)
            target.Add(new Pm4MshdCorrelation(field, metric, scope, r.Value, rows.Count));
    }

    private static Pm4MshdFitSummary Summarize(string name, IReadOnlyList<Pm4MshdAxisFit> fits)
    {
        int pairs = fits.Sum(static f => f.TileCount);
        int exact = fits.Sum(static f => f.ExactMatches);
        double mae = pairs == 0 ? double.NaN : fits.Sum(f => f.MeanAbsError * f.TileCount) / pairs;
        double max = fits.Count == 0 ? double.NaN : fits.Max(static f => f.MaxAbsError);
        return new Pm4MshdFitSummary(
            name, fits.Count, pairs, exact, Rate(exact, pairs), mae, max);
    }

    private static Pm4MshdAxisFit? BuildAxisFit(
        IReadOnlyList<Pm4MshdRectangleObservation> members,
        bool useA,
        (double Lo, double Hi)? forcedRectangle)
    {
        (int tMin, int tMax) = CoveredIndexRange(members, useA);
        if (tMin < 0 || tMax <= tMin)
            return null;

        double lo, hi;
        if (forcedRectangle.HasValue)
        {
            lo = forcedRectangle.Value.Lo;
            hi = forcedRectangle.Value.Hi;
        }
        else
        {
            double lowValue = ValueAt(members, useA, tMin);
            double highValue = ValueAt(members, useA, tMax);
            lo = (tMin + 1) * (double)TileSpan - lowValue;
            hi = tMax * (double)TileSpan + highValue;
            if (hi <= lo)
                return null;
        }

        string axis = useA ? "A(stored-y)" : "C(stored-x)";
        var tiles = new List<Pm4MshdTileFit>(members.Count);
        int exact = 0;
        double totalError = 0, maxError = 0;
        foreach (Pm4MshdRectangleObservation o in members)
        {
            int index = useA ? o.TileX : o.TileY;
            double observed = useA ? o.A : o.C;
            double overlap = Math.Min((index + 1) * (double)TileSpan, hi)
                             - Math.Max(index * (double)TileSpan, lo);
            double predicted = Math.Clamp(overlap, 0, TileSpan);
            double error = Math.Abs(predicted - observed);
            if (error <= ExactTolerance)
                exact++;
            totalError += error;
            maxError = Math.Max(maxError, error);
            tiles.Add(new Pm4MshdTileFit(o.FileId, index, observed, predicted, error));
        }

        return new Pm4MshdAxisFit(
            members[0].B, axis, tiles.Count, lo, hi, exact,
            Rate(exact, tiles.Count), tiles.Count == 0 ? double.NaN : totalError / tiles.Count,
            maxError, tiles);
    }

    private static (int Min, int Max) CoveredIndexRange(
        IReadOnlyList<Pm4MshdRectangleObservation> members, bool useA)
    {
        int min = int.MaxValue, max = int.MinValue;
        foreach (Pm4MshdRectangleObservation o in members)
        {
            double value = useA ? o.A : o.C;
            if (value <= 0)
                continue;
            int index = useA ? o.TileX : o.TileY;
            min = Math.Min(min, index);
            max = Math.Max(max, index);
        }
        return min == int.MaxValue ? (-1, -1) : (min, max);
    }

    private static double ValueAt(
        IReadOnlyList<Pm4MshdRectangleObservation> members, bool useA, int index)
    {
        foreach (Pm4MshdRectangleObservation o in members)
        {
            int candidate = useA ? o.TileX : o.TileY;
            if (candidate == index && (useA ? o.A : o.C) > 0)
                return useA ? o.A : o.C;
        }
        return 0;
    }

    private static int ConnectedComponents(IReadOnlyList<Pm4MshdRectangleObservation> members)
    {
        var tiles = members.Select(static o => (o.TileX, o.TileY)).ToHashSet();
        var seen = new HashSet<(int, int)>();
        int components = 0;
        foreach ((int x, int y) in tiles)
        {
            if (!seen.Add((x, y)))
                continue;
            components++;
            var stack = new Stack<(int, int)>();
            stack.Push((x, y));
            while (stack.Count > 0)
            {
                (int cx, int cy) = stack.Pop();
                foreach ((int nx, int ny) in new[] { (cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1) })
                {
                    if (tiles.Contains((nx, ny)) && seen.Add((nx, ny)))
                        stack.Push((nx, ny));
                }
            }
        }
        return components;
    }

    private static Pm4MshdPositiveGroupCheck CheckGroup(
        string name, (int X, int Y)[] tiles, uint? expectedB, uint[]? expectedA, uint[]? expectedC,
        IReadOnlyList<Pm4MshdRectangleObservation> eligible)
    {
        var found = new List<Pm4MshdRectangleObservation>();
        foreach ((int x, int y) in tiles)
        {
            Pm4MshdRectangleObservation? match = eligible.FirstOrDefault(o => o.TileX == x && o.TileY == y);
            if (match is not null)
                found.Add(match);
        }

        bool allPresent = found.Count == tiles.Length;
        bool bMatches = !expectedB.HasValue || (allPresent && found.All(o => o.B == expectedB.Value));
        Pm4MshdRectangleObservation[] ordered = found.OrderBy(o => o.TileY).ThenBy(o => o.TileX).ToArray();
        string expectedASummary = expectedA is null ? "-" : string.Join(",", expectedA);
        string expectedCSummary = expectedC is null ? "-" : string.Join(",", expectedC);
        string foundA = allPresent ? string.Join(",", ordered.Select(o => o.A)) : "-";
        string foundC = allPresent ? string.Join(",", ordered.Select(o => o.C)) : "-";
        bool aMatches = expectedA is null || (allPresent && ordered.Select(o => o.A).SequenceEqual(expectedA));
        bool cMatches = expectedC is null || (allPresent && ordered.Select(o => o.C).SequenceEqual(expectedC));

        return new Pm4MshdPositiveGroupCheck(
            name, tiles.Length, found.Count, allPresent, expectedB, bMatches,
            expectedASummary, foundA, aMatches, expectedCSummary, foundC, cMatches);
    }

    private static double Span(IReadOnlyList<Vector3> points, int component)
    {
        if (points.Count == 0)
            return 0;
        double min = double.MaxValue, max = double.MinValue;
        foreach (Vector3 p in points)
        {
            double v = component switch { 0 => p.X, 1 => p.Y, _ => p.Z };
            min = Math.Min(min, v);
            max = Math.Max(max, v);
        }
        return max - min;
    }

    private static double? Pearson(double[] x, double[] y)
    {
        if (x.Length < 2 || x.Length != y.Length)
            return null;
        double mx = x.Average(), my = y.Average();
        double sxy = 0, sxx = 0, syy = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double dx = x[i] - mx, dy = y[i] - my;
            sxy += dx * dy;
            sxx += dx * dx;
            syy += dy * dy;
        }
        if (sxx <= 1e-12 || syy <= 1e-12)
            return null;
        return sxy / Math.Sqrt(sxx * syy);
    }

    private static double Rate(int numerator, int denominator)
        => denominator == 0 ? double.NaN : numerator / (double)denominator;

    private static void Shuffle<T>(T[] items, Random rng)
    {
        for (int i = items.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (items[i], items[j]) = (items[j], items[i]);
        }
    }
}
