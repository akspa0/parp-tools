using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>
/// One tile's stored-vs-computed evidence. <c>A</c>/<c>B</c>/<c>C</c> are MSHD Field00/Field04/Field08
/// under Titi's naming. Every extent is in the raw MSVT distance-from-origin space, so a fitted
/// rectangle endpoint and a geometry extent on the same axis are directly comparable.
/// </summary>
/// <remarks>
/// Field names follow Titi's PM4 document, upstream
/// <see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/> (MSHD section L488–504),
/// fetched 2026-12-06 and diffed in
/// <c>wow-viewer/specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md</c>.
/// </remarks>
public sealed record Pm4MshdOriginTile(
    string FileId, int TileX, int TileY, uint A, uint B, uint C,
    int MsvtCount, double MsvtMinX, double MsvtMaxX, double MsvtMinY, double MsvtMaxY,
    int MscnCount, double MscnMinX, double MscnMaxX, double MscnMinY, double MscnMaxY,
    int MprlCount, double MprlMinX, double MprlMaxX, double MprlMinY, double MprlMaxY,
    int AdtModfCount, double AdtModfMinX, double AdtModfMaxX, double AdtModfMinY, double AdtModfMaxY,
    int AdtMddfCount, double AdtMddfMinX, double AdtMddfMaxX, double AdtMddfMinY, double AdtMddfMaxY,
    bool HasAdt, int Surfaces);

/// <summary>Geometry extent for one source on one fitted group/axis.</summary>
public sealed record Pm4MshdSourceExtent(
    string Source, bool Available, double GeoMinResidual, double GeoMaxResidual,
    double GeoMinAbsolute, double GeoMaxAbsolute, double MarginLo, double MarginHi);

/// <summary>One fitted rectangle endpoint pair with its tile-span-controlled residuals.</summary>
public sealed record Pm4MshdEndpointSample(
    uint B, string Axis, int TileCount, int TileMin, int TileMax,
    double Lo, double Hi, double LoResidual, double HiResidual,
    double DistanceToTileGridLo, double DistanceToTileGridHi,
    IReadOnlyList<Pm4MshdSourceExtent> Sources);

/// <summary>One measured criterion with explicit denominator, rate and MAE where applicable.</summary>
public sealed record Pm4MshdOriginCriterion(
    string Name, string Rival, string Description, string Control,
    int Denominator, int Matches, double? Rate, double? Mae, double? Pearson,
    int Samples, string Detail, string Verdict);

/// <summary>Cross-axis correlation reconciliation under wrong-group and within-group controls.</summary>
public sealed record Pm4MshdCrossAxisCheck(
    string Field, string Metric, string Scope, double OriginalR, double WrongGroupR, double WithinGroupR,
    int Samples, bool SurvivesWrongGroup, bool SurvivesWithinGroup);

/// <summary>Endpoint constancy across connected components that share a <c>B</c> value.</summary>
public sealed record Pm4MshdConstantBCheck(
    uint B, int Components, int AxesCompared, int ConstantAxes, double? Rate);

/// <summary>Complete read-only stored-vs-computed Q02 follow-up report.</summary>
public sealed record Pm4MshdOriginReport(
    string InputDirectory, string AdtDirectory,
    int FilesTotal, int FilesZeroByte, int FilesWithMshd, int TilesWithAdt,
    IReadOnlyList<Pm4MshdEndpointSample> EndpointSamples,
    IReadOnlyList<Pm4MshdOriginCriterion> Criteria,
    IReadOnlyList<Pm4MshdCrossAxisCheck> CrossAxisChecks,
    IReadOnlyList<Pm4MshdConstantBCheck> ConstantBChecks,
    IReadOnlyList<Pm4MshdPositiveGroupCheck> PositiveGroups,
    Pm4MshdFitSummary BaselineFit,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only follow-up to the Spec 279 Q02 rank-2 probe. Decides whether the shared multi-tile
/// MSHD rectangle is STORED (fixed world rectangle, independent of current geometry) or COMPUTED
/// (group geometry extent plus a margin, clamped at 534). Explicit rivals, a wrong-group control,
/// a shuffled-label control and cross-axis reconciliation are reported with real denominators.
/// </summary>
/// <remarks>
/// <para>
/// Authority: Titi's PM4 document, upstream
/// <see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/> (MSHD L488–504),
/// fetched 2026-12-06 (101,885 bytes, byte-identical to the earlier fetch) and diffed in
/// <c>specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md</c>. The stale
/// <c>.secrets/from_Titi/PM4.md</c> snapshot is not used as authority. The upstream claim is
/// external, not a local receipt; this probe decides nothing by itself.
/// </para>
/// <para>
/// The group/fit logic is reused from <see cref="Pm4MshdRectangleProbe"/>: this analyzer builds
/// <see cref="Pm4MshdRectangleObservation"/> inputs, calls <see cref="Pm4MshdRectangleProbe.Analyze"/>
/// and reads the public <see cref="Pm4MshdAxisFit.Lo"/>/<see cref="Pm4MshdAxisFit.Hi"/> endpoints.
/// A local helper replicates the same interval formula only for per-connected-component fits,
/// which the existing probe does not expose. All permutations use the fixed seed
/// <see cref="ShuffleSeed"/>. No production reader, writer or viewer code is modified.
/// </para>
/// </remarks>
public static class Pm4MshdRectangleOriginProbe
{
    /// <summary>ceil(tile size) — the clamp named in the upstream claim.</summary>
    public const int TileSpan = Pm4MshdRectangleProbe.TileSpan;

    /// <summary>Fixed seed for every permutation control.</summary>
    public const int ShuffleSeed = Pm4MshdRectangleProbe.ShuffleSeed;

    /// <summary>Tolerance for calling an endpoint tile-grid aligned, in yards.</summary>
    public const double AlignTolerance = 1.0;

    /// <summary>Fraction of the original |r| a control must retain to count as "surviving".</summary>
    public const double SurvivalFraction = 0.5;

    private const float MapOrigin = Pm4CoordinateService.MapOrigin;
    private const double EndpointTolerance = 0.5;

    private static readonly string[] SourceNames = ["Msvt", "Mscn", "Mprl", "AdtModf", "AdtMddf"];

    private static readonly (string Field, string Metric)[] CrossAxisPairs =
    [
        ("A", "MprlSpanX"), ("C", "MscnSpanY"), ("C", "MsvtSpanY"),
        ("A", "MsvtSpanX"), ("A", "MscnSpanX"), ("A", "MscnSpanY"),
        ("A", "MprlSpanY"), ("C", "MsvtSpanX"), ("C", "MscnSpanX"),
        ("C", "MprlSpanX"), ("C", "MprlSpanY"), ("A", "MsvtSpanY"),
    ];

    /// <summary>Loads every <c>*.pm4</c> in <paramref name="inputDirectory"/> and runs the probe.</summary>
    /// <param name="inputDirectory">PM4 corpus directory.</param>
    /// <param name="adtDirectory">Optional companion-ADT directory; defaults to the PM4 directory.</param>
    public static Pm4MshdOriginReport AnalyzeDirectory(string inputDirectory, string? adtDirectory = null)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        string resolvedAdt = string.IsNullOrWhiteSpace(adtDirectory)
            ? resolved
            : Pm4CoordinateService.ResolveMapDirectory(adtDirectory!);

        string[] files = Directory.GetFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase)
            .ToArray();

        var tiles = new List<Pm4MshdOriginTile>(files.Length);
        int zeroByte = 0;
        foreach (string path in files)
        {
            byte[] bytes = File.ReadAllBytes(path);
            if (bytes.Length == 0)
            {
                zeroByte++;
                continue;
            }

            Pm4MshdOriginTile? tile = LoadTile(path, bytes, resolvedAdt);
            if (tile is not null)
                tiles.Add(tile);
        }

        return Compute(tiles, resolved, resolvedAdt, files.Length, zeroByte, tiles.Count);
    }

    /// <summary>Runs the stored-vs-computed logic over pre-extracted tiles (used by unit tests).</summary>
    public static Pm4MshdOriginReport Analyze(
        IReadOnlyList<Pm4MshdOriginTile> tiles,
        string inputDirectory = "", string adtDirectory = "")
        => Compute(tiles, inputDirectory, adtDirectory, tiles.Count, 0, tiles.Count);

    private static Pm4MshdOriginTile? LoadTile(string path, byte[] bytes, string adtDirectory)
    {
        string fileId = Path.GetFileName(path);
        if (!Pm4CoordinateService.TryParseTileCoordinates(fileId, out int tileX, out int tileY))
            return null;

        Pm4ResearchDocument document = Pm4ResearchReader.Read(bytes, path);
        Pm4KnownChunkSet c = document.KnownChunks;
        if (c.Mshd is null)
            return null;

        Vector3[] msvt = c.Msvt.ToArray();
        Vector3[] mscn = c.Mscn.ToArray();
        Vector3[] mprl = c.Mprl.Select(static p => p.Position).ToArray();
        (double msvtMinX, double msvtMaxX) = Extent(msvt, 0);
        (double msvtMinY, double msvtMaxY) = Extent(msvt, 1);
        (double mscnMinX, double mscnMaxX) = Extent(mscn, 0);
        (double mscnMinY, double mscnMaxY) = Extent(mscn, 1);
        (double mprlMinX, double mprlMaxX) = Extent(mprl, 0);
        (double mprlMinY, double mprlMaxY) = Extent(mprl, 1);

        AdtExtentResult adt = ReadAdtExtents(ResolveAdtPath(path, adtDirectory));

        return new Pm4MshdOriginTile(
            fileId, tileX, tileY, c.Mshd.Field00, c.Mshd.Field04, c.Mshd.Field08,
            msvt.Length, msvtMinX, msvtMaxX, msvtMinY, msvtMaxY,
            mscn.Length, mscnMinX, mscnMaxX, mscnMinY, mscnMaxY,
            mprl.Length, mprlMinX, mprlMaxX, mprlMinY, mprlMaxY,
            adt.ModfCount, adt.ModfMinX, adt.ModfMaxX, adt.ModfMinY, adt.ModfMaxY,
            adt.MddfCount, adt.MddfMinX, adt.MddfMaxX, adt.MddfMinY, adt.MddfMaxY,
            adt.HasAdt, c.Msur.Count);
    }

    private static Pm4MshdOriginReport Compute(
        IReadOnlyList<Pm4MshdOriginTile> tiles,
        string inputDirectory, string adtDirectory,
        int filesTotal, int filesZeroByte, int filesWithMshd)
    {
        ArgumentNullException.ThrowIfNull(tiles);

        Pm4MshdEndpointSample[] samples = BuildSamples(tiles);
        var criteria = new List<Pm4MshdOriginCriterion>();
        AddStoredCriteria(samples, criteria);
        AddComputedCriteria(samples, criteria);
        AddShuffledControl(tiles, samples, criteria);

        Pm4MshdConstantBCheck[] constantB = ConstantBChecks(tiles);
        criteria.Add(new Pm4MshdOriginCriterion(
            "stored-constant-same-b", "(a) STORED",
            "Connected components sharing a B value must carry identical fitted endpoints if one rectangle is stored per B.",
            "none",
            constantB.Sum(static c => c.AxesCompared), constantB.Sum(static c => c.ConstantAxes),
            Rate(constantB.Sum(static c => c.ConstantAxes), constantB.Sum(static c => c.AxesCompared)),
            null, null, constantB.Length,
            $"b-values-with-multiple-components={constantB.Length}",
            constantB.Length == 0 ? "inconclusive"
                : constantB.All(static c => c.ConstantAxes == c.AxesCompared) ? "supports-stored" : "refutes-naive-stored"));

        Pm4MshdCrossAxisCheck[] crossAxis = CrossAxisChecks(tiles);
        Pm4MshdRectangleObservation[] observations = tiles.Select(ToObservation).ToArray();
        Pm4MshdRectangleReport baseline = Pm4MshdRectangleProbe.Analyze(observations, inputDirectory);

        string[] notes =
        [
            "Authority: Titi PM4.md MSHD L488-504 (https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md); delta receipt specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md. External claim, not a local receipt.",
            $"Tile span clamp = {TileSpan}; shuffle seed = {ShuffleSeed}; endpoint tolerance = +/-{EndpointTolerance} yd; alignment tolerance = +/-{AlignTolerance} yd; control survival threshold = {SurvivalFraction:P0} of original |r|.",
            "A is fitted on the stored-Y tile index (filename first number); C on the stored-X tile index (filename second number), per the fetched upstream and Pm4CoordinateService.",
            "Fitted endpoints are reused from Pm4MshdRectangleProbe.Analyze; LoResidual = Lo - tileMin*534 and HiResidual = Hi - tileMax*534 control for the group's tile span.",
            "Geometry extents are min/max in raw MSVT distance-from-origin space; MODF bounds are converted from placement space with MapOrigin - placement, MDDF contributes a degenerate point extent. Endpoint-vs-geometry MAE uses ABSOLUTE world coordinates so a wrong-group partner in another tile region cannot accidentally fit; residual fields are retained for tile-span-controlled inspection.",
            "STORED rival predictions tested: tile-grid-aligned endpoints, a small discrete endpoint set, and endpoint constancy across same-B components. A stored rectangle may legitimately have arbitrary endpoints, so a low alignment rate refutes only the naive tile-aligned variant, not STORED in general.",
            "COMPUTED rival predictions tested: endpoint residuals track group geometry extrema with a near-constant margin, and break under wrong-group geometry and shuffled group labels.",
            "Wrong-group control pairs each group with a different-B group deterministically in sorted (B, axis, tileMin) order; shuffled labels use seed 20261206.",
            "Cross-axis 'survives' means the control retains at least half the original absolute Pearson r; it is a descriptive threshold, not a semantic decision.",
            "Pearson r is descriptive association, not semantics; compilation and synthetic unit tests never prove runtime, visual or client behaviour.",
        ];

        return new Pm4MshdOriginReport(
            inputDirectory, adtDirectory, filesTotal, filesZeroByte, filesWithMshd,
            tiles.Count(static t => t.HasAdt),
            samples, criteria, crossAxis, constantB, baseline.PositiveGroups,
            baseline.ObservedFitNoB1, notes);
    }

    // ── Sample construction ────────────────────────────────────────────────────────────────

    private static Pm4MshdEndpointSample[] BuildSamples(IReadOnlyList<Pm4MshdOriginTile> tiles)
    {
        Pm4MshdRectangleObservation[] observations = tiles.Select(ToObservation).ToArray();
        Pm4MshdRectangleReport report = Pm4MshdRectangleProbe.Analyze(observations);
        var samples = new List<Pm4MshdEndpointSample>();

        foreach (Pm4MshdRectangleGroup group in report.Groups)
        {
            Pm4MshdOriginTile[] members = tiles.Where(t => t.B == group.B).ToArray();
            foreach (Pm4MshdAxisFit? fit in new[] { group.AFit, group.CFit })
            {
                if (fit is null)
                    continue;

                bool useA = fit.Axis.StartsWith("A", StringComparison.Ordinal);
                int tileMin = fit.Tiles.Min(static t => t.TileIndex);
                int tileMax = fit.Tiles.Max(static t => t.TileIndex);
                double loResidual = fit.Lo - tileMin * (double)TileSpan;
                double hiResidual = fit.Hi - tileMax * (double)TileSpan;

                var sources = new List<Pm4MshdSourceExtent>(SourceNames.Length);
                foreach (string source in SourceNames)
                {
                    (double geoMin, double geoMax, bool available) = GroupExtent(members, source, useA);
                    double minResidual = available ? geoMin - tileMin * (double)TileSpan : 0;
                    double maxResidual = available ? geoMax - tileMax * (double)TileSpan : 0;
                    sources.Add(new Pm4MshdSourceExtent(
                        source, available, minResidual, maxResidual,
                        available ? geoMin : 0, available ? geoMax : 0,
                        available ? fit.Lo - geoMin : 0,
                        available ? fit.Hi - geoMax : 0));
                }

                samples.Add(new Pm4MshdEndpointSample(
                    group.B, fit.Axis, fit.TileCount, tileMin, tileMax, fit.Lo, fit.Hi,
                    loResidual, hiResidual, DistanceToGrid(fit.Lo), DistanceToGrid(fit.Hi), sources));
            }
        }

        return samples.OrderBy(static s => s.B).ThenBy(static s => s.Axis, StringComparer.Ordinal)
            .ThenBy(static s => s.TileMin).ToArray();
    }

    private static Pm4MshdRectangleObservation ToObservation(Pm4MshdOriginTile t)
        => new(t.FileId, t.TileX, t.TileY, 12304, false, true, t.A, t.B, t.C,
            t.MsvtMaxX - t.MsvtMinX, t.MsvtMaxY - t.MsvtMinY,
            t.MscnMaxX - t.MscnMinX, t.MscnMaxY - t.MscnMinY,
            t.MprlMaxX - t.MprlMinX, t.MprlMaxY - t.MprlMinY,
            t.Surfaces, 0);

    private static (double Min, double Max, bool Available) GroupExtent(
        IReadOnlyList<Pm4MshdOriginTile> members, string source, bool useA)
    {
        double min = double.MaxValue, max = double.MinValue;
        bool any = false;
        foreach (Pm4MshdOriginTile t in members)
        {
            int count;
            double lo, hi;
            switch (source)
            {
                case "Msvt":
                    count = t.MsvtCount; lo = useA ? t.MsvtMinY : t.MsvtMinX; hi = useA ? t.MsvtMaxY : t.MsvtMaxX; break;
                case "Mscn":
                    count = t.MscnCount; lo = useA ? t.MscnMinY : t.MscnMinX; hi = useA ? t.MscnMaxY : t.MscnMaxX; break;
                case "Mprl":
                    count = t.MprlCount; lo = useA ? t.MprlMinY : t.MprlMinX; hi = useA ? t.MprlMaxY : t.MprlMaxX; break;
                case "AdtModf":
                    count = t.AdtModfCount; lo = useA ? t.AdtModfMinY : t.AdtModfMinX; hi = useA ? t.AdtModfMaxY : t.AdtModfMaxX; break;
                case "AdtMddf":
                    count = t.AdtMddfCount; lo = useA ? t.AdtMddfMinY : t.AdtMddfMinX; hi = useA ? t.AdtMddfMaxY : t.AdtMddfMaxX; break;
                default:
                    continue;
            }

            if (count <= 0)
                continue;
            any = true;
            min = Math.Min(min, lo);
            max = Math.Max(max, hi);
        }

        return any ? (min, max, true) : (0, 0, false);
    }

    // ── STORED criteria ────────────────────────────────────────────────────────────────────

    private static void AddStoredCriteria(
        Pm4MshdEndpointSample[] samples, List<Pm4MshdOriginCriterion> criteria)
    {
        int endpoints = samples.Length * 2;
        int aligned = samples.Count(static s => s.DistanceToTileGridLo <= AlignTolerance)
                    + samples.Count(static s => s.DistanceToTileGridHi <= AlignTolerance);
        double gridMae = samples.Length == 0 ? 0
            : samples.Average(static s => (s.DistanceToTileGridLo + s.DistanceToTileGridHi) / 2.0);
        criteria.Add(new Pm4MshdOriginCriterion(
            "stored-tile-aligned-endpoints", "(a) STORED",
            "Fitted rectangle endpoints should fall on tile boundaries if the rectangle is a stored whole-tile object.",
            "none", endpoints, aligned, Rate(aligned, endpoints), gridMae, null, samples.Length,
            $"mean-distance-to-534-grid={gridMae:F2} yd",
            endpoints > 0 && aligned / (double)endpoints >= 0.8 ? "supports-stored" : "refutes-naive-stored"));

        double[] loResiduals = samples.Select(static s => Math.Round(s.LoResidual, 3)).ToArray();
        int distinct = loResiduals.Distinct().Count();
        int topFive = loResiduals.GroupBy(static v => v).OrderByDescending(static g => g.Count())
            .Take(5).Sum(static g => g.Count());
        criteria.Add(new Pm4MshdOriginCriterion(
            "stored-discrete-endpoints", "(a) STORED",
            "A small set of recurring endpoint residuals is consistent with a fixed stored rectangle set; a near-unique set is not.",
            "none", samples.Length, topFive, Rate(topFive, samples.Length), null, null, samples.Length,
            $"distinct-lo-residuals={distinct}; top-5-coverage={Rate(topFive, samples.Length):F4}",
            samples.Length > 0 && distinct <= 10 ? "supports-stored" : "refutes-naive-stored"));
    }

    // ── COMPUTED criteria ──────────────────────────────────────────────────────────────────

    private static void AddComputedCriteria(
        Pm4MshdEndpointSample[] samples, List<Pm4MshdOriginCriterion> criteria)
    {
        foreach (string source in SourceNames)
        {
            Pm4MshdEndpointSample[] valid = samples
                .Where(s => s.Sources.Any(x => x.Source == source && x.Available)).ToArray();
            if (valid.Length < 2)
                continue;

            double[] trueLo = valid.Select(s => ExtentOf(s, source).MarginLo).ToArray();
            double[] trueHi = valid.Select(s => ExtentOf(s, source).MarginHi).ToArray();
            double medianLo = Median(trueLo), medianHi = Median(trueHi);
            double trueMae = valid.Average(s =>
                (Math.Abs(ExtentOf(s, source).MarginLo - medianLo)
                 + Math.Abs(ExtentOf(s, source).MarginHi - medianHi)) / 2.0);

            double wrongMae = 0;
            double[] wrongLo = new double[valid.Length], wrongHi = new double[valid.Length];
            for (int i = 0; i < valid.Length; i++)
            {
                Pm4MshdSourceExtent partner = ExtentOf(WrongPartner(valid, i), source);
                wrongLo[i] = valid[i].Lo - partner.GeoMinAbsolute;
                wrongHi[i] = valid[i].Hi - partner.GeoMaxAbsolute;
                wrongMae += (Math.Abs(wrongLo[i] - medianLo) + Math.Abs(wrongHi[i] - medianHi)) / 2.0;
            }
            wrongMae /= valid.Length;

            double rLo = Pearson(valid.Select(static s => s.Lo).ToArray(),
                valid.Select(s => ExtentOf(s, source).GeoMinAbsolute).ToArray()) ?? 0;
            double rHi = Pearson(valid.Select(static s => s.Hi).ToArray(),
                valid.Select(s => ExtentOf(s, source).GeoMaxAbsolute).ToArray()) ?? 0;
            double wrongRLo = Pearson(valid.Select(static s => s.Lo).ToArray(), wrongLo) ?? 0;
            double wrongRHi = Pearson(valid.Select(static s => s.Hi).ToArray(), wrongHi) ?? 0;

            criteria.Add(new Pm4MshdOriginCriterion(
                $"computed-{source}-matching-axis", "(b) COMPUTED",
                "Endpoint residuals should track group geometry extrema with a near-constant margin; wrong-group geometry should fit worse.",
                "wrong-group", valid.Length, 0, null, trueMae, rLo, valid.Length,
                $"wrongGroupMae={wrongMae:F2}; rHi={rHi:F4}; wrongGroupRLo={wrongRLo:F4}; wrongGroupRHi={wrongRHi:F4}; medianMarginLo={medianLo:F2}; medianMarginHi={medianHi:F2}; coordinate=absolute-world",
                trueMae < wrongMae ? "supports-computed" : "inconclusive"));

            double[] allMargins = trueLo.Concat(trueHi).ToArray();
            int withinSpan = allMargins.Count(static m => Math.Abs(m) <= TileSpan);
            criteria.Add(new Pm4MshdOriginCriterion(
                $"computed-{source}-margin-within-tile-span", "(b) COMPUTED",
                "Endpoint minus geometry extent should be a small margin (upstream: median about +28 yd, clamped at 534).",
                "none", allMargins.Length, withinSpan, Rate(withinSpan, allMargins.Length), null, null, valid.Length,
                $"median-margin={Median(allMargins):F2} yd; p10={Percentile(allMargins, 0.10):F2}; p90={Percentile(allMargins, 0.90):F2}",
                allMargins.Length > 0 && withinSpan / (double)allMargins.Length >= 0.8 ? "supports-computed" : "inconclusive"));
        }
    }

    private static void AddShuffledControl(
        IReadOnlyList<Pm4MshdOriginTile> tiles,
        Pm4MshdEndpointSample[] samples, List<Pm4MshdOriginCriterion> criteria)
    {
        Pm4MshdEndpointSample[] shuffledSamples = BuildSamples(ShuffleLabels(tiles));
        var details = new List<string>();
        bool anySeparation = false;
        foreach (string source in SourceNames)
        {
            Pm4MshdEndpointSample[] trueValid = samples
                .Where(s => s.Sources.Any(x => x.Source == source && x.Available)).ToArray();
            Pm4MshdEndpointSample[] shuffledValid = shuffledSamples
                .Where(s => s.Sources.Any(x => x.Source == source && x.Available)).ToArray();
            if (trueValid.Length < 2 || shuffledValid.Length < 2)
                continue;

            double trueMae = MarginMae(trueValid, source);
            double shuffledMae = MarginMae(shuffledValid, source);
            if (trueMae < shuffledMae)
                anySeparation = true;
            details.Add($"{source}: true={trueMae:F2} shuffled={shuffledMae:F2}");
        }

        criteria.Add(new Pm4MshdOriginCriterion(
            "computed-shuffled-labels", "(b) COMPUTED",
            "Permuting B labels across the same tiles must degrade the endpoint-to-geometry fit if group membership carries a computed rectangle.",
            "shuffled-labels", samples.Length, 0, null, null, null, samples.Length,
            string.Join("; ", details), anySeparation ? "supports-computed" : "inconclusive"));
    }

    private static double MarginMae(Pm4MshdEndpointSample[] valid, string source)
    {
        double medianLo = Median(valid.Select(s => ExtentOf(s, source).MarginLo).ToArray());
        double medianHi = Median(valid.Select(s => ExtentOf(s, source).MarginHi).ToArray());
        return valid.Average(s =>
            (Math.Abs(ExtentOf(s, source).MarginLo - medianLo)
             + Math.Abs(ExtentOf(s, source).MarginHi - medianHi)) / 2.0);
    }

    private static Pm4MshdSourceExtent ExtentOf(Pm4MshdEndpointSample sample, string source)
        => sample.Sources.First(x => x.Source == source);

    private static Pm4MshdEndpointSample WrongPartner(Pm4MshdEndpointSample[] ordered, int index)
    {
        for (int step = 1; step <= ordered.Length; step++)
        {
            Pm4MshdEndpointSample candidate = ordered[(index + step) % ordered.Length];
            if (candidate.B != ordered[index].B)
                return candidate;
        }
        return ordered[index];
    }

    // ── Same-B component constancy ─────────────────────────────────────────────────────────

    private static Pm4MshdConstantBCheck[] ConstantBChecks(IReadOnlyList<Pm4MshdOriginTile> tiles)
    {
        var checks = new List<Pm4MshdConstantBCheck>();
        foreach (IGrouping<uint, Pm4MshdOriginTile> group in tiles.GroupBy(static t => t.B).OrderBy(static g => g.Key))
        {
            Pm4MshdOriginTile[][] components = ConnectedComponents(group.ToArray());
            if (components.Length < 2)
                continue;

            foreach (bool useA in new[] { true, false })
            {
                var fits = new List<(double LoResidual, double HiResidual)>();
                foreach (Pm4MshdOriginTile[] component in components)
                {
                    (double, double, double, double)? fit = FitAxis(component, useA);
                    if (fit.HasValue)
                        fits.Add((fit.Value.Item3, fit.Value.Item4));
                }
                if (fits.Count < 2)
                    continue;

                bool constant = fits.All(f =>
                    Math.Abs(f.LoResidual - fits[0].LoResidual) <= EndpointTolerance
                    && Math.Abs(f.HiResidual - fits[0].HiResidual) <= EndpointTolerance);
                checks.Add(new Pm4MshdConstantBCheck(
                    group.Key, components.Length, 1, constant ? 1 : 0, constant ? 1.0 : 0.0));
            }
        }
        return checks.ToArray();
    }

    /// <summary>Replicates the interval formula in Pm4MshdRectangleProbe.BuildAxisFit (L312–360).</summary>
    private static (double Lo, double Hi, double LoResidual, double HiResidual)? FitAxis(
        IReadOnlyList<Pm4MshdOriginTile> members, bool useA)
    {
        int tileMin = int.MaxValue, tileMax = int.MinValue;
        foreach (Pm4MshdOriginTile t in members)
        {
            double value = useA ? t.A : t.C;
            if (value <= 0)
                continue;
            int index = useA ? t.TileX : t.TileY;
            tileMin = Math.Min(tileMin, index);
            tileMax = Math.Max(tileMax, index);
        }
        if (tileMin == int.MaxValue || tileMax <= tileMin)
            return null;

        double lowValue = 0, highValue = 0;
        foreach (Pm4MshdOriginTile t in members)
        {
            int index = useA ? t.TileX : t.TileY;
            double value = useA ? t.A : t.C;
            if (value <= 0)
                continue;
            if (index == tileMin)
                lowValue = value;
            if (index == tileMax)
                highValue = value;
        }

        double lo = (tileMin + 1) * (double)TileSpan - lowValue;
        double hi = tileMax * (double)TileSpan + highValue;
        if (hi <= lo)
            return null;
        return (lo, hi, lo - tileMin * (double)TileSpan, hi - tileMax * (double)TileSpan);
    }

    private static Pm4MshdOriginTile[][] ConnectedComponents(IReadOnlyList<Pm4MshdOriginTile> members)
    {
        var tiles = members.Select(static t => (t.TileX, t.TileY)).ToHashSet();
        var seen = new HashSet<(int, int)>();
        var components = new List<Pm4MshdOriginTile[]>();
        foreach ((int x, int y) in tiles)
        {
            if (!seen.Add((x, y)))
                continue;
            var found = new List<Pm4MshdOriginTile>();
            var stack = new Stack<(int, int)>();
            stack.Push((x, y));
            while (stack.Count > 0)
            {
                (int cx, int cy) = stack.Pop();
                found.AddRange(members.Where(t => t.TileX == cx && t.TileY == cy));
                foreach ((int nx, int ny) in new[] { (cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1) })
                {
                    if (tiles.Contains((nx, ny)) && seen.Add((nx, ny)))
                        stack.Push((nx, ny));
                }
            }
            components.Add(found.ToArray());
        }
        return components.ToArray();
    }

    // ── Cross-axis reconciliation ──────────────────────────────────────────────────────────

    private static Pm4MshdCrossAxisCheck[] CrossAxisChecks(IReadOnlyList<Pm4MshdOriginTile> tiles)
    {
        Pm4MshdOriginTile[] all = tiles.OrderBy(static t => t.FileId, StringComparer.Ordinal).ToArray();
        var checks = new List<Pm4MshdCrossAxisCheck>(CrossAxisPairs.Length * 2);

        // "geometry" reproduces the phase-2g denominator (Surfaces > 0, n=309); "all" is the
        // full 502-file denominator. Both are reported so the earlier r values can be reconciled.
        foreach ((string scope, Pm4MshdOriginTile[] eligible) in new[]
                 {
                     ("all", all),
                     ("geometry", all.Where(static t => t.Surfaces > 0).ToArray()),
                 })
        {
            foreach ((string field, string metric) in CrossAxisPairs)
            {
                double[] values = eligible.Select(t => FieldValue(t, field)).ToArray();
                double[] measures = eligible.Select(t => MetricValue(t, metric)).ToArray();
                double original = Pearson(values, measures) ?? 0;

                double[] wrong = new double[eligible.Length];
                for (int i = 0; i < eligible.Length; i++)
                {
                    int partner = WrongTilePartner(eligible, i);
                    wrong[i] = MetricValue(eligible[partner], metric);
                }
                double wrongR = Pearson(values, wrong) ?? 0;

                double[] groupValues = new double[eligible.Length], groupMeasures = new double[eligible.Length];
                foreach (IGrouping<uint, Pm4MshdOriginTile> group in eligible.GroupBy(static t => t.B))
                {
                    int[] indices = group.Select(t => Array.IndexOf(eligible, t)).ToArray();
                    double meanValue = indices.Average(i => values[i]);
                    double meanMeasure = indices.Average(i => measures[i]);
                    foreach (int i in indices)
                    {
                        groupValues[i] = values[i] - meanValue;
                        groupMeasures[i] = measures[i] - meanMeasure;
                    }
                }
                double withinR = Pearson(groupValues, groupMeasures) ?? 0;

                checks.Add(new Pm4MshdCrossAxisCheck(
                    field, metric, scope, original, wrongR, withinR, eligible.Length,
                    Survives(original, wrongR), Survives(original, withinR)));
            }
        }

        return checks.ToArray();
    }

    private static int WrongTilePartner(Pm4MshdOriginTile[] ordered, int index)
    {
        for (int step = 1; step <= ordered.Length; step++)
        {
            int candidate = (index + step) % ordered.Length;
            if (ordered[candidate].B != ordered[index].B)
                return candidate;
        }
        return index;
    }

    private static bool Survives(double original, double control)
        => Math.Abs(original) > 1e-9 && Math.Abs(control) >= SurvivalFraction * Math.Abs(original);

    private static double FieldValue(Pm4MshdOriginTile t, string field)
        => field == "A" ? t.A : t.C;

    private static double MetricValue(Pm4MshdOriginTile t, string metric)
        => metric switch
        {
            "MsvtSpanX" => t.MsvtMaxX - t.MsvtMinX,
            "MsvtSpanY" => t.MsvtMaxY - t.MsvtMinY,
            "MscnSpanX" => t.MscnMaxX - t.MscnMinX,
            "MscnSpanY" => t.MscnMaxY - t.MscnMinY,
            "MprlSpanX" => t.MprlMaxX - t.MprlMinX,
            "MprlSpanY" => t.MprlMaxY - t.MprlMinY,
            _ => 0,
        };

    // ── ADT extent reader (minimal, read-only) ─────────────────────────────────────────────

    private sealed record AdtExtentResult(
        bool HasAdt, int ModfCount, int MddfCount,
        double ModfMinX, double ModfMaxX, double ModfMinY, double ModfMaxY,
        double MddfMinX, double MddfMaxX, double MddfMinY, double MddfMaxY);

    private static string ResolveAdtPath(string pm4Path, string adtDirectory)
    {
        // TryParseTileCoordinates requires the .pm4 suffix; pass the full filename, not the stem.
        string fileName = Path.GetFileName(pm4Path);
        string fileId = Path.GetFileNameWithoutExtension(pm4Path);
        if (Pm4CoordinateService.TryParseTileCoordinates(fileName, out int first, out int second))
        {
            string stem = fileId[..fileId.LastIndexOf('_')];
            stem = stem[..stem.LastIndexOf('_')];
            string candidate = Path.Combine(adtDirectory, $"{stem}_{first}_{second}_obj0.adt");
            if (File.Exists(candidate))
                return candidate;
        }

        return Pm4CoordinateService.TryGetObj0PathForPm4(pm4Path) ?? string.Empty;
    }

    private static AdtExtentResult ReadAdtExtents(string path)
    {
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
            return new AdtExtentResult(false, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);

        byte[] bytes = File.ReadAllBytes(path);
        Dictionary<string, (int Offset, int Size)> chunks = ScanTopLevelChunks(bytes);

        // LK ADTs carry MHDR with offsets; the older development ADTs have no MHDR and store
        // reversed fourCC tags (FDOM/FDDM) as top-level chunks. Both are handled here.
        (int modfOffset, int modfSize) = chunks.TryGetValue("MODF", out (int Offset, int Size) directModf)
            ? directModf : (0, 0);
        (int mddfOffset, int mddfSize) = chunks.TryGetValue("MDDF", out (int Offset, int Size) directMddf)
            ? directMddf : (0, 0);
        if (chunks.TryGetValue("MHDR", out (int Offset, int Size) mhdr))
        {
            (modfOffset, modfSize) = ResolveViaMhdr(bytes, mhdr.Offset, 28, chunks, "MODF");
            (mddfOffset, mddfSize) = ResolveViaMhdr(bytes, mhdr.Offset, 24, chunks, "MDDF");
        }

        if (modfSize <= 0 && mddfSize <= 0)
            return new AdtExtentResult(false, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);

        double modfMinX = double.MaxValue, modfMaxX = double.MinValue;
        double modfMinY = double.MaxValue, modfMaxY = double.MinValue;
        int modfCount = 0;
        for (int p = modfOffset; p + 64 <= modfOffset + modfSize; p += 64)
        {
            // MODF raw-space X = [bbMinY, bbMaxY] (offsets 40, 52); Y = [bbMinX, bbMaxX] (32, 44).
            float minX = ReadSingle(bytes, p + 40);
            float maxX = ReadSingle(bytes, p + 52);
            float minY = ReadSingle(bytes, p + 32);
            float maxY = ReadSingle(bytes, p + 44);
            modfMinX = Math.Min(modfMinX, minX); modfMaxX = Math.Max(modfMaxX, maxX);
            modfMinY = Math.Min(modfMinY, minY); modfMaxY = Math.Max(modfMaxY, maxY);
            modfCount++;
        }

        double mddfMinX = double.MaxValue, mddfMaxX = double.MinValue;
        double mddfMinY = double.MaxValue, mddfMaxY = double.MinValue;
        int mddfCount = 0;
        for (int p = mddfOffset; p + 36 <= mddfOffset + mddfSize; p += 36)
        {
            // MDDF raw-space X = rawX (offset 8); Y = rawY (offset 16). No extent: degenerate point.
            float x = ReadSingle(bytes, p + 8);
            float y = ReadSingle(bytes, p + 16);
            mddfMinX = Math.Min(mddfMinX, x); mddfMaxX = Math.Max(mddfMaxX, x);
            mddfMinY = Math.Min(mddfMinY, y); mddfMaxY = Math.Max(mddfMaxY, y);
            mddfCount++;
        }

        return new AdtExtentResult(true, modfCount, mddfCount,
            modfCount == 0 ? 0 : modfMinX, modfCount == 0 ? 0 : modfMaxX,
            modfCount == 0 ? 0 : modfMinY, modfCount == 0 ? 0 : modfMaxY,
            mddfCount == 0 ? 0 : mddfMinX, mddfCount == 0 ? 0 : mddfMaxX,
            mddfCount == 0 ? 0 : mddfMinY, mddfCount == 0 ? 0 : mddfMaxY);
    }

    private static Dictionary<string, (int Offset, int Size)> ScanTopLevelChunks(byte[] bytes)
    {
        Dictionary<string, (int, int)> chunks = ScanChunks(bytes, padOdd: false);
        return chunks.Count >= 2 ? chunks : ScanChunks(bytes, padOdd: true);
    }

    private static Dictionary<string, (int Offset, int Size)> ScanChunks(byte[] bytes, bool padOdd)
    {
        var chunks = new Dictionary<string, (int, int)>(StringComparer.Ordinal);
        int position = 0;
        while (position + 8 <= bytes.Length)
        {
            string tag = Encoding.ASCII.GetString(bytes, position, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > bytes.Length)
                break;
            if (!chunks.ContainsKey(tag))
                chunks[tag] = (position + 8, size);
            string reversed = new string(tag.Reverse().ToArray());
            if (!chunks.ContainsKey(reversed))
                chunks[reversed] = (position + 8, size);
            position += 8 + size + (padOdd ? size & 1 : 0);
        }
        return chunks;
    }

    private static (int Offset, int Size) ResolveViaMhdr(
        byte[] bytes, int mhdrDataOffset, int fieldOffset,
        IReadOnlyDictionary<string, (int Offset, int Size)> chunks, string tag)
    {
        if (mhdrDataOffset + fieldOffset + 4 <= bytes.Length)
        {
            int relative = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(mhdrDataOffset + fieldOffset, 4));
            int header = mhdrDataOffset + relative;
            if (relative > 0 && header + 8 <= bytes.Length)
            {
                string found = Encoding.ASCII.GetString(bytes, header, 4);
                int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(header + 4, 4));
                string reversedTag = new string(tag.Reverse().ToArray());
                if ((string.Equals(found, tag, StringComparison.Ordinal) || string.Equals(found, reversedTag, StringComparison.Ordinal))
                    && size >= 0 && header + 8 + size <= bytes.Length)
                    return (header + 8, size);
            }
        }
        return chunks.TryGetValue(tag, out (int Offset, int Size) fallback) ? fallback : (0, 0);
    }

    private static float ReadSingle(byte[] bytes, int offset)
        => BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(offset, 4)));

    // ── Arithmetic helpers ─────────────────────────────────────────────────────────────────

    private static (double Min, double Max) Extent(IReadOnlyList<Vector3> points, int component)
    {
        if (points.Count == 0)
            return (0, 0);
        double min = double.MaxValue, max = double.MinValue;
        foreach (Vector3 p in points)
        {
            double value = component switch { 0 => p.X, 1 => p.Y, _ => p.Z };
            min = Math.Min(min, value);
            max = Math.Max(max, value);
        }
        return (min, max);
    }

    private static double DistanceToGrid(double value)
    {
        double remainder = Math.Abs(value % TileSpan);
        return Math.Min(remainder, TileSpan - remainder);
    }

    private static double Median(double[] values)
        => Percentile(values, 0.5);

    private static double Percentile(double[] values, double fraction)
    {
        if (values.Length == 0)
            return 0;
        double[] sorted = values.OrderBy(static v => v).ToArray();
        double position = (sorted.Length - 1) * fraction;
        int lower = (int)Math.Floor(position), upper = (int)Math.Ceiling(position);
        return lower == upper ? sorted[lower]
            : sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
    }

    private static double? Pearson(double[] x, double[] y)
    {
        if (x.Length < 2 || x.Length != y.Length)
            return null;
        double meanX = x.Average(), meanY = y.Average();
        double sxy = 0, sxx = 0, syy = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double dx = x[i] - meanX, dy = y[i] - meanY;
            sxy += dx * dy;
            sxx += dx * dx;
            syy += dy * dy;
        }
        return sxx <= 1e-12 || syy <= 1e-12 ? null : sxy / Math.Sqrt(sxx * syy);
    }

    private static double? Rate(int numerator, int denominator)
        => denominator == 0 ? null : numerator / (double)denominator;

    private static Pm4MshdOriginTile[] ShuffleLabels(IReadOnlyList<Pm4MshdOriginTile> tiles)
    {
        uint[] labels = tiles.Select(static t => t.B).ToArray();
        var rng = new Random(ShuffleSeed);
        for (int i = labels.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (labels[i], labels[j]) = (labels[j], labels[i]);
        }
        return tiles.Select((t, i) => t with { B = labels[i] }).ToArray();
    }
}
