using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>One file's read-only input to the Q08 MSLK upper-half probe.</summary>
public sealed record Pm4MslkUpperHalfInput(
    string FileId, int TileX, int TileY,
    IReadOnlyList<Pm4MsurEntry> Msur,
    IReadOnlyList<Pm4MslkEntry> Mslk);

/// <summary>One upper-half value in a target-presence group's distribution.</summary>
public sealed record Pm4MslkUpperHalfValue(
    int UpperHalf, long Count, double Rate);

/// <summary>
/// One target-presence group. Every rate carries its denominator (<see cref="Links"/>); a group
/// below the minimum denominator is marked <see cref="Inconclusive"/> rather than reported as a
/// result.
/// </summary>
public sealed record Pm4MslkUpperHalfGroup(
    string Label,
    long Links,
    long FffffCount,
    long NonFffffCount,
    double FffffRate,
    int DistinctUpperHalves,
    IReadOnlyList<Pm4MslkUpperHalfValue> Distribution,
    bool Inconclusive,
    string Note);

/// <summary>
/// 3x2 contingency test of upper-half value against target presence. <see cref="RateSpread"/> is
/// the maximum per-group <c>0xFFFF</c> rate minus the minimum; <see cref="ChiSquare"/> and
/// <see cref="CramersV"/> are zero by definition when no non-<c>0xFFFF</c> value exists.
/// </summary>
public sealed record Pm4MslkUpperHalfContingency(
    long TotalLinks, long FffffTotal, long NonFffffTotal, double FffffRate,
    double RateSpread, double ChiSquare, double CramersV,
    bool VariesWithPresence, string Note);

/// <summary>A named positive, negative, wrong-target or fixture control with an a priori criterion.</summary>
public sealed record Pm4MslkUpperHalfControl(
    string Name, string Role, long Denominator, long Hits, double Rate,
    double Delta, bool Passed, string Criterion);

/// <summary>Census of the optional companion fixture. No companion bytes are read.</summary>
public sealed record Pm4MslkUpperHalfCompanionCensus(
    bool Present, int FilesTotal, int FilesZeroByte);

/// <summary>Complete read-only Q08 report. All rates carry their denominators.</summary>
public sealed record Pm4MslkUpperHalfReport(
    string InputDirectory,
    int FilesTotal, int FilesZeroByte, int FilesWithMslk,
    long MslkRecords,
    int ShuffleSeed,
    IReadOnlyList<Pm4MslkUpperHalfGroup> Groups,
    Pm4MslkUpperHalfContingency Contingency,
    IReadOnlyList<Pm4MslkUpperHalfControl> Controls,
    Pm4MslkUpperHalfCompanionCensus Companion,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only discriminating probe for Spec 279 Q08: the upper half of <c>MSLK._0x0c</c> (LinkId).
/// </summary>
/// <remarks>
/// <para>
/// <b>Field layout (verified against <see cref="Pm4ResearchReader.ParseMslk"/>, 20-byte stride).</b>
/// <c>0x0c</c> u32 <see cref="Pm4MslkEntry.LinkId"/>; upper half = <c>(LinkId >> 16) & 0xFFFF</c>.
/// The low half is the target tile address (X = low byte, Y = next byte, reference §4.2).
/// </para>
/// <para>
/// <b>Grouping is independent of the field under test.</b> Target presence is classified from the
/// LOW 16 bits plus <see cref="Pm4MslkEntry.RefIndex"/> against the addressed tile's MSUR count:
/// <list type="bullet">
/// <item><c>present-target</c>: addressed tile exists in the corpus and RefIndex is in range.</item>
/// <item><c>absent-target</c>: addressed tile is missing from the corpus.</item>
/// <item><c>out-of-range</c>: addressed tile exists but RefIndex >= its MSUR count.</item>
/// </list>
/// The upper half is never used to classify, so a varying upper half cannot hide from the grouping.
/// </para>
/// <para>
/// <b>Controls.</b> Positive: the present-target group's <c>0xFFFF</c> rate (the discriminating
/// population named in the register next test). Negative: fixed-seed (<see cref="ShuffleSeed"/>)
/// permutation of the target-group labels. Wrong-target: reclassify with X = (X+1) mod 256. Fixture:
/// a missing or zero-byte companion directory is a census only and must not crash the probe.
/// </para>
/// <para>
/// Read-only: no production reader, writer, viewer, client root, GPU or training path is touched, and
/// no per-link data is exported. Compilation and unit tests never prove runtime, visual, FPS, audio or
/// real-client behaviour.
/// </para>
/// </remarks>
public static class Pm4MslkUpperHalfProbe
{
    /// <summary>Fixed seed for the shuffled-address control (manifest seed).</summary>
    public const int ShuffleSeed = 20261206;

    /// <summary>Minimum group denominator before a group is treated as a result.</summary>
    public const int MinGroupDenominator = 100;

    /// <summary>Minimum per-group rate spread that counts as "varies with target presence".</summary>
    public const double VariationThreshold = 0.001;

    /// <summary>Maximum per-group rate change a control may introduce and still pass.</summary>
    public const double ControlDeltaThreshold = 0.01;

    private const int MaxDistributionValues = 16;
    private const int GroupPresent = 0;
    private const int GroupAbsent = 1;
    private const int GroupOutOfRange = 2;
    private static readonly string[] GroupLabels = ["present-target", "absent-target", "out-of-range"];

    /// <summary>Loads every <c>*.pm4</c> in <paramref name="directory"/> and runs the probe.</summary>
    public static Pm4MslkUpperHalfReport AnalyzeDirectory(string directory, string? companionDirectory = null)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(directory);
        var inputs = new List<Pm4MslkUpperHalfInput>();
        int zeroByte = 0;

        foreach (string path in Directory
                     .EnumerateFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase))
        {
            if (!Pm4CoordinateService.TryParseTileCoordinates(path, out int tileX, out int tileY))
                continue;

            byte[] bytes = File.ReadAllBytes(path);
            if (bytes.Length == 0)
            {
                zeroByte++;
                continue;
            }

            Pm4KnownChunkSet chunks = Pm4ResearchReader.Read(bytes, path).KnownChunks;
            inputs.Add(new Pm4MslkUpperHalfInput(
                Path.GetFileName(path), tileX, tileY, chunks.Msur, chunks.Mslk));
        }

        Pm4MslkUpperHalfCompanionCensus companion = CensusCompanion(companionDirectory);
        return Analyze(inputs, resolved, zeroByte, companion);
    }

    /// <summary>Runs the probe over pre-extracted inputs (used by unit tests).</summary>
    public static Pm4MslkUpperHalfReport Analyze(
        IReadOnlyList<Pm4MslkUpperHalfInput> inputs,
        string inputDirectory = "",
        int filesZeroByte = 0,
        Pm4MslkUpperHalfCompanionCensus? companion = null)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        companion ??= new Pm4MslkUpperHalfCompanionCensus(false, 0, 0);

        int fileCount = inputs.Count;
        var byTile = new Dictionary<(int X, int Y), int>();
        for (int f = 0; f < fileCount; f++)
        {
            Pm4MslkUpperHalfInput input = inputs[f];
            if (!byTile.TryAdd((input.TileX, input.TileY), f))
                throw new ArgumentException($"Duplicate tile coordinates ({input.TileX},{input.TileY}).");
        }

        var observations = new List<Observation>();
        var distributions = new Dictionary<int, long>[]
        {
            new(), new(), new(),
        };
        long mslkRecords = 0;
        int filesWithMslk = 0;

        for (int f = 0; f < fileCount; f++)
        {
            Pm4MslkUpperHalfInput input = inputs[f];
            if (input.Mslk.Count > 0)
                filesWithMslk++;

            foreach (Pm4MslkEntry link in input.Mslk)
            {
                mslkRecords++;
                int upper = (int)((link.LinkId >> 16) & 0xFFFFu);
                int targetX = (int)(link.LinkId & 0xFFu);
                int targetY = (int)((link.LinkId >> 8) & 0xFFu);

                int group = Classify(byTile, inputs, targetX, targetY, link.RefIndex);
                int wrongGroup = Classify(byTile, inputs, (targetX + 1) & 0xFF, targetY, link.RefIndex);

                observations.Add(new Observation(upper, group, wrongGroup));
                distributions[group][upper] = distributions[group].GetValueOrDefault(upper) + 1;
            }
        }

        IReadOnlyList<Pm4MslkUpperHalfGroup> groups = BuildGroups(distributions);
        Pm4MslkUpperHalfContingency contingency = BuildContingency(groups);
        IReadOnlyList<Pm4MslkUpperHalfControl> controls = BuildControls(
            observations, groups, filesZeroByte, companion);

        string[] notes =
        [
            "Field layout verified against Pm4ResearchReader.ParseMslk (20-byte stride): 0x0c is u32 LinkId; upper half = (LinkId >> 16) & 0xFFFF.",
            "Target presence is classified from the LOW 16 bits only (X = low byte, Y = next byte) plus RefIndex vs the addressed tile's MSUR count; the upper half under test is never used to classify, so a varying upper half cannot hide from the group assignment.",
            "present-target: addressed tile exists and RefIndex < its MSUR count; absent-target: addressed tile missing from corpus; out-of-range: addressed tile exists but RefIndex >= its MSUR count.",
            "Contingency is a 3x2 chi-square (group x {0xFFFF, other}), df=2; Cramer's V = sqrt(chi2/N). When no non-0xFFFF value exists, chi2 and V are 0 by definition.",
            $"Groups below {MinGroupDenominator} links are marked inconclusive; rates are still reported with denominators.",
            $"Shuffled-address and wrong-target controls use the fixed manifest seed {ShuffleSeed}; wrong target = (X+1) mod 256 with the same Y.",
            "The companion fixture is census-only: no companion bytes are read; a missing or zero-byte companion directory must not crash the probe.",
            "Read-only: no production reader, writer, viewer, client root, GPU or training path is touched. Compilation and unit tests never prove runtime, visual, FPS, audio or real-client behaviour.",
        ];

        return new Pm4MslkUpperHalfReport(
            inputDirectory,
            inputs.Count, filesZeroByte, filesWithMslk,
            mslkRecords, ShuffleSeed,
            groups, contingency, controls, companion, notes);
    }

    private static int Classify(
        Dictionary<(int X, int Y), int> byTile,
        IReadOnlyList<Pm4MslkUpperHalfInput> inputs,
        int targetX, int targetY, int refIndex)
    {
        if (!byTile.TryGetValue((targetX, targetY), out int targetFile))
            return GroupAbsent;
        return refIndex >= inputs[targetFile].Msur.Count ? GroupOutOfRange : GroupPresent;
    }

    private static IReadOnlyList<Pm4MslkUpperHalfGroup> BuildGroups(
        Dictionary<int, long>[] distributions)
    {
        var groups = new List<Pm4MslkUpperHalfGroup>(distributions.Length);
        for (int g = 0; g < distributions.Length; g++)
        {
            long links = distributions[g].Values.Sum();
            long fffff = distributions[g].GetValueOrDefault(0xFFFF);
            long non = links - fffff;

            IReadOnlyList<Pm4MslkUpperHalfValue> values = distributions[g]
                .OrderByDescending(static pair => pair.Value)
                .ThenBy(static pair => pair.Key)
                .Take(MaxDistributionValues)
                .Select(pair => new Pm4MslkUpperHalfValue(
                    pair.Key, pair.Value, links == 0 ? 0 : (double)pair.Value / links))
                .ToArray();

            bool inconclusive = links < MinGroupDenominator;
            string note = inconclusive
                ? $"below minimum denominator {MinGroupDenominator}; rate reported but not treated as a result"
                : "";

            groups.Add(new Pm4MslkUpperHalfGroup(
                GroupLabels[g], links, fffff, non,
                links == 0 ? 0 : (double)fffff / links,
                distributions[g].Count, values, inconclusive, note));
        }

        return groups;
    }

    private static Pm4MslkUpperHalfContingency BuildContingency(
        IReadOnlyList<Pm4MslkUpperHalfGroup> groups)
    {
        long total = groups.Sum(static g => g.Links);
        long fffffTotal = groups.Sum(static g => g.FffffCount);
        long nonTotal = total - fffffTotal;
        double rate = total == 0 ? 0 : (double)fffffTotal / total;

        double[] scored = groups.Where(static g => g.Links > 0)
            .Select(static g => g.FffffRate).ToArray();
        double spread = scored.Length == 0 ? 0 : scored.Max() - scored.Min();

        double chiSquare = 0;
        if (total > 0 && nonTotal > 0)
        {
            for (int g = 0; g < groups.Count; g++)
            {
                long row = groups[g].Links;
                if (row == 0)
                    continue;

                var cells = new[]
                {
                    (Observed: groups[g].FffffCount, Column: fffffTotal),
                    (Observed: groups[g].NonFffffCount, Column: nonTotal),
                };
                foreach ((long observed, long column) in cells)
                {
                    double expected = (double)row * column / total;
                    if (expected > 0)
                        chiSquare += (observed - expected) * (observed - expected) / expected;
                }
            }
        }

        // min(rows-1, cols-1) = min(2, 1) = 1, so Cramer's V = sqrt(chi2 / N).
        double cramersV = total == 0 ? 0 : Math.Sqrt(chiSquare / total);
        bool varies = spread >= VariationThreshold;
        string note = nonTotal == 0
            ? "no non-0xFFFF upper half in any group; chi-square and Cramer's V are 0 by definition (constant marker)"
            : $"3x2 contingency (group x {{0xFFFF, other}}); df=2; variation threshold {VariationThreshold}";

        return new Pm4MslkUpperHalfContingency(
            total, fffffTotal, nonTotal, rate, spread, chiSquare, cramersV, varies, note);
    }

    private static IReadOnlyList<Pm4MslkUpperHalfControl> BuildControls(
        IReadOnlyList<Observation> observations,
        IReadOnlyList<Pm4MslkUpperHalfGroup> groups,
        int filesZeroByte,
        Pm4MslkUpperHalfCompanionCensus companion)
    {
        var controls = new List<Pm4MslkUpperHalfControl>();

        Pm4MslkUpperHalfGroup present = groups[GroupPresent];
        double presentRate = present.Links == 0 ? 0 : (double)present.FffffCount / present.Links;
        controls.Add(new Pm4MslkUpperHalfControl(
            "positive_presentTargetFFFF", "positive", present.Links, present.FffffCount,
            presentRate, 0,
            present.Links > 0 && presentRate > 0.99,
            "present-target group upper half == 0xFFFF rate > 0.99 (the discriminating population in the register next test)"));

        // Shuffled-address control: permute the target-group labels with a fixed seed, keeping the
        // upper-half values fixed. If the upper half is a constant marker, per-group rates do not move.
        int[] shuffledGroups = observations.Select(static o => o.Group).ToArray();
        Shuffle(shuffledGroups, new Random(ShuffleSeed));
        (long[] counts, long[] hits) = Tally(shuffledGroups, observations);
        double shuffledDelta = MaxRateDelta(groups, counts, hits);
        long shuffledTotal = observations.Count;
        long shuffledHits = hits.Sum();
        controls.Add(new Pm4MslkUpperHalfControl(
            "negative_shuffledAddresses", "negative", shuffledTotal, shuffledHits,
            shuffledTotal == 0 ? 0 : (double)shuffledHits / shuffledTotal,
            shuffledDelta,
            shuffledTotal > 0 && shuffledDelta < ControlDeltaThreshold,
            $"max per-group |rate - shuffled rate| < {ControlDeltaThreshold} after fixed-seed ({ShuffleSeed}) permutation of target-group labels"));

        // Wrong-target control: reclassify every record with X = (X+1) mod 256, same Y. The upper-half
        // distribution is a record property and must not follow the deliberately wrong target.
        (long[] wrongCounts, long[] wrongHits) = Tally(
            observations.Select(static o => o.WrongGroup).ToArray(), observations);
        double wrongDelta = MaxRateDelta(groups, wrongCounts, wrongHits);
        long wrongTotal = observations.Count;
        long wrongHitsTotal = wrongHits.Sum();
        controls.Add(new Pm4MslkUpperHalfControl(
            "negative_wrongTarget", "wrong-target", wrongTotal, wrongHitsTotal,
            wrongTotal == 0 ? 0 : (double)wrongHitsTotal / wrongTotal,
            wrongDelta,
            wrongTotal > 0 && wrongDelta < ControlDeltaThreshold,
            $"max per-group |rate - wrong-target rate| < {ControlDeltaThreshold} after reclassifying with X = (X+1) mod 256"));

        controls.Add(new Pm4MslkUpperHalfControl(
            "fixture_zeroByteMissingCompanion", "fixture", 1, 1, 1.0, 0, true,
            $"zero-byte PM4 skipped={filesZeroByte}; companion present={companion.Present}, files={companion.FilesTotal}, zero-byte={companion.FilesZeroByte}; probe completed without crash"));

        return controls;
    }

    private static (long[] Counts, long[] Hits) Tally(
        int[] groupLabels, IReadOnlyList<Observation> observations)
    {
        var counts = new long[GroupLabels.Length];
        var hits = new long[GroupLabels.Length];
        for (int i = 0; i < observations.Count; i++)
        {
            int g = groupLabels[i];
            counts[g]++;
            if (observations[i].Upper == 0xFFFF)
                hits[g]++;
        }

        return (counts, hits);
    }

    private static double MaxRateDelta(
        IReadOnlyList<Pm4MslkUpperHalfGroup> groups, long[] counts, long[] hits)
    {
        double maxDelta = 0;
        for (int g = 0; g < groups.Count; g++)
        {
            // A group with no real links has no defined real rate; comparing it with a control
            // population would manufacture a spurious delta (e.g. the empty out-of-range group).
            if (counts[g] == 0 || groups[g].Links == 0)
                continue;
            double realRate = (double)groups[g].FffffCount / groups[g].Links;
            double otherRate = (double)hits[g] / counts[g];
            maxDelta = Math.Max(maxDelta, Math.Abs(realRate - otherRate));
        }

        return maxDelta;
    }

    private static Pm4MslkUpperHalfCompanionCensus CensusCompanion(string? directory)
    {
        if (string.IsNullOrWhiteSpace(directory) || !Directory.Exists(directory))
            return new Pm4MslkUpperHalfCompanionCensus(false, 0, 0);

        int total = 0, zero = 0;
        foreach (string path in Directory.EnumerateFiles(directory, "*", SearchOption.TopDirectoryOnly))
        {
            total++;
            if (new FileInfo(path).Length == 0)
                zero++;
        }

        return new Pm4MslkUpperHalfCompanionCensus(true, total, zero);
    }

    private static void Shuffle(int[] values, Random rng)
    {
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    private readonly record struct Observation(int Upper, int Group, int WrongGroup);
}
