using System.Globalization;
using System.Numerics;

namespace WowViewer.Core.PM4.Research;

/// <summary>Shape-audit class for one reconstructed ring against its nearest PM4 ring.</summary>
public enum Pm4Stage1ShapeClass
{
    /// <summary>
    /// The ring matches its nearest PM4 ring at the near tolerance. This is a control-only
    /// outcome: the main audit classifies only non-matching rings, so <see cref="Match"/> never
    /// appears in the non-matching counts.
    /// </summary>
    Match,

    /// <summary>
    /// One reconstructed ring covers two or more PM4 rings, or is materially larger than the
    /// nearest PM4 ring and contains that ring's corners.
    /// </summary>
    OverMerge,

    /// <summary>
    /// The ring is materially smaller than the nearest PM4 ring and at least two non-matching
    /// reconstructed rings map to that same PM4 ring.
    /// </summary>
    UnderMerge,

    /// <summary>
    /// The ring is materially smaller than the nearest PM4 ring and at least half of its corners
    /// lie on the PM4 ring's boundary: a fragment left by the cut.
    /// </summary>
    CutRemainder,

    /// <summary>
    /// Same corner count as the nearest PM4 ring but different positions, not explained by
    /// over-merge, under-merge or cut remainder.
    /// </summary>
    Stage2Alteration,

    /// <summary>Anything else. Reported with its count; never forced into another bucket.</summary>
    Unclassified,

    /// <summary>
    /// A one-way containment relation that fails the phase-2S guards: the smaller ring is less than
    /// <see cref="Pm4Stage1ReconstructionProbe.RingSetContainmentAreaRatioThreshold"/> of the larger,
    /// or no reconstructed corner lies on the PM4 ring's boundary. This is a selection/shape
    /// mismatch, not a stage-1 cut. Appended last so the existing enum indices stay stable.
    /// </summary>
    ContainmentArtifact,
}

/// <summary>Counts per shape class. <see cref="Total"/> is the sum of the five non-match buckets.</summary>
public sealed record Pm4Stage1ShapeClassCounts(
    int OverMerge, int UnderMerge, int CutRemainder, int Stage2Alteration, int Unclassified)
{
    /// <summary>Sum of the five non-match buckets (excludes <see cref="Pm4Stage1ShapeClass.Match"/>).</summary>
    public int Total => OverMerge + UnderMerge + CutRemainder + Stage2Alteration + Unclassified;
}

/// <summary>One concrete shape-audit example, bounded to a few per class.</summary>
public sealed record Pm4Stage1ShapeExample(
    string ModelPath, int RingIndex, Pm4Stage1ShapeClass Class,
    int ReconstructedCorners, int Pm4Corners,
    double ReconstructedArea, double Pm4Area, double AreaRatio,
    double CentroidDistance, string Detail);

/// <summary>
/// Matched-pair shape audit for the Spec 279 stage-1 probe. Every non-matching reconstructed ring
/// is classified against its nearest PM4 ring by centroid. The same classifier is run on the
/// matching rings (guard control) and on a shuffled-label pairing (negative control). Descriptive,
/// not a verdict.
/// </summary>
public sealed record Pm4Stage1ShapeAudit(
    int ModelsAudited,
    int NonMatchingRings,
    int MatchingRings,
    Pm4Stage1ShapeClassCounts NonMatching,
    Pm4Stage1ShapeClassCounts MatchingControl,
    int MatchingControlMatches,
    int ShuffledRings,
    int ShuffledMatches,
    Pm4Stage1ShapeClassCounts ShuffledControl,
    IReadOnlyList<Pm4Stage1ShapeExample> Examples,
    string Detail);

/// <summary>
/// Shape classifier and audit builder for the Spec 279 stage-1 probe. Kept in a separate file so
/// the main probe and the distribution diagnostics stay under the ~2,000-line cap; the members
/// are part of the same partial class.
/// </summary>
public static partial class Pm4Stage1ReconstructionProbe
{
    /// <summary>
    /// Area ratio at or above this is "materially larger"; at or below its reciprocal is
    /// "materially smaller". A ratio of 1.5 is a deliberate, documented threshold, not a fitted
    /// constant.
    /// </summary>
    public const double ShapeAreaRatioThreshold = 1.5;

    /// <summary>
    /// Fraction of reconstructed corners that must lie on the PM4 boundary for a cut remainder.
    /// A cut fragment keeps the original boundary corners and adds cut-line corners, so half is
    /// the conservative floor.
    /// </summary>
    public const double ShapeBoundaryFraction = 0.5;

    /// <summary>Default number of examples kept per class.</summary>
    public const int ShapeExamplesPerClass = 3;

    /// <summary>
    /// Maximum centroid distance (yd) for a stage-2 alteration. A stage-2 difference is a local
    /// alteration (tile clip, cut under another object, float32 placement), so the two rings must
    /// be co-located; a distant same-corner-count ring is not evidence of stage-2.
    /// </summary>
    public const double ShapeStage2MaxCentroidDistanceYards = 5.0;

    /// <summary>
    /// Classifies one reconstructed ring against one PM4 ring. The match guard runs first so a
    /// ring that already matches at the near tolerance is never forced into a non-match bucket.
    /// Precedence is over-merge, under-merge, cut remainder, stage-2, unclassified.
    /// </summary>
    /// <param name="reconstructed">Reconstructed ring in model coordinates.</param>
    /// <param name="pm4">Nearest PM4 ring in model coordinates.</param>
    /// <param name="pm4RingsInModel">All PM4 rings of the same model, used for the coverage test.</param>
    /// <param name="reconstructedRingsSharingPm4Ring">
    /// Number of non-matching reconstructed rings whose nearest PM4 ring is <paramref name="pm4"/>.
    /// </param>
    public static Pm4Stage1ShapeClass ClassifyRingShape(
        IReadOnlyList<Vector3> reconstructed,
        IReadOnlyList<Vector3> pm4,
        IReadOnlyList<IReadOnlyList<Vector3>> pm4RingsInModel,
        int reconstructedRingsSharingPm4Ring)
    {
        ArgumentNullException.ThrowIfNull(reconstructed);
        ArgumentNullException.ThrowIfNull(pm4);
        ArgumentNullException.ThrowIfNull(pm4RingsInModel);

        if (RingsMatchCanonical(reconstructed, pm4, NearToleranceYards, out _))
            return Pm4Stage1ShapeClass.Match;

        double areaReconstructed = Math.Abs(Pm4GeneratorStageProbe.SignedArea(reconstructed));
        double areaPm4 = Math.Abs(Pm4GeneratorStageProbe.SignedArea(pm4));
        if (areaPm4 < 1e-9)
            return Pm4Stage1ShapeClass.Unclassified;
        double ratio = areaReconstructed / areaPm4;

        bool pm4Contained = AllCornersContainedInRing(pm4, reconstructed);
        int covered = CountPm4RingsCovered(reconstructed, pm4RingsInModel);
        if ((ratio >= ShapeAreaRatioThreshold && pm4Contained) || (covered >= 2 && ratio >= 1.0))
            return Pm4Stage1ShapeClass.OverMerge;

        if (ratio <= 1.0 / ShapeAreaRatioThreshold
            && reconstructedRingsSharingPm4Ring >= 2
            && CentroidInsideRing(reconstructed, pm4))
            return Pm4Stage1ShapeClass.UnderMerge;

        if (ratio <= 1.0 / ShapeAreaRatioThreshold
            && BoundaryFraction(reconstructed, pm4) >= ShapeBoundaryFraction)
            return Pm4Stage1ShapeClass.CutRemainder;

        if (reconstructed.Count == pm4.Count
            && ratio >= 1.0 / ShapeAreaRatioThreshold
            && ratio <= ShapeAreaRatioThreshold
            && Vector3.Distance(RingCentroid(reconstructed), RingCentroid(pm4))
                <= ShapeStage2MaxCentroidDistanceYards)
            return Pm4Stage1ShapeClass.Stage2Alteration;

        return Pm4Stage1ShapeClass.Unclassified;
    }

    /// <summary>
    /// Builds the matched-pair shape audit. Non-degenerate reconstructed rings are paired with the
    /// nearest PM4 ring by centroid; matching rings are excluded from the main counts and used as
    /// the guard control. A seeded cyclic model relabel supplies the shuffled negative control.
    /// </summary>
    public static Pm4Stage1ShapeAudit BuildShapeAudit(
        IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>> reconstructedByModel,
        IReadOnlyDictionary<string, IReadOnlyList<Pm4GeneratorStageRing>> pm4ByModel,
        int maxExamplesPerClass = ShapeExamplesPerClass)
    {
        ArgumentNullException.ThrowIfNull(reconstructedByModel);
        ArgumentNullException.ThrowIfNull(pm4ByModel);

        string[] models = reconstructedByModel.Keys
            .Intersect(pm4ByModel.Keys, StringComparer.Ordinal)
            .OrderBy(static k => k, StringComparer.Ordinal)
            .ToArray();

        int auditedModels = 0, nonMatching = 0, matching = 0;
        var mainCounts = new int[6];
        var controlCounts = new int[6];
        int controlMatches = 0;
        var examples = new List<Pm4Stage1ShapeExample>();
        var exampleCounts = new int[6];

        foreach (string model in models)
        {
            IReadOnlyList<IReadOnlyList<Vector3>> source = reconstructedByModel[model];
            var reconstructed = new List<(int Index, IReadOnlyList<Vector3> Ring)>();
            for (int i = 0; i < source.Count; i++)
                if (!IsDegenerateRing(source[i]))
                    reconstructed.Add((i, source[i]));

            var pm4 = new List<IReadOnlyList<Vector3>>();
            foreach (Pm4GeneratorStageRing ring in pm4ByModel[model])
                if (ring.ModelCorners.Count >= 3)
                    pm4.Add(ring.ModelCorners);
            if (reconstructed.Count == 0 || pm4.Count == 0)
                continue;
            auditedModels++;

            var nearIndex = new RingMatchIndex(pm4ByModel[model], NearToleranceYards);
            var nearest = new int[reconstructed.Count];
            var isMatch = new bool[reconstructed.Count];
            for (int i = 0; i < reconstructed.Count; i++)
            {
                IReadOnlyList<Vector3> ring = reconstructed[i].Ring;
                bool matched = false;
                foreach (IReadOnlyList<Vector3> candidate in nearIndex.Candidates(ring))
                {
                    if (RingsMatchCanonical(ring, candidate, NearToleranceYards, out _))
                    {
                        matched = true;
                        break;
                    }
                }
                isMatch[i] = matched;
                nearest[i] = NearestPm4Index(ring, pm4);
            }

            var shared = new int[pm4.Count];
            for (int i = 0; i < reconstructed.Count; i++)
                if (!isMatch[i] && nearest[i] >= 0)
                    shared[nearest[i]]++;

            for (int i = 0; i < reconstructed.Count; i++)
            {
                IReadOnlyList<Vector3> ring = reconstructed[i].Ring;
                int pIndex = nearest[i];
                if (pIndex < 0)
                {
                    if (isMatch[i])
                    {
                        matching++;
                        controlMatches++;
                    }
                    else
                    {
                        nonMatching++;
                        mainCounts[(int)Pm4Stage1ShapeClass.Unclassified]++;
                    }
                    continue;
                }

                IReadOnlyList<Vector3> pm4Ring = pm4[pIndex];
                Pm4Stage1ShapeClass shape = ClassifyRingShape(ring, pm4Ring, pm4, shared[pIndex]);
                if (isMatch[i])
                {
                    matching++;
                    if (shape == Pm4Stage1ShapeClass.Match)
                        controlMatches++;
                    else
                        controlCounts[(int)shape]++;
                }
                else
                {
                    nonMatching++;
                    mainCounts[(int)shape]++;
                    if (shape != Pm4Stage1ShapeClass.Match
                        && exampleCounts[(int)shape] < maxExamplesPerClass)
                    {
                        exampleCounts[(int)shape]++;
                        examples.Add(BuildShapeExample(
                            model, reconstructed[i].Index, shape, ring, pm4Ring, pm4));
                    }
                }
            }
        }

        // Shuffled-label negative control: pair each model with another model's PM4 rings.
        int shuffledRings = 0, shuffledMatches = 0;
        var shuffledCounts = new int[6];
        if (models.Length >= 2)
        {
            var rng = new Random(ShuffleSeed);
            int offset = 1 + rng.Next(models.Length - 1);
            for (int i = 0; i < models.Length; i++)
            {
                string other = models[(i + offset) % models.Length];
                var pm4 = new List<IReadOnlyList<Vector3>>();
                foreach (Pm4GeneratorStageRing ring in pm4ByModel[other])
                    if (ring.ModelCorners.Count >= 3)
                        pm4.Add(ring.ModelCorners);
                if (pm4.Count == 0)
                    continue;

                var rings = new List<IReadOnlyList<Vector3>>();
                foreach (IReadOnlyList<Vector3> ring in reconstructedByModel[models[i]])
                    if (!IsDegenerateRing(ring))
                        rings.Add(ring);
                if (rings.Count == 0)
                    continue;

                var nearest = new int[rings.Count];
                for (int j = 0; j < rings.Count; j++)
                    nearest[j] = NearestPm4Index(rings[j], pm4);
                var shared = new int[pm4.Count];
                for (int j = 0; j < rings.Count; j++)
                    if (nearest[j] >= 0)
                        shared[nearest[j]]++;

                for (int j = 0; j < rings.Count; j++)
                {
                    if (nearest[j] < 0)
                        continue;
                    shuffledRings++;
                    Pm4Stage1ShapeClass shape = ClassifyRingShape(
                        rings[j], pm4[nearest[j]], pm4, shared[nearest[j]]);
                    if (shape == Pm4Stage1ShapeClass.Match)
                        shuffledMatches++;
                    else
                        shuffledCounts[(int)shape]++;
                }
            }
        }

        string detail =
            "nearest PM4 ring by centroid in model coordinates; over-merge = (area ratio >= 1.5 and PM4 corners contained) "
            + "or (one reconstructed ring covers >= 2 PM4 centroids and is at least as large as the nearest PM4 ring); "
            + "under-merge = area ratio <= 1/1.5, >= 2 non-matching reconstructed rings share the nearest PM4 ring, and the "
            + "ring's centroid lies inside that PM4 ring; cut remainder = area ratio <= 1/1.5 and >= 50% of reconstructed "
            + "corners lie on the PM4 boundary; stage-2 = same corner count, area ratio within 1/1.5..1.5, "
            + $"centroid distance <= {ShapeStage2MaxCentroidDistanceYards} yd, and not explained by the other classes; "
            + "matching control classifies rings that already match at the near tolerance; shuffled control pairs each model "
            + $"with another model's PM4 rings (seed {ShuffleSeed}); unclassified is reported, not forced.";

        return new Pm4Stage1ShapeAudit(
            auditedModels, nonMatching, matching,
            ToCounts(mainCounts),
            ToCounts(controlCounts),
            controlMatches,
            shuffledRings, shuffledMatches,
            ToCounts(shuffledCounts),
            examples, detail);
    }

    private static Pm4Stage1ShapeClassCounts ToCounts(int[] counts)
        => new(
            counts[(int)Pm4Stage1ShapeClass.OverMerge],
            counts[(int)Pm4Stage1ShapeClass.UnderMerge],
            counts[(int)Pm4Stage1ShapeClass.CutRemainder],
            counts[(int)Pm4Stage1ShapeClass.Stage2Alteration],
            counts[(int)Pm4Stage1ShapeClass.Unclassified]);

    private static Pm4Stage1ShapeExample BuildShapeExample(
        string model, int ringIndex, Pm4Stage1ShapeClass shape,
        IReadOnlyList<Vector3> ring, IReadOnlyList<Vector3> pm4Ring,
        IReadOnlyList<IReadOnlyList<Vector3>> pm4Rings)
    {
        double areaReconstructed = Math.Abs(Pm4GeneratorStageProbe.SignedArea(ring));
        double areaPm4 = Math.Abs(Pm4GeneratorStageProbe.SignedArea(pm4Ring));
        double ratio = areaPm4 < 1e-9 ? 0.0 : areaReconstructed / areaPm4;
        double distance = Vector3.Distance(RingCentroid(ring), RingCentroid(pm4Ring));
        bool contained = AllCornersContainedInRing(pm4Ring, ring);
        int covered = CountPm4RingsCovered(ring, pm4Rings);
        double boundary = BoundaryFraction(ring, pm4Ring);
        string detail = string.Create(CultureInfo.InvariantCulture,
            $"contained={contained} covered={covered} boundary={boundary:F2}");
        return new Pm4Stage1ShapeExample(
            model, ringIndex, shape, ring.Count, pm4Ring.Count,
            areaReconstructed, areaPm4, ratio, distance, detail);
    }

    private static int NearestPm4Index(
        IReadOnlyList<Vector3> ring, IReadOnlyList<IReadOnlyList<Vector3>> pm4)
    {
        Vector3 centroid = RingCentroid(ring);
        int best = -1;
        double bestDistance = double.MaxValue;
        for (int i = 0; i < pm4.Count; i++)
        {
            double distance = Vector3.DistanceSquared(centroid, RingCentroid(pm4[i]));
            if (distance < bestDistance)
            {
                bestDistance = distance;
                best = i;
            }
        }
        return best;
    }

    private static bool CentroidInsideRing(
        IReadOnlyList<Vector3> ring, IReadOnlyList<Vector3> container)
    {
        Vector3 centroid = RingCentroid(ring);
        return PointInRingXY(centroid, container)
            || DistanceToRingBoundaryXY(centroid, container) <= NearToleranceYards;
    }

    private static bool AllCornersContainedInRing(
        IReadOnlyList<Vector3> inner, IReadOnlyList<Vector3> outer)
    {
        foreach (Vector3 corner in inner)
            if (!PointInRingXY(corner, outer)
                && DistanceToRingBoundaryXY(corner, outer) > NearToleranceYards)
                return false;
        return true;
    }

    private static int CountPm4RingsCovered(
        IReadOnlyList<Vector3> ring, IReadOnlyList<IReadOnlyList<Vector3>> pm4Rings)
    {
        int covered = 0;
        foreach (IReadOnlyList<Vector3> candidate in pm4Rings)
        {
            if (candidate.Count < 3)
                continue;
            if (PointInRingXY(RingCentroid(candidate), ring))
                covered++;
        }
        return covered;
    }

    private static double BoundaryFraction(
        IReadOnlyList<Vector3> ring, IReadOnlyList<Vector3> boundary)
    {
        if (ring.Count == 0)
            return 0.0;
        int onBoundary = 0;
        foreach (Vector3 corner in ring)
            if (DistanceToRingBoundaryXY(corner, boundary) <= NearToleranceYards)
                onBoundary++;
        return onBoundary / (double)ring.Count;
    }

    private static bool PointInRingXY(Vector3 point, IReadOnlyList<Vector3> ring)
    {
        bool inside = false;
        for (int i = 0, j = ring.Count - 1; i < ring.Count; j = i++)
        {
            float xi = ring[i].X, yi = ring[i].Y;
            float xj = ring[j].X, yj = ring[j].Y;
            if ((yi > point.Y) != (yj > point.Y)
                && point.X < (xj - xi) * (point.Y - yi) / (yj - yi) + xi)
                inside = !inside;
        }
        return inside;
    }

    private static double DistanceToRingBoundaryXY(
        Vector3 point, IReadOnlyList<Vector3> ring)
    {
        double best = double.MaxValue;
        for (int i = 0; i < ring.Count; i++)
        {
            double distance = DistanceToSegmentXY(point, ring[i], ring[(i + 1) % ring.Count]);
            if (distance < best)
                best = distance;
        }
        return best;
    }

    private static double DistanceToSegmentXY(Vector3 point, Vector3 a, Vector3 b)
    {
        double dx = b.X - a.X;
        double dy = b.Y - a.Y;
        double lengthSquared = dx * dx + dy * dy;
        if (lengthSquared < 1e-12)
            return Math.Sqrt((point.X - a.X) * (point.X - a.X) + (point.Y - a.Y) * (point.Y - a.Y));
        double t = ((point.X - a.X) * dx + (point.Y - a.Y) * dy) / lengthSquared;
        t = Math.Clamp(t, 0.0, 1.0);
        double cx = a.X + t * dx;
        double cy = a.Y + t * dy;
        return Math.Sqrt((point.X - cx) * (point.X - cx) + (point.Y - cy) * (point.Y - cy));
    }
}
