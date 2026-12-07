using System.Globalization;
using System.Numerics;

namespace WowViewer.Core.PM4.Research;

/// <summary>
/// Many-to-many ring-set alignment for the Spec 279 stage-1 probe. Replaces the phase-2Q
/// nearest-centroid pairing with an XY area-overlap (coverage) alignment: every non-matching
/// reconstructed ring is compared with every PM4 ring whose XY bounding box overlaps it, and the
/// class is decided from the two-way coverage fractions. Descriptive, not a verdict.
/// </summary>
public sealed record Pm4Stage1RingSetAlignment(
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
/// Counts per refined shape class. Adds <see cref="ContainmentArtifact"/> to the phase-2R buckets so
/// the cut-remainder number is not inflated by one-way containment in very large PM4 rings.
/// </summary>
public sealed record Pm4Stage1RefinedClassCounts(
    int OverMerge, int UnderMerge, int CutRemainder, int ContainmentArtifact,
    int Stage2Alteration, int Unclassified)
{
    /// <summary>Sum of the six non-match buckets (excludes <see cref="Pm4Stage1ShapeClass.Match"/>).</summary>
    public int Total => OverMerge + UnderMerge + CutRemainder + ContainmentArtifact
        + Stage2Alteration + Unclassified;
}

/// <summary>
/// Phase-2S refined many-to-many alignment. Same shape as <see cref="Pm4Stage1RingSetAlignment"/>
/// plus the <see cref="ContainmentArtifact"/> bucket and the per-guard pass/fail counters for the
/// rings that the phase-2R one-way cut rule would have labelled cut remainder.
/// </summary>
public sealed record Pm4Stage1RingSetRefinement(
    int ModelsAudited,
    int NonMatchingRings,
    int MatchingRings,
    Pm4Stage1RefinedClassCounts NonMatching,
    Pm4Stage1RefinedClassCounts MatchingControl,
    int MatchingControlMatches,
    int ShuffledRings,
    int ShuffledMatches,
    Pm4Stage1RefinedClassCounts ShuffledControl,
    int CutCandidates,
    int TwoWayOverlapPass,
    int TwoWayOverlapFail,
    int BoundaryContactPass,
    int BoundaryContactFail,
    IReadOnlyList<Pm4Stage1ShapeExample> Examples,
    string Detail);

/// <summary>
/// Many-to-many XY-overlap classifier and audit builder for the Spec 279 stage-1 probe. Kept in a
/// separate file so the main probe and the phase-2Q shape audit stay under the ~2,000-line cap; the
/// members are part of the same partial class.
/// </summary>
public static partial class Pm4Stage1ReconstructionProbe
{
    /// <summary>
    /// Two-way coverage threshold for the many-to-many alignment. A ring pair is "aligned" when
    /// each ring covers at least this fraction of the other. 0.8 is a documented choice, not a
    /// fitted constant.
    /// </summary>
    public const double RingSetCoverageThreshold = 0.8;

    /// <summary>
    /// Phase-2S two-way overlap guard: the smaller ring must be at least this fraction of the larger
    /// ring's area for a one-way containment relation to count as a genuine cut remainder. A 1.59 yd²
    /// ring inside a 2,308.97 yd² ring has a ratio of 0.0007 and is a containment artifact, not a cut.
    /// 0.1 is a documented choice, not a fitted constant.
    /// </summary>
    public const double RingSetContainmentAreaRatioThreshold = 0.1;

    /// <summary>
    /// Builds the phase-2R many-to-many ring-set alignment (one-way cut rule, no containment guard).
    /// Non-degenerate reconstructed rings are compared with every PM4 ring whose XY bounding box
    /// overlaps them; matching rings are excluded from the main counts and used as the guard control.
    /// A seeded cyclic model relabel supplies the shuffled negative control.
    /// </summary>
    public static Pm4Stage1RingSetAlignment BuildRingSetAlignment(
        IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>> reconstructedByModel,
        IReadOnlyDictionary<string, IReadOnlyList<Pm4GeneratorStageRing>> pm4ByModel,
        int maxExamplesPerClass = ShapeExamplesPerClass)
    {
        RingSetCoreResult core = BuildRingSetCore(
            reconstructedByModel, pm4ByModel, refined: false, maxExamplesPerClass);

        return new Pm4Stage1RingSetAlignment(
            core.AuditedModels, core.NonMatching, core.Matching,
            ToCounts(core.MainCounts),
            ToCounts(core.ControlCounts),
            core.ControlMatches,
            core.ShuffledRings, core.ShuffledMatches,
            ToCounts(core.ShuffledCounts),
            core.Examples, BuildRingSetDetail(refined: false));
    }

    /// <summary>
    /// Builds the phase-2S refined many-to-many alignment. The cut-remainder rule is guarded by a
    /// two-way overlap ratio and a boundary-contact test; one-way relations that fail either guard
    /// are reported as <see cref="Pm4Stage1ShapeClass.ContainmentArtifact"/> instead of cut remainder.
    /// Over-merge, under-merge, stage-2 and unclassified rules are unchanged.
    /// </summary>
    public static Pm4Stage1RingSetRefinement BuildRingSetRefinedAlignment(
        IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>> reconstructedByModel,
        IReadOnlyDictionary<string, IReadOnlyList<Pm4GeneratorStageRing>> pm4ByModel,
        int maxExamplesPerClass = ShapeExamplesPerClass)
    {
        RingSetCoreResult core = BuildRingSetCore(
            reconstructedByModel, pm4ByModel, refined: true, maxExamplesPerClass);

        return new Pm4Stage1RingSetRefinement(
            core.AuditedModels, core.NonMatching, core.Matching,
            ToRefinedCounts(core.MainCounts),
            ToRefinedCounts(core.ControlCounts),
            core.ControlMatches,
            core.ShuffledRings, core.ShuffledMatches,
            ToRefinedCounts(core.ShuffledCounts),
            core.CutCandidates,
            core.TwoWayOverlapPass, core.TwoWayOverlapFail,
            core.BoundaryContactPass, core.BoundaryContactFail,
            core.Examples, BuildRingSetDetail(refined: true));
    }

    /// <summary>Shared model loop for the phase-2R and phase-2S alignments.</summary>
    private static RingSetCoreResult BuildRingSetCore(
        IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>> reconstructedByModel,
        IReadOnlyDictionary<string, IReadOnlyList<Pm4GeneratorStageRing>> pm4ByModel,
        bool refined,
        int maxExamplesPerClass)
    {
        ArgumentNullException.ThrowIfNull(reconstructedByModel);
        ArgumentNullException.ThrowIfNull(pm4ByModel);

        string[] models = reconstructedByModel.Keys
            .Intersect(pm4ByModel.Keys, StringComparer.Ordinal)
            .OrderBy(static k => k, StringComparer.Ordinal)
            .ToArray();

        int auditedModels = 0, nonMatching = 0, matching = 0;
        var mainCounts = new int[7];
        var controlCounts = new int[7];
        int controlMatches = 0;
        var examples = new List<Pm4Stage1ShapeExample>();
        var exampleCounts = new int[7];
        int cutCandidates = 0, twoWayPass = 0, twoWayFail = 0, boundaryPass = 0, boundaryFail = 0;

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

            var rings = new List<IReadOnlyList<Vector3>>(reconstructed.Count);
            foreach ((int _, IReadOnlyList<Vector3> ring) in reconstructed)
                rings.Add(ring);

            bool[] isMatch = FindNearMatches(rings, pm4ByModel[model]);
            RingSetClassification[] classes = ClassifyRingSet(rings, pm4, isMatch, refined);
            for (int i = 0; i < rings.Count; i++)
            {
                if (isMatch[i])
                {
                    matching++;
                    controlMatches++;
                    continue;
                }
                nonMatching++;
                Pm4Stage1ShapeClass shape = classes[i].Class;
                mainCounts[(int)shape]++;
                if (refined && classes[i].HadCutCandidate)
                {
                    cutCandidates++;
                    if (classes[i].TwoWayOverlapPass)
                        twoWayPass++;
                    else
                        twoWayFail++;
                    if (classes[i].BoundaryContactPass)
                        boundaryPass++;
                    else
                        boundaryFail++;
                }
                if (exampleCounts[(int)shape] < maxExamplesPerClass)
                {
                    exampleCounts[(int)shape]++;
                    examples.Add(BuildRingSetExample(
                        model, reconstructed[i].Index, shape, rings[i], pm4, classes[i]));
                }
            }
        }

        // Shuffled-label negative control: pair each model with another model's PM4 rings.
        int shuffledRings = 0, shuffledMatches = 0;
        var shuffledCounts = new int[7];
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

                bool[] isMatch = FindNearMatches(rings, pm4ByModel[other]);
                RingSetClassification[] classes = ClassifyRingSet(rings, pm4, isMatch, refined);
                for (int j = 0; j < rings.Count; j++)
                {
                    shuffledRings++;
                    if (isMatch[j])
                    {
                        shuffledMatches++;
                        continue;
                    }
                    shuffledCounts[(int)classes[j].Class]++;
                }
            }
        }

        return new RingSetCoreResult(
            auditedModels, nonMatching, matching,
            mainCounts, controlCounts, controlMatches,
            shuffledRings, shuffledMatches, shuffledCounts,
            cutCandidates, twoWayPass, twoWayFail, boundaryPass, boundaryFail,
            examples);
    }

    private static string BuildRingSetDetail(bool refined)
    {
        string baseDetail =
            "many-to-many XY area-overlap alignment in model coordinates; a uniform grid indexes the PM4 rings by "
            + "bounding box; for each non-matching reconstructed ring R every PM4 ring P whose XY bounding box overlaps R "
            + "is clipped (Sutherland-Hodgman, convex) and the two-way coverage is measured: coverage(R)=area(R n P)/area(R) "
            + "and coverage(P)=area(P n R)/area(P); over-merge = >= 2 PM4 rings each with coverage(P) >= "
            + $"{RingSetCoverageThreshold} and union coverage(R) >= {RingSetCoverageThreshold}; under-merge = >= 2 reconstructed "
            + $"rings each with coverage(R) >= {RingSetCoverageThreshold} and union coverage(P) >= {RingSetCoverageThreshold}; "
            + $"cut remainder = one ring covers >= {RingSetCoverageThreshold} of the other but not both ways; stage-2 = same "
            + $"corner count with both coverages >= {RingSetCoverageThreshold} but not matching at the near tolerance; "
            + "union coverage is approximated by the capped sum of pairwise intersections (PM4 rings are near-disjoint); "
            + "matching control classifies rings that already match at the near tolerance; shuffled control pairs each model "
            + $"with another model's PM4 rings (seed {ShuffleSeed}); unclassified is reported, not forced.";
        if (!refined)
            return baseDetail;

        return baseDetail
            + $" phase-2S refinement: a one-way cut candidate is a genuine cut remainder only when min(area(R),area(P))/"
            + $"max(area(R),area(P)) >= {RingSetContainmentAreaRatioThreshold} AND at least one reconstructed corner lies within "
            + $"{NearToleranceYards} yd of the PM4 ring boundary (a shared edge implies corner contact); a one-way relation that "
            + "fails either guard is reported as containment-artifact, not cut remainder; over-merge, under-merge, stage-2 and "
            + "unclassified rules are unchanged.";
    }

    private static Pm4Stage1RefinedClassCounts ToRefinedCounts(int[] counts)
        => new(
            counts[(int)Pm4Stage1ShapeClass.OverMerge],
            counts[(int)Pm4Stage1ShapeClass.UnderMerge],
            counts[(int)Pm4Stage1ShapeClass.CutRemainder],
            counts[(int)Pm4Stage1ShapeClass.ContainmentArtifact],
            counts[(int)Pm4Stage1ShapeClass.Stage2Alteration],
            counts[(int)Pm4Stage1ShapeClass.Unclassified]);

    private static bool[] FindNearMatches(
        IReadOnlyList<IReadOnlyList<Vector3>> rings,
        IReadOnlyList<Pm4GeneratorStageRing> pm4)
    {
        var isMatch = new bool[rings.Count];
        var nearIndex = new RingMatchIndex(pm4, NearToleranceYards);
        for (int i = 0; i < rings.Count; i++)
        {
            foreach (IReadOnlyList<Vector3> candidate in nearIndex.Candidates(rings[i]))
            {
                if (RingsMatchCanonical(rings[i], candidate, NearToleranceYards, out _))
                {
                    isMatch[i] = true;
                    break;
                }
            }
        }
        return isMatch;
    }

    /// <summary>One ring's many-to-many classification plus the representative PM4 pair.</summary>
    private readonly record struct RingSetClassification(
        Pm4Stage1ShapeClass Class,
        int Pm4Index,
        double CoverageReconstructed,
        double CoveragePm4,
        int Candidates,
        bool HadCutCandidate = false,
        bool TwoWayOverlapPass = false,
        bool BoundaryContactPass = false);

    private static RingSetClassification[] ClassifyRingSet(
        IReadOnlyList<IReadOnlyList<Vector3>> reconstructed,
        IReadOnlyList<IReadOnlyList<Vector3>> pm4,
        IReadOnlyList<bool> isMatch,
        bool refined)
    {
        int count = reconstructed.Count;
        var result = new RingSetClassification[count];
        var grid = new RingGrid(pm4);

        var candidates = new List<int>[count];
        var coverageReconstructed = new List<double>[count];
        var coveragePm4 = new List<double>[count];
        for (int i = 0; i < count; i++)
        {
            if (isMatch[i])
            {
                result[i] = new RingSetClassification(Pm4Stage1ShapeClass.Match, -1, 0.0, 0.0, 0);
                continue;
            }

            List<int> cand = grid.Query(reconstructed[i]);
            var cr = new List<double>(cand.Count);
            var cp = new List<double>(cand.Count);
            double areaReconstructed = Math.Abs(Pm4GeneratorStageProbe.SignedArea(reconstructed[i]));
            foreach (int p in cand)
            {
                double intersection = ConvexIntersectionAreaXY(reconstructed[i], pm4[p]);
                double areaPm4 = Math.Abs(Pm4GeneratorStageProbe.SignedArea(pm4[p]));
                cr.Add(areaReconstructed < 1e-12 ? 0.0 : intersection / areaReconstructed);
                cp.Add(areaPm4 < 1e-12 ? 0.0 : intersection / areaPm4);
            }
            candidates[i] = cand;
            coverageReconstructed[i] = cr;
            coveragePm4[i] = cp;
        }

        // Under-merge is a property of a PM4 ring: >= 2 reconstructed rings each mostly inside it,
        // whose union covers most of it. Precompute the triggering PM4 ring per reconstructed ring.
        var underMergePm4 = new int[count];
        Array.Fill(underMergePm4, -1);
        var perPm4 = new List<(int Ring, int Candidate)>[pm4.Count];
        for (int i = 0; i < count; i++)
        {
            if (isMatch[i])
                continue;
            for (int k = 0; k < candidates[i].Count; k++)
            {
                if (coverageReconstructed[i][k] < RingSetCoverageThreshold)
                    continue;
                int p = candidates[i][k];
                (perPm4[p] ??= []).Add((i, k));
            }
        }
        for (int p = 0; p < pm4.Count; p++)
        {
            List<(int Ring, int Candidate)>? list = perPm4[p];
            if (list is null || list.Count < 2)
                continue;
            double union = 0.0;
            foreach ((int ring, int candidate) in list)
                union += coveragePm4[ring][candidate];
            if (union < RingSetCoverageThreshold)
                continue;
            foreach ((int ring, int _) in list)
                if (underMergePm4[ring] < 0)
                    underMergePm4[ring] = p;
        }

        for (int i = 0; i < count; i++)
        {
            if (isMatch[i])
                continue;

            List<int> cand = candidates[i];
            List<double> cr = coverageReconstructed[i];
            List<double> cp = coveragePm4[i];

            // Default representative: the candidate with the largest coverage(P).
            int representative = -1;
            double bestCoveragePm4 = -1.0, bestCoverageReconstructed = 0.0;
            for (int k = 0; k < cand.Count; k++)
            {
                if (cp[k] > bestCoveragePm4)
                {
                    bestCoveragePm4 = cp[k];
                    bestCoverageReconstructed = cr[k];
                    representative = cand[k];
                }
            }

            double coveredReconstructed = 0.0;
            foreach (double value in cr)
                coveredReconstructed += value;
            coveredReconstructed = Math.Min(1.0, coveredReconstructed);

            int pm4Covered = 0;
            for (int k = 0; k < cand.Count; k++)
                if (cp[k] >= RingSetCoverageThreshold)
                    pm4Covered++;

            bool hadCut = false, twoWayPass = false, boundaryPass = false;
            Pm4Stage1ShapeClass shape;
            if (pm4Covered >= 2 && coveredReconstructed >= RingSetCoverageThreshold)
            {
                shape = Pm4Stage1ShapeClass.OverMerge;
            }
            else if (underMergePm4[i] >= 0)
            {
                shape = Pm4Stage1ShapeClass.UnderMerge;
                representative = underMergePm4[i];
                int k = cand.IndexOf(representative);
                if (k >= 0)
                {
                    bestCoverageReconstructed = cr[k];
                    bestCoveragePm4 = cp[k];
                }
            }
            else
            {
                int cut = FindCutCandidate(cr, cp);
                if (cut >= 0)
                {
                    if (!refined)
                    {
                        shape = Pm4Stage1ShapeClass.CutRemainder;
                        representative = cand[cut];
                        bestCoverageReconstructed = cr[cut];
                        bestCoveragePm4 = cp[cut];
                    }
                    else
                    {
                        (shape, representative, bestCoverageReconstructed, bestCoveragePm4,
                            hadCut, twoWayPass, boundaryPass) = ClassifyRefinedCut(
                                reconstructed[i], pm4, cand, cr, cp, cut);
                    }
                }
                else
                {
                    int stage2 = FindStage2Candidate(reconstructed[i], pm4, cand, cr, cp);
                    if (stage2 >= 0)
                    {
                        shape = Pm4Stage1ShapeClass.Stage2Alteration;
                        representative = cand[stage2];
                        bestCoverageReconstructed = cr[stage2];
                        bestCoveragePm4 = cp[stage2];
                    }
                    else
                    {
                        shape = Pm4Stage1ShapeClass.Unclassified;
                    }
                }
            }

            result[i] = new RingSetClassification(
                shape, representative, bestCoverageReconstructed, bestCoveragePm4, cand.Count,
                hadCut, twoWayPass, boundaryPass);
        }

        return result;
    }

    /// <summary>
    /// Phase-2S refined cut decision. Every one-way candidate is tested against the two-way overlap
    /// guard and the boundary-contact guard. A ring is a genuine cut remainder when at least one
    /// one-way candidate passes both guards; otherwise the one-way relation is a containment artifact.
    /// </summary>
    private static (Pm4Stage1ShapeClass Shape, int Representative,
        double CoverageReconstructed, double CoveragePm4,
        bool HadCut, bool TwoWayPass, bool BoundaryPass) ClassifyRefinedCut(
        IReadOnlyList<Vector3> reconstructed,
        IReadOnlyList<IReadOnlyList<Vector3>> pm4,
        List<int> candidates,
        List<double> coverageReconstructed,
        List<double> coveragePm4,
        int firstCut)
    {
        double areaReconstructed = Math.Abs(Pm4GeneratorStageProbe.SignedArea(reconstructed));
        bool anyTwoWay = false, anyBoundary = false, anyBoth = false;
        int best = -1;
        double bestScore = -1.0;

        for (int k = 0; k < candidates.Count; k++)
        {
            bool oneWay =
                (coverageReconstructed[k] >= RingSetCoverageThreshold
                    && coveragePm4[k] < RingSetCoverageThreshold)
                || (coveragePm4[k] >= RingSetCoverageThreshold
                    && coverageReconstructed[k] < RingSetCoverageThreshold);
            if (!oneWay)
                continue;

            double areaPm4 = Math.Abs(Pm4GeneratorStageProbe.SignedArea(pm4[candidates[k]]));
            double larger = Math.Max(areaReconstructed, areaPm4);
            double ratio = larger < 1e-12 ? 0.0 : Math.Min(areaReconstructed, areaPm4) / larger;
            bool twoWay = ratio >= RingSetContainmentAreaRatioThreshold;
            bool boundary = HasBoundaryContact(reconstructed, pm4[candidates[k]]);
            if (twoWay)
                anyTwoWay = true;
            if (boundary)
                anyBoundary = true;
            if (twoWay && boundary)
            {
                anyBoth = true;
                double score = Math.Min(coverageReconstructed[k], coveragePm4[k]);
                if (score > bestScore)
                {
                    bestScore = score;
                    best = k;
                }
            }
        }

        if (anyBoth)
        {
            return (Pm4Stage1ShapeClass.CutRemainder, candidates[best],
                coverageReconstructed[best], coveragePm4[best],
                true, anyTwoWay, anyBoundary);
        }

        return (Pm4Stage1ShapeClass.ContainmentArtifact, candidates[firstCut],
            coverageReconstructed[firstCut], coveragePm4[firstCut],
            true, anyTwoWay, anyBoundary);
    }

    /// <summary>
    /// Boundary-contact guard: at least one reconstructed corner lies within the near tolerance of
    /// the PM4 ring's boundary. A shared edge implies its endpoints are on the boundary, so this
    /// also covers the shared-edge case.
    /// </summary>
    private static bool HasBoundaryContact(
        IReadOnlyList<Vector3> reconstructed, IReadOnlyList<Vector3> pm4)
    {
        foreach (Vector3 corner in reconstructed)
            if (DistanceToRingBoundaryXY(corner, pm4) <= NearToleranceYards)
                return true;
        return false;
    }

    private static int FindCutCandidate(
        List<double> coverageReconstructed, List<double> coveragePm4)
    {
        for (int k = 0; k < coverageReconstructed.Count; k++)
        {
            if (coverageReconstructed[k] >= RingSetCoverageThreshold
                && coveragePm4[k] < RingSetCoverageThreshold)
                return k;
            if (coveragePm4[k] >= RingSetCoverageThreshold
                && coverageReconstructed[k] < RingSetCoverageThreshold)
                return k;
        }
        return -1;
    }

    private static int FindStage2Candidate(
        IReadOnlyList<Vector3> reconstructed,
        IReadOnlyList<IReadOnlyList<Vector3>> pm4,
        List<int> candidates,
        List<double> coverageReconstructed,
        List<double> coveragePm4)
    {
        for (int k = 0; k < candidates.Count; k++)
        {
            if (reconstructed.Count == pm4[candidates[k]].Count
                && coverageReconstructed[k] >= RingSetCoverageThreshold
                && coveragePm4[k] >= RingSetCoverageThreshold)
                return k;
        }
        return -1;
    }

    private static Pm4Stage1ShapeExample BuildRingSetExample(
        string model, int ringIndex, Pm4Stage1ShapeClass shape,
        IReadOnlyList<Vector3> ring, IReadOnlyList<IReadOnlyList<Vector3>> pm4,
        RingSetClassification classification)
    {
        double areaReconstructed = Math.Abs(Pm4GeneratorStageProbe.SignedArea(ring));
        IReadOnlyList<Vector3> pm4Ring = classification.Pm4Index >= 0
            ? pm4[classification.Pm4Index]
            : [];
        double areaPm4 = pm4Ring.Count >= 3
            ? Math.Abs(Pm4GeneratorStageProbe.SignedArea(pm4Ring))
            : 0.0;
        double ratio = areaPm4 < 1e-9 ? 0.0 : areaReconstructed / areaPm4;
        double distance = pm4Ring.Count >= 3
            ? Vector3.Distance(RingCentroid(ring), RingCentroid(pm4Ring))
            : 0.0;
        string detail = string.Create(CultureInfo.InvariantCulture,
            $"candidates={classification.Candidates} coverage-r={classification.CoverageReconstructed:F2} coverage-p={classification.CoveragePm4:F2}");
        return new Pm4Stage1ShapeExample(
            model, ringIndex, shape, ring.Count, pm4Ring.Count,
            areaReconstructed, areaPm4, ratio, distance, detail);
    }

    /// <summary>
    /// Area of the XY intersection of two convex rings, via Sutherland-Hodgman clipping of the
    /// subject by each edge half-plane of the clip ring. Returns 0 for degenerate input.
    /// </summary>
    private static double ConvexIntersectionAreaXY(
        IReadOnlyList<Vector3> subject, IReadOnlyList<Vector3> clip)
    {
        if (subject.Count < 3 || clip.Count < 3)
            return 0.0;

        var output = new List<(double X, double Y)>(subject.Count);
        foreach (Vector3 point in subject)
            output.Add((point.X, point.Y));

        bool counterClockwise = SignedArea2D(clip) >= 0.0;
        for (int i = 0; i < clip.Count && output.Count > 0; i++)
        {
            (double X, double Y) a = (clip[i].X, clip[i].Y);
            (double X, double Y) b = (clip[(i + 1) % clip.Count].X, clip[(i + 1) % clip.Count].Y);
            List<(double X, double Y)> input = output;
            output = new List<(double X, double Y)>(input.Count + 2);
            (double X, double Y) s = input[^1];
            foreach ((double X, double Y) e in input)
            {
                bool eInside = InsideHalfPlane(e, a, b, counterClockwise);
                bool sInside = InsideHalfPlane(s, a, b, counterClockwise);
                if (eInside)
                {
                    if (!sInside)
                        output.Add(IntersectSegments(s, e, a, b));
                    output.Add(e);
                }
                else if (sInside)
                {
                    output.Add(IntersectSegments(s, e, a, b));
                }
                s = e;
            }
        }

        return Math.Abs(SignedArea2D(output));
    }

    private static bool InsideHalfPlane(
        (double X, double Y) point, (double X, double Y) a, (double X, double Y) b,
        bool counterClockwise)
    {
        double cross = (b.X - a.X) * (point.Y - a.Y) - (b.Y - a.Y) * (point.X - a.X);
        return counterClockwise ? cross >= 0.0 : cross <= 0.0;
    }

    private static (double X, double Y) IntersectSegments(
        (double X, double Y) s, (double X, double Y) e,
        (double X, double Y) a, (double X, double Y) b)
    {
        double dx = e.X - s.X, dy = e.Y - s.Y;
        double ex = b.X - a.X, ey = b.Y - a.Y;
        double denominator = dx * ey - dy * ex;
        if (Math.Abs(denominator) < 1e-12)
            return e;
        double t = ((a.X - s.X) * ey - (a.Y - s.Y) * ex) / denominator;
        return (s.X + t * dx, s.Y + t * dy);
    }

    private static double SignedArea2D(IReadOnlyList<Vector3> ring)
    {
        double sum = 0.0;
        for (int i = 0, j = ring.Count - 1; i < ring.Count; j = i++)
            sum += (double)ring[j].X * ring[i].Y - (double)ring[i].X * ring[j].Y;
        return sum * 0.5;
    }

    private static double SignedArea2D(List<(double X, double Y)> ring)
    {
        double sum = 0.0;
        for (int i = 0, j = ring.Count - 1; i < ring.Count; j = i++)
            sum += ring[j].X * ring[i].Y - ring[i].X * ring[j].Y;
        return sum * 0.5;
    }

    /// <summary>Shared result of the phase-2R/2S model loop.</summary>
    private sealed record RingSetCoreResult(
        int AuditedModels,
        int NonMatching,
        int Matching,
        int[] MainCounts,
        int[] ControlCounts,
        int ControlMatches,
        int ShuffledRings,
        int ShuffledMatches,
        int[] ShuffledCounts,
        int CutCandidates,
        int TwoWayOverlapPass,
        int TwoWayOverlapFail,
        int BoundaryContactPass,
        int BoundaryContactFail,
        List<Pm4Stage1ShapeExample> Examples);

    /// <summary>
    /// Uniform XY grid over the PM4 rings. Cell size is the mean ring bounding-box extent (floored
    /// at 0.5 yd); each ring is inserted into every cell its bounding box covers. A query returns
    /// the rings whose bounding box overlaps the query ring's bounding box.
    /// </summary>
    private sealed class RingGrid
    {
        private readonly double _cell;
        private readonly Dictionary<(int X, int Y), List<int>> _cells = new();
        private readonly List<(double MinX, double MinY, double MaxX, double MaxY)> _bounds = new();

        public RingGrid(IReadOnlyList<IReadOnlyList<Vector3>> rings)
        {
            double sumExtent = 0.0;
            int counted = 0;
            foreach (IReadOnlyList<Vector3> ring in rings)
            {
                (double MinX, double MinY, double MaxX, double MaxY) bounds = Bounds(ring);
                _bounds.Add(bounds);
                double extent = Math.Max(bounds.MaxX - bounds.MinX, bounds.MaxY - bounds.MinY);
                if (extent > 0.0)
                {
                    sumExtent += extent;
                    counted++;
                }
            }
            _cell = counted == 0 ? 1.0 : Math.Max(0.5, sumExtent / counted);

            for (int i = 0; i < rings.Count; i++)
            {
                (double MinX, double MinY, double MaxX, double MaxY) bounds = _bounds[i];
                int x0 = Cell(bounds.MinX), x1 = Cell(bounds.MaxX);
                int y0 = Cell(bounds.MinY), y1 = Cell(bounds.MaxY);
                for (int x = x0; x <= x1; x++)
                {
                    for (int y = y0; y <= y1; y++)
                    {
                        if (!_cells.TryGetValue((x, y), out List<int>? list))
                            _cells[(x, y)] = list = [];
                        list.Add(i);
                    }
                }
            }
        }

        public List<int> Query(IReadOnlyList<Vector3> ring)
        {
            (double MinX, double MinY, double MaxX, double MaxY) bounds = Bounds(ring);
            var result = new List<int>();
            var seen = new HashSet<int>();
            int x0 = Cell(bounds.MinX), x1 = Cell(bounds.MaxX);
            int y0 = Cell(bounds.MinY), y1 = Cell(bounds.MaxY);
            for (int x = x0; x <= x1; x++)
            {
                for (int y = y0; y <= y1; y++)
                {
                    if (!_cells.TryGetValue((x, y), out List<int>? list))
                        continue;
                    foreach (int index in list)
                        if (seen.Add(index) && Overlaps(_bounds[index], bounds))
                            result.Add(index);
                }
            }
            return result;
        }

        private int Cell(double value) => (int)Math.Floor(value / _cell);

        private static (double MinX, double MinY, double MaxX, double MaxY) Bounds(
            IReadOnlyList<Vector3> ring)
        {
            double minX = double.MaxValue, minY = double.MaxValue;
            double maxX = double.MinValue, maxY = double.MinValue;
            foreach (Vector3 point in ring)
            {
                if (point.X < minX) minX = point.X;
                if (point.Y < minY) minY = point.Y;
                if (point.X > maxX) maxX = point.X;
                if (point.Y > maxY) maxY = point.Y;
            }
            return (minX, minY, maxX, maxY);
        }

        private static bool Overlaps(
            (double MinX, double MinY, double MaxX, double MaxY) a,
            (double MinX, double MinY, double MaxX, double MaxY) b)
            => a.MinX <= b.MaxX && b.MinX <= a.MaxX && a.MinY <= b.MaxY && b.MinY <= a.MaxY;
    }
}
