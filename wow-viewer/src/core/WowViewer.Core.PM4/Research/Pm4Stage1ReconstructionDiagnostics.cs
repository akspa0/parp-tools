using System.Numerics;

namespace WowViewer.Core.PM4.Research;

/// <summary>
/// Distribution and offset diagnostics for the controlled single-placement fixture. These numbers
/// separate a model-coordinate transform offset (distributions agree, exact match low) from a
/// merge/cut pipeline difference (distributions disagree). They are descriptive, not a verdict.
/// </summary>
public sealed record Pm4Stage1FixtureDiagnostics(
    int SinglePlacementModels,
    int ModelsCompared,
    int ReconstructedRings,
    int Pm4Rings,
    IReadOnlyList<int> ReconstructedCornerHistogram,
    IReadOnlyList<int> Pm4CornerHistogram,
    IReadOnlyList<int> ReconstructedAreaHistogram,
    IReadOnlyList<int> Pm4AreaHistogram,
    double ReconstructedCentroidX, double ReconstructedCentroidY, double ReconstructedCentroidZ,
    double Pm4CentroidX, double Pm4CentroidY, double Pm4CentroidZ,
    double CentroidOffsetX, double CentroidOffsetY, double CentroidOffsetZ,
    double CentroidOffsetLength,
    double MaxTransformResidual,
    int TransformResidualSamples,
    int CurrentRuleFaces,
    int AuthorityRuleFaces,
    double MaxTransformConventionDelta,
    int TransformConventionSamples,
    string Detail,
    int ExactRuleFaces = 0,
    Pm4Stage1TransformFitSummary? TransformFit = null,
    Pm4Stage1ShapeAudit? ShapeAudit = null,
    Pm4Stage1RingSetAlignment? RingSetAlignment = null,
    Pm4Stage1RingSetRefinement? RingSetRefinement = null);

/// <summary>Per-model translation/yaw fit between reconstructed and PM4 ring sets in model space.</summary>
public sealed record Pm4Stage1ModelTransformFit(
    string ModelPath,
    int ReconstructedRings,
    int Pm4Rings,
    double OffsetX, double OffsetY, double OffsetZ, double OffsetLength,
    double FittedYawDegrees,
    double ResidualBefore,
    double ResidualAfterTranslation,
    double ResidualAfterYaw,
    int NearMatchesBefore,
    int NearMatchesAfterTranslation,
    int NearMatchesAfterYaw);

/// <summary>
/// Aggregate of the per-model transform fit. A near-zero <see cref="OffsetSpreadLength"/> with a
/// large <see cref="MeanOffsetLength"/> means the offset is a constant translation; a large spread
/// means the rotation/axis convention differs per placement.
/// </summary>
public sealed record Pm4Stage1TransformFitSummary(
    int ModelsFitted,
    double MeanOffsetX, double MeanOffsetY, double MeanOffsetZ,
    double MeanOffsetLength,
    double MaxOffsetLength,
    double OffsetSpreadLength,
    double ResidualBefore,
    double ResidualAfterTranslation,
    double ResidualAfterTranslationAndYaw,
    int Denominator,
    int NearMatchesBefore,
    int NearMatchesAfterTranslation,
    int NearMatchesAfterTranslationAndYaw,
    IReadOnlyList<Pm4Stage1ModelTransformFit> Models,
    string Detail);

/// <summary>Best yaw found for one model, with the translation-only and yaw residuals.</summary>
public sealed record Pm4Stage1YawFit(
    double Degrees,
    double ResidualTranslationOnly,
    double ResidualAfterYaw,
    int ReconstructedSamples,
    int Pm4Samples);

/// <summary>
/// Controlled-fixture diagnostics for the Spec 279 stage-1 probe. Kept in a separate file so the
/// main probe stays under the ~2,000-line cap; the members are part of the same partial class.
/// </summary>
public static partial class Pm4Stage1ReconstructionProbe
{
    /// <summary>Corner-count histogram buckets: 3..10 then 11+ (index 8).</summary>
    public const int CornerHistogramBuckets = 9;

    /// <summary>Area histogram buckets: <0.01, <0.1, <1, <10, <100, <1000, >=1000 yd^2.</summary>
    public const int AreaHistogramBuckets = 7;

    /// <summary>Yaw search step, coarse pass, in degrees.</summary>
    public const double YawCoarseStepDegrees = 5.0;

    /// <summary>Yaw search step, refinement pass, in degrees.</summary>
    public const double YawFineStepDegrees = 1.0;

    /// <summary>Half-width of the refinement window around the coarse best, in degrees.</summary>
    public const double YawFineWindowDegrees = 4.0;

    /// <summary>Maximum reconstructed ring centroids used by the yaw fit per model.</summary>
    public const int YawReconstructedSamples = 64;

    /// <summary>Maximum PM4 ring centroids used by the yaw fit per model.</summary>
    public const int YawPm4Samples = 256;

    /// <summary>
    /// Forward placement transform, mirroring <see cref="Pm4GeneratorStageProbe.ToModelCoordinates"/>.
    /// Used only for the model→placement→model round-trip residual; it is not a second authority.
    /// </summary>
    public static Vector3 ToPlacementCoordinates(
        Vector3 modelVertex, Vector3 position, Vector3 rotationRadians,
        Pm4GeneratorStageTransform transform)
    {
        Matrix4x4 forward = transform switch
        {
            Pm4GeneratorStageTransform.Generator =>
                Matrix4x4.CreateRotationZ(MathF.PI)
                * Matrix4x4.CreateRotationX(rotationRadians.X)
                * Matrix4x4.CreateRotationY(rotationRadians.Y)
                * Matrix4x4.CreateRotationZ(rotationRadians.Z)
                * Matrix4x4.CreateTranslation(position),
            Pm4GeneratorStageTransform.GeneratorNoHalfTurn =>
                Matrix4x4.CreateRotationX(rotationRadians.X)
                * Matrix4x4.CreateRotationY(rotationRadians.Y)
                * Matrix4x4.CreateRotationZ(rotationRadians.Z)
                * Matrix4x4.CreateTranslation(position),
            _ => Matrix4x4.CreateTranslation(position),
        };
        return Vector3.Transform(modelVertex, forward);
    }

    /// <summary>
    /// Normalized model paths with exactly one MODF placement in the supplied placement list.
    /// This is the controlled-fixture selector: one placement removes cross-placement ambiguity.
    /// </summary>
    public static IReadOnlyList<string> SelectSinglePlacementModels(
        IEnumerable<Pm4GeneratorStagePlacement> placements)
    {
        ArgumentNullException.ThrowIfNull(placements);
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (Pm4GeneratorStagePlacement placement in placements)
        {
            string model = NormalizeModel(placement.ModelPath);
            if (model.Length == 0)
                continue;
            counts[model] = counts.TryGetValue(model, out int count) ? count + 1 : 1;
        }
        return counts.Where(static kv => kv.Value == 1)
            .Select(static kv => kv.Key)
            .OrderBy(static k => k, StringComparer.Ordinal)
            .ToArray();
    }

    /// <summary>Unweighted mean of the ring centroids of a ring set, in model coordinates.</summary>
    public static Vector3 RingSetCentroid(IReadOnlyList<IReadOnlyList<Vector3>> rings)
    {
        ArgumentNullException.ThrowIfNull(rings);
        if (rings.Count == 0)
            return Vector3.Zero;
        Vector3 sum = Vector3.Zero;
        foreach (IReadOnlyList<Vector3> ring in rings)
            sum += RingCentroid(ring);
        return sum / rings.Count;
    }

    /// <summary>Mean of a ring's corners; zero for an empty ring.</summary>
    public static Vector3 RingCentroid(IReadOnlyList<Vector3> ring)
    {
        ArgumentNullException.ThrowIfNull(ring);
        if (ring.Count == 0)
            return Vector3.Zero;
        Vector3 sum = Vector3.Zero;
        foreach (Vector3 corner in ring)
            sum += corner;
        return sum / ring.Count;
    }

    /// <summary>
    /// Per-model translation that maps the reconstructed ring-set centroid onto the PM4 ring-set
    /// centroid. This is a probe-local diagnostic; it never touches the production transform.
    /// </summary>
    public static Vector3 FitTranslation(
        IReadOnlyList<IReadOnlyList<Vector3>> reconstructed,
        IReadOnlyList<IReadOnlyList<Vector3>> pm4)
        => RingSetCentroid(pm4) - RingSetCentroid(reconstructed);

    /// <summary>
    /// Best yaw (about the model Z axis) that minimises the mean nearest-centroid distance between
    /// the reconstructed and PM4 ring sets after aligning their centroids. The objective is
    /// translation-invariant, so a pure translation cannot masquerade as a yaw. Deterministic
    /// stride sampling bounds the cost; the sample sizes are reported.
    /// </summary>
    public static Pm4Stage1YawFit FitYaw(
        IReadOnlyList<IReadOnlyList<Vector3>> reconstructed,
        IReadOnlyList<IReadOnlyList<Vector3>> pm4,
        int maxReconstructedSamples = YawReconstructedSamples,
        int maxPm4Samples = YawPm4Samples)
    {
        ArgumentNullException.ThrowIfNull(reconstructed);
        ArgumentNullException.ThrowIfNull(pm4);

        List<Vector3> recon = SampleRingCentroids(reconstructed, maxReconstructedSamples);
        List<Vector3> target = SampleRingCentroids(pm4, maxPm4Samples);
        if (recon.Count == 0 || target.Count == 0)
            return new Pm4Stage1YawFit(0.0, 0.0, 0.0, recon.Count, target.Count);

        Vector3 reconPivot = Mean(recon);
        Vector3 targetPivot = Mean(target);
        double translationOnly = MeanNearestDistanceAligned(recon, target, reconPivot, targetPivot, 0.0);

        double bestDegrees = 0.0;
        double best = translationOnly;
        for (double degrees = 0.0; degrees < 360.0; degrees += YawCoarseStepDegrees)
        {
            double residual = MeanNearestDistanceAligned(recon, target, reconPivot, targetPivot, degrees);
            if (residual < best - 1e-9)
            {
                best = residual;
                bestDegrees = degrees;
            }
        }
        for (double degrees = bestDegrees - YawFineWindowDegrees;
             degrees <= bestDegrees + YawFineWindowDegrees;
             degrees += YawFineStepDegrees)
        {
            double residual = MeanNearestDistanceAligned(recon, target, reconPivot, targetPivot, degrees);
            if (residual < best - 1e-9)
            {
                best = residual;
                bestDegrees = degrees;
            }
        }

        double normalized = ((bestDegrees % 360.0) + 360.0) % 360.0;
        return new Pm4Stage1YawFit(normalized, translationOnly, best, recon.Count, target.Count);
    }

    /// <summary>
    /// Per-model translation and yaw fit plus the ring-level near-match rate before and after each
    /// fit. If a per-model translation collapses the offset and the match rate jumps, the transform
    /// convention is the cause; if the offset is not a constant translation, the rotation/axis
    /// convention is the cause.
    /// </summary>
    public static Pm4Stage1TransformFitSummary BuildTransformFit(
        IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>> reconstructedByModel,
        IReadOnlyDictionary<string, IReadOnlyList<Pm4GeneratorStageRing>> pm4ByModel,
        double nearTolerance = NearToleranceYards)
    {
        ArgumentNullException.ThrowIfNull(reconstructedByModel);
        ArgumentNullException.ThrowIfNull(pm4ByModel);

        string[] models = reconstructedByModel.Keys
            .Intersect(pm4ByModel.Keys, StringComparer.Ordinal)
            .OrderBy(static k => k, StringComparer.Ordinal)
            .ToArray();

        var fits = new List<Pm4Stage1ModelTransformFit>();
        double sumX = 0.0, sumY = 0.0, sumZ = 0.0, sumLength = 0.0, maxLength = 0.0;
        double sumResidualBefore = 0.0, sumResidualTranslation = 0.0, sumResidualYaw = 0.0;
        int denominator = 0, nearBefore = 0, nearTranslation = 0, nearYaw = 0;

        foreach (string model in models)
        {
            var reconstructed = new List<IReadOnlyList<Vector3>>();
            foreach (IReadOnlyList<Vector3> ring in reconstructedByModel[model])
                if (!IsDegenerateRing(ring))
                    reconstructed.Add(ring);
            var pm4 = new List<IReadOnlyList<Vector3>>();
            foreach (Pm4GeneratorStageRing ring in pm4ByModel[model])
                if (ring.ModelCorners.Count >= 3)
                    pm4.Add(ring.ModelCorners);
            if (reconstructed.Count == 0 || pm4.Count == 0)
                continue;

            Vector3 reconstructedCentroid = RingSetCentroid(reconstructed);
            Vector3 pm4Centroid = RingSetCentroid(pm4);
            Vector3 offset = pm4Centroid - reconstructedCentroid;
            Pm4Stage1YawFit yaw = FitYaw(reconstructed, pm4);

            double residualBefore = MeanNearestDistanceRaw(
                SampleRingCentroids(reconstructed, YawReconstructedSamples),
                SampleRingCentroids(pm4, YawPm4Samples));

            int matchesBefore = CountNearMatches(reconstructed, pm4ByModel[model], nearTolerance);
            var translated = new List<IReadOnlyList<Vector3>>(reconstructed.Count);
            foreach (IReadOnlyList<Vector3> ring in reconstructed)
                translated.Add(TranslateRing(ring, offset));
            int matchesTranslation = CountNearMatches(translated, pm4ByModel[model], nearTolerance);

            var yawed = new List<IReadOnlyList<Vector3>>(reconstructed.Count);
            double yawRadians = yaw.Degrees * Math.PI / 180.0;
            foreach (IReadOnlyList<Vector3> ring in reconstructed)
                yawed.Add(TranslateRing(RotateRing(ring, reconstructedCentroid, yawRadians), offset));
            int matchesYaw = CountNearMatches(yawed, pm4ByModel[model], nearTolerance);

            fits.Add(new Pm4Stage1ModelTransformFit(
                model, reconstructed.Count, pm4.Count,
                offset.X, offset.Y, offset.Z, offset.Length(),
                yaw.Degrees, residualBefore, yaw.ResidualTranslationOnly, yaw.ResidualAfterYaw,
                matchesBefore, matchesTranslation, matchesYaw));

            sumX += offset.X;
            sumY += offset.Y;
            sumZ += offset.Z;
            sumLength += offset.Length();
            maxLength = Math.Max(maxLength, offset.Length());
            sumResidualBefore += residualBefore;
            sumResidualTranslation += yaw.ResidualTranslationOnly;
            sumResidualYaw += yaw.ResidualAfterYaw;
            denominator += reconstructed.Count;
            nearBefore += matchesBefore;
            nearTranslation += matchesTranslation;
            nearYaw += matchesYaw;
        }

        int count = fits.Count;
        double meanX = count == 0 ? 0.0 : sumX / count;
        double meanY = count == 0 ? 0.0 : sumY / count;
        double meanZ = count == 0 ? 0.0 : sumZ / count;
        double variance = 0.0;
        foreach (Pm4Stage1ModelTransformFit fit in fits)
        {
            double dx = fit.OffsetX - meanX;
            double dy = fit.OffsetY - meanY;
            double dz = fit.OffsetZ - meanZ;
            variance += dx * dx + dy * dy + dz * dz;
        }
        double spread = count == 0 ? 0.0 : Math.Sqrt(variance / count);

        string detail =
            "per-model fit in model coordinates; offset = PM4 ring-set centroid - reconstructed ring-set centroid; "
            + "residuals are mean nearest-centroid distances (yd) on a deterministic stride sample "
            + $"(<= {YawReconstructedSamples} reconstructed, <= {YawPm4Samples} PM4 centroids per model); "
            + "yaw is searched about the model Z axis in 5 deg steps then 1 deg refinement, with the centroids aligned so a pure translation cannot masquerade as a yaw; "
            + "near-match counts use the full non-degenerate ring set at the primary tolerance; "
            + "offset-spread is the length of the per-model offset standard deviation (near zero = constant translation, large = rotation/axis convention); "
            + "this fit is probe-local and does not change the production Pm4Generator transform.";

        return new Pm4Stage1TransformFitSummary(
            count,
            meanX, meanY, meanZ,
            count == 0 ? 0.0 : sumLength / count,
            maxLength,
            spread,
            count == 0 ? 0.0 : sumResidualBefore / count,
            count == 0 ? 0.0 : sumResidualTranslation / count,
            count == 0 ? 0.0 : sumResidualYaw / count,
            denominator, nearBefore, nearTranslation, nearYaw, fits, detail);
    }

    /// <summary>
    /// Compares reconstructed and PM4 ring distributions and centroids in model coordinates.
    /// Degenerate reconstructed rings are excluded, matching the primary metric denominator.
    /// </summary>
    public static Pm4Stage1FixtureDiagnostics BuildFixtureDiagnostics(
        IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>> reconstructedByModel,
        IReadOnlyDictionary<string, IReadOnlyList<Pm4GeneratorStageRing>> pm4ByModel,
        int singlePlacementModels = 0,
        double maxTransformResidual = 0.0,
        int transformResidualSamples = 0,
        int currentRuleFaces = 0,
        int authorityRuleFaces = 0,
        double maxTransformConventionDelta = 0.0,
        int transformConventionSamples = 0,
        int exactRuleFaces = 0,
        Pm4Stage1TransformFitSummary? transformFit = null,
        Pm4Stage1ShapeAudit? shapeAudit = null,
        Pm4Stage1RingSetAlignment? ringSetAlignment = null,
        Pm4Stage1RingSetRefinement? ringSetRefinement = null)
    {
        ArgumentNullException.ThrowIfNull(reconstructedByModel);
        ArgumentNullException.ThrowIfNull(pm4ByModel);

        string[] models = reconstructedByModel.Keys
            .Intersect(pm4ByModel.Keys, StringComparer.Ordinal)
            .OrderBy(static k => k, StringComparer.Ordinal)
            .ToArray();

        var reconstructedRings = new List<IReadOnlyList<Vector3>>();
        var pm4Rings = new List<IReadOnlyList<Vector3>>();
        foreach (string model in models)
        {
            foreach (IReadOnlyList<Vector3> ring in reconstructedByModel[model])
                if (!IsDegenerateRing(ring))
                    reconstructedRings.Add(ring);
            foreach (Pm4GeneratorStageRing ring in pm4ByModel[model])
                if (ring.ModelCorners.Count >= 3)
                    pm4Rings.Add(ring.ModelCorners);
        }

        int[] reconstructedCorners = CornerHistogram(reconstructedRings);
        int[] pm4Corners = CornerHistogram(pm4Rings);
        int[] reconstructedAreas = AreaHistogram(reconstructedRings);
        int[] pm4Areas = AreaHistogram(pm4Rings);
        Vector3 reconstructedCentroid = RingSetCentroid(reconstructedRings);
        Vector3 pm4Centroid = RingSetCentroid(pm4Rings);
        Vector3 offset = reconstructedCentroid - pm4Centroid;

        const string detail =
            "corner histogram index=corner count 3..10 then 11+; area histogram buckets (yd^2)=<0.01,<0.1,<1,<10,<100,<1000,>=1000; "
            + "centroids are unweighted means of ring centroids in model coordinates; degenerate reconstructed rings excluded; "
            + "a constant centroid offset points at the model-coordinate transform, matching distributions with a low exact rate point at a transform offset, differing distributions point at the merge/cut pipeline; "
            + "face-rule counts compare the current MOPY-flag rule (collidable-only) with the exact Titi rule (collidable AND unit normal z >= 0.6) and the phase-2O authority arm (collision 0x08 only, no 0x04, walkable); "
            + "transform-convention delta is the max distance between the current inverse and the authority Rz(rot[1]+180) inverse.";

        return new Pm4Stage1FixtureDiagnostics(
            singlePlacementModels, models.Length,
            reconstructedRings.Count, pm4Rings.Count,
            reconstructedCorners, pm4Corners, reconstructedAreas, pm4Areas,
            reconstructedCentroid.X, reconstructedCentroid.Y, reconstructedCentroid.Z,
            pm4Centroid.X, pm4Centroid.Y, pm4Centroid.Z,
            offset.X, offset.Y, offset.Z, offset.Length(),
            maxTransformResidual, transformResidualSamples,
            currentRuleFaces, authorityRuleFaces,
            maxTransformConventionDelta, transformConventionSamples, detail,
            exactRuleFaces, transformFit, shapeAudit, ringSetAlignment, ringSetRefinement);
    }

    private static int[] CornerHistogram(IReadOnlyList<IReadOnlyList<Vector3>> rings)
    {
        var histogram = new int[CornerHistogramBuckets];
        foreach (IReadOnlyList<Vector3> ring in rings)
        {
            int index = Math.Clamp(ring.Count - 3, 0, CornerHistogramBuckets - 1);
            histogram[index]++;
        }
        return histogram;
    }

    private static int[] AreaHistogram(IReadOnlyList<IReadOnlyList<Vector3>> rings)
    {
        var histogram = new int[AreaHistogramBuckets];
        foreach (IReadOnlyList<Vector3> ring in rings)
        {
            double area = Math.Abs(Pm4GeneratorStageProbe.SignedArea(ring));
            int index = area < 0.01 ? 0
                : area < 0.1 ? 1
                : area < 1.0 ? 2
                : area < 10.0 ? 3
                : area < 100.0 ? 4
                : area < 1000.0 ? 5
                : 6;
            histogram[index]++;
        }
        return histogram;
    }

    private static List<Vector3> SampleRingCentroids(
        IReadOnlyList<IReadOnlyList<Vector3>> rings, int max)
    {
        var result = new List<Vector3>(Math.Min(max, rings.Count));
        if (rings.Count == 0 || max <= 0)
            return result;
        int stride = Math.Max(1, rings.Count / max);
        for (int i = 0; i < rings.Count && result.Count < max; i += stride)
            result.Add(RingCentroid(rings[i]));
        return result;
    }

    private static Vector3 Mean(IReadOnlyList<Vector3> points)
    {
        if (points.Count == 0)
            return Vector3.Zero;
        Vector3 sum = Vector3.Zero;
        foreach (Vector3 point in points)
            sum += point;
        return sum / points.Count;
    }

    private static double MeanNearestDistanceRaw(
        IReadOnlyList<Vector3> reconstructed, IReadOnlyList<Vector3> target)
    {
        if (reconstructed.Count == 0 || target.Count == 0)
            return 0.0;
        double sum = 0.0;
        foreach (Vector3 point in reconstructed)
        {
            double best = double.MaxValue;
            foreach (Vector3 candidate in target)
            {
                double distance = Vector3.DistanceSquared(point, candidate);
                if (distance < best)
                    best = distance;
            }
            sum += Math.Sqrt(best);
        }
        return sum / reconstructed.Count;
    }

    private static double MeanNearestDistanceAligned(
        IReadOnlyList<Vector3> reconstructed, IReadOnlyList<Vector3> target,
        Vector3 reconstructedPivot, Vector3 targetPivot, double yawDegrees)
    {
        if (reconstructed.Count == 0 || target.Count == 0)
            return 0.0;
        double radians = yawDegrees * Math.PI / 180.0;
        Vector3 translation = targetPivot - reconstructedPivot;
        double sum = 0.0;
        foreach (Vector3 point in reconstructed)
        {
            Vector3 transformed = RotateYaw(point, reconstructedPivot, radians) + translation;
            double best = double.MaxValue;
            foreach (Vector3 candidate in target)
            {
                double distance = Vector3.DistanceSquared(transformed, candidate);
                if (distance < best)
                    best = distance;
            }
            sum += Math.Sqrt(best);
        }
        return sum / reconstructed.Count;
    }

    private static Vector3 RotateYaw(Vector3 point, Vector3 pivot, double radians)
    {
        float dx = point.X - pivot.X;
        float dy = point.Y - pivot.Y;
        float cos = MathF.Cos((float)radians);
        float sin = MathF.Sin((float)radians);
        return new Vector3(
            pivot.X + dx * cos - dy * sin,
            pivot.Y + dx * sin + dy * cos,
            point.Z);
    }

    private static IReadOnlyList<Vector3> RotateRing(
        IReadOnlyList<Vector3> ring, Vector3 pivot, double radians)
    {
        var result = new Vector3[ring.Count];
        for (int i = 0; i < ring.Count; i++)
            result[i] = RotateYaw(ring[i], pivot, radians);
        return result;
    }

    private static IReadOnlyList<Vector3> TranslateRing(
        IReadOnlyList<Vector3> ring, Vector3 translation)
    {
        var result = new Vector3[ring.Count];
        for (int i = 0; i < ring.Count; i++)
            result[i] = ring[i] + translation;
        return result;
    }

    private static int CountNearMatches(
        IReadOnlyList<IReadOnlyList<Vector3>> rings,
        IReadOnlyList<Pm4GeneratorStageRing> pm4,
        double tolerance)
    {
        var index = new RingMatchIndex(pm4, tolerance);
        int matches = 0;
        foreach (IReadOnlyList<Vector3> ring in rings)
        {
            foreach (IReadOnlyList<Vector3> candidate in index.Candidates(ring))
            {
                if (RingsMatchCanonical(ring, candidate, tolerance, out _))
                {
                    matches++;
                    break;
                }
            }
        }
        return matches;
    }
}
