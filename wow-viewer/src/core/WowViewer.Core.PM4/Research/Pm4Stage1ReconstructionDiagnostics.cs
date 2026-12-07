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
    string Detail);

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
        int transformConventionSamples = 0)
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
        Vector3 reconstructedCentroid = MeanCentroid(reconstructedRings);
        Vector3 pm4Centroid = MeanCentroid(pm4Rings);
        Vector3 offset = reconstructedCentroid - pm4Centroid;

        const string detail =
            "corner histogram index=corner count 3..10 then 11+; area histogram buckets (yd^2)=<0.01,<0.1,<1,<10,<100,<1000,>=1000; "
            + "centroids are unweighted means of ring centroids in model coordinates; degenerate reconstructed rings excluded; "
            + "a constant centroid offset points at the model-coordinate transform, matching distributions with a low exact rate point at a transform offset, differing distributions point at the merge/cut pipeline; "
            + "face-rule counts compare the current MOPY-flag rule with the authority rule (collision 0x08, no 0x04, unit normal z >= 0.6); "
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
            maxTransformConventionDelta, transformConventionSamples, detail);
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

    private static Vector3 MeanCentroid(IReadOnlyList<IReadOnlyList<Vector3>> rings)
    {
        if (rings.Count == 0)
            return Vector3.Zero;
        Vector3 sum = Vector3.Zero;
        foreach (IReadOnlyList<Vector3> ring in rings)
        {
            Vector3 centroid = Vector3.Zero;
            foreach (Vector3 corner in ring)
                centroid += corner;
            sum += centroid / ring.Count;
        }
        return sum / rings.Count;
    }
}
