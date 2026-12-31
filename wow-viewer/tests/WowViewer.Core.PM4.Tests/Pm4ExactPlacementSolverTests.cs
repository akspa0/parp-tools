using System.Numerics;
using WowViewer.Core.PM4.Matching;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Tests;

public sealed class Pm4ExactPlacementSolverTests
{
    private const byte WmoSurfaceClass = 0x10;
    private const byte M2SurfaceClass = 0x03;

    [Fact]
    public void ExtractEulerDegrees_RoundTripsBuildPlacementMatrix_GeneralAndGimbalLock()
    {
        Vector3[] cases =
        [
            new(0f, 0f, 0f),
            new(12.5f, 37.25f, -8.75f),
            new(-24.0f, 215.5f, 19.25f),
            new(35.0f, 310.0f, -40.0f),
            new(90.0f, 45.0f, 0f),    // +90 gimbal lock
            new(-90.0f, 130.0f, 0f),  // -90 gimbal lock
        ];

        foreach (Vector3 expected in cases)
        {
            float[] orig = Pm4TitiPlacementMath.BuildPlacementMatrix([expected.X, expected.Y, expected.Z], 1f);
            double[,] r = new double[3, 3]
            {
                { orig[0], orig[1], orig[2] },
                { orig[3], orig[4], orig[5] },
                { orig[6], orig[7], orig[8] },
            };

            Vector3 extracted = Pm4ExactPlacementSolver.ExtractEulerDegrees(r);
            float[] rebuilt = Pm4TitiPlacementMath.BuildPlacementMatrix([extracted.X, extracted.Y, extracted.Z], 1f);

            for (int i = 0; i < 9; i++)
                Assert.True(MathF.Abs(orig[i] - rebuilt[i]) < 1e-4f,
                    $"Euler round-trip mismatch for {expected} -> {extracted} at [{i}]: {orig[i]} vs {rebuilt[i]}");
        }
    }

    [Fact]
    public void InvertPlacementToLocal_RoundTripsTitiPlacement_ForWmoAndTiltedScaledM2()
    {
        Vector3[] local =
        [
            new(-4.5f, 2.25f, 1.0f),
            new(6.0f, -3.5f, 2.75f),
            new(1.25f, 8.0f, -1.5f),
            new(-2.0f, -4.0f, 4.5f),
        ];

        // WMO case
        Vector3 wmoPos = new(16200.5f, 15900.25f, 42.5f);
        Vector3 wmoRot = new(7.5f, 132.0f, -4.25f);
        float wmoScale = 1.0f;
        Vector3[] wmoWorld = local.Select(v => Pm4TitiPlacementMath.PlaceLocalVertexToWorld(v, wmoPos, wmoRot, wmoScale, Pm4PlacementVertexOrder.Wmo)).ToArray();
        Vector3[] wmoRecovered = Pm4ExactPlacementSolver.InvertPlacementToLocal(wmoWorld, wmoPos, wmoRot, wmoScale);

        for (int i = 0; i < local.Length; i++)
            Assert.True(Vector3.Distance(local[i], wmoRecovered[i]) < 1e-3f,
                $"WMO invert mismatch [{i}]: {local[i]} vs {wmoRecovered[i]}");

        // Tilted & scaled M2 case
        Vector3 m2Pos = new(16310.75f, 15840.5f, 51.125f);
        Vector3 m2Rot = new(14.0f, 248.5f, -9.5f);
        float m2Scale = Pm4TitiPlacementMath.ScaleOf(1375);
        Vector3[] m2World = local.Select(v => Pm4TitiPlacementMath.PlaceLocalVertexToWorld(v, m2Pos, m2Rot, m2Scale, Pm4PlacementVertexOrder.M2Corner12)).ToArray();
        Vector3[] m2Recovered = Pm4ExactPlacementSolver.InvertPlacementToLocal(m2World, m2Pos, m2Rot, m2Scale);

        for (int i = 0; i < local.Length; i++)
            Assert.True(Vector3.Distance(local[i], m2Recovered[i]) < 1e-3f,
                $"M2 invert mismatch [{i}]: {local[i]} vs {m2Recovered[i]}");
    }

    [Fact]
    public void Solve7DofUmeyama_RecoversExactTiltedScaledM2_AndSnapsScale1024()
    {
        Vector3[] local =
        [
            new(0f, 0f, 0f),
            new(8f, 0f, 0.5f),
            new(8f, 6f, 1.5f),
            new(0f, 6f, -0.5f),
            new(3f, 2f, 4.5f),
            new(5f, 4f, 3.0f),
        ];

        const int trueScale1024 = 1280; // 1.25
        float trueScale = Pm4TitiPlacementMath.ScaleOf(trueScale1024);
        Vector3 truePos = new(16512.3f, 16244.7f, 63.25f);
        Vector3 trueRot = new(11.5f, 67.25f, -6.5f);

        Vector3[] targetStored = local
            .Select(v => Pm4TitiPlacementMath.PlaceLocalVertexToStored(v, truePos, trueRot, trueScale, Pm4PlacementVertexOrder.M2Corner12))
            .ToArray();

        Pm4UmeyamaFit fit = Pm4ExactPlacementSolver.Solve7DofUmeyama(local, targetStored, allowScale: true);

        Assert.False(fit.DegenerateFallback);
        Assert.True(Vector3.Distance(truePos, fit.AdtPosition) < 1e-2f, $"Pos mismatch: {truePos} vs {fit.AdtPosition}");
        Assert.True(MathF.Abs(trueScale - fit.Scale) < 1e-3f, $"Scale mismatch: {trueScale} vs {fit.Scale}");
        Assert.Equal(trueScale1024, (int)MathF.Round(fit.Scale * 1024f));
        Assert.True(fit.RmsErrorYards < 1e-2f, $"RMS too high: {fit.RmsErrorYards}");
    }

    [Fact]
    public void Solve7DofUmeyama_CoplanarFloor_ProducesProperRotationWithoutReflection()
    {
        Vector3[] local =
        [
            new(0f, 0f, 0f),
            new(10f, 0f, 0f),
            new(10f, 6f, 0f),
            new(0f, 6f, 0f),
        ];

        Vector3 truePos = new(16600f, 16500f, 22f);
        Vector3 trueRot = new(0f, 145f, 0f);
        float trueScale = 1.5f;
        Vector3[] targetStored = local
            .Select(v => Pm4TitiPlacementMath.PlaceLocalVertexToStored(v, truePos, trueRot, trueScale, Pm4PlacementVertexOrder.Wmo))
            .ToArray();

        Pm4UmeyamaFit fit = Pm4ExactPlacementSolver.Solve7DofUmeyama(local, targetStored, allowScale: true);

        Assert.False(fit.DegenerateFallback);
        Assert.True(fit.Scale > 0f);
        Assert.True(Vector3.Distance(truePos, fit.AdtPosition) < 1e-2f);
        Assert.True(MathF.Abs(trueScale - fit.Scale) < 1e-3f);
        Assert.True(fit.RmsErrorYards < 1e-2f);
    }

    [Fact]
    public void RefineIcp_FromPerturbedPoseWithScaleTiltAndDistractors_ConvergesToExactScale1024()
    {
        Vector3[] local =
        [
            new(-4f, -3f, 0f),
            new(5f, -3f, 0.5f),
            new(5f, 4f, 1.0f),
            new(-4f, 4f, -0.25f),
            new(0f, 0f, 3.5f),
            new(2f, -1f, 2.25f),
        ];

        const int trueScale1024 = 1536; // 1.5
        float trueScale = Pm4TitiPlacementMath.ScaleOf(trueScale1024);
        Vector3 truePos = new(16400f, 16300f, 35.0f);
        Vector3 trueRot = new(6.0f, 125.0f, -3.5f);

        List<Vector3> targetStored = local
            .Select(v => Pm4TitiPlacementMath.PlaceLocalVertexToStored(v, truePos, trueRot, trueScale, Pm4PlacementVertexOrder.M2Corner12))
            .ToList();

        // Add distractor points nearby.
        targetStored.Add(targetStored[0] + new Vector3(14f, 11f, 3f));
        targetStored.Add(targetStored[1] + new Vector3(-13f, 9f, -4f));

        Vector3 perturbedPos = truePos + new Vector3(1.25f, -0.9f, 0.6f);
        Vector3 perturbedRot = trueRot + new Vector3(-2.0f, 6.0f, 1.5f);
        float perturbedScale = 1.38f;

        Pm4ExactPlacementResult result = Pm4ExactPlacementSolver.RefineIcp(
            local, targetStored, perturbedPos, perturbedRot, perturbedScale, isWmo: false);

        Assert.True(result.ImprovedOverInitial);
        Assert.Equal(trueScale1024, result.Scale1024);
        Assert.True(Vector3.Distance(truePos, result.AdtPosition) < 0.05f, $"Pos: {result.AdtPosition} vs {truePos}");
        Assert.True(result.RmsErrorYards < 0.01f, $"RMS: {result.RmsErrorYards}");
        Assert.Equal(local.Length, result.ExactVertexMatchCount);
    }

    [Fact]
    public void RefineIcp_WmoWithLockedMsurPlacementZ_PinsExactZ()
    {
        Vector3[] local =
        [
            new(0f, 0f, 0f),
            new(12f, 0f, 0f),
            new(12f, 8f, 0f),
            new(0f, 8f, 0f),
            new(4f, 4f, 3f),
        ];

        const float lockedZ = 47.25f;
        Vector3 truePos = new(16700f, 16600f, lockedZ);
        Vector3 trueRot = new(0f, 90f, 0f);
        Vector3[] targetStored = local
            .Select(v => Pm4TitiPlacementMath.PlaceLocalVertexToStored(v, truePos, trueRot, 1.0f, Pm4PlacementVertexOrder.Wmo))
            .ToArray();

        Pm4ExactPlacementResult result = Pm4ExactPlacementSolver.RefineIcp(
            local, targetStored,
            truePos + new Vector3(0.5f, -0.5f, 0.02f),
            new Vector3(0f, 94f, 0f),
            initialScale: 1.0f,
            isWmo: true,
            lockedWmoPlacementZ: lockedZ);

        Assert.True(result.ImprovedOverInitial);
        Assert.Equal(lockedZ, result.AdtPosition.Z, 4);
        Assert.True(result.RmsErrorYards < 0.01f, $"RMS: {result.RmsErrorYards}");
    }

    [Fact]
    public void Pm4ProvenanceObjectMatcher_With7DofRefinement_SnapsTiltedRescaledM2AndNeverMirrors()
    {
        const int tileX = 0;
        const int tileY = 0;
        Vector3[] local =
        [
            new(-4f, -3f, 0f),
            new(6f, -3f, 0.5f),
            new(6f, 5f, 1.0f),
            new(-4f, 5f, -0.25f),
            new(1f, 1f, 3.5f),
        ];

        Vector3 donorPos = new(16800f, 16800f, 20f);
        Vector3 donorRot = Vector3.Zero;
        float donorScale = 1.0f;
        Vector3[] donorWorld = local
            .Select(v => Pm4TitiPlacementMath.PlaceLocalVertexToWorld(v, donorPos, donorRot, donorScale, Pm4PlacementVertexOrder.M2Corner12))
            .ToArray();

        Vector3 bMin = donorWorld[0], bMax = donorWorld[0];
        foreach (Vector3 w in donorWorld) { bMin = Vector3.Min(bMin, w); bMax = Vector3.Max(bMax, w); }

        Pm4ProvenanceTemplate template = new(
            "M2", "World/Doodad/Test/refined_prop.m2", 77u, tileX, tileY,
            donorPos, donorRot, donorScale, bMin, bMax, 0f,
            donorWorld, Enumerable.Repeat(M2SurfaceClass, donorWorld.Length).ToArray());

        const int trueScale1024 = 1280; // 1.25
        float trueScale = Pm4TitiPlacementMath.ScaleOf(trueScale1024);
        Vector3 targetPos = donorPos + new Vector3(1.5f, -1.0f, 0.75f);
        Vector3 targetRot = new(5.0f, 8.0f, -3.0f);
        Vector3[] targetWorld = local
            .Select(v => Pm4TitiPlacementMath.PlaceLocalVertexToWorld(v, targetPos, targetRot, trueScale, Pm4PlacementVertexOrder.M2Corner12))
            .ToArray();
        byte[] targetClasses = Enumerable.Repeat(M2SurfaceClass, targetWorld.Length).ToArray();
        float[] targetZs = new float[targetWorld.Length];

        IReadOnlyList<Pm4ProvenancePlacementMatch> hits = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [template], targetWorld, targetClasses, targetZs, tileX, tileY, Pm4D4Transform.Rot0,
            options: new Pm4ProvenanceMatchOptions(
                MaxChamferDistanceYards: 12f,
                MinScore: 0.1f,
                EnableExact7DofRefinement: true,
                AllowM2ScaleRefinement: true));

        Pm4ProvenancePlacementMatch match = Assert.Single(hits);
        Assert.True(match.Refined7Dof);
        Assert.True(match.Scale > 0f);
        Assert.Equal(trueScale1024, match.RefinedScale1024);
        Assert.True(Vector3.Distance(targetPos, match.MatchedPosition) < 0.1f, $"Pos: {match.MatchedPosition} vs {targetPos}");
        Assert.True(match.RefinedRmsErrorYards < 0.02f, $"RMS: {match.RefinedRmsErrorYards}");
        Assert.Equal(local.Length, match.ExactVertexMatchCount);
    }
}
