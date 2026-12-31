using System.Numerics;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Matching;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Tests;

public sealed class Pm4ProvenanceObjectMatcherTests
{
    private const byte MopyFlagCollision = 0x08;
    private const byte WmoSurfaceClass = 0x10;
    private const byte M2SurfaceClass = 0x03;

    [Fact]
    public void ExtractTemplates_ExtractsWmoAndM2WithNormalizedPathsScalesBoundsAndOptionalCoverMask()
    {
        Pm4TerrainTileInput terrain = CreateUniformTerrain(tileFileX: 0, tileFileY: 0, height: 10f);
        Pm4WmoPlacementInput wmo = CreateWmoFloor(
            modelPath: @"World\Wmo\Test\keep_floor.wmo",
            uniqueId: 1001u,
            storedOrigin: new Vector3(100f, 100f, 12.5f),
            scale: 1.0f);
        Pm4M2PlacementInput m2 = CreateM2Doodad(
            modelPath: @"World\Doodad\Test\pillar.m2",
            uniqueId: 2001u,
            storedOrigin: new Vector3(220f, 220f, 10f),
            rawScale1024: 1536);

        Pm4MasteredTile mastered = Pm4NavmeshMasterBuilder.BuildTile(
            terrain,
            [wmo],
            [m2],
            [],
            Pm4MasteringOptions.Default);

        IReadOnlyList<Pm4ProvenanceTemplate> withoutMprr = Pm4ProvenanceObjectMatcher.ExtractTemplates(mastered);

        Assert.Equal(2, withoutMprr.Count);

        Pm4ProvenanceTemplate wmoTemplate = Assert.Single(withoutMprr, t => t.AssetKind == "WMO");
        Assert.Equal("World/Wmo/Test/keep_floor.wmo", wmoTemplate.ModelPath);
        Assert.Equal(1001u, wmoTemplate.UniqueId);
        Assert.Equal(0, wmoTemplate.SourceTileX);
        Assert.Equal(0, wmoTemplate.SourceTileY);
        Assert.True(wmoTemplate.Scale > 0f);
        Assert.Equal(1.0f, wmoTemplate.Scale, 4);
        Assert.NotEqual(0f, wmoTemplate.PlacementZ);
        Assert.Equal(12.5f, wmoTemplate.PlacementZ, 3);
        Assert.NotEmpty(wmoTemplate.SurfacePoints);
        Assert.Equal(wmoTemplate.SurfacePoints.Length, wmoTemplate.SurfaceClasses.Length);
        Assert.Null(wmoTemplate.MprrCoverMask);
        AssertBoundsContainPoints(wmoTemplate.WorldBoundsMin, wmoTemplate.WorldBoundsMax, wmoTemplate.SurfacePoints);

        Pm4ProvenanceTemplate m2Template = Assert.Single(withoutMprr, t => t.AssetKind == "M2");
        Assert.Equal("World/Doodad/Test/pillar.m2", m2Template.ModelPath);
        Assert.Equal(2001u, m2Template.UniqueId);
        Assert.Equal(0, m2Template.SourceTileX);
        Assert.Equal(0, m2Template.SourceTileY);
        Assert.True(m2Template.Scale > 0f);
        Assert.Equal(1.5f, m2Template.Scale, 4);
        Assert.Equal(0f, m2Template.PlacementZ);
        Assert.NotEmpty(m2Template.SurfacePoints);
        Assert.Equal(m2Template.SurfacePoints.Length, m2Template.SurfaceClasses.Length);
        Assert.Null(m2Template.MprrCoverMask);
        AssertBoundsContainPoints(m2Template.WorldBoundsMin, m2Template.WorldBoundsMax, m2Template.SurfacePoints);

        Pm4MprrTileFeatures donorFeatures = CreateUniformCoverFeatures("donor", 0, 0, size: 16, coverValue: 1f);
        IReadOnlyList<Pm4ProvenanceTemplate> withMprr = Pm4ProvenanceObjectMatcher.ExtractTemplates(mastered, donorFeatures);

        Assert.Equal(2, withMprr.Count);
        foreach (Pm4ProvenanceTemplate tpl in withMprr)
        {
            Assert.NotNull(tpl.MprrCoverMask);
            Assert.Equal(16 * 16, tpl.MprrCoverMask!.Length);
            Assert.Contains(tpl.MprrCoverMask, v => v > 0f);
        }
    }

    [Fact]
    public void ExtractTemplatesDirect_MatchesTargetWithoutMasteringDonorPm4()
    {
        const int tileX = 0;
        const int tileY = 0;
        Pm4TerrainTileInput terrain = CreateUniformTerrain(tileX, tileY, height: 10f);
        Pm4WmoPlacementInput wmo = CreateWmoFloor(
            modelPath: @"World\Wmo\Test\direct_hall.wmo",
            uniqueId: 3001u,
            storedOrigin: new Vector3(110f, 120f, 14f),
            scale: 1.0f);
        Pm4M2PlacementInput m2 = CreateM2Doodad(
            modelPath: @"World\Doodad\Test\direct_crate.m2",
            uniqueId: 4001u,
            storedOrigin: new Vector3(240f, 230f, 10f),
            rawScale1024: 1280);

        // Extract donor templates directly from raw collision inputs (zero donor PM4 mastering).
        IReadOnlyList<Pm4ProvenanceTemplate> templates = Pm4ProvenanceObjectMatcher.ExtractTemplatesDirect(
            tileX,
            tileY,
            [wmo],
            [m2]);
        Assert.Equal(2, templates.Count);
        Assert.Contains(templates, t => t.AssetKind == "WMO" && t.ModelPath == "World/Wmo/Test/direct_hall.wmo");
        Assert.Contains(templates, t => t.AssetKind == "M2" && t.ModelPath == "World/Doodad/Test/direct_crate.m2");

        // Match directly extracted templates against a target PM4 tile.
        Pm4MasteredTile targetMastered = Pm4NavmeshMasterBuilder.BuildTile(
            terrain,
            [wmo],
            [m2],
            [],
            Pm4MasteringOptions.Default);
        byte[] targetBytes = Pm4BinaryWriter.WriteMastered(targetMastered);
        Pm4ResearchDocument targetDoc = Pm4ResearchReader.Read(targetBytes, "target_00_00.pm4");

        IReadOnlyList<Pm4ProvenancePlacementMatch> hits = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            templates,
            targetDoc,
            tileX,
            tileY,
            Pm4D4Transform.Rot0,
            targetMprrFeatures: null,
            new Pm4ProvenanceMatchOptions(MinScore: 0.50f, EnableExact7DofRefinement: true));

        Pm4ProvenancePlacementMatch wmoHit = Assert.Single(hits, h => h.AssetKind == "WMO");
        Pm4ProvenancePlacementMatch m2Hit = Assert.Single(hits, h => h.AssetKind == "M2");
        Assert.Equal("World/Wmo/Test/direct_hall.wmo", wmoHit.ModelPath);
        Assert.Equal("World/Doodad/Test/direct_crate.m2", m2Hit.ModelPath);
        Assert.True(Vector3.Distance(wmoHit.MatchedPosition, wmo.Position) < 0.5f);
        Assert.True(Vector3.Distance(m2Hit.MatchedPosition, m2.Position) < 0.5f);
        Assert.Equal(1.25f, m2Hit.Scale, 2);
    }

    [Theory]
    [InlineData(Pm4D4Transform.Rot0, 0f)]
    [InlineData(Pm4D4Transform.Rot90, 270f)]
    [InlineData(Pm4D4Transform.Rot180, 180f)]
    [InlineData(Pm4D4Transform.Rot270, 90f)]
    public void MatchAgainstTargetTile_RigidD4Rotations_RecoversPathTransformAndLowChamfer(
        Pm4D4Transform alignment,
        float expectedDeltaYawDeg)
    {
        const int tileX = 2;
        const int tileY = 3;
        Vector3 sourcePos = TileUnitToWorld(tileX, tileY, 0.25f, 0.30f, z: 42f);
        Vector3 sourceRot = new(0f, 35f, 0f);

        Vector3[] localOffsets =
        [
            new(0f, 0f, 0f),
            new(18f, 0f, 0f),
            new(18f, 6f, 0f),
            new(4f, 6f, 0f),
            new(4f, 14f, 0f),
            new(0f, 14f, 0f),
        ];

        Pm4ProvenanceTemplate template = CreateTemplate(
            assetKind: "WMO",
            modelPath: @"World\Wmo\Test\l_hall.wmo",
            uniqueId: 77u,
            tileX: tileX,
            tileY: tileY,
            sourcePos: sourcePos,
            sourceRotDeg: sourceRot,
            scale: 1.25f,
            placementZ: 42f,
            localOffsets: localOffsets,
            surfaceClass: WmoSurfaceClass);

        Vector3[] targetPoints = template.SurfacePoints
            .Select(p => TransformWorldPointByD4(alignment, p, tileX, tileY, tileX, tileY))
            .ToArray();
        byte[] targetClasses = Enumerable.Repeat(WmoSurfaceClass, targetPoints.Length).ToArray();
        float[] targetZs = Enumerable.Repeat(42f, targetPoints.Length).ToArray();

        IReadOnlyList<Pm4ProvenancePlacementMatch> matches = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [template],
            targetPoints,
            targetClasses,
            targetZs,
            tileX,
            tileY,
            alignment);

        Pm4ProvenancePlacementMatch match = Assert.Single(matches);
        Assert.Equal("WMO", match.AssetKind);
        Assert.Equal(template.ModelPath, match.ModelPath);
        Assert.False(match.UsedYawSweepFallback);
        Assert.True(match.Scale > 0f);
        Assert.Equal(1.25f, match.Scale, 4);
        Assert.True(match.ChamferDistanceYards < 1e-2f, $"Expected near-zero chamfer for {alignment}, got {match.ChamferDistanceYards}.");

        Vector3 expectedPos = TransformWorldPointByD4(alignment, sourcePos, tileX, tileY, tileX, tileY);
        float expectedYaw = NormalizeYaw(sourceRot.Y + expectedDeltaYawDeg);

        Assert.True(Vector3.Distance(expectedPos, match.MatchedPosition) < 0.05f,
            $"Expected position {expectedPos}, got {match.MatchedPosition}.");
        Assert.Equal(sourceRot.X, match.MatchedRotationDegrees.X, 3);
        Assert.Equal(expectedYaw, match.MatchedRotationDegrees.Y, 2);
        Assert.Equal(sourceRot.Z, match.MatchedRotationDegrees.Z, 3);
    }

    [Theory]
    [InlineData(Pm4D4Transform.FlipRot0)]
    [InlineData(Pm4D4Transform.FlipRot180)]
    public void MatchAgainstTargetTile_MirroredRegion_UsesYawSweepPositiveScaleAndMinimizesChamfer(Pm4D4Transform alignment)
    {
        const int tileX = 1;
        const int tileY = 1;

        // Symmetric WMO square footprint -> exact rigid match under reflection + 90-degree yaw steps.
        Pm4ProvenanceTemplate wmoTemplate = CreateTemplate(
            assetKind: "WMO",
            modelPath: @"World\Wmo\Test\courtyard.wmo",
            uniqueId: 101u,
            tileX: tileX,
            tileY: tileY,
            sourcePos: TileUnitToWorld(tileX, tileY, 0.30f, 0.30f, z: 20f),
            sourceRotDeg: new Vector3(0f, 15f, 0f),
            scale: 1.1f,
            placementZ: 20f,
            localOffsets:
            [
                new(-10f, -10f, 0f),
                new(10f, -10f, 0f),
                new(10f, 10f, 0f),
                new(-10f, 10f, 0f),
            ],
            surfaceClass: WmoSurfaceClass);

        // Isosceles right-triangle M2 footprint -> exact rigid match under reflection + yaw sweep.
        Pm4ProvenanceTemplate m2Template = CreateTemplate(
            assetKind: "M2",
            modelPath: @"World\Doodad\Test\wedge.m2",
            uniqueId: 202u,
            tileX: tileX,
            tileY: tileY,
            sourcePos: TileUnitToWorld(tileX, tileY, 0.70f, 0.70f, z: 12f),
            sourceRotDeg: new Vector3(0f, 0f, 0f),
            scale: 1.4f,
            placementZ: 0f,
            localOffsets:
            [
                new(0f, 0f, 0f),
                new(10f, 0f, 0f),
                new(0f, 10f, 0f),
            ],
            surfaceClass: M2SurfaceClass);

        List<Vector3> targetPoints = [];
        List<byte> targetClasses = [];
        List<float> targetZs = [];

        foreach (Vector3 p in wmoTemplate.SurfacePoints)
        {
            targetPoints.Add(TransformWorldPointByD4(alignment, p, tileX, tileY, tileX, tileY));
            targetClasses.Add(WmoSurfaceClass);
            targetZs.Add(20f);
        }

        foreach (Vector3 p in m2Template.SurfacePoints)
        {
            targetPoints.Add(TransformWorldPointByD4(alignment, p, tileX, tileY, tileX, tileY));
            targetClasses.Add(M2SurfaceClass);
            targetZs.Add(0f);
        }

        IReadOnlyList<Pm4ProvenancePlacementMatch> matches = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [wmoTemplate, m2Template],
            targetPoints,
            targetClasses,
            targetZs,
            tileX,
            tileY,
            alignment,
            options: new Pm4ProvenanceMatchOptions(YawSweepSteps: 24));

        Assert.Equal(2, matches.Count);

        Pm4ProvenancePlacementMatch wmoMatch = Assert.Single(matches, m => m.AssetKind == "WMO");
        Assert.Equal(wmoTemplate.ModelPath, wmoMatch.ModelPath);
        Assert.True(wmoMatch.UsedYawSweepFallback);
        Assert.True(wmoMatch.Scale > 0f);
        Assert.Equal(1.1f, wmoMatch.Scale, 4);
        Assert.True(wmoMatch.ChamferDistanceYards < 0.05f, $"WMO chamfer too large: {wmoMatch.ChamferDistanceYards}");

        Pm4ProvenancePlacementMatch m2Match = Assert.Single(matches, m => m.AssetKind == "M2");
        Assert.Equal(m2Template.ModelPath, m2Match.ModelPath);
        Assert.True(m2Match.UsedYawSweepFallback);
        Assert.True(m2Match.Scale > 0f);
        Assert.Equal(1.4f, m2Match.Scale, 4);
        Assert.True(m2Match.ChamferDistanceYards < 0.05f, $"M2 chamfer too large: {m2Match.ChamferDistanceYards}");
    }

    [Fact]
    public void MatchAgainstTargetTile_MirroredAsymmetricWmo_PicksMinimumChamferRigidYawWithoutNegativeScale()
    {
        const int tileX = 0;
        const int tileY = 0;
        const int yawSteps = 24;
        Pm4D4Transform alignment = Pm4D4Transform.FlipRot0;

        Pm4ProvenanceTemplate asymmetric = CreateTemplate(
            assetKind: "WMO",
            modelPath: @"World\Wmo\Test\asym_wing.wmo",
            uniqueId: 303u,
            tileX: tileX,
            tileY: tileY,
            sourcePos: TileUnitToWorld(tileX, tileY, 0.40f, 0.40f, z: 15f),
            sourceRotDeg: Vector3.Zero,
            scale: 1.0f,
            placementZ: 15f,
            localOffsets:
            [
                new(0f, 0f, 0f),
                new(20f, 0f, 0f),
                new(20f, 4f, 0f),
                new(4f, 4f, 0f),
                new(4f, 12f, 0f),
                new(0f, 12f, 0f),
            ],
            surfaceClass: WmoSurfaceClass);

        Vector3[] targetPoints = asymmetric.SurfacePoints
            .Select(p => TransformWorldPointByD4(alignment, p, tileX, tileY, tileX, tileY))
            .ToArray();
        byte[] targetClasses = Enumerable.Repeat(WmoSurfaceClass, targetPoints.Length).ToArray();
        float[] targetZs = Enumerable.Repeat(15f, targetPoints.Length).ToArray();

        IReadOnlyList<Pm4ProvenancePlacementMatch> matches = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [asymmetric],
            targetPoints,
            targetClasses,
            targetZs,
            tileX,
            tileY,
            alignment,
            options: new Pm4ProvenanceMatchOptions(MaxChamferDistanceYards: 12f, MinScore: 0.1f, YawSweepSteps: yawSteps));

        Pm4ProvenancePlacementMatch best = Assert.Single(matches);
        Assert.True(best.UsedYawSweepFallback);
        Assert.True(best.Scale > 0f);

        Vector3 srcCentroid = ComputeCentroid(asymmetric.SurfacePoints);
        Vector3 tgtCentroid = TransformWorldPointByD4(alignment, srcCentroid, tileX, tileY, tileX, tileY);
        float minSweepChamfer = float.PositiveInfinity;
        for (int step = 0; step < yawSteps; step++)
        {
            float yawRad = step * (360f / yawSteps) * Pm4TitiPlacementMath.DegreesToRadians;
            float cos = MathF.Cos(yawRad);
            float sin = MathF.Sin(yawRad);
            Vector3[] rotated = asymmetric.SurfacePoints.Select(p =>
            {
                Vector3 d = p - srcCentroid;
                return new Vector3(
                    tgtCentroid.X + (cos * d.X) - (sin * d.Y),
                    tgtCentroid.Y + (sin * d.X) + (cos * d.Y),
                    tgtCentroid.Z + d.Z);
            }).ToArray();

            float chamfer = ComputeSymmetricChamfer(rotated, targetPoints);
            if (chamfer < minSweepChamfer)
                minSweepChamfer = chamfer;
        }

        Assert.Equal(minSweepChamfer, best.ChamferDistanceYards, 3);
    }

    [Fact]
    public void MatchAgainstTargetTile_PlacementZBonus_ScoresMatchingHigherThanMismatched()
    {
        const int tileX = 0;
        const int tileY = 0;
        const float placementZ = 18.0f;

        Pm4ProvenanceTemplate wmo = CreateTemplate(
            assetKind: "WMO",
            modelPath: @"World\Wmo\Test\z_bonus.wmo",
            uniqueId: 404u,
            tileX: tileX,
            tileY: tileY,
            sourcePos: TileUnitToWorld(tileX, tileY, 0.50f, 0.50f, z: placementZ),
            sourceRotDeg: Vector3.Zero,
            scale: 1.0f,
            placementZ: placementZ,
            localOffsets:
            [
                new(0f, 0f, 0f),
                new(12f, 0f, 0f),
                new(12f, 12f, 0f),
                new(0f, 12f, 0f),
            ],
            surfaceClass: WmoSurfaceClass);

        // Shift target by 2 yd so chamferScore < 1.0 and the PlacementZ bonus is not clipped by clamping to 1.0.
        Vector3[] targetPoints = wmo.SurfacePoints.Select(p => p + new Vector3(2.0f, 0f, 0f)).ToArray();
        byte[] targetClasses = Enumerable.Repeat(WmoSurfaceClass, targetPoints.Length).ToArray();
        float[] matchingZs = Enumerable.Repeat(placementZ, targetPoints.Length).ToArray();
        float[] mismatchedZs = Enumerable.Repeat(placementZ + 10.0f, targetPoints.Length).ToArray();

        Pm4ProvenanceMatchOptions options = new(
            MaxChamferDistanceYards: 12.0f,
            PlacementZToleranceYards: 1.5f,
            PlacementZBonus: 0.15f);

        Pm4ProvenancePlacementMatch matching = Assert.Single(Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [wmo], targetPoints, targetClasses, matchingZs, tileX, tileY, Pm4D4Transform.Rot0, options: options));
        Pm4ProvenancePlacementMatch mismatched = Assert.Single(Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [wmo], targetPoints, targetClasses, mismatchedZs, tileX, tileY, Pm4D4Transform.Rot0, options: options));

        Assert.Equal(0.15f, matching.PlacementZBonusApplied, 4);
        Assert.Equal(0f, mismatched.PlacementZBonusApplied, 4);
        Assert.True(matching.Score > mismatched.Score, $"Expected {matching.Score} > {mismatched.Score}.");
        Assert.Equal(0.15f, matching.Score - mismatched.Score, 4);
    }

    [Fact]
    public void MatchAgainstTargetTile_MprrCoverIoU_IncreasesScoreForMatchingMaskOverDisjointMask()
    {
        const int tileX = 0;
        const int tileY = 0;
        const int size = 4;

        float[] donorMask = new float[size * size];
        donorMask[0] = 1f;
        donorMask[1] = 1f;

        float[] disjointCover = new float[size * size];
        disjointCover[14] = 1f;
        disjointCover[15] = 1f;

        Pm4ProvenanceTemplate wmo = CreateTemplate(
            assetKind: "WMO",
            modelPath: @"World\Wmo\Test\mprr_cover.wmo",
            uniqueId: 505u,
            tileX: tileX,
            tileY: tileY,
            sourcePos: TileUnitToWorld(tileX, tileY, 0.25f, 0.125f, z: 10f),
            sourceRotDeg: Vector3.Zero,
            scale: 1.0f,
            placementZ: 0f,
            localOffsets:
            [
                new(0f, 0f, 0f),
                new(8f, 0f, 0f),
                new(0f, 8f, 0f),
            ],
            surfaceClass: WmoSurfaceClass,
            mprrCoverMask: donorMask);

        Vector3[] targetPoints = wmo.SurfacePoints;
        byte[] targetClasses = Enumerable.Repeat(WmoSurfaceClass, targetPoints.Length).ToArray();
        float[] targetZs = new float[targetPoints.Length];

        Pm4MprrTileFeatures matchingFeatures = CreateFeaturesWithCover("tgt", tileX, tileY, size, donorMask);
        Pm4MprrTileFeatures disjointFeatures = CreateFeaturesWithCover("tgt", tileX, tileY, size, disjointCover);
        Pm4ProvenanceMatchOptions options = new(MprrIoUWeight: 0.25f, MinScore: 0.1f);

        Pm4ProvenancePlacementMatch matching = Assert.Single(Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [wmo], targetPoints, targetClasses, targetZs, tileX, tileY, Pm4D4Transform.Rot0, matchingFeatures, options));
        Pm4ProvenancePlacementMatch disjoint = Assert.Single(Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [wmo], targetPoints, targetClasses, targetZs, tileX, tileY, Pm4D4Transform.Rot0, disjointFeatures, options));

        Assert.Equal(1.0f, matching.MprrIoU, 4);
        Assert.Equal(0.0f, disjoint.MprrIoU, 4);
        Assert.True(matching.Score > disjoint.Score, $"Expected {matching.Score} > {disjoint.Score}.");
        Assert.Equal(0.25f, matching.Score - disjoint.Score, 4);
    }

    [Fact]
    public void MatchAgainstTargetTile_Deduplication_CollapsesWithin4YardsAndKeepsBeyond4Yards()
    {
        const int tileX = 0;
        const int tileY = 0;
        const string sharedPath = @"World\Wmo\Test\dup_tower.wmo";
        Vector3[] localOffsets =
        [
            new(0f, 0f, 0f),
            new(10f, 0f, 0f),
            new(0f, 10f, 0f),
        ];

        Vector3 basePos = TileUnitToWorld(tileX, tileY, 0.30f, 0.30f, z: 10f);
        Vector3 nearPos = basePos + new Vector3(2.0f, 0f, 0f);
        Vector3 farPos = basePos + new Vector3(8.0f, 0f, 0f);

        Pm4ProvenanceTemplate exactTemplate = CreateTemplate(
            "WMO", sharedPath, 1u, tileX, tileY, basePos, Vector3.Zero, 1.0f, 10f, localOffsets, WmoSurfaceClass);
        Pm4ProvenanceTemplate nearTemplate = CreateTemplate(
            "WMO", sharedPath, 2u, tileX, tileY, nearPos, Vector3.Zero, 1.0f, 10f, localOffsets, WmoSurfaceClass);
        Pm4ProvenanceTemplate farTemplate = CreateTemplate(
            "WMO", sharedPath, 3u, tileX, tileY, farPos, Vector3.Zero, 1.0f, 10f, localOffsets, WmoSurfaceClass);

        // Provide exact target geometry at basePos only for the near pair check.
        Vector3[] singleTarget = exactTemplate.SurfacePoints;
        byte[] singleClasses = Enumerable.Repeat(WmoSurfaceClass, singleTarget.Length).ToArray();
        float[] singleZs = Enumerable.Repeat(10f, singleTarget.Length).ToArray();

        IReadOnlyList<Pm4ProvenancePlacementMatch> deduped = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [nearTemplate, exactTemplate],
            singleTarget,
            singleClasses,
            singleZs,
            tileX,
            tileY,
            Pm4D4Transform.Rot0,
            options: new Pm4ProvenanceMatchOptions(DedupRadiusYards: 4.0f));

        Pm4ProvenancePlacementMatch kept = Assert.Single(deduped);
        Assert.True(Vector3.Distance(basePos, kept.MatchedPosition) < 0.05f,
            $"Expected highest-scoring template at {basePos}, got {kept.MatchedPosition}.");

        // Now provide exact target geometry at both basePos and farPos (8 yd apart > 4 yd).
        Vector3[] twoTargets = [.. exactTemplate.SurfacePoints, .. farTemplate.SurfacePoints];
        byte[] twoClasses = Enumerable.Repeat(WmoSurfaceClass, twoTargets.Length).ToArray();
        float[] twoZs = Enumerable.Repeat(10f, twoTargets.Length).ToArray();

        IReadOnlyList<Pm4ProvenancePlacementMatch> separated = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [exactTemplate, farTemplate],
            twoTargets,
            twoClasses,
            twoZs,
            tileX,
            tileY,
            Pm4D4Transform.Rot0,
            options: new Pm4ProvenanceMatchOptions(DedupRadiusYards: 4.0f));

        Assert.Equal(2, separated.Count);
        Assert.Contains(separated, m => Vector3.Distance(basePos, m.MatchedPosition) < 0.05f);
        Assert.Contains(separated, m => Vector3.Distance(farPos, m.MatchedPosition) < 0.05f);
    }

    [Fact]
    public void MatchAgainstTargetTile_FilteringAndThresholds_RespectIncludeFlagsMaxChamferAndMinScore()
    {
        const int tileX = 0;
        const int tileY = 0;

        Pm4ProvenanceTemplate wmo = CreateTemplate(
            "WMO", @"World\Wmo\Test\filter.wmo", 10u, tileX, tileY,
            TileUnitToWorld(tileX, tileY, 0.25f, 0.25f, z: 10f), Vector3.Zero, 1.0f, 10f,
            [new(0f, 0f, 0f), new(10f, 0f, 0f), new(0f, 10f, 0f)], WmoSurfaceClass);
        Pm4ProvenanceTemplate m2 = CreateTemplate(
            "M2", @"World\Doodad\Test\filter.m2", 20u, tileX, tileY,
            TileUnitToWorld(tileX, tileY, 0.65f, 0.65f, z: 10f), Vector3.Zero, 1.0f, 0f,
            [new(0f, 0f, 0f), new(8f, 0f, 0f), new(0f, 8f, 0f)], M2SurfaceClass);

        Vector3[] exactPoints = [.. wmo.SurfacePoints, .. m2.SurfacePoints];
        byte[] classes =
        [
            .. Enumerable.Repeat(WmoSurfaceClass, wmo.SurfacePoints.Length),
            .. Enumerable.Repeat(M2SurfaceClass, m2.SurfacePoints.Length),
        ];
        float[] zs =
        [
            .. Enumerable.Repeat(10f, wmo.SurfacePoints.Length),
            .. Enumerable.Repeat(0f, m2.SurfacePoints.Length),
        ];

        IReadOnlyList<Pm4ProvenancePlacementMatch> m2Only = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [wmo, m2], exactPoints, classes, zs, tileX, tileY, Pm4D4Transform.Rot0,
            options: new Pm4ProvenanceMatchOptions(IncludeWmos: false, IncludeM2s: true));
        Assert.Equal("M2", Assert.Single(m2Only).AssetKind);

        IReadOnlyList<Pm4ProvenancePlacementMatch> wmoOnly = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [wmo, m2], exactPoints, classes, zs, tileX, tileY, Pm4D4Transform.Rot0,
            options: new Pm4ProvenanceMatchOptions(IncludeWmos: true, IncludeM2s: false));
        Assert.Equal("WMO", Assert.Single(wmoOnly).AssetKind);

        IReadOnlyList<Pm4ProvenancePlacementMatch> none = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [wmo, m2], exactPoints, classes, zs, tileX, tileY, Pm4D4Transform.Rot0,
            options: new Pm4ProvenanceMatchOptions(IncludeWmos: false, IncludeM2s: false));
        Assert.Empty(none);

        // Shift target geometry by 5 yd to exercise MaxChamferDistanceYards and MinScore rejections.
        Vector3[] shiftedPoints = exactPoints.Select(p => p + new Vector3(5.0f, 0f, 0f)).ToArray();

        IReadOnlyList<Pm4ProvenancePlacementMatch> rejectedChamfer = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [wmo, m2], shiftedPoints, classes, zs, tileX, tileY, Pm4D4Transform.Rot0,
            options: new Pm4ProvenanceMatchOptions(MaxChamferDistanceYards: 3.0f));
        Assert.Empty(rejectedChamfer);

        IReadOnlyList<Pm4ProvenancePlacementMatch> rejectedScore = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [wmo, m2], shiftedPoints, classes, zs, tileX, tileY, Pm4D4Transform.Rot0,
            options: new Pm4ProvenanceMatchOptions(MaxChamferDistanceYards: 12.0f, MinScore: 0.99f));
        Assert.Empty(rejectedScore);

        IReadOnlyList<Pm4ProvenancePlacementMatch> acceptedLoose = Pm4ProvenanceObjectMatcher.MatchAgainstTargetTile(
            [wmo, m2], shiftedPoints, classes, zs, tileX, tileY, Pm4D4Transform.Rot0,
            options: new Pm4ProvenanceMatchOptions(MaxChamferDistanceYards: 12.0f, MinScore: 0.2f));
        Assert.Equal(2, acceptedLoose.Count);
    }

    private static Pm4ProvenanceTemplate CreateTemplate(
        string assetKind,
        string modelPath,
        uint uniqueId,
        int tileX,
        int tileY,
        Vector3 sourcePos,
        Vector3 sourceRotDeg,
        float scale,
        float placementZ,
        Vector3[] localOffsets,
        byte surfaceClass,
        float[]? mprrCoverMask = null)
    {
        Vector3[] pts = localOffsets.Select(o => sourcePos + o).ToArray();
        Vector3 min = pts[0];
        Vector3 max = pts[0];
        for (int i = 1; i < pts.Length; i++)
        {
            min = Vector3.Min(min, pts[i]);
            max = Vector3.Max(max, pts[i]);
        }

        return new Pm4ProvenanceTemplate(
            assetKind,
            modelPath,
            uniqueId,
            tileX,
            tileY,
            sourcePos,
            sourceRotDeg,
            scale,
            min,
            max,
            assetKind == "WMO" ? placementZ : 0f,
            pts,
            Enumerable.Repeat(surfaceClass, pts.Length).ToArray(),
            mprrCoverMask);
    }

    private static Vector3 TileUnitToWorld(int tileX, int tileY, float u, float v, float z)
        => new(
            Pm4CoordinateService.MapOrigin - ((tileY + v) * Pm4CoordinateService.TileSize),
            Pm4CoordinateService.MapOrigin - ((tileX + u) * Pm4CoordinateService.TileSize),
            z);

    private static Vector3 TransformWorldPointByD4(
        Pm4D4Transform transform,
        Vector3 worldPoint,
        int sourceTileX,
        int sourceTileY,
        int targetTileX,
        int targetTileY)
    {
        float invTile = 1f / Pm4CoordinateService.TileSize;
        float u = ((Pm4CoordinateService.MapOrigin - worldPoint.Y) * invTile) - sourceTileX;
        float v = ((Pm4CoordinateService.MapOrigin - worldPoint.X) * invTile) - sourceTileY;
        (float uT, float vT) = transform switch
        {
            Pm4D4Transform.Rot0 => (u, v),
            Pm4D4Transform.Rot90 => (1f - v, u),
            Pm4D4Transform.Rot180 => (1f - u, 1f - v),
            Pm4D4Transform.Rot270 => (v, 1f - u),
            Pm4D4Transform.FlipRot0 => (1f - u, v),
            Pm4D4Transform.FlipRot90 => (1f - v, 1f - u),
            Pm4D4Transform.FlipRot180 => (u, 1f - v),
            Pm4D4Transform.FlipRot270 => (v, u),
            _ => throw new ArgumentOutOfRangeException(nameof(transform), transform, "Unknown D4 transform."),
        };

        return TileUnitToWorld(targetTileX, targetTileY, uT, vT, worldPoint.Z);
    }

    private static float NormalizeYaw(float yaw) => ((yaw % 360f) + 360f) % 360f;

    private static Vector3 ComputeCentroid(Vector3[] points)
    {
        double sx = 0d, sy = 0d, sz = 0d;
        for (int i = 0; i < points.Length; i++)
        {
            sx += points[i].X;
            sy += points[i].Y;
            sz += points[i].Z;
        }
        double inv = 1d / points.Length;
        return new Vector3((float)(sx * inv), (float)(sy * inv), (float)(sz * inv));
    }

    private static float ComputeSymmetricChamfer(Vector3[] a, Vector3[] b)
    {
        static float MeanNearest(Vector3[] from, Vector3[] to)
        {
            double sum = 0d;
            for (int i = 0; i < from.Length; i++)
            {
                float bestSq = float.PositiveInfinity;
                for (int j = 0; j < to.Length; j++)
                {
                    float dSq = Vector3.DistanceSquared(from[i], to[j]);
                    if (dSq < bestSq) bestSq = dSq;
                }
                sum += MathF.Sqrt(bestSq);
            }
            return (float)(sum / from.Length);
        }

        return 0.5f * (MeanNearest(a, b) + MeanNearest(b, a));
    }

    private static void AssertBoundsContainPoints(Vector3 min, Vector3 max, Vector3[] points)
    {
        const float eps = 1e-2f;
        foreach (Vector3 p in points)
        {
            Assert.True(p.X >= min.X - eps && p.X <= max.X + eps, $"Point {p} outside X bounds [{min.X}, {max.X}].");
            Assert.True(p.Y >= min.Y - eps && p.Y <= max.Y + eps, $"Point {p} outside Y bounds [{min.Y}, {max.Y}].");
            Assert.True(p.Z >= min.Z - eps && p.Z <= max.Z + eps, $"Point {p} outside Z bounds [{min.Z}, {max.Z}].");
        }
    }

    private static Pm4TerrainTileInput CreateUniformTerrain(int tileFileX, int tileFileY, float height)
    {
        const int outer = Pm4TerrainTileInput.OuterVertsPerTileSide;
        const int cells = Pm4TerrainTileInput.CellsPerTileSide;

        float[,] corners = new float[outer, outer];
        float[,] inner = new float[cells, cells];
        for (int y = 0; y < outer; y++)
            for (int x = 0; x < outer; x++)
                corners[y, x] = height;
        for (int y = 0; y < cells; y++)
            for (int x = 0; x < cells; x++)
                inner[y, x] = height;

        return new Pm4TerrainTileInput(
            TileFileX: tileFileX,
            TileFileY: tileFileY,
            CornerHeights: corners,
            InnerHeights: inner,
            ChunkFlags: new byte[256],
            ChunkHoles: new ushort[256],
            LiquidHeights: new float[outer, outer],
            LiquidWet: new bool[cells, cells]);
    }

    private static Pm4WmoPlacementInput CreateWmoFloor(
        string modelPath,
        uint uniqueId,
        Vector3 storedOrigin,
        float scale)
    {
        Pm4WmoGroupInput floorGroup = new(
            GroupIndex: 0,
            Flags: 0,
            BoundsMin: new Vector3(0f, 0f, -1f),
            BoundsMax: new Vector3(20f, 20f, 2f),
            Vertices:
            [
                new Vector3(0f, 0f, 0f),
                new Vector3(20f, 0f, 0f),
                new Vector3(20f, 20f, 0f),
                new Vector3(0f, 20f, 0f),
            ],
            Indices: [0, 1, 2, 0, 2, 3],
            FaceFlags: [MopyFlagCollision, MopyFlagCollision],
            FaceMaterials: [0, 0],
            Liquid: null);

        return new Pm4WmoPlacementInput(
            ModelPath: modelPath,
            UniqueId: uniqueId,
            Position: Pm4CoordinateService.Pm4LocalToAdtPlacement(storedOrigin),
            RotationDegrees: Vector3.Zero,
            Scale: scale,
            BoundsMin: floorGroup.BoundsMin,
            BoundsMax: floorGroup.BoundsMax,
            Groups: [floorGroup]);
    }

    private static Pm4M2PlacementInput CreateM2Doodad(
        string modelPath,
        uint uniqueId,
        Vector3 storedOrigin,
        ushort rawScale1024)
        => new(
            ModelPath: modelPath,
            UniqueId: uniqueId,
            Position: Pm4CoordinateService.Pm4LocalToAdtPlacement(storedOrigin),
            RotationDegrees: Vector3.Zero,
            RawScale1024: rawScale1024,
            HeaderBoundsMin: Vector3.Zero,
            HeaderBoundsMax: new Vector3(10f, 10f, 5f),
            CollisionVertices:
            [
                new Vector3(0f, 0f, 0f),
                new Vector3(10f, 0f, 0f),
                new Vector3(0f, 10f, 0f),
            ],
            CollisionIndices: [0, 1, 2]);

    private static Pm4MprrTileFeatures CreateUniformCoverFeatures(string mapName, int tileX, int tileY, int size, float coverValue)
    {
        float[] cover = new float[size * size];
        Array.Fill(cover, coverValue);
        return CreateFeaturesWithCover(mapName, tileX, tileY, size, cover);
    }

    private static Pm4MprrTileFeatures CreateFeaturesWithCover(string mapName, int tileX, int tileY, int size, float[] cover)
    {
        int n = size * size;
        return new Pm4MprrTileFeatures(mapName, tileX, tileY, size, new float[n], new float[n], cover, new float[n], ActiveFraction: 1f);
    }
}
