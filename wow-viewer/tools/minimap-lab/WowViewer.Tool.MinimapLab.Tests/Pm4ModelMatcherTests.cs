using System.Numerics;
using System.Text.Json;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class Pm4ModelMatcherTests
{
    [Fact]
    public void ExtractWmoGeometrySignature_FiltersVerticalWallsAndUsesOriginRelativeZ()
    {
        // Build a walkable floor + pitched roof structure whose local origin is at Z=0,
        // with walkable surfaces spanning Z in [2.0, 9.0].
        List<Vector3> walkableVerts = [];
        List<(int A, int B, int C)> walkableTris = [];
        AddWalkableFloor(walkableVerts, walkableTris, -6f, -4f, 6f, 4f, z: 2f);
        AddWalkableFloor(walkableVerts, walkableTris, -6f, -4f, 6f, 4f, z: 6f);
        AddSlopedRamp(walkableVerts, walkableTris, x0: -4f, x1: 4f, y0: -2f, y1: 2f, z0: 6f, z1: 9f);

        WmoGeometrySignature walkableOnly = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", "walkable_only.wmo", walkableVerts, walkableTris)!;
        Assert.NotNull(walkableOnly);
        Assert.True(walkableOnly.HasOriginRelativeZ);
        Assert.InRange(walkableOnly.BoundsMinZ, 1.99f, 2.01f);
        Assert.InRange(walkableOnly.BoundsMaxZ, 8.99f, 9.01f);

        // Verify SampledPoints3D Z values are in true WMO local-origin coordinates [2, 9], not minZ-shifted [0, 7].
        float minSampleZ = float.PositiveInfinity;
        float maxSampleZ = float.NegativeInfinity;
        for (int i = 0; i < Pm4ModelLibraryIndex.SamplePointCount; i++)
        {
            float sz = walkableOnly.SampledPoints3D[(i * 3) + 2];
            if (sz < minSampleZ) minSampleZ = sz;
            if (sz > maxSampleZ) maxSampleZ = sz;
        }
        Assert.InRange(minSampleZ, 1.99f, 2.05f);
        Assert.InRange(maxSampleZ, 8.5f, 9.01f);

        // Now add massive vertical walls (nz == 0) reaching Z=35, downward ceilings (nz == -1) at Z=-5,
        // and a steep 70-deg wall (nz ~ 0.34 < cos(53 deg) = 0.601815).
        List<Vector3> withWallsVerts = [.. walkableVerts];
        List<(int A, int B, int C)> withWallsTris = [.. walkableTris];
        AddVerticalWallQuad(withWallsVerts, withWallsTris, new Vector3(-6f, -4f, -5f), new Vector3(6f, -4f, -5f), height: 40f);
        AddVerticalWallQuad(withWallsVerts, withWallsTris, new Vector3(6f, -4f, -5f), new Vector3(6f, 4f, -5f), height: 40f);
        AddDownwardCeiling(withWallsVerts, withWallsTris, -6f, -4f, 6f, 4f, z: -5f);
        AddSlopedRamp(withWallsVerts, withWallsTris, x0: 6f, x1: 9.64f, y0: -4f, y1: 4f, z0: 2f, z1: 12f); // slope ~70 deg, nz ~ 0.34

        WmoGeometrySignature withWalls = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", "with_walls.wmo", withWallsVerts, withWallsTris)!;
        Assert.NotNull(withWalls);

        // Vertical walls, ceilings, and steep faces must be completely filtered out -> identical signature!
        Assert.Equal(walkableOnly.BoundsMinZ, withWalls.BoundsMinZ, 4);
        Assert.Equal(walkableOnly.BoundsMaxZ, withWalls.BoundsMaxZ, 4);
        Assert.Equal(walkableOnly.TotalArea, withWalls.TotalArea, 3);
        for (int b = 0; b < Pm4ModelLibraryIndex.HistogramBins; b++)
            Assert.Equal(walkableOnly.NormalPitchHist8[b], withWalls.NormalPitchHist8[b], 4);
        for (int i = 0; i < Pm4ModelLibraryIndex.SampleFloatCount; i++)
            Assert.Equal(walkableOnly.SampledPoints3D[i], withWalls.SampledPoints3D[i], 4);

        // Wall-only mesh with zero walkable faces must still gracefully fall back rather than returning null.
        List<Vector3> wallOnlyVerts = [];
        List<(int A, int B, int C)> wallOnlyTris = [];
        AddVerticalWallQuad(wallOnlyVerts, wallOnlyTris, new Vector3(-4f, 0f, 0f), new Vector3(4f, 0f, 0f), height: 8f);
        WmoGeometrySignature? wallFallback = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", "wall_only.wmo", wallOnlyVerts, wallOnlyTris);
        Assert.NotNull(wallFallback);
        Assert.InRange(wallFallback!.BoundsMaxZ, 7.99f, 8.01f);
    }

    [Fact]
    public void MatchInMemory_ExactModfZ_WalkablePm4HullAgainstWmosWithWalls_RecoversBitExactPositionZ()
    {
        // Build 3 geometrically distinct synthetic 3D WMOs containing BOTH walkable floors/roofs AND vertical walls.
        (List<Vector3> houseVerts, List<(int A, int B, int C)> houseTris) = BuildPitchedRoofHouse();
        (List<Vector3> towerVerts, List<(int A, int B, int C)> towerTris) = BuildOctagonalTower();
        (List<Vector3> fortVerts, List<(int A, int B, int C)> fortTris) = BuildLShapedFortress();

        WmoGeometrySignature houseSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", @"World\wmo\azeroth\buildings\human_house\house.wmo", houseVerts, houseTris)!;
        WmoGeometrySignature towerSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", @"World\wmo\azeroth\buildings\guard_tower\tower.wmo", towerVerts, towerTris)!;
        WmoGeometrySignature fortSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", @"World\wmo\azeroth\buildings\fortress\rampart_l.wmo", fortVerts, fortTris)!;

        Assert.NotNull(houseSig);
        Assert.NotNull(towerSig);
        Assert.NotNull(fortSig);

        // Simulate real PM4 MSUR: strip all vertical/downward faces from the fortress BEFORE placing it at (500, -300, 85)
        // with 135 deg yaw + realistic +-0.25 yd noise, and reverse triangle ordering.
        List<(int A, int B, int C)> walkableFortTris = FilterWalkableUpwardTriangles(fortVerts, fortTris);
        Assert.True(walkableFortTris.Count < fortTris.Count, "Expected test fortress to contain vertical walls that PM4 omits.");

        const float expectedYawDeg = 135f;
        const float expectedModfZ = 85.0f;
        Vector3 expectedOrigin = new(500f, -300f, expectedModfZ);
        List<Vector3> transformedVerts = TransformWithNoise(fortVerts, expectedYawDeg, expectedOrigin, noiseAmpYd: 0.25f, seed: 42);
        List<(int A, int B, int C)> reversedWalkableTris = walkableFortTris.AsEnumerable().Reverse().ToList();

        WmoGeometrySignature pm4HullSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            string.Empty,
            "pm4",
            "pm4_32_32_ck42AA01",
            transformedVerts,
            reversedWalkableTris,
            assetKind: "PM4",
            useOriginRelativeZ: true,
            zOrigin: expectedModfZ)!;
        Assert.NotNull(pm4HullSig);

        Pm4HullMatchResult result = Pm4ModelMatcherCommand.MatchInMemory(
            pm4HullSig,
            [houseSig, towerSig, fortSig],
            tileX: 32,
            tileY: 32,
            ck24: (BitConverter.SingleToUInt32Bits(expectedModfZ) >> 8) & 0x00FF_FFFFu,
            minScore: 0.58f,
            topK: 5,
            hasExactModfZ: true,
            exactModfZ: expectedModfZ);

        Assert.NotNull(result.Best);
        Assert.Equal(fortSig.ModelPath, result.Best!.Asset.ModelPath);
        Assert.True(result.Best.Score > 0.80f, $"Expected score > 0.80, got {result.Best.Score:F4}");

        float yawErr = Pm4ModelMatcherCommand.AngularDifferenceDegrees(result.Best.SolvedYawDegrees, expectedYawDeg);
        Assert.True(yawErr < 5.0f, $"Expected yaw within 5 deg of {expectedYawDeg}, got {result.Best.SolvedYawDegrees:F2} (err={yawErr:F2})");

        // MSUR+0x1C anchors PositionZ bit-exact to MODF.PositionZ despite vertex noise!
        Assert.InRange(MathF.Abs(result.Best.SolvedPosition.Z - expectedModfZ), 0f, 1e-4f);

        float posErr = Vector3.Distance(result.Best.SolvedPosition, expectedOrigin);
        Assert.True(
            posErr < 1.5f,
            $"Expected placement origin within 1.5 yd of {expectedOrigin}, got {result.Best.SolvedPosition} (err={posErr:F3} yd)");
    }

    [Fact]
    public void MatchInMemory_ExactModfZ_DistinguishesIdenticalFootprintsAtDifferentOriginZOffsets()
    {
        // Build 3 buildings with IDENTICAL XY footprints, walls, and relative Z spans (spanZ = 10 yd),
        // differing ONLY in where their floors sit relative to their WMO local origin (z = 0):
        //   - origin0:   floors at local Z = 0 and 10
        //   - origin2p5: floors at local Z = +2.5 and +12.5 (subtle shift: passes Stage 1 zTol=4.0, separated by Stage 2!)
        //   - origin8:   floors at local Z = +8.0 and +18.0 (large shift: pruned immediately by Stage 1!)
        (List<Vector3> v0, List<(int A, int B, int C)> t0) = BuildTwoStoryHallWithOriginOffset(zOffset: 0f);
        (List<Vector3> v2p5, List<(int A, int B, int C)> t2p5) = BuildTwoStoryHallWithOriginOffset(zOffset: 2.5f);
        (List<Vector3> v8, List<(int A, int B, int C)> t8) = BuildTwoStoryHallWithOriginOffset(zOffset: 8.0f);

        WmoGeometrySignature sig0 = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", @"World\wmo\hall_origin_0.wmo", v0, t0)!;
        WmoGeometrySignature sig2p5 = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", @"World\wmo\hall_origin_2p5.wmo", v2p5, t2p5)!;
        WmoGeometrySignature sig8 = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", @"World\wmo\hall_origin_8.wmo", v8, t8)!;

        // Place the zOffset=+2.5 building at MODF.PositionZ = 85.0f with yaw = 60 deg.
        const float expectedModfZ = 85.0f;
        const float expectedYaw = 60f;
        Vector3 expectedOrigin = new(120f, -240f, expectedModfZ);
        List<Vector3> placed2p5 = TransformWithNoise(v2p5, expectedYaw, expectedOrigin, noiseAmpYd: 0.05f, seed: 7);
        List<(int A, int B, int C)> walkable2p5 = FilterWalkableUpwardTriangles(v2p5, t2p5);

        WmoGeometrySignature hull2p5 = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            string.Empty, "pm4", "pm4_hull_2p5", placed2p5, walkable2p5,
            assetKind: "PM4", useOriginRelativeZ: true, zOrigin: expectedModfZ)!;

        Pm4HullMatchResult result2p5 = Pm4ModelMatcherCommand.MatchInMemory(
            hull2p5,
            [sig0, sig2p5, sig8],
            hasExactModfZ: true,
            exactModfZ: expectedModfZ);

        Assert.NotNull(result2p5.Best);
        Assert.Equal(sig2p5.ModelPath, result2p5.Best!.Asset.ModelPath);
        Assert.InRange(MathF.Abs(result2p5.Best.SolvedPosition.Z - expectedModfZ), 0f, 1e-4f);
        // sig8 (offset difference 5.5 yd > zTol 4.0 yd) must have been pruned in Stage 1!
        Assert.DoesNotContain(result2p5.TopCandidates, c => c.Asset.ModelPath == sig8.ModelPath);

        // Now place the zOffset=+8.0 building at MODF.PositionZ = 85.0f and verify it beats both sig0 and sig2p5.
        List<Vector3> placed8 = TransformWithNoise(v8, expectedYaw, expectedOrigin, noiseAmpYd: 0.05f, seed: 13);
        List<(int A, int B, int C)> walkable8 = FilterWalkableUpwardTriangles(v8, t8);
        WmoGeometrySignature hull8 = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            string.Empty, "pm4", "pm4_hull_8", placed8, walkable8,
            assetKind: "PM4", useOriginRelativeZ: true, zOrigin: expectedModfZ)!;

        Pm4HullMatchResult result8 = Pm4ModelMatcherCommand.MatchInMemory(
            hull8,
            [sig0, sig2p5, sig8],
            hasExactModfZ: true,
            exactModfZ: expectedModfZ);

        Assert.NotNull(result8.Best);
        Assert.Equal(sig8.ModelPath, result8.Best!.Asset.ModelPath);
        Assert.InRange(MathF.Abs(result8.Best.SolvedPosition.Z - expectedModfZ), 0f, 1e-4f);
        Assert.DoesNotContain(result8.TopCandidates, c => c.Asset.ModelPath == sig0.ModelPath);
    }

    [Fact]
    public void MatchInMemory_MinZFallback_RotatedNoisyPitchedHouse_RecoversIdentityYawAndOrigin()
    {
        (List<Vector3> houseVerts, List<(int A, int B, int C)> houseTris) = BuildPitchedRoofHouse();
        (List<Vector3> towerVerts, List<(int A, int B, int C)> towerTris) = BuildOctagonalTower();
        (List<Vector3> fortVerts, List<(int A, int B, int C)> fortTris) = BuildLShapedFortress();

        WmoGeometrySignature houseSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", @"World\wmo\azeroth\buildings\human_house\house.wmo", houseVerts, houseTris)!;
        WmoGeometrySignature towerSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", @"World\wmo\azeroth\buildings\guard_tower\tower.wmo", towerVerts, towerTris)!;
        WmoGeometrySignature fortSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", @"World\wmo\azeroth\buildings\fortress\rampart_l.wmo", fortVerts, fortTris)!;

        const float expectedYawDeg = 135f;
        Vector3 expectedOrigin = new(500f, -300f, 85f);
        List<Vector3> transformedVerts = TransformWithNoise(houseVerts, expectedYawDeg, expectedOrigin, noiseAmpYd: 0.25f, seed: 99);
        List<(int A, int B, int C)> walkableHouseTris = FilterWalkableUpwardTriangles(houseVerts, houseTris);

        // Explicitly exercise minZ-aligned fallback (HasExactModfZ = false, useOriginRelativeZ = false).
        WmoGeometrySignature pm4HullSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            string.Empty,
            "pm4",
            "pm4_12_18_fallback",
            transformedVerts,
            walkableHouseTris,
            assetKind: "PM4",
            useOriginRelativeZ: false)!;
        Assert.False(pm4HullSig.HasOriginRelativeZ);

        Pm4HullMatchResult result = Pm4ModelMatcherCommand.MatchInMemory(
            pm4HullSig,
            [houseSig, towerSig, fortSig],
            tileX: 12,
            tileY: 18,
            ck24: 0u,
            hasExactModfZ: false);

        Assert.NotNull(result.Best);
        Assert.Equal(houseSig.ModelPath, result.Best!.Asset.ModelPath);
        Assert.True(result.Best.Score > 0.80f, $"Expected score > 0.80, got {result.Best.Score:F4}");

        float yawErr = Pm4ModelMatcherCommand.AngularDifferenceDegrees(result.Best.SolvedYawDegrees, expectedYawDeg);
        Assert.True(yawErr < 5.0f, $"Expected yaw within 5 deg of {expectedYawDeg}, got {result.Best.SolvedYawDegrees:F2} (err={yawErr:F2})");

        float posErr = Vector3.Distance(result.Best.SolvedPosition, expectedOrigin);
        Assert.True(posErr < 1.5f, $"Expected origin within 1.5 yd of {expectedOrigin}, got {result.Best.SolvedPosition} (err={posErr:F3} yd)");
    }

    [Fact]
    public void ExtractPm4Hulls_FiltersMsurClassBitsAndGroupsByExactBitwiseModfZ()
    {
        (List<Vector3> houseVerts, List<(int A, int B, int C)> houseTris) = BuildPitchedRoofHouse();
        (List<Vector3> fortVerts, List<(int A, int B, int C)> fortTris) = BuildLShapedFortress();

        WmoGeometrySignature houseSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", @"World\wmo\azeroth\buildings\human_house\house.wmo", houseVerts, houseTris)!;
        WmoGeometrySignature fortSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", @"World\wmo\azeroth\buildings\fortress\rampart_l.wmo", fortVerts, fortTris)!;

        // Place two WMO hulls with nearly identical MODF.PositionZ (85.0f vs 85.001f — same high 24 bits / Ck24,
        // differing only in the low mantissa bits of MSUR+0x1C!), plus an under-liquid 0x14 surface and an M2 0x03 surface.
        const float fortModfZ = 85.0f;
        const float houseModfZ = 85.001f;
        uint fortBits = BitConverter.SingleToUInt32Bits(fortModfZ);
        uint houseBits = BitConverter.SingleToUInt32Bits(houseModfZ);
        Assert.NotEqual(fortBits, houseBits);

        List<Vector3> msvt = [];
        List<uint> msvi = [];
        List<Pm4MsurEntry> msur = [];

        // 1. Ordinary WMO #1 (class 0x12 = WMO + exterior) -> L-shaped fortress at (500, -300, 85.0)
        AppendMeshToPm4(
            msvt, msvi, msur,
            TransformWithNoise(fortVerts, 90f, new Vector3(500f, -300f, fortModfZ), 0f, 1),
            FilterWalkableUpwardTriangles(fortVerts, fortTris),
            groupKey: 0x12,
            packedParams: fortBits);

        // 2. Ordinary WMO #2 (class 0x10 = WMO interior) -> Pitched house right next to it at (500, -300, 85.001)
        //    Even overlapping in XY, distinct exact 32-bit MSUR+0x1C keeps them cleanly separated!
        AppendMeshToPm4(
            msvt, msvi, msur,
            TransformWithNoise(houseVerts, 45f, new Vector3(500f, -300f, houseModfZ), 0f, 2),
            FilterWalkableUpwardTriangles(houseVerts, houseTris),
            groupKey: 0x10,
            packedParams: houseBits);

        // 3. Under-WMO-liquid surface (class 0x14 = WMO + 0x04 under-liquid, 0x1C = liquid height) -> MUST be skipped!
        AppendMeshToPm4(
            msvt, msvi, msur,
            TransformWithNoise(houseVerts, 0f, new Vector3(700f, -100f, 79.5f), 0f, 3),
            FilterWalkableUpwardTriangles(houseVerts, houseTris),
            groupKey: 0x14,
            packedParams: BitConverter.SingleToUInt32Bits(79.5f));

        // 4. M2 doodad surface (class 0x03, 0x1C = 0) -> single connected 18-tri deck; MUST be skipped by default!
        (List<Vector3> m2Verts, List<(int A, int B, int C)> m2Tris) = BuildConnectedWalkableGrid(3, 3, width: 6f, depth: 6f, z: 0f);
        AppendMeshToPm4(
            msvt, msvi, msur,
            TransformWithNoise(m2Verts, 0f, new Vector3(900f, -100f, 40.0f), 0f, 4),
            m2Tris,
            groupKey: 0x03,
            packedParams: 0u);

        Pm4ResearchDocument doc = new(
            SourcePath: "synthetic_32_32.pm4",
            Version: 12304,
            Chunks: [],
            KnownChunks: new Pm4KnownChunkSet(
                Mshd: null,
                Mslk: [],
                Mspv: [],
                Mspi: [],
                Msvt: msvt,
                Msvi: msvi,
                Msur: msur,
                Mscn: [],
                Mprl: [],
                Mprr: [],
                Mdbh: null,
                Mdbi: [],
                Mdbf: [],
                Mdos: [],
                Mdsf: []),
            Diagnostics: []);

        IReadOnlyList<Pm4HullCandidate> wmoHulls = Pm4ModelMatcherCommand.ExtractPm4Hulls(doc, tileX: 32, tileY: 32);
        Assert.Equal(2, wmoHulls.Count);
        Assert.All(wmoHulls, static h => Assert.True(h.HasExactModfZ));
        Assert.Contains(wmoHulls, h => BitConverter.SingleToUInt32Bits(h.ExactModfZ) == fortBits);
        Assert.Contains(wmoHulls, h => BitConverter.SingleToUInt32Bits(h.ExactModfZ) == houseBits);

        IReadOnlyList<Pm4HullMatchResult> matches = Pm4ModelMatcherCommand.MatchInMemory(wmoHulls, [houseSig, fortSig]);
        Assert.Equal(2, matches.Count);

        Pm4HullMatchResult fortMatch = Assert.Single(matches, m => m.Best?.Asset.ModelPath == fortSig.ModelPath);
        Assert.Equal(fortModfZ, fortMatch.Best!.SolvedPosition.Z);

        Pm4HullMatchResult houseMatch = Assert.Single(matches, m => m.Best?.Asset.ModelPath == houseSig.ModelPath);
        Assert.Equal(houseModfZ, houseMatch.Best!.SolvedPosition.Z);

        // When includeM2Hulls: true, M2 surfaces are emitted tagged "M2" with HasExactModfZ = false.
        IReadOnlyList<Pm4HullCandidate> allHulls = Pm4ModelMatcherCommand.ExtractPm4Hulls(doc, tileX: 32, tileY: 32, includeM2Hulls: true);
        Assert.Equal(3, allHulls.Count);
        Pm4HullCandidate m2Hull = Assert.Single(allHulls, static h => h.Signature.AssetKind == "M2");
        Assert.False(m2Hull.HasExactModfZ);
        Assert.Equal(0x03, m2Hull.SurfaceClass);
    }

    [Fact]
    public void ExtractWmoGeometrySignature_RespectsMopyCollisionFlagsWithFallback()
    {
        List<Vector3> verts = [];
        List<(int A, int B, int C)> tris = [];
        List<byte> flags = [];

        // Collidable floor box from Z=0..4 (top walkable face at Z=4).
        AddBox(verts, tris, new Vector3(-4f, -4f, 0f), new Vector3(4f, 4f, 4f));
        int collidableCount = tris.Count;
        for (int i = 0; i < collidableCount; i++)
            flags.Add(0x20); // Render + collidable

        // Non-collidable decorative spire reaching Z=40 (Render | NoCollide = 0x24).
        AddBox(verts, tris, new Vector3(-1f, -1f, 4f), new Vector3(1f, 1f, 40f));
        while (flags.Count < tris.Count)
            flags.Add(0x24);

        WmoGeometrySignature? filtered = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", "filtered.wmo", verts, tris, flags);
        Assert.NotNull(filtered);
        Assert.InRange(filtered!.BoundsMaxZ, 3.99f, 4.01f);

        // If ALL faces are marked non-collidable, fallback keeps all triangles.
        byte[] allNonCollidable = Enumerable.Repeat((byte)0x24, tris.Count).ToArray();
        WmoGeometrySignature? fallback = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", "fallback.wmo", verts, tris, allNonCollidable);
        Assert.NotNull(fallback);
        Assert.InRange(fallback!.BoundsMaxZ, 39.99f, 40.01f);
    }

    [Fact]
    public void JsonRoundTrip_Pm4ModelLibraryFile_And_Pm4MatchedPlacementManifest()
    {
        (List<Vector3> fortVerts, List<(int A, int B, int C)> fortTris) = BuildLShapedFortress();
        WmoGeometrySignature fortSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "client_a", "3.3.5", @"World\wmo\azeroth\buildings\fortress\rampart_l.wmo", fortVerts, fortTris)!;

        Assert.Equal(2, Pm4ModelLibraryIndex.CurrentVersion);
        Assert.True(fortSig.HasOriginRelativeZ);

        Pm4ModelLibraryFile library = new(
            Version: Pm4ModelLibraryIndex.CurrentVersion,
            BuiltUtc: "2026-12-25T00:00:00.0000000+00:00",
            ClientRoots: ["client_a"],
            Assets: [fortSig]);

        string tempDir = Path.Combine(Path.GetTempPath(), $"pm4_matcher_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string libPath = Path.Combine(tempDir, "wmo_library.json");
            Pm4ModelLibraryIndex.SaveIndex(libPath, library);
            Pm4ModelLibraryFile reloadedLib = Pm4ModelLibraryIndex.LoadIndex(libPath);

            Assert.Equal(library.Version, reloadedLib.Version);
            Assert.Equal(library.BuiltUtc, reloadedLib.BuiltUtc);
            Assert.Single(reloadedLib.Assets);
            WmoGeometrySignature loadedAsset = reloadedLib.Assets[0];
            Assert.Equal(fortSig.ModelPath, loadedAsset.ModelPath);
            Assert.Equal(fortSig.AssetKind, loadedAsset.AssetKind);
            Assert.True(loadedAsset.HasOriginRelativeZ);
            Assert.Equal(Pm4ModelLibraryIndex.HistogramBins, loadedAsset.NormalPitchHist8.Length);
            Assert.Equal(Pm4ModelLibraryIndex.HistogramBins, loadedAsset.ZSliceHist8.Length);
            Assert.Equal(Pm4ModelLibraryIndex.SampleFloatCount, loadedAsset.SampledPoints3D.Length);
            Assert.Equal(fortSig.TotalArea, loadedAsset.TotalArea, 3);
            Assert.Equal(fortSig.SampledPoints3D[0], loadedAsset.SampledPoints3D[0], 4);
            Assert.Equal(fortSig.SampledPoints3D[2], loadedAsset.SampledPoints3D[2], 4);

            Pm4MatchManifestFile manifest = new(
                TargetMap: "development",
                TotalEntries: 1,
                Entries:
                [
                    new Pm4MatchManifestRecord(
                        TileX: 32,
                        TileY: 48,
                        ModelPath: fortSig.ModelPath,
                        AssetKind: "WMO",
                        PositionX: 500.25f,
                        PositionY: -300.5f,
                        PositionZ: 85.125f,
                        RotationX: 0f,
                        RotationY: 0f,
                        RotationZ: 135f,
                        Scale: 1.0f,
                        BoundsMinX: 470f,
                        BoundsMinY: -330f,
                        BoundsMinZ: 83f,
                        BoundsMaxX: 530f,
                        BoundsMaxY: -270f,
                        BoundsMaxZ: 97f,
                        Score: 0.9125f,
                        DoodadSet: 0,
                        NameSet: 0,
                        Pm4Ck24: 0x42AA01u)
                ]);

            string manifestPath = Path.Combine(tempDir, "pm4_placements.json");
            Pm4ModelMatcherCommand.SaveManifest(manifestPath, manifest);
            Pm4MatchManifestFile reloadedManifest = Pm4ModelMatcherCommand.LoadManifest(manifestPath);

            Assert.Equal("development", reloadedManifest.TargetMap);
            Assert.Equal(1, reloadedManifest.TotalEntries);
            Assert.Single(reloadedManifest.Entries);
            Pm4MatchManifestRecord entry = reloadedManifest.Entries[0];
            Assert.Equal(32, entry.TileX);
            Assert.Equal(48, entry.TileY);
            Assert.Equal(fortSig.ModelPath, entry.ModelPath);
            Assert.Equal("WMO", entry.AssetKind);
            Assert.Equal(500.25f, entry.PositionX, 3);
            Assert.Equal(-300.5f, entry.PositionY, 3);
            Assert.Equal(85.125f, entry.PositionZ, 3);
            Assert.Equal(135f, entry.RotationZ, 3);
            Assert.Equal(1.0f, entry.Scale, 3);
            Assert.Equal(0.9125f, entry.Score, 4);
            Assert.Equal(0x42AA01u, entry.Pm4Ck24);

            // Also verify wire-compatibility directly with MapObjectTransferService's Pm4MatchedPlacementManifest.
            Pm4MatchedPlacementManifest? transferManifest = JsonSerializer.Deserialize<Pm4MatchedPlacementManifest>(
                File.ReadAllText(manifestPath));
            Assert.NotNull(transferManifest);
            Assert.Equal("development", transferManifest!.TargetMap);
            Assert.Equal(1, transferManifest.TotalEntries);
            Assert.Single(transferManifest.Entries);
            Assert.Equal(fortSig.ModelPath, transferManifest.Entries[0].ModelPath);
            Assert.Equal(135f, transferManifest.Entries[0].RotationZ, 3);
            Assert.Equal(0x42AA01u, transferManifest.Entries[0].Pm4Ck24);
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    private static List<(int A, int B, int C)> FilterWalkableUpwardTriangles(
        IReadOnlyList<Vector3> verts,
        IReadOnlyList<(int A, int B, int C)> tris)
    {
        List<(int A, int B, int C)> result = [];
        for (int i = 0; i < tris.Count; i++)
        {
            (int a, int b, int c) = tris[i];
            Vector3 cross = Vector3.Cross(verts[b] - verts[a], verts[c] - verts[a]);
            float len = cross.Length();
            if (len > 1e-5f && (cross.Z / len) >= Pm4ModelLibraryIndex.WalkableMinNormalZ)
                result.Add(tris[i]);
        }
        return result;
    }

    private static void AppendMeshToPm4(
        List<Vector3> msvt,
        List<uint> msvi,
        List<Pm4MsurEntry> msur,
        IReadOnlyList<Vector3> worldVerts,
        IReadOnlyList<(int A, int B, int C)> tris,
        byte groupKey,
        uint packedParams)
    {
        int vertBase = msvt.Count;
        for (int i = 0; i < worldVerts.Count; i++)
        {
            // Inverse of Pm4LocalToAdtPlacement: (MapOrigin - wx, MapOrigin - wy, wz)
            Vector3 w = worldVerts[i];
            msvt.Add(new Vector3(Pm4CoordinateService.MapOrigin - w.X, Pm4CoordinateService.MapOrigin - w.Y, w.Z));
        }

        for (int i = 0; i < tris.Count; i++)
        {
            (int a, int b, int c) = tris[i];
            Vector3 va = worldVerts[a];
            Vector3 vb = worldVerts[b];
            Vector3 vc = worldVerts[c];
            Vector3 n = Vector3.Normalize(Vector3.Cross(vb - va, vc - va));
            uint firstIdx = (uint)msvi.Count;
            msvi.Add((uint)(vertBase + a));
            msvi.Add((uint)(vertBase + b));
            msvi.Add((uint)(vertBase + c));
            msur.Add(new Pm4MsurEntry(
                GroupKey: groupKey,
                IndexCount: 3,
                AttributeMask: 0,
                Padding: 0,
                Normal: n,
                Height: -Vector3.Dot(n, va),
                MsviFirstIndex: firstIdx,
                _0x18: 0u,
                PackedParams: packedParams));
        }
    }

    private static List<Vector3> TransformWithNoise(
        IReadOnlyList<Vector3> localVerts,
        float modfYawDeg,
        Vector3 translation,
        float noiseAmpYd,
        int seed)
    {
        // Match WoW MODF / WorldPlacementTransform.Build / Titi PM4.md exact contract:
        // world.XY = RotateZ(local, modfYaw + 180 deg).XY + position.XY
        float worldYawRad = (modfYawDeg + 180f) * (MathF.PI / 180f);
        Random rng = new(seed);
        List<Vector3> result = new(localVerts.Count);

        for (int i = 0; i < localVerts.Count; i++)
        {
            Vector3 rotated = Pm4ModelMatcherCommand.RotateZ(localVerts[i], worldYawRad) + translation;
            float nx = (float)((rng.NextDouble() * 2.0) - 1.0) * noiseAmpYd;
            float ny = (float)((rng.NextDouble() * 2.0) - 1.0) * noiseAmpYd;
            float nz = (float)((rng.NextDouble() * 2.0) - 1.0) * noiseAmpYd;
            result.Add(new Vector3(rotated.X + nx, rotated.Y + ny, rotated.Z + nz));
        }

        return result;
    }

    [Theory]
    [InlineData(37f)]
    [InlineData(142f)]
    [InlineData(295f)]
    public void ExtractPm4Hulls_AndMatch_TitiBitExactModfPlacementLaw_RecoversExactModfYaw(float expectedModfYawDeg)
    {
        (List<Vector3> fortVerts, List<(int A, int B, int C)> fortTris) = BuildLShapedFortress();
        WmoGeometrySignature fortSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            "synthetic", "test", @"World\wmo\azeroth\buildings\fortress\rampart_l.wmo", fortVerts, fortTris)!;

        // Raw binary MODF position fields (pos[0] = rawX, pos[1] = rawZ, pos[2] = rawY):
        float rawX = 1234.5f;
        float rawZ = 91.25f;
        float rawY = 2345.75f;
        Vector3 expectedAdtPos = new(
            Pm4CoordinateService.MapOrigin - rawY,
            Pm4CoordinateService.MapOrigin - rawX,
            rawZ);

        // Apply Titi's verified bit-for-bit PM4.md line 70 placement formula directly into MSVT:
        //   msvt.x = (c*x - s*y) + pos[2], msvt.y = (s*x + c*y) + pos[0], msvt.z = z + pos[1]
        float yawRad = expectedModfYawDeg * (MathF.PI / 180f);
        float cos = MathF.Cos(yawRad);
        float sin = MathF.Sin(yawRad);

        List<Vector3> msvt = new(fortVerts.Count);
        for (int i = 0; i < fortVerts.Count; i++)
        {
            Vector3 v = fortVerts[i];
            msvt.Add(new Vector3(
                ((cos * v.X) - (sin * v.Y)) + rawY,
                ((sin * v.X) + (cos * v.Y)) + rawX,
                v.Z + rawZ));
        }

        List<(int A, int B, int C)> walkable = FilterWalkableUpwardTriangles(fortVerts, fortTris);
        List<uint> msvi = [];
        List<Pm4MsurEntry> msur = [];
        uint modfZBits = BitConverter.SingleToUInt32Bits(rawZ);

        for (int i = 0; i < walkable.Count; i++)
        {
            (int a, int b, int c) = walkable[i];
            uint firstIdx = (uint)msvi.Count;
            msvi.Add((uint)a);
            msvi.Add((uint)b);
            msvi.Add((uint)c);
            msur.Add(new Pm4MsurEntry(
                GroupKey: 0x12,
                IndexCount: 3,
                AttributeMask: 0,
                Padding: 0,
                Normal: Vector3.UnitZ,
                Height: 0f,
                MsviFirstIndex: firstIdx,
                _0x18: 0u,
                PackedParams: modfZBits));
        }

        Pm4ResearchDocument doc = new(
            SourcePath: "synthetic_titi_yaw.pm4",
            Version: 12304,
            Chunks: [],
            KnownChunks: new Pm4KnownChunkSet(
                Mshd: null, Mslk: [], Mspv: [], Mspi: [],
                Msvt: msvt, Msvi: msvi, Msur: msur, Mscn: [],
                Mprl: [], Mprr: [], Mdbh: null, Mdbi: [], Mdbf: [], Mdos: [], Mdsf: []),
            Diagnostics: []);

        IReadOnlyList<Pm4HullCandidate> hulls = Pm4ModelMatcherCommand.ExtractPm4Hulls(doc, tileX: 2, tileY: 4);
        Assert.Single(hulls);

        IReadOnlyList<Pm4HullMatchResult> matches = Pm4ModelMatcherCommand.MatchInMemory(hulls, [fortSig], minScore: 0.70f);
        Assert.NotNull(matches[0].Best);

        float yawErr = Pm4ModelMatcherCommand.AngularDifferenceDegrees(matches[0].Best!.SolvedYawDegrees, expectedModfYawDeg);
        Assert.True(yawErr < 2.0f, $"Expected MODF yaw within 2 deg of {expectedModfYawDeg}, got {matches[0].Best!.SolvedYawDegrees:F2} (err={yawErr:F2})");

        float posErr = Vector3.Distance(matches[0].Best!.SolvedPosition, expectedAdtPos);
        Assert.True(posErr < 0.5f, $"Expected MODF position within 0.5 yd of {expectedAdtPos}, got {matches[0].Best!.SolvedPosition} (err={posErr:F3} yd)");
    }

    /// <summary>
    /// Synthesizes an asymmetric two-story hall with walkable ground floor, upper balcony, sloped stairs,
    /// and vertical walls, shifted in local WMO space by <paramref name="zOffset"/>.
    /// </summary>
    private static (List<Vector3> Verts, List<(int A, int B, int C)> Tris) BuildTwoStoryHallWithOriginOffset(float zOffset)
    {
        List<Vector3> v = [];
        List<(int A, int B, int C)> t = [];

        // Ground floor + exterior walls + upper roof slab (spanZ = 10 yd).
        AddWalkableFloor(v, t, -10f, -6f, 10f, 6f, zOffset);
        AddBox(v, t, new Vector3(-10f, -6f, zOffset), new Vector3(10f, 6f, zOffset + 10f));
        // Asymmetric mezzanine deck + stairs inside
        AddWalkableFloor(v, t, -10f, -6f, 2f, 6f, zOffset + 5f);
        AddSlopedRamp(v, t, x0: 2f, x1: 9f, y0: -5f, y1: -1f, z0: zOffset, z1: zOffset + 5f);
        // Asymmetric entrance alcove on +X/+Y
        AddWalkableFloor(v, t, 4f, 6f, 9f, 10f, zOffset);
        AddBox(v, t, new Vector3(4f, 6f, zOffset), new Vector3(9f, 10f, zOffset + 4f));

        return (v, t);
    }

    /// <summary>
    /// Synthesizes a pitched-roof house (16 x 12 x 12 yd) with walkable ground floor, porch floor,
    /// upper attic deck, pitched roof slopes (nz ~ 0.763 >= 0.601815), chimney, and vertical walls (nz == 0).
    /// </summary>
    private static (List<Vector3> Verts, List<(int A, int B, int C)> Tris) BuildPitchedRoofHouse()
    {
        List<Vector3> v = [];
        List<(int A, int B, int C)> t = [];

        // Walkable ground floor (nz = +1) + main lower walls/attic slab: X in [-8, 8], Y in [-6, 6], Z in [0, 7]
        AddWalkableFloor(v, t, -8f, -6f, 8f, 6f, z: 0f);
        AddBox(v, t, new Vector3(-8f, -6f, 0f), new Vector3(8f, 6f, 7f));

        // Pitched roof prism from Z=7 (eaves at Y=-6.5..6.5) up to ridge at Y=0, Z=12.5 (nz = +0.763)
        int b = v.Count;
        v.Add(new Vector3(-8.5f, -6.5f, 7f)); // 0
        v.Add(new Vector3(8.5f, -6.5f, 7f));  // 1
        v.Add(new Vector3(8.5f, 0f, 12.5f));  // 2
        v.Add(new Vector3(-8.5f, 0f, 12.5f)); // 3
        v.Add(new Vector3(-8.5f, 6.5f, 7f));  // 4
        v.Add(new Vector3(8.5f, 6.5f, 7f));   // 5

        // Two walkable pitched roof slopes
        AddQuad(t, b + 0, b + 1, b + 2, b + 3);
        AddQuad(t, b + 3, b + 2, b + 5, b + 4);
        // Two vertical gable ends (nz == 0, filtered out by walkable filter)
        t.Add((b + 0, b + 3, b + 4));
        t.Add((b + 1, b + 5, b + 2));

        // Asymmetric front porch wing on +X/+Y side (with walkable ground floor) + chimney
        AddWalkableFloor(v, t, 2f, 6f, 7f, 10f, z: 0f);
        AddBox(v, t, new Vector3(2f, 6f, 0f), new Vector3(7f, 10f, 4.5f));
        AddBox(v, t, new Vector3(-6.5f, -3.5f, 7f), new Vector3(-4.5f, -1.5f, 14f));

        return (v, t);
    }

    /// <summary>
    /// Synthesizes a tall octagonal guard tower (radius ~4.5 yd, height 29 yd) with walkable interior decks,
    /// conical spire (nz ~ 0.625 >= 0.601815), and vertical octagonal walls (nz == 0).
    /// </summary>
    private static (List<Vector3> Verts, List<(int A, int B, int C)> Tris) BuildOctagonalTower()
    {
        List<Vector3> v = [];
        List<(int A, int B, int C)> t = [];
        const int sides = 8;

        AddOctagonalCylinder(v, t, sides, radius: 4.5f, z0: 0f, z1: 20f);
        AddOctagonalWalkableDeck(v, t, sides, radius: 4.4f, z: 0f);
        AddOctagonalWalkableDeck(v, t, sides, radius: 4.4f, z: 7f);
        AddOctagonalWalkableDeck(v, t, sides, radius: 4.4f, z: 14f);
        AddOctagonalCylinder(v, t, sides, radius: 5.5f, z0: 19f, z1: 22f);

        // Conical spire from Z=22 to Z=29 (slope 51.3 deg, nz = 0.625 >= 0.601815)
        int ringStart = v.Count;
        for (int i = 0; i < sides; i++)
        {
            float ang = i * (2f * MathF.PI / sides);
            v.Add(new Vector3(5.6f * MathF.Cos(ang), 5.6f * MathF.Sin(ang), 22f));
        }

        int apex = v.Count;
        v.Add(new Vector3(0f, 0f, 29f));
        for (int i = 0; i < sides; i++)
        {
            int next = (i + 1) % sides;
            t.Add((ringStart + i, ringStart + next, apex));
        }

        return (v, t);
    }

    /// <summary>
    /// Synthesizes a wide L-shaped fortress rampart with non-zero local origin offset (base at Z=-2),
    /// walkable courtyard/battlement floors, inclined access ramp (nz = 0.80), and vertical walls (nz == 0).
    /// </summary>
    private static (List<Vector3> Verts, List<(int A, int B, int C)> Tris) BuildLShapedFortress()
    {
        List<Vector3> v = [];
        List<(int A, int B, int C)> t = [];

        // Deliberately offset from local (0, 0, 0) to verify world-origin back-projection!
        // Walkable ground floors at Z=-2 + main east-west rampart wall: X in [-4, 32], Y in [-5, 7], Z in [-2, 10]
        AddWalkableFloor(v, t, -4f, -5f, 32f, 7f, z: -2f);
        AddBox(v, t, new Vector3(-4f, -5f, -2f), new Vector3(32f, 7f, 10f));

        // Walkable ground floor + perpendicular north-south bastion wing: X in [-4, 10], Y in [7, 29], Z in [-2, 12]
        AddWalkableFloor(v, t, -4f, 7f, 10f, 29f, z: -2f);
        AddBox(v, t, new Vector3(-4f, 7f, -2f), new Vector3(10f, 29f, 12f));

        // Corner keep tower rising at the L-junction
        AddBox(v, t, new Vector3(-4f, -5f, 10f), new Vector3(9f, 8f, 17f));

        // Sloped stone access ramp along the inner courtyard (dx=16, dz=12 => nz = 0.80 >= 0.601815) + vertical sides
        int b = v.Count;
        v.Add(new Vector3(10f, 7f, -2f));
        v.Add(new Vector3(26f, 7f, 10f));
        v.Add(new Vector3(26f, 12f, 10f));
        v.Add(new Vector3(10f, 12f, -2f));
        v.Add(new Vector3(26f, 7f, -2f));
        v.Add(new Vector3(26f, 12f, -2f));
        AddQuad(t, b + 0, b + 1, b + 2, b + 3); // walkable sloped ramp
        AddQuad(t, b + 4, b + 5, b + 2, b + 1); // vertical end wall (nz == 0)
        t.Add((b + 0, b + 4, b + 1));           // vertical side wall (nz == 0)
        t.Add((b + 3, b + 2, b + 5));           // vertical side wall (nz == 0)

        return (v, t);
    }

    private static (List<Vector3> Verts, List<(int A, int B, int C)> Tris) BuildConnectedWalkableGrid(
        int cellsX,
        int cellsY,
        float width,
        float depth,
        float z)
    {
        List<Vector3> v = [];
        List<(int A, int B, int C)> t = [];
        for (int iy = 0; iy <= cellsY; iy++)
        {
            float py = -0.5f * depth + (depth * iy / cellsY);
            for (int ix = 0; ix <= cellsX; ix++)
            {
                float px = -0.5f * width + (width * ix / cellsX);
                v.Add(new Vector3(px, py, z));
            }
        }

        int stride = cellsX + 1;
        for (int iy = 0; iy < cellsY; iy++)
        {
            for (int ix = 0; ix < cellsX; ix++)
            {
                int i0 = (iy * stride) + ix;
                int i1 = i0 + 1;
                int i2 = i1 + stride;
                int i3 = i0 + stride;
                AddQuad(t, i0, i1, i2, i3);
            }
        }

        return (v, t);
    }

    private static void AddWalkableFloor(
        List<Vector3> v,
        List<(int A, int B, int C)> t,
        float minX,
        float minY,
        float maxX,
        float maxY,
        float z)
    {
        int b = v.Count;
        v.Add(new Vector3(minX, minY, z));
        v.Add(new Vector3(maxX, minY, z));
        v.Add(new Vector3(maxX, maxY, z));
        v.Add(new Vector3(minX, maxY, z));
        AddQuad(t, b + 0, b + 1, b + 2, b + 3); // +Z upward normal
    }

    private static void AddDownwardCeiling(
        List<Vector3> v,
        List<(int A, int B, int C)> t,
        float minX,
        float minY,
        float maxX,
        float maxY,
        float z)
    {
        int b = v.Count;
        v.Add(new Vector3(minX, minY, z));
        v.Add(new Vector3(maxX, minY, z));
        v.Add(new Vector3(maxX, maxY, z));
        v.Add(new Vector3(minX, maxY, z));
        AddQuad(t, b + 0, b + 3, b + 2, b + 1); // -Z downward normal
    }

    private static void AddSlopedRamp(
        List<Vector3> v,
        List<(int A, int B, int C)> t,
        float x0,
        float x1,
        float y0,
        float y1,
        float z0,
        float z1)
    {
        int b = v.Count;
        v.Add(new Vector3(x0, y0, z0));
        v.Add(new Vector3(x1, y0, z1));
        v.Add(new Vector3(x1, y1, z1));
        v.Add(new Vector3(x0, y1, z0));
        AddQuad(t, b + 0, b + 1, b + 2, b + 3);
    }

    private static void AddVerticalWallQuad(
        List<Vector3> v,
        List<(int A, int B, int C)> t,
        Vector3 p0,
        Vector3 p1,
        float height)
    {
        int b = v.Count;
        v.Add(p0);
        v.Add(p1);
        v.Add(p1 + new Vector3(0f, 0f, height));
        v.Add(p0 + new Vector3(0f, 0f, height));
        AddQuad(t, b + 0, b + 1, b + 2, b + 3);
    }

    private static void AddOctagonalWalkableDeck(
        List<Vector3> v,
        List<(int A, int B, int C)> t,
        int sides,
        float radius,
        float z)
    {
        int center = v.Count;
        v.Add(new Vector3(0f, 0f, z));
        int ring = v.Count;
        for (int i = 0; i < sides; i++)
        {
            float ang = i * (2f * MathF.PI / sides);
            v.Add(new Vector3(radius * MathF.Cos(ang), radius * MathF.Sin(ang), z));
        }

        for (int i = 0; i < sides; i++)
        {
            int next = (i + 1) % sides;
            t.Add((center, ring + i, ring + next)); // +Z upward normal
        }
    }

    private static void AddOctagonalCylinder(
        List<Vector3> v,
        List<(int A, int B, int C)> t,
        int sides,
        float radius,
        float z0,
        float z1)
    {
        int b = v.Count;
        for (int i = 0; i < sides; i++)
        {
            float ang = i * (2f * MathF.PI / sides);
            float x = radius * MathF.Cos(ang);
            float y = radius * MathF.Sin(ang);
            v.Add(new Vector3(x, y, z0));
            v.Add(new Vector3(x, y, z1));
        }

        int botCenter = v.Count;
        v.Add(new Vector3(0f, 0f, z0));
        int topCenter = v.Count;
        v.Add(new Vector3(0f, 0f, z1));

        for (int i = 0; i < sides; i++)
        {
            int next = (i + 1) % sides;
            int b0 = b + (i * 2);
            int t0 = b0 + 1;
            int b1 = b + (next * 2);
            int t1 = b1 + 1;

            AddQuad(t, b0, b1, t1, t0);
            t.Add((botCenter, b1, b0));
            t.Add((topCenter, t0, t1));
        }
    }

    private static void AddBox(
        List<Vector3> v,
        List<(int A, int B, int C)> t,
        Vector3 min,
        Vector3 max)
    {
        int b = v.Count;
        v.Add(new Vector3(min.X, min.Y, min.Z)); // 0
        v.Add(new Vector3(max.X, min.Y, min.Z)); // 1
        v.Add(new Vector3(max.X, max.Y, min.Z)); // 2
        v.Add(new Vector3(min.X, max.Y, min.Z)); // 3
        v.Add(new Vector3(min.X, min.Y, max.Z)); // 4
        v.Add(new Vector3(max.X, min.Y, max.Z)); // 5
        v.Add(new Vector3(max.X, max.Y, max.Z)); // 6
        v.Add(new Vector3(min.X, max.Y, max.Z)); // 7

        AddQuad(t, b + 0, b + 3, b + 2, b + 1); // bottom (-Z)
        AddQuad(t, b + 4, b + 5, b + 6, b + 7); // top (+Z)
        AddQuad(t, b + 0, b + 1, b + 5, b + 4); // -Y wall
        AddQuad(t, b + 2, b + 3, b + 7, b + 6); // +Y wall
        AddQuad(t, b + 0, b + 4, b + 7, b + 3); // -X wall
        AddQuad(t, b + 1, b + 2, b + 6, b + 5); // +X wall
    }

    private static void AddQuad(List<(int A, int B, int C)> t, int a, int b, int c, int d)
    {
        t.Add((a, b, c));
        t.Add((a, c, d));
    }
}
