using System.Numerics;
using System.Text.Json;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class Pm4ModelMatcherTests
{
    [Fact]
    public void MatchInMemory_RotatedNoisyLShapedFortress_RecoversIdentityYawAndOrigin()
    {
        // Build 3 geometrically distinct synthetic 3D WMOs.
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

        // Place the L-shaped fortress at (500, -300, 85) with 135 deg yaw + realistic +-0.25 yd noise,
        // and reverse triangle ordering so matching relies purely on 3D geometry.
        const float expectedYawDeg = 135f;
        Vector3 expectedOrigin = new(500f, -300f, 85f);
        List<Vector3> transformedVerts = TransformWithNoise(fortVerts, expectedYawDeg, expectedOrigin, noiseAmpYd: 0.25f, seed: 42);
        List<(int A, int B, int C)> reversedTris = fortTris.AsEnumerable().Reverse().ToList();

        WmoGeometrySignature pm4HullSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            string.Empty, "pm4", "pm4_32_32_ck42AA01", transformedVerts, reversedTris, assetKind: "PM4")!;
        Assert.NotNull(pm4HullSig);

        Pm4HullMatchResult result = Pm4ModelMatcherCommand.MatchInMemory(
            pm4HullSig,
            [houseSig, towerSig, fortSig],
            tileX: 32,
            tileY: 32,
            ck24: 0x42AA01u,
            minScore: 0.58f,
            topK: 5);

        Assert.NotNull(result.Best);
        Assert.Equal(fortSig.ModelPath, result.Best!.Asset.ModelPath);
        Assert.True(result.Best.Score > 0.80f, $"Expected score > 0.80, got {result.Best.Score:F4}");

        float yawErr = Pm4ModelMatcherCommand.AngularDifferenceDegrees(result.Best.SolvedYawDegrees, expectedYawDeg);
        Assert.True(yawErr < 5.0f, $"Expected yaw within 5 deg of {expectedYawDeg}, got {result.Best.SolvedYawDegrees:F2} (err={yawErr:F2})");

        float posErr = Vector3.Distance(result.Best.SolvedPosition, expectedOrigin);
        Assert.True(
            posErr < 1.5f,
            $"Expected placement origin within 1.5 yd of {expectedOrigin}, got {result.Best.SolvedPosition} (err={posErr:F3} yd)");
    }

    [Fact]
    public void MatchInMemory_RotatedNoisyPitchedHouse_RecoversIdentityYawModuloSymmetryAndOrigin()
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

        WmoGeometrySignature pm4HullSig = Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            string.Empty, "pm4", "pm4_12_18_ck42BB02", transformedVerts, houseTris, assetKind: "PM4")!;

        Pm4HullMatchResult result = Pm4ModelMatcherCommand.MatchInMemory(
            pm4HullSig,
            [houseSig, towerSig, fortSig],
            tileX: 12,
            tileY: 18,
            ck24: 0x42BB02u);

        Assert.NotNull(result.Best);
        Assert.Equal(houseSig.ModelPath, result.Best!.Asset.ModelPath);
        Assert.True(result.Best.Score > 0.80f, $"Expected score > 0.80, got {result.Best.Score:F4}");

        // Pitched-roof house with front porch is asymmetric (exact 135 deg), and even modulo 180 deg holds.
        float yawErr = Pm4ModelMatcherCommand.AngularDifferenceDegrees(result.Best.SolvedYawDegrees, expectedYawDeg);
        Assert.True(yawErr < 5.0f, $"Expected yaw within 5 deg of {expectedYawDeg}, got {result.Best.SolvedYawDegrees:F2} (err={yawErr:F2})");

        float posErr = Vector3.Distance(result.Best.SolvedPosition, expectedOrigin);
        Assert.True(posErr < 1.5f, $"Expected origin within 1.5 yd of {expectedOrigin}, got {result.Best.SolvedPosition} (err={posErr:F3} yd)");
    }

    [Fact]
    public void ExtractWmoGeometrySignature_RespectsMopyCollisionFlagsWithFallback()
    {
        List<Vector3> verts = [];
        List<(int A, int B, int C)> tris = [];
        List<byte> flags = [];

        // Collidable floor box from Z=0..4.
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
            Assert.Equal(Pm4ModelLibraryIndex.HistogramBins, loadedAsset.NormalPitchHist8.Length);
            Assert.Equal(Pm4ModelLibraryIndex.HistogramBins, loadedAsset.ZSliceHist8.Length);
            Assert.Equal(Pm4ModelLibraryIndex.SampleFloatCount, loadedAsset.SampledPoints3D.Length);
            Assert.Equal(fortSig.TotalArea, loadedAsset.TotalArea, 3);
            Assert.Equal(fortSig.SampledPoints3D[0], loadedAsset.SampledPoints3D[0], 4);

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

    private static List<Vector3> TransformWithNoise(
        IReadOnlyList<Vector3> localVerts,
        float yawDeg,
        Vector3 translation,
        float noiseAmpYd,
        int seed)
    {
        float yawRad = yawDeg * (MathF.PI / 180f);
        Random rng = new(seed);
        List<Vector3> result = new(localVerts.Count);

        for (int i = 0; i < localVerts.Count; i++)
        {
            Vector3 rotated = Pm4ModelMatcherCommand.RotateZ(localVerts[i], yawRad) + translation;
            float nx = (float)((rng.NextDouble() * 2.0) - 1.0) * noiseAmpYd;
            float ny = (float)((rng.NextDouble() * 2.0) - 1.0) * noiseAmpYd;
            float nz = (float)((rng.NextDouble() * 2.0) - 1.0) * noiseAmpYd;
            result.Add(new Vector3(rotated.X + nx, rotated.Y + ny, rotated.Z + nz));
        }

        return result;
    }

    /// <summary>
    /// Synthesizes a pitched-roof house (16 x 12 x 12 yd) with an asymmetric front porch and chimney
    /// so it has strong pitched normal bins and unique 3D shape.
    /// </summary>
    private static (List<Vector3> Verts, List<(int A, int B, int C)> Tris) BuildPitchedRoofHouse()
    {
        List<Vector3> v = [];
        List<(int A, int B, int C)> t = [];

        // Main lower walls: X in [-8, 8], Y in [-6, 6], Z in [0, 7]
        AddBox(v, t, new Vector3(-8f, -6f, 0f), new Vector3(8f, 6f, 7f));

        // Pitched roof prism from Z=7 (eaves at Y=-6.5..6.5) up to ridge at Y=0, Z=12.5
        int b = v.Count;
        v.Add(new Vector3(-8.5f, -6.5f, 7f)); // 0
        v.Add(new Vector3(8.5f, -6.5f, 7f));  // 1
        v.Add(new Vector3(8.5f, 0f, 12.5f));  // 2
        v.Add(new Vector3(-8.5f, 0f, 12.5f)); // 3
        v.Add(new Vector3(-8.5f, 6.5f, 7f));  // 4
        v.Add(new Vector3(8.5f, 6.5f, 7f));   // 5

        // Two pitched roof slopes
        AddQuad(t, b + 0, b + 1, b + 2, b + 3);
        AddQuad(t, b + 3, b + 2, b + 5, b + 4);
        // Two gable ends
        t.Add((b + 0, b + 3, b + 4));
        t.Add((b + 1, b + 5, b + 2));

        // Asymmetric front porch wing on +X/+Y side + chimney
        AddBox(v, t, new Vector3(2f, 6f, 0f), new Vector3(7f, 10f, 4.5f));
        AddBox(v, t, new Vector3(-6.5f, -3.5f, 7f), new Vector3(-4.5f, -1.5f, 14f));

        return (v, t);
    }

    /// <summary>
    /// Synthesizes a tall octagonal guard tower (radius ~4.5 yd, height 28 yd) with interior decks and conical spire.
    /// </summary>
    private static (List<Vector3> Verts, List<(int A, int B, int C)> Tris) BuildOctagonalTower()
    {
        List<Vector3> v = [];
        List<(int A, int B, int C)> t = [];
        const int sides = 8;

        AddOctagonalCylinder(v, t, sides, radius: 4.5f, z0: 0f, z1: 20f);
        AddOctagonalCylinder(v, t, sides, radius: 5.5f, z0: 19f, z1: 22f);

        // Conical spire from Z=22 to Z=29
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
    /// Synthesizes a wide L-shaped fortress rampart with non-zero local origin offset,
    /// stepped battlements, and an inclined access ramp.
    /// </summary>
    private static (List<Vector3> Verts, List<(int A, int B, int C)> Tris) BuildLShapedFortress()
    {
        List<Vector3> v = [];
        List<(int A, int B, int C)> t = [];

        // Deliberately offset from local (0, 0, 0) to verify world-origin back-projection!
        // Main east-west rampart wall: X in [-4, 32], Y in [-5, 7], Z in [-2, 10]
        AddBox(v, t, new Vector3(-4f, -5f, -2f), new Vector3(32f, 7f, 10f));

        // Perpendicular north-south bastion wing: X in [-4, 10], Y in [7, 29], Z in [-2, 12]
        AddBox(v, t, new Vector3(-4f, 7f, -2f), new Vector3(10f, 29f, 12f));

        // Corner keep tower rising at the L-junction
        AddBox(v, t, new Vector3(-4f, -5f, 10f), new Vector3(9f, 8f, 17f));

        // Sloped stone access ramp along the inner courtyard
        int b = v.Count;
        v.Add(new Vector3(10f, 7f, -2f));
        v.Add(new Vector3(26f, 7f, 10f));
        v.Add(new Vector3(26f, 12f, 10f));
        v.Add(new Vector3(10f, 12f, -2f));
        v.Add(new Vector3(26f, 7f, -2f));
        v.Add(new Vector3(26f, 12f, -2f));
        AddQuad(t, b + 0, b + 1, b + 2, b + 3);
        AddQuad(t, b + 4, b + 5, b + 2, b + 1);
        t.Add((b + 0, b + 4, b + 1));
        t.Add((b + 3, b + 2, b + 5));

        return (v, t);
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

        AddQuad(t, b + 0, b + 3, b + 2, b + 1); // bottom
        AddQuad(t, b + 4, b + 5, b + 6, b + 7); // top
        AddQuad(t, b + 0, b + 1, b + 5, b + 4); // -Y
        AddQuad(t, b + 2, b + 3, b + 7, b + 6); // +Y
        AddQuad(t, b + 0, b + 4, b + 7, b + 3); // -X
        AddQuad(t, b + 1, b + 2, b + 6, b + 5); // +X
    }

    private static void AddQuad(List<(int A, int B, int C)> t, int a, int b, int c, int d)
    {
        t.Add((a, b, c));
        t.Add((a, c, d));
    }
}
