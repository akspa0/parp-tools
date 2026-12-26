using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using System.Text.Json;
using WowViewer.Core.Chunks;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Models;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class MapObjectTransferTests
{
    private const float MapOrigin = MapObjectTransferService.MapOrigin;
    private const float TileSize = MapObjectTransferService.TileSize;
    private const float ChunkSize = MapObjectTransferService.ChunkSize;

    [Fact]
    public void VoidSpikeSharkFinFilter_RejectsOutlandSpikeOnFlatWdlAndClampsGradients()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(guideDir);

            // Flat WDL tile (20, 20) at Z = 0 yd (whiteplate).
            short[] flatOuter = new short[17 * 17];
            short[] flatInner = new short[16 * 16];
            WdlWriter.Write(
                Path.Combine(guideDir, "spikemap.wdl"),
                [new WdlHeightTile(20, 20, flatOuter, flatInner)]);

            WdlSummary wdlSummary = WdlSummaryReader.Read(Path.Combine(guideDir, "spikemap.wdl"));
            Assert.True(wdlSummary.TryGetTile(20, 20, out WdlTileSummary? tileWdl));
            float[,] flatWdl257 = GuidedTerrainFusionService.ExpandWdlSummary(tileWdl!);

            // Outland/dungeon-style 4x4 chunk donor patch (65x65) with a 250-yard single-cell border void-drop spike.
            float[,] spikePatch65 = new float[65, 65];
            for (int y = 0; y < 65; y++)
            {
                for (int x = 0; x < 65; x++)
                    spikePatch65[y, x] = (x == 0) ? -250f : 0f;
            }

            GuidedDonorTileAccumulator acc = new();
            bool acceptedVerbatim = acc.AddVerbatimPatch(
                spikePatch65,
                dstChunkX: 0,
                dstChunkY: 0,
                sizeChunks: 4,
                zScale: 1.0f,
                weight: 0.92f,
                targetWdl257: flatWdl257);

            Assert.False(acceptedVerbatim);
            Assert.False(acc.HasVerbatim);

            bool acceptedDetail = acc.AddDetailPatch(
                spikePatch65,
                dstX0: 0,
                dstY0: 0,
                zScale: 1.0f,
                confidenceWeight: 0.75f,
                targetWdl257: flatWdl257);

            Assert.False(acceptedDetail);
            Assert.False(acc.HasDetail);

            // Also verify per-edge gradient clamp when a patch is accepted (e.g. without targetWdl257):
            // a 250-yard jump is clamped to <= 24.0 yd per edge, never injecting a 250-yd shark-fin.
            GuidedDonorTileAccumulator clampedAcc = new();
            bool acceptedNoWdl = clampedAcc.AddVerbatimPatch(
                spikePatch65,
                dstChunkX: 0,
                dstChunkY: 0,
                sizeChunks: 4,
                zScale: 1.0f,
                weight: 1.0f,
                targetWdl257: null);

            Assert.True(acceptedNoWdl);
            GuidedDonorTile clampedTile = clampedAcc.Build();
            Assert.NotNull(clampedTile.VerbatimGxEdge);
            float maxClampedGx = 0f;
            foreach (float g in clampedTile.VerbatimGxEdge!)
                maxClampedGx = MathF.Max(maxClampedGx, MathF.Abs(g));
            Assert.InRange(maxClampedGx, 23.9f, 24.001f);

            // Fusing the rejected-accumulator tile (no donor stamped) keeps flat tile at |h| < 10 yd (zero shark-fin).
            Dictionary<(int, int), GuidedDonorTile> donorMap = acc.HasAnyData
                ? new() { [(20, 20)] = acc.Build() }
                : new();
            GuidedFusionResult fusion = GuidedTerrainFusionService.Fuse(
                predictedHeights: new Dictionary<(int, int), float[,]> { [(20, 20)] = new float[257, 257] },
                options: new GuidedFusionOptions(guideDir, "spikemap", ExplicitHeightScale: 1.0f),
                donorTiles: donorMap);

            float[,] fusedH = fusion.Tiles[(20, 20)].Height257;
            float maxAbsH = 0f;
            for (int y = 0; y < 257; y++)
                for (int x = 0; x < 257; x++)
                    maxAbsH = MathF.Max(maxAbsH, MathF.Abs(fusedH[y, x]));

            Assert.True(maxAbsH < 10.0f, $"Expected max |h| < 10 yd with zero shark-fin, got {maxAbsH:F3} yd.");
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void Tier1_Obj0Adt_RoundTripsThroughMapObjectTransferAndLkAdtWriterAndMcrf()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            const int tileX = 10;
            const int tileY = 12;
            string guideDir = Path.Combine(tempDir, "guide");
            Directory.CreateDirectory(guideDir);

            float tileOriginX = MapOrigin - (tileY * TileSize);
            float tileOriginY = MapOrigin - (tileX * TileSize);

            // Two doodads in distinct chunks: (cx=2, cy=3) and (cx=10, cy=11)
            Vector3 doodadPos0 = new(tileOriginX - (3.5f * ChunkSize), tileOriginY - (2.5f * ChunkSize), 42.5f);
            Vector3 doodadRot0 = new(1.5f, 2.5f, 135.0f);
            Vector3 doodadPos1 = new(tileOriginX - (11.5f * ChunkSize), tileOriginY - (10.5f * ChunkSize), 88.25f);
            Vector3 doodadRot1 = new(0f, 0f, 270.0f);

            // One WMO spanning chunks (cx=6..7, cy=5..6) with raw MODF scale = 0 (must become 1.0f!)
            Vector3 wmoPos = new(tileOriginX - (6.0f * ChunkSize), tileOriginY - (7.0f * ChunkSize), 60.0f);
            Vector3 wmoRot = new(0f, 0f, 45.0f);
            Vector3 wmoMin = new(wmoPos.X - 20f, wmoPos.Y - 20f, wmoPos.Z - 5f);
            Vector3 wmoMax = new(wmoPos.X + 20f, wmoPos.Y + 20f, wmoPos.Z + 35f);

            string obj0Path = Path.Combine(guideDir, $"testmap_{tileX}_{tileY}_obj0.adt");
            WriteSyntheticObj0Adt(
                obj0Path,
                modelNames: [@"World\Generic\Tree01.m2", @"World\Generic\Rock02.m2"],
                worldModelNames: [@"World\wmo\Azeroth\Buildings\Human_Farm\Farm.wmo"],
                mddfEntries:
                [
                    new LkMddfEntry(0, 1001, doodadPos0, doodadRot0, 1.25f),
                    new LkMddfEntry(1, 1002, doodadPos1, doodadRot1, 0.75f),
                ],
                modfEntries:
                [
                    (new LkModfEntry(0, 2001, wmoPos, wmoRot, wmoMin, wmoMax, Flags: 0x0001, DoodadSet: 2, NameSet: 1, Scale: 1.0f), RawScale: (ushort)0),
                ]);

            TileObjectPlacements? loaded = MapObjectTransferService.LoadTier1TilePlacements(guideDir, "testmap", tileX, tileY);
            Assert.NotNull(loaded);
            Assert.Equal(2, loaded!.ModelNames.Count);
            Assert.Single(loaded.WorldModelNames);
            Assert.Equal(2, loaded.ModelPlacements.Count);
            Assert.Single(loaded.WorldModelPlacements);
            Assert.Equal(1.0f, loaded.WorldModelPlacements[0].Scale, precision: 4);

            // Attach to a 256-chunk LkAdtData and serialize via LkAdtWriter.Build
            LkAdtData baseAdt = CreateMinimalLkAdt(tileX, tileY);
            LkAdtData populatedAdt = MapObjectTransferService.AttachPlacementsToAdt(baseAdt, loaded);

            // Verify MCRF chunk assignments on populatedAdt
            int chunkD0 = (3 * 16) + 2;
            int chunkD1 = (11 * 16) + 10;
            int chunkWmo = (5 * 16) + 6;
            Assert.Contains(0, populatedAdt.Chunks[chunkD0].DoodadRefs);
            Assert.DoesNotContain(1, populatedAdt.Chunks[chunkD0].DoodadRefs);
            Assert.Contains(1, populatedAdt.Chunks[chunkD1].DoodadRefs);
            Assert.Contains(0, populatedAdt.Chunks[chunkWmo].WorldModelRefs);
            Assert.Contains(0, populatedAdt.Chunks[(6 * 16) + 7].WorldModelRefs);
            Assert.Empty(populatedAdt.Chunks[0].DoodadRefs);
            Assert.Empty(populatedAdt.Chunks[0].WorldModelRefs);

            // Serialize with LkAdtWriter.Build and read back with AdtPlacementReader.Read
            byte[] adtBytes = LkAdtWriter.Build(populatedAdt, MapConversionTargetFormat.LkAdtV18);
            using MemoryStream ms = new(adtBytes, writable: false);
            MapFileSummary summary = MapFileSummaryReader.Read(ms, $"testmap_{tileX}_{tileY}.adt");
            AdtPlacementCatalog roundTripped = AdtPlacementReader.Read(ms, summary);

            Assert.Equal(2, roundTripped.ModelPlacements.Count);
            Assert.Single(roundTripped.WorldModelPlacements);
            Assert.Equal(@"World\Generic\Tree01.m2", roundTripped.ModelPlacements[0].ModelPath);
            Assert.Equal(@"World\Generic\Rock02.m2", roundTripped.ModelPlacements[1].ModelPath);
            Assert.Equal(@"World\wmo\Azeroth\Buildings\Human_Farm\Farm.wmo", roundTripped.WorldModelPlacements[0].ModelPath);

            AssertVector3Near(doodadPos0, roundTripped.ModelPlacements[0].Position, 1e-2f);
            AssertVector3Near(doodadRot0, roundTripped.ModelPlacements[0].Rotation, 1e-3f);
            Assert.Equal(1.25f, roundTripped.ModelPlacements[0].Scale, precision: 3);

            AssertVector3Near(doodadPos1, roundTripped.ModelPlacements[1].Position, 1e-2f);
            AssertVector3Near(doodadRot1, roundTripped.ModelPlacements[1].Rotation, 1e-3f);
            Assert.Equal(0.75f, roundTripped.ModelPlacements[1].Scale, precision: 3);

            AdtWorldModelPlacement rtWmo = roundTripped.WorldModelPlacements[0];
            AssertVector3Near(wmoPos, rtWmo.Position, 1e-2f);
            AssertVector3Near(wmoRot, rtWmo.Rotation, 1e-3f);
            AssertVector3Near(wmoMin, rtWmo.BoundsMin, 1e-2f);
            AssertVector3Near(wmoMax, rtWmo.BoundsMax, 1e-2f);
            Assert.Equal((ushort)2, rtWmo.DoodadSet);
            Assert.Equal((ushort)1, rtWmo.NameSet);
            Assert.Equal((ushort)1024, rtWmo.Scale);

            // Verify serialized MCRF subchunks exist in the written ADT bytes with exact counts
            (int serializedDoodadRefs, int serializedWmoRefs) = ReadMcnkHeaderRefCounts(adtBytes, chunkD0);
            Assert.Equal(1, serializedDoodadRefs);
            Assert.Equal(0, serializedWmoRefs);

            (int wmoChunkDoodadRefs, int wmoChunkWmoRefs) = ReadMcnkHeaderRefCounts(adtBytes, chunkWmo);
            Assert.Equal(0, wmoChunkDoodadRefs);
            Assert.Equal(1, wmoChunkWmoRefs);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void Tier2_DonorRigidRotation_Rot90AndZRebasing_AndFlipXRejection()
    {
        // Donor tile (5, 7) has flat terrain at Z_donor = 100 yd; target tile (20, 22) has fused terrain at Z_fused = 145 yd (+45 yd delta).
        const int donorTx = 5, donorTy = 7;
        const int targetTx = 20, targetTy = 22;
        float[,] donorHeight257 = CreateConstantGrid(100f);
        float[,] targetHeight257 = CreateConstantGrid(145f);

        // Place a doodad at donor local (u = 100 yd, v = 200 yd) with yaw = 30 deg, Z = 103 yd (3 yd above donor terrain)
        float donorOriginX = MapOrigin - (donorTy * TileSize);
        float donorOriginY = MapOrigin - (donorTx * TileSize);
        float targetOriginX = MapOrigin - (targetTy * TileSize);
        float targetOriginY = MapOrigin - (targetTx * TileSize);

        const float u = 100f;
        const float v = 200f;
        Vector3 donorPos = new(donorOriginX - v, donorOriginY - u, 103f);
        Vector3 donorRot = new(5f, -3f, 30f);

        // Also place a WMO at same position with an asymmetric AABB [-10..+20 in X, -5..+15 in Y, 100..120 in Z]
        Vector3 wmoMin = new(donorPos.X - 10f, donorPos.Y - 5f, 100f);
        Vector3 wmoMax = new(donorPos.X + 20f, donorPos.Y + 15f, 120f);

        AdtPlacementCatalog donorCatalog = new(
            "donor.adt",
            MapFileKind.Adt,
            [@"World\Generic\Crate.m2"],
            [@"World\wmo\House.wmo"],
            [new AdtModelPlacement(0, @"World\Generic\Crate.m2", 500, donorPos, donorRot, 1.0f)],
            [new AdtWorldModelPlacement(0, @"World\wmo\House.wmo", 501, donorPos, donorRot, wmoMin, wmoMax, 0, 0, 0, 1024)]);

        // 1. Proper rigid rotation Rot90: forward maps (u, v) -> (v, TileSize - u) and yaw -> (yaw + 90)
        bool transformed = MapObjectTransferService.TryTransformDonorPlacements(
            donorCatalog,
            donorHeight257,
            donorTx,
            donorTy,
            donorChunkX: 0,
            donorChunkY: 0,
            targetTx,
            targetTy,
            targetChunkX: 0,
            targetChunkY: 0,
            sizeChunks: 16,
            DonorDihedralTransform.Rot90,
            targetHeight257,
            accumulateInto: null,
            out TileObjectPlacements? rotResult,
            out bool skippedMirroredRot);

        Assert.True(transformed);
        Assert.False(skippedMirroredRot);
        Assert.NotNull(rotResult);
        Assert.Single(rotResult!.ModelPlacements);
        Assert.Single(rotResult.WorldModelPlacements);

        // Expected target local coords: u' = v = 200, v' = TileSize - u = TileSize - 100
        float expectedX = targetOriginX - (TileSize - u);
        float expectedY = targetOriginY - v;
        float expectedZ = 103f + (145f - 100f); // 148f

        LkMddfEntry mddf = rotResult.ModelPlacements[0];
        Assert.Equal(expectedX, mddf.Position.X, precision: 2);
        Assert.Equal(expectedY, mddf.Position.Y, precision: 2);
        Assert.Equal(expectedZ, mddf.Position.Z, precision: 2);
        Assert.Equal(5f, mddf.Rotation.X, precision: 3);
        Assert.Equal(-3f, mddf.Rotation.Y, precision: 3);
        Assert.Equal(120f, mddf.Rotation.Z, precision: 3); // 30 + 90 = 120

        // Verify the inverse DonorHeight257Sampler.TransformDensePoint maps target dense back to donor dense!
        const float densePerYard = 256f / TileSize;
        float targetDenseX = (targetOriginY - mddf.Position.Y) * densePerYard;
        float targetDenseY = (targetOriginX - mddf.Position.X) * densePerYard;
        (float recoveredDonorX, float recoveredDonorY) = DonorHeight257Sampler.TransformDensePoint(
            targetDenseX, targetDenseY, DonorDihedralTransform.Rot90, 256f);
        Assert.Equal(u * densePerYard, recoveredDonorX, precision: 2);
        Assert.Equal(v * densePerYard, recoveredDonorY, precision: 2);

        // Verify WMO bounds Z-rebased by +45 yd and XY span swapped (30x20 -> 20x30)
        LkModfEntry modf = rotResult.WorldModelPlacements[0];
        Assert.Equal(145f, modf.BoundsMin.Z, precision: 2);
        Assert.Equal(165f, modf.BoundsMax.Z, precision: 2);
        Assert.Equal(20f, modf.BoundsMax.X - modf.BoundsMin.X, precision: 2);
        Assert.Equal(30f, modf.BoundsMax.Y - modf.BoundsMin.Y, precision: 2);

        // 2. FlipX MUST be rejected (never mirror objects!)
        bool flipResult = MapObjectTransferService.TryTransformDonorPlacements(
            donorCatalog,
            donorHeight257,
            donorTx,
            donorTy,
            0, 0,
            targetTx,
            targetTy,
            0, 0,
            16,
            DonorDihedralTransform.FlipX,
            targetHeight257,
            accumulateInto: null,
            out TileObjectPlacements? flipPlacements,
            out bool skippedMirroredFlip);

        Assert.False(flipResult);
        Assert.True(skippedMirroredFlip);
        Assert.Null(flipPlacements);

        // 3. Verify TransferAll counts SkippedMirroredDonors == 1 for a FlipX manifest match
        string tempDir = CreateTestTempDir();
        try
        {
            string manifestPath = Path.Combine(tempDir, "donor_manifest.json");
            DonorMatchManifest manifest = new(
                Version: 2,
                TargetMap: "testmap",
                CreatedUtc: DateTimeOffset.UtcNow,
                TargetTileCount: 1,
                DonorPoolCount: 1,
                MatchedExactOrHigh: 1,
                MatchedMedium: 0,
                Tiles:
                [
                    new TargetDonorMatchRow(
                        targetTx,
                        targetTy,
                        HasTargetWdl: true,
                        HasTargetPred: false,
                        HasTargetMinimap: true,
                        Best: new DonorCandidateMatch(
                            ClientRoot: tempDir,
                            ClientTag: "test",
                            DonorMap: "Azeroth",
                            DonorFormat: "StandardLK",
                            DonorTileX: donorTx,
                            DonorTileY: donorTy,
                            Transform: "FlipX",
                            HeightCorr: 0.95f,
                            HeightRmseYd: 1.0f,
                            ZScale: 1.0f,
                            ZOffset: 0f,
                            MinimapCorr: 0.90f,
                            AlbedoCorr: 0.90f,
                            CombinedScore: 0.93f,
                            Confidence: "High"),
                        TopCandidates: [])
                ]);
            File.WriteAllText(manifestPath, JsonSerializer.Serialize(manifest));

            Dictionary<(int, int), GuidedTileHeight> fusedTiles = new()
            {
                [(targetTx, targetTy)] = new GuidedTileHeight(targetTx, targetTy, targetHeight257, GuidedTileTier.DonorAdt, true),
            };

            (_, MapObjectTransferReport report) = MapObjectTransferService.TransferAll(
                "testmap",
                guideMapDir: null,
                fusedTiles,
                donorManifestPath: manifestPath,
                donorObjectMinScore: 0.85f);

            Assert.Equal(1, report.SkippedMirroredDonors);
            Assert.Equal(0, report.Tier2DonorTiles);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void Tier3_Pm4MatchedPlacementManifest_MergesCleanlyAndSuppressesDuplicatesWithin4Yd()
    {
        string tempDir = CreateTestTempDir();
        try
        {
            const int tileX = 15;
            const int tileY = 18;
            float tileOriginX = MapOrigin - (tileY * TileSize);
            float tileOriginY = MapOrigin - (tileX * TileSize);

            Vector3 existingWmoPos = new(tileOriginX - 100f, tileOriginY - 120f, 50f);
            Vector3 existingDoodadPos = new(tileOriginX - 200f, tileOriginY - 220f, 52f);

            // Existing Tier 1 placements on tile (15, 18) with UniqueIds up to 5000.
            TileObjectPlacements existing = new(
                ModelNames: [@"World\Generic\Lamp.m2"],
                WorldModelNames: [@"World\wmo\Tower.wmo"],
                ModelPlacements: [new LkMddfEntry(0, 4900, existingDoodadPos, new Vector3(0f, 0f, 15f), 1.0f)],
                WorldModelPlacements: [new LkModfEntry(0, 5000, existingWmoPos, new Vector3(0f, 0f, 90f), existingWmoPos - new Vector3(10f, 10f, 0f), existingWmoPos + new Vector3(10f, 10f, 20f), 0, 0, 0, 1.0f)],
                SourceTag: "Tier1_Authored_Obj0");

            // Tier 3 manifest with:
            // 1. Duplicate WMO 2.5 yd away (slash + case variation) -> MUST BE SUPPRESSED!
            // 2. Duplicate doodad 3.9 yd away -> MUST BE SUPPRESSED!
            // 3. New WMO 12 yd away -> MUST BE MERGED with UniqueId > 5000!
            // 4. New doodad 25 yd away -> MUST BE MERGED with UniqueId > 5000!
            Pm4MatchedPlacementManifest manifest = new(
                TargetMap: "development",
                TotalEntries: 4,
                Entries:
                [
                    new Pm4MatchedPlacementEntry(
                        tileX, tileY,
                        ModelPath: "world/wmo/TOWER.wmo",
                        AssetKind: "wmo",
                        PositionX: existingWmoPos.X + 2.5f, PositionY: existingWmoPos.Y, PositionZ: existingWmoPos.Z,
                        RotationX: 0f, RotationY: 0f, RotationZ: 90f,
                        Scale: 1.0f,
                        BoundsMinX: existingWmoPos.X - 8f, BoundsMinY: existingWmoPos.Y - 8f, BoundsMinZ: existingWmoPos.Z,
                        BoundsMaxX: existingWmoPos.X + 12f, BoundsMaxY: existingWmoPos.Y + 12f, BoundsMaxZ: existingWmoPos.Z + 20f,
                        Score: 0.94f, DoodadSet: 0, NameSet: 0, Pm4Ck24: 0x123456),
                    new Pm4MatchedPlacementEntry(
                        tileX, tileY,
                        ModelPath: "world/generic/lamp.m2",
                        AssetKind: "m2",
                        PositionX: existingDoodadPos.X, PositionY: existingDoodadPos.Y + 3.9f, PositionZ: existingDoodadPos.Z,
                        RotationX: 0f, RotationY: 0f, RotationZ: 15f,
                        Scale: 1.0f,
                        BoundsMinX: 0f, BoundsMinY: 0f, BoundsMinZ: 0f,
                        BoundsMaxX: 0f, BoundsMaxY: 0f, BoundsMaxZ: 0f,
                        Score: 0.91f),
                    new Pm4MatchedPlacementEntry(
                        tileX, tileY,
                        ModelPath: @"World\wmo\Barn.wmo",
                        AssetKind: "wmo",
                        PositionX: existingWmoPos.X - 12f, PositionY: existingWmoPos.Y - 12f, PositionZ: 55f,
                        RotationX: 0f, RotationY: 0f, RotationZ: 180f,
                        Scale: 1.0f,
                        BoundsMinX: existingWmoPos.X - 24f, BoundsMinY: existingWmoPos.Y - 24f, BoundsMinZ: 55f,
                        BoundsMaxX: existingWmoPos.X, BoundsMaxY: existingWmoPos.Y, BoundsMaxZ: 75f,
                        Score: 0.89f, DoodadSet: 3, NameSet: 2, Pm4Ck24: 0xABCDEF),
                    new Pm4MatchedPlacementEntry(
                        tileX, tileY,
                        ModelPath: @"World\Generic\Well.m2",
                        AssetKind: "m2",
                        PositionX: existingDoodadPos.X - 25f, PositionY: existingDoodadPos.Y, PositionZ: 53f,
                        RotationX: 0f, RotationY: 0f, RotationZ: 45f,
                        Scale: 1.1f,
                        BoundsMinX: 0f, BoundsMinY: 0f, BoundsMinZ: 0f,
                        BoundsMaxX: 0f, BoundsMaxY: 0f, BoundsMaxZ: 0f,
                        Score: 0.87f),
                ]);

            string manifestPath = Path.Combine(tempDir, "pm4_placements.json");
            File.WriteAllText(manifestPath, JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true }));

            Pm4MatchedPlacementManifest loaded = MapObjectTransferService.LoadPm4PlacementManifest(manifestPath);
            Assert.Equal("development", loaded.TargetMap);
            Assert.Equal(4, loaded.Entries.Count);

            Dictionary<(int, int), TileObjectPlacements> byTile = new()
            {
                [(tileX, tileY)] = existing,
            };

            int tier3Count = MapObjectTransferService.MergeTier3Pm4Manifest(loaded, [(tileX, tileY)], byTile);
            Assert.Equal(1, tier3Count);

            TileObjectPlacements merged = byTile[(tileX, tileY)];
            Assert.Equal("Tier1_Authored_Obj0+Tier3_PM4", merged.SourceTag);

            // 1 existing + 1 new doodad (duplicate suppressed); 1 existing + 1 new WMO (duplicate suppressed)
            Assert.Equal(2, merged.ModelPlacements.Count);
            Assert.Equal(2, merged.WorldModelPlacements.Count);
            Assert.Equal(2, merged.ModelNames.Count);
            Assert.Equal(2, merged.WorldModelNames.Count);

            // Newly merged entries must carry UniqueIds strictly above existing max (5000)
            LkModfEntry newWmo = merged.WorldModelPlacements[1];
            LkMddfEntry newDoodad = merged.ModelPlacements[1];
            Assert.True(newWmo.UniqueId > 5000, $"Expected UniqueId > 5000, got {newWmo.UniqueId}");
            Assert.True(newDoodad.UniqueId > 5000, $"Expected UniqueId > 5000, got {newDoodad.UniqueId}");
            Assert.NotEqual(newWmo.UniqueId, newDoodad.UniqueId);
            Assert.Equal((ushort)3, newWmo.DoodadSet);
            Assert.Equal((ushort)2, newWmo.NameSet);
            Assert.Equal(@"World\wmo\Barn.wmo", merged.WorldModelNames[newWmo.NameId]);
            Assert.Equal(@"World\Generic\Well.m2", merged.ModelNames[newDoodad.NameId]);
        }
        finally
        {
            CleanupTestTempDir(tempDir);
        }
    }

    [Fact]
    public void RenumberMapWideUniqueIds_AssignsSequentialMapWideIdsAndPreservesAuthenticTier1()
    {
        Vector3 pos = new(100f, 200f, 50f);
        Dictionary<(int, int), TileObjectPlacements> byTile = new()
        {
            [(0, 0)] = new(
                ModelNames: [@"a.m2"], WorldModelNames: [@"a.wmo"],
                ModelPlacements: [new LkMddfEntry(0, 4900, pos, Vector3.Zero, 1f)],
                WorldModelPlacements: [new LkModfEntry(0, 5000, pos, Vector3.Zero, pos - Vector3.One, pos + Vector3.One, 0, 0, 0, 1f)],
                SourceTag: "Tier1_Authored_Obj0"),
            [(1, 0)] = new(
                ModelNames: [@"b.m2"], WorldModelNames: [],
                ModelPlacements: [new LkMddfEntry(0, 1, pos, Vector3.Zero, 1f), new LkMddfEntry(0, 2, pos, Vector3.Zero, 1f)],
                WorldModelPlacements: [],
                SourceTag: "Tier2_Donor"),
            [(0, 1)] = new(
                ModelNames: [], WorldModelNames: [@"c.wmo"],
                ModelPlacements: [],
                WorldModelPlacements: [new LkModfEntry(0, 1, pos, Vector3.Zero, pos - Vector3.One, pos + Vector3.One, 0, 0, 0, 1f), new LkModfEntry(0, 3, pos, Vector3.Zero, pos - Vector3.One, pos + Vector3.One, 0, 0, 0, 1f)],
                SourceTag: "Tier3_PM4"),
            [(1, 1)] = new(
                ModelNames: [@"d.m2"], WorldModelNames: [],
                ModelPlacements: [new LkMddfEntry(0, 6000, pos, Vector3.Zero, 1f), new LkMddfEntry(0, 1, pos, Vector3.Zero, 1f)],
                WorldModelPlacements: [],
                SourceTag: "Tier1_Authored_Obj0+Tier2_Donor"),
        };

        int reassigned = MapObjectTransferService.RenumberMapWideUniqueIds(byTile);

        Assert.Equal(5, reassigned);
        List<int> allIds = byTile.Values
            .SelectMany(p => p.ModelPlacements.Select(static m => m.UniqueId)
                .Concat(p.WorldModelPlacements.Select(static w => w.UniqueId)))
            .ToList();
        Assert.Equal(allIds.Count, allIds.Distinct().Count());
        Assert.Contains(4900, allIds);
        Assert.Contains(5000, allIds);
        Assert.Contains(6000, allIds);
        Assert.Equal(6001, byTile[(1, 0)].ModelPlacements[0].UniqueId);
        Assert.Equal(6002, byTile[(1, 0)].ModelPlacements[1].UniqueId);
        Assert.Equal(6003, byTile[(0, 1)].WorldModelPlacements[0].UniqueId);
        Assert.Equal(6004, byTile[(0, 1)].WorldModelPlacements[1].UniqueId);
        Assert.Equal(6000, byTile[(1, 1)].ModelPlacements[0].UniqueId);
        Assert.Equal(6005, byTile[(1, 1)].ModelPlacements[1].UniqueId);
    }

    private static void WriteSyntheticObj0Adt(
        string path,
        IReadOnlyList<string> modelNames,
        IReadOnlyList<string> worldModelNames,
        IReadOnlyList<LkMddfEntry> mddfEntries,
        IReadOnlyList<(LkModfEntry Entry, ushort RawScale)> modfEntries)
    {
        using FileStream fs = File.Create(path);
        using BinaryWriter bw = new(fs, Encoding.ASCII, leaveOpen: true);

        byte[] mver = new byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(mver, 18);
        WriteChunk(bw, "MVER", mver);

        WriteChunk(bw, "MMDX", BuildStringBlock(modelNames, out byte[] mmid));
        WriteChunk(bw, "MMID", mmid);
        WriteChunk(bw, "MWMO", BuildStringBlock(worldModelNames, out byte[] mwid));
        WriteChunk(bw, "MWID", mwid);

        byte[] mddf = new byte[mddfEntries.Count * 36];
        for (int i = 0; i < mddfEntries.Count; i++)
        {
            LkMddfEntry p = mddfEntries[i];
            int off = i * 36;
            BinaryPrimitives.WriteInt32LittleEndian(mddf.AsSpan(off), p.NameId);
            BinaryPrimitives.WriteInt32LittleEndian(mddf.AsSpan(off + 4), p.UniqueId);
            BinaryPrimitives.WriteSingleLittleEndian(mddf.AsSpan(off + 8), MapOrigin - p.Position.Y);
            BinaryPrimitives.WriteSingleLittleEndian(mddf.AsSpan(off + 12), p.Position.Z);
            BinaryPrimitives.WriteSingleLittleEndian(mddf.AsSpan(off + 16), MapOrigin - p.Position.X);
            BinaryPrimitives.WriteSingleLittleEndian(mddf.AsSpan(off + 20), p.Rotation.X);
            BinaryPrimitives.WriteSingleLittleEndian(mddf.AsSpan(off + 24), p.Rotation.Z);
            BinaryPrimitives.WriteSingleLittleEndian(mddf.AsSpan(off + 28), p.Rotation.Y);
            BinaryPrimitives.WriteUInt16LittleEndian(mddf.AsSpan(off + 32), (ushort)MathF.Round(p.Scale * 1024f));
            BinaryPrimitives.WriteUInt16LittleEndian(mddf.AsSpan(off + 34), 0);
        }
        WriteChunk(bw, "MDDF", mddf);

        byte[] modf = new byte[modfEntries.Count * 64];
        for (int i = 0; i < modfEntries.Count; i++)
        {
            (LkModfEntry p, ushort rawScale) = modfEntries[i];
            int off = i * 64;
            BinaryPrimitives.WriteInt32LittleEndian(modf.AsSpan(off), p.NameId);
            BinaryPrimitives.WriteInt32LittleEndian(modf.AsSpan(off + 4), p.UniqueId);
            BinaryPrimitives.WriteSingleLittleEndian(modf.AsSpan(off + 8), MapOrigin - p.Position.Y);
            BinaryPrimitives.WriteSingleLittleEndian(modf.AsSpan(off + 12), p.Position.Z);
            BinaryPrimitives.WriteSingleLittleEndian(modf.AsSpan(off + 16), MapOrigin - p.Position.X);
            BinaryPrimitives.WriteSingleLittleEndian(modf.AsSpan(off + 20), p.Rotation.X);
            BinaryPrimitives.WriteSingleLittleEndian(modf.AsSpan(off + 24), p.Rotation.Z);
            BinaryPrimitives.WriteSingleLittleEndian(modf.AsSpan(off + 28), p.Rotation.Y);
            BinaryPrimitives.WriteSingleLittleEndian(modf.AsSpan(off + 32), MapOrigin - p.BoundsMax.Y);
            BinaryPrimitives.WriteSingleLittleEndian(modf.AsSpan(off + 36), p.BoundsMin.Z);
            BinaryPrimitives.WriteSingleLittleEndian(modf.AsSpan(off + 40), MapOrigin - p.BoundsMax.X);
            BinaryPrimitives.WriteSingleLittleEndian(modf.AsSpan(off + 44), MapOrigin - p.BoundsMin.Y);
            BinaryPrimitives.WriteSingleLittleEndian(modf.AsSpan(off + 48), p.BoundsMax.Z);
            BinaryPrimitives.WriteSingleLittleEndian(modf.AsSpan(off + 52), MapOrigin - p.BoundsMin.X);
            BinaryPrimitives.WriteUInt16LittleEndian(modf.AsSpan(off + 56), p.Flags);
            BinaryPrimitives.WriteUInt16LittleEndian(modf.AsSpan(off + 58), p.DoodadSet);
            BinaryPrimitives.WriteUInt16LittleEndian(modf.AsSpan(off + 60), p.NameSet);
            BinaryPrimitives.WriteUInt16LittleEndian(modf.AsSpan(off + 62), rawScale);
        }
        WriteChunk(bw, "MODF", modf);
    }

    private static byte[] BuildStringBlock(IReadOnlyList<string> names, out byte[] offsets)
    {
        offsets = new byte[names.Count * 4];
        using MemoryStream ms = new();
        for (int i = 0; i < names.Count; i++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(offsets.AsSpan(i * 4), (uint)ms.Position);
            byte[] utf8 = Encoding.UTF8.GetBytes(names[i]);
            ms.Write(utf8, 0, utf8.Length);
            ms.WriteByte(0);
        }
        return ms.ToArray();
    }

    private static void WriteChunk(BinaryWriter bw, string tag, byte[] payload)
    {
        bw.Write(FourCC.FromString(tag).ToFileBytes());
        bw.Write(payload.Length);
        bw.Write(payload);
    }

    private static LkAdtData CreateMinimalLkAdt(int tileX, int tileY)
    {
        List<LkMcnkData> chunks = new(256);
        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                chunks.Add(new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    BaseHeight = 0f,
                    Heights = new float[145],
                    Normals = new byte[448],
                    PosX = MapOrigin - (tileY * TileSize) - (cy * ChunkSize),
                    PosY = MapOrigin - (tileX * TileSize) - (cx * ChunkSize),
                    PosZ = 0f,
                });
            }
        }

        return new LkAdtData
        {
            MapName = "testmap",
            TileX = tileX,
            TileY = tileY,
            Chunks = chunks,
        };
    }

    private static (int DoodadRefCount, int WmoRefCount) ReadMcnkHeaderRefCounts(byte[] adtBytes, int chunkIndex)
    {
        // Locate MCIN chunk (tag 'NICM') to find the exact MCNK file offset for chunkIndex.
        int mcinPos = adtBytes.AsSpan().IndexOf("NICM"u8);
        Assert.True(mcinPos >= 0, "MCIN chunk not found in serialized ADT.");
        int entryOff = mcinPos + 8 + (chunkIndex * 16);
        int mcnkOffset = BinaryPrimitives.ReadInt32LittleEndian(adtBytes.AsSpan(entryOff));
        Assert.True(mcnkOffset > 0, $"MCNK offset for chunk {chunkIndex} was 0.");
        int headerStart = mcnkOffset + 8;
        int nDoodadRefs = BinaryPrimitives.ReadInt32LittleEndian(adtBytes.AsSpan(headerStart + 0x10));
        int nMapObjRefs = BinaryPrimitives.ReadInt32LittleEndian(adtBytes.AsSpan(headerStart + 0x38));
        return (nDoodadRefs, nMapObjRefs);
    }

    private static float[,] CreateConstantGrid(float value)
    {
        float[,] grid = new float[257, 257];
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                grid[y, x] = value;
        return grid;
    }

    private static void AssertVector3Near(Vector3 expected, Vector3 actual, float tolerance)
    {
        Assert.InRange(MathF.Abs(expected.X - actual.X), 0f, tolerance);
        Assert.InRange(MathF.Abs(expected.Y - actual.Y), 0f, tolerance);
        Assert.InRange(MathF.Abs(expected.Z - actual.Z), 0f, tolerance);
    }

    private static string CreateTestTempDir()
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "test-tmp", $"minimaplab_objtransfer_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void CleanupTestTempDir(string dir)
    {
        if (Directory.Exists(dir))
            Directory.Delete(dir, recursive: true);
    }
}
