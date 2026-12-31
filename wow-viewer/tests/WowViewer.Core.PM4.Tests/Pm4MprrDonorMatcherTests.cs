using WowViewer.Core.PM4.Matching;
using WowViewer.Core.PM4.Models;

namespace WowViewer.Core.PM4.Tests;

public class Pm4MprrDonorMatcherTests
{
    private static readonly Pm4D4Transform[] AllD4Transforms =
    [
        Pm4D4Transform.Rot0,
        Pm4D4Transform.Rot90,
        Pm4D4Transform.Rot180,
        Pm4D4Transform.Rot270,
        Pm4D4Transform.FlipRot0,
        Pm4D4Transform.FlipRot90,
        Pm4D4Transform.FlipRot180,
        Pm4D4Transform.FlipRot270,
    ];

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(8)]
    public void D4Transform_InverseRoundTripAndBijection_HoldForAllEightTransforms(int size)
    {
        foreach (Pm4D4Transform t in AllD4Transforms)
        {
            Pm4D4Transform inv = t.Inverse();
            Assert.Equal(t, inv.Inverse());

            HashSet<(int X, int Y)> seen = [];
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    (int tx, int ty) = t.TransformCoords(x, y, size);
                    Assert.InRange(tx, 0, size - 1);
                    Assert.InRange(ty, 0, size - 1);
                    Assert.True(seen.Add((tx, ty)), $"Duplicate output ({tx},{ty}) for {t} on size {size}.");

                    Assert.Equal((x, y), inv.TransformCoords(tx, ty, size));
                    (int ix, int iy) = inv.TransformCoords(x, y, size);
                    Assert.Equal((x, y), t.TransformCoords(ix, iy, size));
                }
            }

            Assert.Equal(size * size, seen.Count);
        }
    }

    [Fact]
    public void D4Transform_IsReflection_ReturnsExactFourTrueAndFourFalse()
    {
        Pm4D4Transform[] reflections = AllD4Transforms.Where(static t => t.IsReflection()).ToArray();
        Pm4D4Transform[] rotations = AllD4Transforms.Where(static t => !t.IsReflection()).ToArray();

        Assert.Equal(4, reflections.Length);
        Assert.Equal(4, rotations.Length);
        Assert.Equal(
            [Pm4D4Transform.Rot0, Pm4D4Transform.Rot90, Pm4D4Transform.Rot180, Pm4D4Transform.Rot270],
            rotations);
        Assert.Equal(
            [Pm4D4Transform.FlipRot0, Pm4D4Transform.FlipRot90, Pm4D4Transform.FlipRot180, Pm4D4Transform.FlipRot270],
            reflections);
    }

    [Fact]
    public void D4Transform_InvalidSizeOrValue_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Pm4D4Transform.Rot0.TransformCoords(0, 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => Pm4D4Transform.Rot0.TransformCoords(0, 0, -3));
        Assert.Throws<ArgumentOutOfRangeException>(() => ((Pm4D4Transform)99).TransformCoords(0, 0, 4));
        Assert.Throws<ArgumentOutOfRangeException>(() => ((Pm4D4Transform)99).Inverse());
    }

    [Fact]
    public void FromMprrFlags_MapsAllChannelsAndComputesActiveFractionCorrectly()
    {
        const int side = Pm4MprrTileFeatures.MprrGridSize;
        byte[] flags = new byte[side * side];

        // Fill distinct 256x256 / 128x128 subregions (with downsampleSize = 4, each cell is 128x128).
        FillRect(flags, 0, 0, 127, 127, 0x03);     // walkable only (not active)
        FillRect(flags, 128, 0, 255, 127, 0x05);   // steep only
        FillRect(flags, 256, 0, 383, 127, 0x09);   // liquid only
        FillRect(flags, 384, 0, 511, 127, 0x11);   // cover only
        FillRect(flags, 0, 128, 127, 255, 0x19);   // liquid + cover
        FillRect(flags, 128, 128, 255, 255, 0x29); // liquid + cover (0x20 bit)
        FillRect(flags, 256, 128, 383, 255, 0x01); // unmapped (not active)

        Pm4MprrTileFeatures features = Pm4MprrTileFeatures.FromMprrFlags("testMap", 3, 7, flags, downsampleSize: 4);

        Assert.Equal("testMap", features.MapName);
        Assert.Equal(3, features.TileX);
        Assert.Equal(7, features.TileY);
        Assert.Equal(4, features.Size);

        // Cell (0,0) = 0x03
        AssertChannels(features, 0, 0, steep: 0f, liquid: 0f, cover: 0f, walkable: 1f);
        // Cell (1,0) = 0x05
        AssertChannels(features, 1, 0, steep: 1f, liquid: 0f, cover: 0f, walkable: 0f);
        // Cell (2,0) = 0x09
        AssertChannels(features, 2, 0, steep: 0f, liquid: 1f, cover: 0f, walkable: 0f);
        // Cell (3,0) = 0x11
        AssertChannels(features, 3, 0, steep: 0f, liquid: 0f, cover: 1f, walkable: 0f);
        // Cell (0,1) = 0x19
        AssertChannels(features, 0, 1, steep: 0f, liquid: 1f, cover: 1f, walkable: 0f);
        // Cell (1,1) = 0x29
        AssertChannels(features, 1, 1, steep: 0f, liquid: 1f, cover: 1f, walkable: 0f);
        // Cell (2,1) = 0x01
        AssertChannels(features, 2, 1, steep: 0f, liquid: 0f, cover: 0f, walkable: 0f);
        // Cell (3,1) = 0x00
        AssertChannels(features, 3, 1, steep: 0f, liquid: 0f, cover: 0f, walkable: 0f);

        // 5 active cells out of 16 (0x05, 0x09, 0x11, 0x19, 0x29). 0x03 walkable-only is excluded.
        Assert.Equal(5f / 16f, features.ActiveFraction, 5);
    }

    [Fact]
    public void FromBlocks_MatchesFromMprrFlagsAndIgnoresNonLeafAndUnorderedBounds()
    {
        const int side = Pm4MprrTileFeatures.MprrGridSize;
        byte[] expectedFlags = new byte[side * side];
        FillRect(expectedFlags, 0, 0, 63, 63, 0x05);
        FillRect(expectedFlags, 128, 0, 191, 63, 0x19);
        FillRect(expectedFlags, 0, 128, 127, 255, 0x03);
        FillRect(expectedFlags, 256, 256, 383, 383, 0x29);

        MprrBlock16[] blocks =
        [
            MakeBlock(0, 0x05, 0, 0, 63, 63, MprrBlockKind.Leaf),
            MakeBlock(1, 0x19, 128, 0, 191, 63, MprrBlockKind.FlaggedVariant),
            MakeBlock(2, 0x03, 0, 128, 127, 255, MprrBlockKind.Leaf),
            MakeBlock(3, 0x29, 256, 256, 383, 383, MprrBlockKind.FlaggedVariant),
            // Must be ignored: internal quadtree node
            MakeBlock(4, 0x05, 384, 0, 511, 127, MprrBlockKind.InternalQuadtree),
            // Must be ignored: unordered X bounds
            MakeBlock(5, 0x09, 300, 0, 200, 63, MprrBlockKind.Leaf),
            // Must be ignored: out-of-range Y bound
            MakeBlock(6, 0x09, 0, 0, 63, 512, MprrBlockKind.Leaf),
        ];

        Pm4MprrTileFeatures fromFlags = Pm4MprrTileFeatures.FromMprrFlags("map", 1, 2, expectedFlags, downsampleSize: 16);
        Pm4MprrTileFeatures fromBlocks = Pm4MprrTileFeatures.FromBlocks("map", 1, 2, blocks, downsampleSize: 16);

        Assert.Equal(fromFlags.ActiveFraction, fromBlocks.ActiveFraction, 6);
        Assert.Equal(fromFlags.Steep, fromBlocks.Steep);
        Assert.Equal(fromFlags.Liquid, fromBlocks.Liquid);
        Assert.Equal(fromFlags.ObjectCover, fromBlocks.ObjectCover);
        Assert.Equal(fromFlags.Walkable, fromBlocks.Walkable);
    }

    [Fact]
    public void Downsample_PreservesActiveFractionAcrossShrinkIdentityAndGrow()
    {
        const int side = Pm4MprrTileFeatures.MprrGridSize;
        byte[] flags = new byte[side * side];
        FillRect(flags, 0, 0, 127, 127, 0x05);
        FillRect(flags, 256, 256, 319, 319, 0x19);

        Pm4MprrTileFeatures base64 = Pm4MprrTileFeatures.FromMprrFlags("map", 0, 0, flags, downsampleSize: 64);
        Pm4MprrTileFeatures same64 = Pm4MprrDonorMatcher.Downsample(base64, 64);
        Pm4MprrTileFeatures down16 = Pm4MprrDonorMatcher.Downsample(base64, 16);
        Pm4MprrTileFeatures down4 = Pm4MprrDonorMatcher.Downsample(down16, 4);
        Pm4MprrTileFeatures up32 = Pm4MprrDonorMatcher.Downsample(down16, 32);

        Assert.Same(base64, same64);
        Assert.Equal(base64.ActiveFraction, down16.ActiveFraction);
        Assert.Equal(base64.ActiveFraction, down4.ActiveFraction);
        Assert.Equal(base64.ActiveFraction, up32.ActiveFraction);
        Assert.Equal(16, down16.Size);
        Assert.Equal(4, down4.Size);
        Assert.Equal(32, up32.Size);
    }

    [Fact]
    public void ComputeWeightedScore_ExcludesEmptyChannelsAndReturnsZeroForAllEmpty()
    {
        Pm4MprrMatchOptions options = new(
            SteepWeight: 0.35f,
            LiquidWeight: 0.30f,
            CoverWeight: 0.25f,
            WalkableWeight: 0.10f);

        // All-empty returns 0 across score and channels.
        Pm4MprrTileFeatures emptyA = CreateEmptyTile("a", 0, 0, size: 4);
        Pm4MprrTileFeatures emptyB = CreateEmptyTile("b", 0, 0, size: 4);
        var emptyResult = Pm4MprrDonorMatcher.ComputeWeightedScore(emptyA, emptyB, Pm4D4Transform.Rot0, options);
        Assert.Equal(0f, emptyResult.Score);
        Assert.Equal(0f, emptyResult.SteepIoU);
        Assert.Equal(0f, emptyResult.LiquidIoU);
        Assert.Equal(0f, emptyResult.CoverIoU);
        Assert.Equal(0f, emptyResult.WalkableIoU);

        // Empty liquid channel must NOT dilute an otherwise perfect score.
        Pm4MprrTileFeatures targetNoLiquid = CreateTile(
            "t", 0, 0, 4,
            steep: [1f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f],
            liquid: new float[16],
            cover: [0f, 1f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f],
            walkable: [0f, 0f, 1f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f],
            activeFraction: 0.5f);

        var noLiquidPerfect = Pm4MprrDonorMatcher.ComputeWeightedScore(
            targetNoLiquid, targetNoLiquid, Pm4D4Transform.Rot0, options);
        Assert.Equal(1f, noLiquidPerfect.Score, 5);
        Assert.Equal(1f, noLiquidPerfect.SteepIoU, 5);
        Assert.Equal(0f, noLiquidPerfect.LiquidIoU, 5);
        Assert.Equal(1f, noLiquidPerfect.CoverIoU, 5);
        Assert.Equal(1f, noLiquidPerfect.WalkableIoU, 5);

        // Empty liquid AND walkable channels with partial steep (IoU = 0.5) and exact cover (IoU = 1.0):
        // score = (0.35 * 0.5 + 0.25 * 1.0) / (0.35 + 0.25) = 0.425 / 0.60
        Pm4MprrTileFeatures partialTarget = CreateTile(
            "t", 0, 0, 2,
            steep: [1f, 0f, 0f, 0f],
            liquid: new float[4],
            cover: [0f, 1f, 0f, 0f],
            walkable: new float[4],
            activeFraction: 0.5f);
        Pm4MprrTileFeatures partialDonor = CreateTile(
            "d", 0, 0, 2,
            steep: [1f, 1f, 0f, 0f],
            liquid: new float[4],
            cover: [0f, 1f, 0f, 0f],
            walkable: new float[4],
            activeFraction: 0.5f);

        var partialResult = Pm4MprrDonorMatcher.ComputeWeightedScore(
            partialTarget, partialDonor, Pm4D4Transform.Rot0, options);
        float expectedScore = (0.35f * 0.5f + 0.25f * 1f) / (0.35f + 0.25f);
        Assert.Equal(expectedScore, partialResult.Score, 5);
        Assert.Equal(0.5f, partialResult.SteepIoU, 5);
        Assert.Equal(1f, partialResult.CoverIoU, 5);

        // One-sided liquid channel IS active (maxSum > 0) and contributes 0 IoU to the denominator.
        Pm4MprrTileFeatures donorWithLiquid = partialDonor with { Liquid = [1f, 0f, 0f, 0f] };
        var oneSidedLiquid = Pm4MprrDonorMatcher.ComputeWeightedScore(
            partialTarget, donorWithLiquid, Pm4D4Transform.Rot0, options);
        float expectedDiluted = (0.35f * 0.5f + 0.30f * 0f + 0.25f * 1f) / (0.35f + 0.30f + 0.25f);
        Assert.Equal(expectedDiluted, oneSidedLiquid.Score, 5);
        Assert.Equal(0f, oneSidedLiquid.LiquidIoU, 5);

        // Mismatched feature sizes fail explicitly.
        Assert.Throws<ArgumentException>(() =>
            Pm4MprrDonorMatcher.ComputeWeightedScore(emptyA, partialTarget, Pm4D4Transform.Rot0, options));
    }

    [Theory]
    [InlineData(Pm4D4Transform.Rot0)]
    [InlineData(Pm4D4Transform.Rot90)]
    [InlineData(Pm4D4Transform.Rot180)]
    [InlineData(Pm4D4Transform.Rot270)]
    [InlineData(Pm4D4Transform.FlipRot0)]
    [InlineData(Pm4D4Transform.FlipRot90)]
    [InlineData(Pm4D4Transform.FlipRot180)]
    [InlineData(Pm4D4Transform.FlipRot270)]
    public void MatchTilesFine_RecoversExactRank1DonorAndD4Transform(Pm4D4Transform expectedTransform)
    {
        const int size = 8;
        Pm4MprrTileFeatures donor = CreateAsymmetricTile("donor_main", 12, 34, size, seed: 1);
        Pm4MprrTileFeatures distractor = CreateAsymmetricTile("donor_other", 5, 6, size, seed: 2);
        Pm4MprrTileFeatures target = TransformTile(donor, expectedTransform, "target_map", 7, 9);

        Pm4MprrMatchOptions options = new(FineResolution: size, TopK: 5, MinScore: 0.1f, AllowReflections: true);
        IReadOnlyList<Pm4MprrDonorMatch> matches = Pm4MprrDonorMatcher.MatchTilesFine(
            [target],
            [distractor, donor],
            options);

        Assert.NotEmpty(matches);
        Pm4MprrDonorMatch rank1 = matches[0];
        Assert.Equal(1, rank1.Rank);
        Assert.Equal(7, rank1.TargetTileX);
        Assert.Equal(9, rank1.TargetTileY);
        Assert.Equal("donor_main", rank1.DonorMap);
        Assert.Equal(12, rank1.DonorTileX);
        Assert.Equal(34, rank1.DonorTileY);
        Assert.Equal(expectedTransform, rank1.Transform);
        Assert.Equal(expectedTransform.IsReflection(), rank1.IsReflection);
        Assert.Equal(1f, rank1.Score, 5);
    }

    [Fact]
    public void MatchTilesFine_AndMacroRegions_ExcludeSelfTileAndOverlappingSelfBlock_ButMatchShiftedCopyOnSameMap()
    {
        const int size = 8;
        Pm4MprrTileFeatures tileA = CreateAsymmetricTile("development", 5, 5, size, seed: 41);
        Pm4MprrTileFeatures tileACopy = tileA with { TileX = 9, TileY = 5 };
        Pm4MprrTileFeatures distractor = CreateAsymmetricTile("development", 12, 12, size, seed: 99);

        Pm4MprrMatchOptions fineOptions = new(FineResolution: size, TopK: 5, MinScore: 0.1f, AllowReflections: false);
        IReadOnlyList<Pm4MprrDonorMatch> fineMatches = Pm4MprrDonorMatcher.MatchTilesFine(
            [tileA],
            [tileA, distractor, tileACopy],
            fineOptions);

        Assert.NotEmpty(fineMatches);
        Assert.DoesNotContain(fineMatches, m => m.DonorMap == "development" && m.DonorTileX == 5 && m.DonorTileY == 5);
        Assert.Equal("development", fineMatches[0].DonorMap);
        Assert.Equal(9, fineMatches[0].DonorTileX);
        Assert.Equal(5, fineMatches[0].DonorTileY);
        Assert.Equal(1f, fineMatches[0].Score, 5);

        // 2x2 macro block on same map: block at (2, 2) must skip overlapping (2, 2), (3, 2), (2, 3), (3, 3)
        // and still match the shifted non-overlapping copy at (10, 10).
        const int blockTiles = 2;
        const int cellRes = 4;
        Pm4MprrTileFeatures mosaic = CreateAsymmetricTile("development", 2, 2, blockTiles * cellRes, seed: 73);
        List<Pm4MprrTileFeatures> targetBlock = SplitMosaicIntoTiles(mosaic, "development", originX: 2, originY: 2, blockTiles, cellRes);
        List<Pm4MprrTileFeatures> shiftedBlock = SplitMosaicIntoTiles(mosaic, "development", originX: 10, originY: 10, blockTiles, cellRes);
        Pm4MprrMatchOptions macroOptions = new(
            MacroBlockSize: blockTiles,
            MacroCellResolution: cellRes,
            TopK: 5,
            MinScore: 0.1f,
            MinActiveFraction: 0.01f,
            AllowReflections: false);

        IReadOnlyList<Pm4MprrMacroRegionMatch> macroMatches = Pm4MprrDonorMatcher.MatchMacroRegions(
            targetBlock,
            [.. targetBlock, .. shiftedBlock],
            macroOptions);

        Assert.NotEmpty(macroMatches);
        Assert.DoesNotContain(
            macroMatches,
            m => m.DonorMap == "development" && Math.Abs(m.DonorOriginX - 2) < blockTiles && Math.Abs(m.DonorOriginY - 2) < blockTiles);
        Assert.Equal("development", macroMatches[0].DonorMap);
        Assert.Equal(10, macroMatches[0].DonorOriginX);
        Assert.Equal(10, macroMatches[0].DonorOriginY);
        Assert.Equal(1f, macroMatches[0].Score, 5);
    }

    [Fact]
    public void MatchTilesFine_AllowReflectionsFalse_ExcludesReflectionsAndKeepsPureRotations()
    {
        const int size = 8;
        Pm4MprrTileFeatures donor = CreateAsymmetricTile("donor_main", 4, 8, size, seed: 3);
        Pm4MprrTileFeatures rotatedTarget = TransformTile(donor, Pm4D4Transform.Rot270, "target_rot", 1, 1);
        Pm4MprrTileFeatures reflectedTarget = TransformTile(donor, Pm4D4Transform.FlipRot90, "target_flip", 2, 2);

        Pm4MprrMatchOptions options = new(FineResolution: size, TopK: 8, MinScore: 0.0f, AllowReflections: false);

        IReadOnlyList<Pm4MprrDonorMatch> rotMatches = Pm4MprrDonorMatcher.MatchTilesFine([rotatedTarget], [donor], options);
        Assert.NotEmpty(rotMatches);
        Assert.Equal(Pm4D4Transform.Rot270, rotMatches[0].Transform);
        Assert.False(rotMatches[0].IsReflection);
        Assert.Equal(1f, rotMatches[0].Score, 5);

        IReadOnlyList<Pm4MprrDonorMatch> flipMatches = Pm4MprrDonorMatcher.MatchTilesFine([reflectedTarget], [donor], options);
        Assert.All(flipMatches, static m => Assert.False(m.IsReflection));
        Assert.All(flipMatches, static m => Assert.True(m.Score < 0.99f));
    }

    [Theory]
    [InlineData(Pm4D4Transform.Rot90)]
    [InlineData(Pm4D4Transform.FlipRot180)]
    public void MatchMacroRegions_RecoversExactOriginDonorMapAndD4OrientationOn3x3Mosaic(Pm4D4Transform expectedTransform)
    {
        const int blockTiles = 3;
        const int cellRes = 4;
        const int stitchedSize = blockTiles * cellRes;

        Pm4MprrTileFeatures donorMosaic = CreateAsymmetricTile("donor_mosaic", 10, 20, stitchedSize, seed: 11);
        Pm4MprrTileFeatures distractorMosaic = CreateAsymmetricTile("donor_noise", 0, 0, stitchedSize, seed: 29);
        Pm4MprrTileFeatures targetMosaic = TransformTile(donorMosaic, expectedTransform, "target_map", 2, 5);

        List<Pm4MprrTileFeatures> donorTiles =
        [
            .. SplitMosaicIntoTiles(donorMosaic, "donor_mosaic", originX: 10, originY: 20, blockTiles, cellRes),
            .. SplitMosaicIntoTiles(distractorMosaic, "donor_noise", originX: 0, originY: 0, blockTiles, cellRes),
        ];
        List<Pm4MprrTileFeatures> targetTiles =
            SplitMosaicIntoTiles(targetMosaic, "target_map", originX: 2, originY: 5, blockTiles, cellRes);

        Pm4MprrMatchOptions options = new(
            MacroBlockSize: blockTiles,
            MacroCellResolution: cellRes,
            TopK: 5,
            MinScore: 0.1f,
            MinActiveFraction: 0.01f,
            AllowReflections: true);

        IReadOnlyList<Pm4MprrMacroRegionMatch> matches = Pm4MprrDonorMatcher.MatchMacroRegions(
            targetTiles,
            donorTiles,
            options);

        Assert.NotEmpty(matches);
        Pm4MprrMacroRegionMatch rank1 = matches[0];
        Assert.Equal(1, rank1.Rank);
        Assert.Equal(2, rank1.TargetOriginX);
        Assert.Equal(5, rank1.TargetOriginY);
        Assert.Equal(blockTiles, rank1.WidthTiles);
        Assert.Equal(blockTiles, rank1.HeightTiles);
        Assert.Equal("donor_mosaic", rank1.DonorMap);
        Assert.Equal(10, rank1.DonorOriginX);
        Assert.Equal(20, rank1.DonorOriginY);
        Assert.Equal(expectedTransform, rank1.Transform);
        Assert.Equal(expectedTransform.IsReflection(), rank1.IsReflection);
        Assert.Equal(1f, rank1.Score, 5);
    }

    [Fact]
    public void MatchTilesFine_AppliesDeterministicTieBreakingRegardlessOfInputOrder()
    {
        const int size = 4;
        // Uniform tile so all 8 D4 transforms tie at Score = 1.0.
        float[] full = Enumerable.Repeat(1f, size * size).ToArray();
        float[] zero = new float[size * size];

        Pm4MprrTileFeatures target = CreateTile("target", 0, 0, size, full, zero, zero, zero, activeFraction: 1f);
        Pm4MprrTileFeatures donorBeta = CreateTile("beta", 1, 1, size, full, zero, zero, zero, activeFraction: 1f);
        Pm4MprrTileFeatures donorAlpha10 = CreateTile("alpha", 1, 0, size, full, zero, zero, zero, activeFraction: 1f);
        Pm4MprrTileFeatures donorAlpha01 = CreateTile("alpha", 0, 1, size, full, zero, zero, zero, activeFraction: 1f);
        Pm4MprrTileFeatures donorAlpha00 = CreateTile("alpha", 0, 0, size, full, zero, zero, zero, activeFraction: 1f);

        Pm4MprrMatchOptions options = new(FineResolution: size, TopK: 10, MinScore: 0.9f, AllowReflections: true);

        IReadOnlyList<Pm4MprrDonorMatch> orderA = Pm4MprrDonorMatcher.MatchTilesFine(
            [target], [donorBeta, donorAlpha10, donorAlpha01, donorAlpha00], options);
        IReadOnlyList<Pm4MprrDonorMatch> orderB = Pm4MprrDonorMatcher.MatchTilesFine(
            [target], [donorAlpha01, donorBeta, donorAlpha00, donorAlpha10], options);

        Assert.Equal(orderA, orderB);
        Assert.Equal(10, orderA.Count);

        // First 8 ties are all alpha (0,0) across Rot0..FlipRot270.
        for (int i = 0; i < 8; i++)
        {
            Assert.Equal(i + 1, orderA[i].Rank);
            Assert.Equal("alpha", orderA[i].DonorMap);
            Assert.Equal(0, orderA[i].DonorTileX);
            Assert.Equal(0, orderA[i].DonorTileY);
            Assert.Equal(AllD4Transforms[i], orderA[i].Transform);
            Assert.Equal(1f, orderA[i].Score, 5);
        }

        // Next ties go to alpha (0,1) before (1,0) and beta.
        Assert.Equal("alpha", orderA[8].DonorMap);
        Assert.Equal(0, orderA[8].DonorTileX);
        Assert.Equal(1, orderA[8].DonorTileY);
        Assert.Equal(Pm4D4Transform.Rot0, orderA[8].Transform);
        Assert.Equal(Pm4D4Transform.Rot90, orderA[9].Transform);
    }

    [Fact]
    public void MatchTilesFine_RespectsMinScoreAndMinActiveFractionFiltering()
    {
        const int size = 4;
        Pm4MprrTileFeatures activeTarget = CreateTile(
            "t", 0, 0, size,
            steep: [1f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f],
            liquid: new float[16],
            cover: new float[16],
            walkable: new float[16],
            activeFraction: 0.25f);
        Pm4MprrTileFeatures partialDonor = CreateTile(
            "d", 1, 1, size,
            steep: [1f, 1f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f],
            liquid: new float[16],
            cover: new float[16],
            walkable: new float[16],
            activeFraction: 0.25f);
        Pm4MprrTileFeatures lowActiveDonor = partialDonor with { MapName = "low", TileX = 2, ActiveFraction = 0.005f };
        Pm4MprrTileFeatures walkableOnlyTarget = CreateTile(
            "w", 3, 3, size,
            steep: new float[16],
            liquid: new float[16],
            cover: new float[16],
            walkable: Enumerable.Repeat(1f, 16).ToArray(),
            activeFraction: 0f);

        // Score between activeTarget and partialDonor at Rot0 is 0.5f.
        IReadOnlyList<Pm4MprrDonorMatch> aboveMinScore = Pm4MprrDonorMatcher.MatchTilesFine(
            [activeTarget], [partialDonor],
            new Pm4MprrMatchOptions(FineResolution: size, MinScore: 0.49f, MinActiveFraction: 0.01f));
        Assert.NotEmpty(aboveMinScore);
        Assert.Equal(0.5f, aboveMinScore[0].Score, 5);

        IReadOnlyList<Pm4MprrDonorMatch> belowMinScore = Pm4MprrDonorMatcher.MatchTilesFine(
            [activeTarget], [partialDonor],
            new Pm4MprrMatchOptions(FineResolution: size, MinScore: 0.51f, MinActiveFraction: 0.01f));
        Assert.Empty(belowMinScore);

        // MinActiveFraction filters out walkable-only targets and low-active donors.
        IReadOnlyList<Pm4MprrDonorMatch> filteredTarget = Pm4MprrDonorMatcher.MatchTilesFine(
            [walkableOnlyTarget], [partialDonor],
            new Pm4MprrMatchOptions(FineResolution: size, MinScore: 0f, MinActiveFraction: 0.01f));
        Assert.Empty(filteredTarget);

        IReadOnlyList<Pm4MprrDonorMatch> filteredDonor = Pm4MprrDonorMatcher.MatchTilesFine(
            [activeTarget], [lowActiveDonor],
            new Pm4MprrMatchOptions(FineResolution: size, MinScore: 0f, MinActiveFraction: 0.01f));
        Assert.Empty(filteredDonor);
    }

    private static void FillRect(byte[] grid, int minX, int minY, int maxX, int maxY, byte value)
    {
        const int side = Pm4MprrTileFeatures.MprrGridSize;
        int width = maxX - minX + 1;
        for (int y = minY; y <= maxY; y++)
            Array.Fill(grid, value, y * side + minX, width);
    }

    private static MprrBlock16 MakeBlock(int index, byte highFlags, ushort minX, ushort minY, ushort maxX, ushort maxY, MprrBlockKind kind)
        => new(index, Pair0Low: 0, Pair0High: (ushort)(highFlags << 8), Pair1Low: 0, Pair1High: 0, MinX: minX, MinY: minY, MaxX: maxX, MaxY: maxY, Kind: kind);

    private static void AssertChannels(Pm4MprrTileFeatures features, int x, int y, float steep, float liquid, float cover, float walkable)
    {
        int i = y * features.Size + x;
        Assert.Equal(steep, features.Steep[i], 5);
        Assert.Equal(liquid, features.Liquid[i], 5);
        Assert.Equal(cover, features.ObjectCover[i], 5);
        Assert.Equal(walkable, features.Walkable[i], 5);
    }

    private static Pm4MprrTileFeatures CreateEmptyTile(string mapName, int tileX, int tileY, int size)
    {
        int n = size * size;
        return new Pm4MprrTileFeatures(mapName, tileX, tileY, size, new float[n], new float[n], new float[n], new float[n], 0f);
    }

    private static Pm4MprrTileFeatures CreateTile(
        string mapName, int tileX, int tileY, int size,
        float[] steep, float[] liquid, float[] cover, float[] walkable, float activeFraction)
        => new(mapName, tileX, tileY, size, steep, liquid, cover, walkable, activeFraction);

    private static Pm4MprrTileFeatures CreateAsymmetricTile(string mapName, int tileX, int tileY, int size, int seed)
    {
        int count = size * size;
        float[] steep = new float[count];
        float[] liquid = new float[count];
        float[] cover = new float[count];
        float[] walkable = new float[count];

        int active = 0;
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                int i = y * size + x;
                // Deterministic asymmetric pattern with distinct quadrant mass so all 8 D4 orientations differ.
                int h = (x * 37 + y * 91 + x * y * 17 + seed * 53) & 0xFF;
                bool biasTopLeft = x < size / 2 && y < (size * 2) / 3;
                if (biasTopLeft && x <= y)
                    steep[i] = 0.5f + (h % 50) / 100f;
                if (x >= size / 3 && y < size / 2 && ((x + y + seed) % 3 == 0))
                    liquid[i] = 0.4f + (h % 60) / 100f;
                if ((x * 2 + y + seed) % 5 == 0 && x > y / 2)
                    cover[i] = 0.3f + (h % 70) / 100f;
                if ((x + y * 3 + seed) % 4 == 0)
                    walkable[i] = 0.6f + (h % 40) / 100f;

                if (steep[i] > 0f || liquid[i] > 0f || cover[i] > 0f)
                    active++;
            }
        }

        // Guarantee a unique corner marker so no accidental symmetry exists for any seed/size.
        steep[0] = 1f;
        liquid[1] = 1f;
        cover[size] = 1f;
        return new Pm4MprrTileFeatures(mapName, tileX, tileY, size, steep, liquid, cover, walkable, Math.Max(0.25f, active / (float)count));
    }

    private static Pm4MprrTileFeatures TransformTile(
        Pm4MprrTileFeatures donor, Pm4D4Transform transform, string mapName, int tileX, int tileY)
    {
        int size = donor.Size;
        int count = size * size;
        float[] steep = new float[count];
        float[] liquid = new float[count];
        float[] cover = new float[count];
        float[] walkable = new float[count];

        for (int dy = 0; dy < size; dy++)
        {
            for (int dx = 0; dx < size; dx++)
            {
                (int tx, int ty) = transform.TransformCoords(dx, dy, size);
                int di = dy * size + dx;
                int ti = ty * size + tx;
                steep[ti] = donor.Steep[di];
                liquid[ti] = donor.Liquid[di];
                cover[ti] = donor.ObjectCover[di];
                walkable[ti] = donor.Walkable[di];
            }
        }

        return new Pm4MprrTileFeatures(mapName, tileX, tileY, size, steep, liquid, cover, walkable, donor.ActiveFraction);
    }

    private static List<Pm4MprrTileFeatures> SplitMosaicIntoTiles(
        Pm4MprrTileFeatures mosaic, string mapName, int originX, int originY, int blockTiles, int cellRes)
    {
        List<Pm4MprrTileFeatures> tiles = [];
        int side = mosaic.Size;
        int cellCount = cellRes * cellRes;

        for (int by = 0; by < blockTiles; by++)
        {
            for (int bx = 0; bx < blockTiles; bx++)
            {
                float[] steep = new float[cellCount];
                float[] liquid = new float[cellCount];
                float[] cover = new float[cellCount];
                float[] walkable = new float[cellCount];
                int active = 0;

                for (int py = 0; py < cellRes; py++)
                {
                    int srcOffset = ((by * cellRes + py) * side) + (bx * cellRes);
                    int dstOffset = py * cellRes;
                    Array.Copy(mosaic.Steep, srcOffset, steep, dstOffset, cellRes);
                    Array.Copy(mosaic.Liquid, srcOffset, liquid, dstOffset, cellRes);
                    Array.Copy(mosaic.ObjectCover, srcOffset, cover, dstOffset, cellRes);
                    Array.Copy(mosaic.Walkable, srcOffset, walkable, dstOffset, cellRes);
                    for (int px = 0; px < cellRes; px++)
                    {
                        int di = dstOffset + px;
                        if (steep[di] > 0f || liquid[di] > 0f || cover[di] > 0f)
                            active++;
                    }
                }

                float activeFrac = Math.Max(0.1f, active / (float)cellCount);
                tiles.Add(new Pm4MprrTileFeatures(mapName, originX + bx, originY + by, cellRes, steep, liquid, cover, walkable, activeFrac));
            }
        }

        return tiles;
    }
}
