using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.Tests;

public sealed class DonorTextureSignalTests
{
    [Fact]
    public void ScoreBlendsJaccardWithFlagAgreement()
    {
        // Distinct ids: intersection {2,3} = 2, union {1,2,3,4} = 4 -> Jaccard 0.5.
        // Flags: (1,0,1) vs (1,0,0) -> 2 equal of 3 -> 0.6667. Mean = 0.5833.
        var score = DonorTextureSignal.Score(
            [1, 2, 3], [2, 3, 4], [1, 0, 1], [1, 0, 0]);

        Assert.NotNull(score);
        Assert.Equal(0.5833f, score.Value, 4);
    }

    [Fact]
    public void ScoreReturnsNullWhenNoTextureEvidenceExists()
    {
        Assert.Null(DonorTextureSignal.Score([], [], [], []));
        Assert.Null(DonorTextureSignal.Score([], [], [1, 0], [1, 1]));
    }

    [Fact]
    public void ScoreUsesFlagAgreementWhenIdsMatch()
    {
        // Identical ids -> Jaccard 1.0; flags (1,0) vs (1,1) -> 1 equal of 2 -> 0.5.
        var score = DonorTextureSignal.Score([7], [7, 7], [1, 0], [1, 1]);

        Assert.NotNull(score);
        Assert.Equal(0.75f, score.Value, 4);
    }

    [Fact]
    public void CombineAppliesConfiguredTextureWeight()
    {
        // height 0.25 / max 0.5 -> height term 0.5; 0.75*0.5 + 0.25*0.8 = 0.575.
        float rank = DonorTextureSignal.Combine(0.25f, 0.5f, 0.8f, 0.25f);

        Assert.Equal(0.575f, rank, 4);
    }

    [Fact]
    public void CombineRenormalizesHeightWeightWhenTextureScoreIsNull()
    {
        Assert.Equal(0.5f, DonorTextureSignal.Combine(0.25f, 0.5f, null, 0.25f), 4);
        Assert.Equal(0f, DonorTextureSignal.Combine(0.5f, 0.5f, null, 0.25f), 4);
        Assert.Equal(1f, DonorTextureSignal.Combine(0f, 0.5f, null, 0.25f), 4);
    }
}
