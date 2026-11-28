using System.Numerics;
using WoWViewer;

namespace WowViewer.Core.Tests;

/// <summary>
/// Spec 286 U3 regressions: contextual selection identity presentation, honest asset fallback,
/// lifecycle replacement/clearing, long-name middle truncation, viewport-offset centering, and
/// absence of fabricated health/progress values.
/// </summary>
public sealed class SelectionPresentationTests
{
    [Fact]
    public void NamedEntity_UsesDisplayNameSubnameAndNoFakeHealth()
    {
        SelectionPresentation view = SelectionPresentation.FromWorldObject(
            selectionKey: "Mdx:12:4401",
            displayName: "Marshal Dughan",
            subname: "Goldshire Guard",
            modelName: "HumanMaleGuard.m2",
            modelPath: @"Creature\HumanMaleGuard\HumanMaleGuard.m2",
            assetKind: "NPC Spawn",
            isNpcSpawn: true,
            isGameObjectSpawn: false,
            uniqueId: 4401);

        Assert.True(view.HasSelection);
        Assert.False(view.IsFallbackIdentifier);
        Assert.Equal("Marshal Dughan", view.PrimaryTitle);
        Assert.Contains("<Goldshire Guard>", view.Subtitle);
        Assert.Contains("NPC", view.Subtitle);
        Assert.DoesNotContain("HP", view.Subtitle, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("%", view.Subtitle, StringComparison.Ordinal);
    }

    [Fact]
    public void UnnamedAsset_FallsBackHonestlyToModelFilenameOrFileDataId()
    {
        SelectionPresentation byPath = SelectionPresentation.FromWorldObject(
            selectionKey: "Mdx:4:108",
            displayName: null,
            subname: "NULL",
            modelName: null,
            modelPath: @"World\Azeroth\Elwynn\PassiveDoodads\Trees\ElwynnPine01.m2",
            assetKind: "M2/MDX",
            isNpcSpawn: false,
            isGameObjectSpawn: false,
            uniqueId: 108);

        Assert.True(byPath.HasSelection);
        Assert.True(byPath.IsFallbackIdentifier);
        Assert.Equal("ElwynnPine01.m2", byPath.PrimaryTitle);
        Assert.DoesNotContain("NULL", byPath.Subtitle, StringComparison.OrdinalIgnoreCase);

        SelectionPresentation byFdid = SelectionPresentation.FromWorldObject(
            selectionKey: "Mdx:5:0",
            displayName: "   ",
            subname: "<NULL>",
            modelName: "",
            modelPath: "",
            assetKind: "M2/MDX",
            isNpcSpawn: false,
            isGameObjectSpawn: false,
            fileDataId: 918273,
            uniqueId: 0);

        Assert.True(byFdid.IsFallbackIdentifier);
        Assert.Equal("FileDataID #918273", byFdid.PrimaryTitle);
    }

    [Fact]
    public void ClearingOrReplacingSelection_LeavesNoStaleIdentity()
    {
        SelectionPresentation first = SelectionPresentation.FromNamedTarget(
            "PM4:13_50:0",
            "PM4",
            "[13_50 + 13_51] Cross-Tile Whole Obj #0",
            "4 hulls");

        SelectionPresentation replaced = SelectionPresentation.FromWorldObject(
            "Wmo:2:900",
            displayName: null,
            subname: null,
            modelName: "GoldshireInn.wmo",
            modelPath: @"World\wmo\Azeroth\Buildings\GoldshireInn\GoldshireInn.wmo",
            assetKind: "WMO",
            isNpcSpawn: false,
            isGameObjectSpawn: false,
            uniqueId: 900);

        SelectionPresentation cleared = SelectionPresentation.Empty;

        Assert.NotEqual(first.SelectionKey, replaced.SelectionKey);
        Assert.Equal("GoldshireInn.wmo", replaced.PrimaryTitle);
        Assert.DoesNotContain("13_50", replaced.PrimaryTitle);
        Assert.False(cleared.HasSelection);
        Assert.Empty(cleared.PrimaryTitle);
        Assert.Empty(cleared.Subtitle);
    }

    [Theory]
    [InlineData(1920, 1080, 1.0f, 404f, 1116f)] // Left dock open (404px) + right dock open
    [InlineData(2560, 1440, 1.33f, 44f, 2300f)]
    [InlineData(3840, 2160, 2.0f, 88f, 3400f)]
    public void HeaderRect_CentersInVisibleViewportBandAndStaysInsideBounds(
        int width,
        int height,
        float scale,
        float bandLeft,
        float bandRight)
    {
        var display = new Vector2(width, height);
        var sceneBand = new UiRect(bandLeft, 28f * scale, bandRight - bandLeft, height - 90f * scale);
        UiRect bar = SelectionContextLayout.ComputeHeaderRect(
            sceneBand,
            display,
            scale,
            measuredTitleSize: new Vector2(240f * scale, 22f * scale),
            measuredSubtitleSize: new Vector2(180f * scale, 16f * scale));

        Assert.True(bar.Width > 0f && bar.Height > 0f);
        Assert.True(bar.X >= sceneBand.X);
        Assert.True(bar.Right <= sceneBand.Right + 0.5f);
        Assert.True(bar.X >= 0f && bar.Right <= display.X + 0.5f);
        Assert.True(bar.Y >= sceneBand.Y && bar.Bottom <= display.Y + 0.5f);

        float expectedCenter = sceneBand.X + sceneBand.Width * 0.5f;
        float actualCenter = bar.X + bar.Width * 0.5f;
        Assert.InRange(MathF.Abs(expectedCenter - actualCenter), 0f, 1.0f);
    }

    [Fact]
    public void TruncateMiddle_BoundsLongNamesWhileKeepingPrefixAndSuffix()
    {
        string longName = "World/Azeroth/Elwynn/PassiveDoodads/ExtremelyVerbosePrototypeAssetIdentifier_v070_Final01.m2";
        string truncated = SelectionContextLayout.TruncateMiddle(longName, 40);

        Assert.Equal(40, truncated.Length);
        Assert.StartsWith("World/Azeroth/", truncated, StringComparison.Ordinal);
        Assert.EndsWith("Final01.m2", truncated, StringComparison.Ordinal);
        Assert.Contains("...", truncated, StringComparison.Ordinal);
    }
}
