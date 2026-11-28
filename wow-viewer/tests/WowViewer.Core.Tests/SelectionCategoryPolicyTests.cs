using WoWViewer;

namespace WowViewer.Core.Tests;

/// <summary>
/// Spec 286 U4 regressions: deterministic category precedence, bounded evidenced tree matching,
/// explicit Unknown fallback (never inferring every M2/WMO is a tree), and exact category/color
/// agreement across header, hover, and enabled bounds inputs.
/// </summary>
public sealed class SelectionCategoryPolicyTests
{
    [Theory]
    [InlineData(@"World\Azeroth\Elwynn\PassiveDoodads\Trees\ElwynnTreeCanopy01.m2", "ElwynnTreeCanopy01.m2")]
    [InlineData(@"World/Kalimdor/Teldrassil/Shrubs/KalidarBush02.mdx", "KalidarBush02.mdx")]
    [InlineData(@"Doodads\Lordaeron\SilverpinePine03.mdx", "SilverpinePine03.mdx")]
    public void KnownTrees_ShareTreeCategoryAndDeterministicColor(string path, string modelName)
    {
        SelectionCategoryStyle first = SelectionCategoryPolicy.Resolve("M2/MDX", path, modelName);
        SelectionCategoryStyle treeBaseline = SelectionCategoryPolicy.Resolve(
            "M2/MDX",
            @"World\Azeroth\Elwynn\Trees\Oak01.m2",
            "Oak01.m2");

        Assert.Equal(SelectionSemanticCategory.Tree, first.Category);
        Assert.Equal("Tree", first.Label);
        Assert.Equal(treeBaseline.BoundsColor, first.BoundsColor);
        Assert.Equal(treeBaseline.HeaderColor, first.HeaderColor);
    }

    [Theory]
    [InlineData(@"World\Generic\Human\Passive Doodads\Lamps\StormwindStreetLamp01.m2", "StormwindStreetLamp01.m2")]
    [InlineData(@"World\Generic\Orc\Passive Doodads\Crates\OrcCrate03.mdx", "OrcCrate03.mdx")]
    [InlineData(@"Creature\ThreeHeadedHydra\Hydra.m2", "ThreeHeadedHydra.m2")]
    public void NonTreeM2Props_DoNotFalseMatchTreeAndFallBackHonestlyToUnknown(string path, string modelName)
    {
        SelectionCategoryStyle resolved = SelectionCategoryPolicy.Resolve("M2/MDX", path, modelName);

        Assert.Equal(SelectionSemanticCategory.Unknown, resolved.Category);
        Assert.Contains("Unknown", resolved.Label, StringComparison.Ordinal);
        Assert.Contains("Unknown fallback", resolved.EvidenceReason, StringComparison.Ordinal);
    }

    [Fact]
    public void ExplicitCategories_TakePrecedenceOverGenericPaths()
    {
        SelectionCategoryStyle wmo = SelectionCategoryPolicy.Resolve(
            "WMO",
            @"World\wmo\Azeroth\Buildings\TreehouseInn\TreehouseInn.wmo",
            "TreehouseInn.wmo");
        SelectionCategoryStyle npc = SelectionCategoryPolicy.Resolve(
            "NPC Spawn",
            @"Creature\Treant\Treant.m2",
            "Treant.m2",
            isNpcSpawn: true);
        SelectionCategoryStyle go = SelectionCategoryPolicy.Resolve(
            "GameObject Spawn",
            @"World\Generic\Chest01.m2",
            "Chest01.m2",
            isGameObjectSpawn: true);
        SelectionCategoryStyle pm4 = SelectionCategoryPolicy.Resolve("PM4");

        Assert.Equal(SelectionSemanticCategory.Wmo, wmo.Category);
        Assert.Equal(SelectionSemanticCategory.NpcSpawn, npc.Category);
        Assert.Equal(SelectionSemanticCategory.GameObjectSpawn, go.Category);
        Assert.Equal(SelectionSemanticCategory.Pm4, pm4.Category);
    }

    [Fact]
    public void HeaderHoverAndBoundsInputs_ResolveIdenticalCategoryAndPalette()
    {
        const string kind = "M2/MDX";
        const string path = @"World\Azeroth\Westfall\Trees\WestfallCypress01.m2";
        const string name = "WestfallCypress01.m2";

        SelectionPresentation header = SelectionPresentation.FromWorldObject(
            "Mdx:1:77",
            displayName: null,
            subname: null,
            modelName: name,
            modelPath: path,
            assetKind: kind,
            isNpcSpawn: false,
            isGameObjectSpawn: false,
            uniqueId: 77);

        SelectionCategoryStyle hover = SelectionCategoryPolicy.Resolve(kind, path, name);
        SelectionCategoryStyle bounds = SelectionCategoryPolicy.Resolve(kind, path, name, colorSpawns: true);

        Assert.Equal(header.CategoryStyle.Category, hover.Category);
        Assert.Equal(hover.Category, bounds.Category);
        Assert.Equal(header.CategoryStyle.HeaderColor, hover.HeaderColor);
        Assert.Equal(header.CategoryStyle.BoundsColor, bounds.BoundsColor);
    }
}
