using System.Text.Json;
using WowViewer.Core.Population;
using WowViewer.Core.Runtime.World;
using WoWViewer.Population;
using WoWViewer.Workbench.Services.Dialogue;

namespace WowViewer.Core.Tests.Dialogue;

public sealed class DialogueSpawnPolicyTests
{
    [Fact]
    public void TryMatchSpawnForInstance_MatchesCreatureEvenWhenCanonicalModelExtensionDiffers()
    {
        var spawns = new List<WorldSpawnRecord>
        {
            new()
            {
                SpawnId = 1042,
                EntryId = 197,
                SpawnType = WorldSpawnType.Creature,
                Name = "Marshal McBride",
                Subname = "Commander",
                ModelPath = @"Creature\HumanMaleWarrior\HumanMaleWarrior.mdx",
            },
        };

        var selected = new WorldObjectInstance
        {
            SpawnId = 1042,
            SpawnEntryId = 197,
            AssetKind = "NPC Spawn",
            DisplayName = "Marshal McBride",
            ModelName = "HumanMaleWarrior.m2",
            ModelPath = @"Creature\HumanMaleWarrior\HumanMaleWarrior.m2",
        };

        bool ok = DialogueSpawnPolicy.TryMatchSpawnForInstance(in selected, spawns, out WorldSpawnRecord? matched);

        Assert.True(ok);
        Assert.NotNull(matched);
        Assert.Equal(197, matched!.EntryId);
        Assert.Equal("Marshal McBride", matched.Name);
        Assert.Equal(WorldSpawnType.Creature, matched.SpawnType);
    }

    [Fact]
    public void TryMatchSpawnForInstance_DisambiguatesCreatureAndGameObjectSharingSameSpawnGuid()
    {
        var spawns = new List<WorldSpawnRecord>
        {
            new()
            {
                SpawnId = 42,
                EntryId = 31,
                SpawnType = WorldSpawnType.GameObject,
                Name = "Wanted Poster",
                ModelPath = @"World\Generic\Human\Passive Doodads\SignPosts\WantedPoster01.m2",
            },
            new()
            {
                SpawnId = 42,
                EntryId = 68,
                SpawnType = WorldSpawnType.Creature,
                Name = "Stormwind City Guard",
                ModelPath = @"Creature\HumanMaleGuard\HumanMaleGuard.m2",
            },
        };

        var selectedNpc = new WorldObjectInstance
        {
            SpawnId = 42,
            SpawnEntryId = 68,
            AssetKind = "NPC Spawn",
            DisplayName = "Stormwind City Guard",
            ModelName = "HumanMaleGuard.m2",
            ModelPath = @"Creature\HumanMaleGuard\HumanMaleGuard.m2",
        };

        bool matchedNpc = DialogueSpawnPolicy.TryMatchSpawnForInstance(in selectedNpc, spawns, out WorldSpawnRecord? npcRecord);

        Assert.True(matchedNpc);
        Assert.NotNull(npcRecord);
        Assert.Equal(WorldSpawnType.Creature, npcRecord!.SpawnType);
        Assert.Equal(68, npcRecord.EntryId);
        Assert.Equal("Stormwind City Guard", npcRecord.Name);
    }

    [Fact]
    public void TryMatchSpawnForInstance_DoesNotMatchStaticAdtPlacementWhoseUniqueIdCollidesWithSpawnId()
    {
        var spawns = new List<WorldSpawnRecord>
        {
            new()
            {
                SpawnId = 500,
                EntryId = 68,
                SpawnType = WorldSpawnType.Creature,
                Name = "Stormwind City Guard",
            },
        };

        var staticDoodad = new WorldObjectInstance
        {
            UniqueId = 500,
            SpawnId = null,
            SpawnEntryId = null,
            AssetKind = "M2",
            ModelName = "ElwynnTree01.m2",
            ModelPath = @"World\Azeroth\Elwynn\PassiveDoodads\Trees\ElwynnTree01.m2",
        };

        bool ok = DialogueSpawnPolicy.TryMatchSpawnForInstance(in staticDoodad, spawns, out WorldSpawnRecord? matched);

        Assert.False(ok);
        Assert.Null(matched);
    }

    [Fact]
    public void TryMatchSpawnForInstance_SynthesizesSpawnFromInstanceMetadataWhenMapCacheIsEmpty()
    {
        var selectedNpc = new WorldObjectInstance
        {
            SpawnId = 777,
            SpawnEntryId = 197,
            AssetKind = "NPC Spawn",
            DisplayName = "Marshal McBride",
            Subname = "Commander",
            ModelName = "HumanMaleWarrior.m2",
            ModelPath = @"Creature\HumanMaleWarrior\HumanMaleWarrior.m2",
        };

        bool ok = DialogueSpawnPolicy.TryMatchSpawnForInstance(in selectedNpc, cachedSpawns: null, out WorldSpawnRecord? matched);

        Assert.True(ok);
        Assert.NotNull(matched);
        Assert.Equal(197, matched!.EntryId);
        Assert.Equal(777, matched.SpawnId);
        Assert.Equal(WorldSpawnType.Creature, matched.SpawnType);
        Assert.Equal("Marshal McBride", matched.Name);
        Assert.Equal("Commander", matched.Subname);
    }

    [Fact]
    public void FormatDialogueText_ReplacesLineBreaksPlaceholdersAndGenderTokens()
    {
        string raw = "Greetings, $N!$B$BStand tall, $Glord:lady;, for a $C is needed.";

        string formatted = DialogueSpawnPolicy.FormatDialogueText(raw);

        Assert.Equal("Greetings, Adventurer!\n\nStand tall, lord/lady, for a Adventurer is needed.", formatted);
    }

    [Theory]
    [InlineData("0.5.3")]
    [InlineData("3.3.5a")]
    public void ResolveFlavorFilePath_FindsShippedDialogueFlavorDatasetsFromBuildOutputDepth(string version)
    {
        string? flavorPath = DialogueSpawnPolicy.ResolveFlavorFilePath(version, datasetRoot: null, AppContext.BaseDirectory);

        Assert.False(string.IsNullOrWhiteSpace(flavorPath));
        Assert.True(File.Exists(flavorPath));

        // Verify strict version isolation: requesting 0.5.3 while pointing datasetRoot at 3.3.5a never returns 3.3.5a.
        string otherVersion = version == "0.5.3" ? "3.3.5a" : "0.5.3";
        string? conflictingRoot = DialogueSpawnPolicy.ResolvePopulationDatasetRoot(otherVersion, AppContext.BaseDirectory);
        Assert.NotNull(conflictingRoot);

        string? isolatedPath = DialogueSpawnPolicy.ResolveFlavorFilePath(version, conflictingRoot, AppContext.BaseDirectory);
        Assert.Equal(flavorPath, isolatedPath);
    }

    [Theory]
    [InlineData("0.5.3", 197)]
    [InlineData("3.3.5a", 197)]
    public void ShippedDialogueFlavorJson_DeserializesGossipAndQuestStartersForKnownNpc(string version, int entryId)
    {
        string? flavorPath = DialogueSpawnPolicy.ResolveFlavorFilePath(version, datasetRoot: null, AppContext.BaseDirectory);
        Assert.NotNull(flavorPath);

        using FileStream stream = File.OpenRead(flavorPath!);
        var data = JsonSerializer.Deserialize<EntityDialogueFlavorData>(
            stream,
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true });

        Assert.NotNull(data);
        Assert.Equal(version, data!.Version);
        Assert.True(data.CreatureGossip.TryGetValue(entryId, out List<string>? gossip) && gossip.Count > 0);
        Assert.True(data.CreatureQuestStarters.TryGetValue(entryId, out List<int>? questIds) && questIds.Count > 0);
    }

    [Fact]
    public void ResolveRoots_WhenNoDatasetOrAlphaCoreAncestorsExist_ReturnNullWithoutThrowing()
    {
        string isolatedDir = Path.Combine(Path.GetTempPath(), $"wowviewer-isolated-{Guid.NewGuid():N}");
        Directory.CreateDirectory(isolatedDir);
        try
        {
            string? populationRoot = DialogueSpawnPolicy.ResolvePopulationDatasetRoot(
                "0.5.3",
                includeDefaultRoots: false,
                isolatedDir);
            string? alphaCoreRoot = DialogueSpawnPolicy.ResolveAlphaCoreSqlRoot(
                includeDefaultRoots: false,
                isolatedDir);

            Assert.Null(populationRoot);
            Assert.Null(alphaCoreRoot);
        }
        finally
        {
            if (Directory.Exists(isolatedDir))
                Directory.Delete(isolatedDir, recursive: true);
        }
    }

    [Fact]
    public void ResolveAlphaCoreSqlRoot_FindsLibsAlphaCoreAncestorWithWorldAndDbcDatabases()
    {
        string rootDir = Path.Combine(Path.GetTempPath(), $"wowviewer-alphacore-{Guid.NewGuid():N}");
        string alphaCoreDir = Path.Combine(rootDir, "libs", "alpha-core");
        string worldDir = Path.Combine(alphaCoreDir, "etc", "databases", "world");
        string dbcDir = Path.Combine(alphaCoreDir, "etc", "databases", "dbc");
        string probeDir = Path.Combine(rootDir, "artifacts", "win-x64");
        Directory.CreateDirectory(worldDir);
        Directory.CreateDirectory(dbcDir);
        Directory.CreateDirectory(probeDir);

        try
        {
            string? resolved = DialogueSpawnPolicy.ResolveAlphaCoreSqlRoot(
                includeDefaultRoots: false,
                probeDir);

            Assert.Equal(Path.GetFullPath(alphaCoreDir), resolved);
        }
        finally
        {
            if (Directory.Exists(rootDir))
                Directory.Delete(rootDir, recursive: true);
        }
    }
}
