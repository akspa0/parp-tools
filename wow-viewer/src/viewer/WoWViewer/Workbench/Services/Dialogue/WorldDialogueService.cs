using System.Numerics;
using System.Text.Json;
using WowViewer.Core.Population;
using WoWViewer.Logging;
using WoWViewer.Population;

namespace WoWViewer.Workbench.Services.Dialogue;

/// <summary>
/// Manages world dialogue, NPC proximity-triggered ambient barks, and server-side quest metadata.
/// Enforces strict version isolation (0.5.3 Alpha-Core only, 3.3.5a TrinityCore only).
/// </summary>
public sealed class WorldDialogueService
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private EntityDialogueFlavorData? _flavorData;
    private string _loadedVersion = string.Empty;
    private string _loadedFlavorFile = string.Empty;
    private int _loadAttemptState; // 0 = idle, 1 = loading, 2 = loaded, -1 = missing/error
    private readonly Dictionary<int, DateTime> _creatureLastBarkTime = new();
    private DateTime _lastGlobalBarkTime = DateTime.MinValue;

    public bool BarksEnabled { get; set; } = true;
    public float BarkDistanceYards { get; set; } = 40.0f;
    public float PerCreatureCooldownSeconds { get; set; } = 25.0f;
    public float GlobalBarkIntervalSeconds { get; set; } = 3.0f;

    public string LoadedVersion => _loadedVersion;
    public bool HasFlavorData => _flavorData != null;
    public bool IsLoading => Volatile.Read(ref _loadAttemptState) == 1;
    public bool LoadAttempted => Volatile.Read(ref _loadAttemptState) != 0;
    public int BarkCount => _flavorData?.CreatureBarks.Count ?? 0;
    public int GossipCount => _flavorData?.CreatureGossip.Count ?? 0;
    public int QuestCount => _flavorData?.Quests.Count ?? 0;

    /// <summary>True when the loaded flavor dataset has ambient barks for this creature entry.</summary>
    public bool HasBarkFor(int creatureEntryId) =>
        _flavorData != null
        && _flavorData.CreatureBarks.TryGetValue(creatureEntryId, out var barks)
        && barks.Count > 0;

    /// <summary>
    /// Loads the flavor dataset for the given version string ("3.3.5a" or "0.5.3").
    /// </summary>
    public async Task LoadFlavorDataAsync(string version, string datasetRoot, CancellationToken cancellationToken = default)
    {
        string? flavorFile = DialogueSpawnPolicy.ResolveFlavorFilePath(version, datasetRoot);
        if (flavorFile != null
            && string.Equals(_loadedVersion, version, StringComparison.OrdinalIgnoreCase)
            && string.Equals(_loadedFlavorFile, flavorFile, StringComparison.OrdinalIgnoreCase)
            && _flavorData != null)
        {
            return;
        }

        if (flavorFile == null || !File.Exists(flavorFile))
        {
            Interlocked.Exchange(ref _loadAttemptState, -1);
            ViewerLog.Info(ViewerLog.Category.Terrain, $"[Dialogue] Flavor dataset not found for {version} (root: '{datasetRoot}')");
            return;
        }

        Interlocked.Exchange(ref _loadAttemptState, 1);
        try
        {
            await using var stream = File.OpenRead(flavorFile);
            var data = await JsonSerializer.DeserializeAsync<EntityDialogueFlavorData>(stream, JsonOpts, cancellationToken);
            if (data != null)
            {
                _flavorData = data;
                _loadedVersion = version;
                _loadedFlavorFile = flavorFile;
                _creatureLastBarkTime.Clear();
                Interlocked.Exchange(ref _loadAttemptState, 2);
                ViewerLog.Info(ViewerLog.Category.Terrain,
                    $"[Dialogue] Loaded {data.Version} flavor ({flavorFile}): {data.CreatureBarks.Count} creature barks, {data.Quests.Count} quests, {data.CreatureGossip.Count} gossip entries");
            }
            else
            {
                Interlocked.Exchange(ref _loadAttemptState, -1);
            }
        }
        catch (Exception ex)
        {
            Interlocked.Exchange(ref _loadAttemptState, -1);
            ViewerLog.Error(ViewerLog.Category.Terrain, $"[Dialogue] Error loading flavor dataset for {version}: {ex.Message}");
        }
    }

    /// <summary>
    /// Updates proximity checks against nearby NPC spawns and dispatches ambient barks to the chat service.
    /// </summary>
    public void UpdateProximityBarks(
        Vector3 cameraPos,
        IReadOnlyList<WorldSpawnRecord>? activeSpawns,
        FakeChatWindowService chatWindow)
    {
        if (!BarksEnabled || _flavorData == null || activeSpawns == null || activeSpawns.Count == 0)
            return;

        DateTime now = DateTime.UtcNow;
        if ((now - _lastGlobalBarkTime).TotalSeconds < GlobalBarkIntervalSeconds)
            return;

        float maxDistSq = BarkDistanceYards * BarkDistanceYards;

        foreach (var spawn in activeSpawns)
        {
            if (spawn.SpawnType != WorldSpawnType.Creature)
                continue;

            // Check if creature has registered ambient barks (from authentic creature_text)
            if (!_flavorData.CreatureBarks.TryGetValue(spawn.EntryId, out var barks) || barks.Count == 0)
                continue;

            // Check per-creature cooldown
            if (_creatureLastBarkTime.TryGetValue(spawn.SpawnId, out var lastTime))
            {
                if ((now - lastTime).TotalSeconds < PerCreatureCooldownSeconds)
                    continue;
            }

            // Proximity check in renderer coordinates
            var pos = SqlSpawnCoordinateConverter.ToRendererPosition(spawn.PositionWow);
            float dx = pos.X - cameraPos.X;
            float dy = pos.Y - cameraPos.Y;
            float dz = pos.Z - cameraPos.Z;
            float distSq = dx * dx + dy * dy + dz * dz;

            if (distSq > maxDistSq)
                continue;

            // Pick line from authentic creature barks
            var bark = barks[Random.Shared.Next(barks.Count)];
            string lineText = DialogueSpawnPolicy.FormatDialogueText(bark.Text);
            DialogueChatType chatType = bark.Type;

            // Dispatch bark
            chatWindow.PostNpcBark(spawn.Name, lineText, chatType);

            _lastGlobalBarkTime = now;
            _creatureLastBarkTime[spawn.SpawnId] = now;
            break; // One bark per update cycle
        }
    }

    /// <summary>
    /// Returns quests offered by the given creature entry ID.
    /// </summary>
    public IReadOnlyList<QuestTemplateRecord> GetQuestsForCreature(int entryId)
    {
        if (_flavorData == null || !_flavorData.CreatureQuestStarters.TryGetValue(entryId, out var questIds))
            return Array.Empty<QuestTemplateRecord>();

        var list = new List<QuestTemplateRecord>(questIds.Count);
        foreach (int qid in questIds)
        {
            if (_flavorData.Quests.TryGetValue(qid, out var quest))
                list.Add(quest);
        }
        return list;
    }

    /// <summary>
    /// Returns quests offered by the given gameobject entry ID.
    /// </summary>
    public IReadOnlyList<QuestTemplateRecord> GetQuestsForGameObject(int entryId)
    {
        if (_flavorData == null || !_flavorData.GameObjectQuestStarters.TryGetValue(entryId, out var questIds))
            return Array.Empty<QuestTemplateRecord>();

        var list = new List<QuestTemplateRecord>(questIds.Count);
        foreach (int qid in questIds)
        {
            if (_flavorData.Quests.TryGetValue(qid, out var quest))
                list.Add(quest);
        }
        return list;
    }

    /// <summary>
    /// Returns gossip greeting text options for the given creature entry ID.
    /// </summary>
    public IReadOnlyList<string> GetGossipForCreature(int entryId)
    {
        if (_flavorData != null && _flavorData.CreatureGossip.TryGetValue(entryId, out var gossip))
            return gossip;
        return Array.Empty<string>();
    }

    /// <summary>
    /// Returns spoken bark lines for the given creature entry ID.
    /// </summary>
    public IReadOnlyList<DialogueTextRecord> GetBarksForCreature(int entryId)
    {
        if (_flavorData != null && _flavorData.CreatureBarks.TryGetValue(entryId, out var barks))
            return barks;
        return Array.Empty<DialogueTextRecord>();
    }
}
