using System.Diagnostics;
using System.Numerics;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Text.Json;
using ImGuiNET;
using WowViewer.Core.IO.Mdx;
using WoWViewer.DataSources;
using WoWViewer.Export;
using WoWViewer.Logging;
using WoWViewer.Rendering;
using WoWViewer.Catalog;
using WoWViewer.Capture;
using WoWViewer.Population;
using WoWViewer.Terrain;
using Silk.NET.Input;
using Silk.NET.Maths;
using Silk.NET.OpenGL;
using Silk.NET.OpenGL.Extensions.ImGui;
using Silk.NET.Windowing;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WoWViewer.Terrain.Vlm;
using WowViewer.Core.IO.M2;
using WowViewer.Core.IO.M2Chunked;
using WowViewer.Core.IO.M2Era1121;
using WowViewer.Core.IO.Population;
using WowViewer.Core.M2;
using WowViewer.Core.Runtime.M2;
using WowViewer.Core.Runtime.PromoVideo;
using WowViewer.Core.Runtime.World.Visibility;
using ObjectInstance = WowViewer.Core.Runtime.World.WorldObjectInstance;
using WowViewer.Core.IO.Converters;
using WoWViewer.Workbench;
using CoreMdxCollisionSummary = WowViewer.Core.Mdx.MdxCollisionSummary;
using CoreMdxGeometryFile = WowViewer.Core.Mdx.MdxGeometryFile;
using CoreMdxSummary = WowViewer.Core.Mdx.MdxSummary;
using CorePm4DocumentReader = WowViewer.Core.PM4.Services.Pm4ResearchReader;
using Pm4CoordinateService = WowViewer.Core.PM4.Services.Pm4CoordinateService;
using WowViewer.Core.Runtime.World;
using WowViewer.Core.Runtime.World.Passes;
using WoWViewer.UI;
using WoWViewer.Workbench.Services.Dialogue;
using WowViewer.Core.Population;
using static WoWViewer.ViewerApp;

namespace WoWViewer;

/// <summary>
/// SQL world population: alpha-core spawn loading, camera-AOI streaming into the scene, the population sub-tab and game-object animation controls.
/// Extracted verbatim from <see cref="ViewerApp"/> (Epic 251 U-01). World and app state it
/// needs comes only through <see cref="IViewerAppHost"/>; the bridge members below keep the
/// names the moved code used inside ViewerApp, so no moved body was edited.
/// </summary>
internal sealed class SqlSpawnStreamingService
{
    private readonly IViewerAppHost _host;

    internal SqlSpawnStreamingService(IViewerAppHost host)
    {
        _host = host;
    }

    // Host bridge (same names as the former ViewerApp members).
    private ref Camera _camera => ref _host.Camera;
    private ref int _currentMapId => ref _host.CurrentMapId;
    private ref bool _sqlForceStreamRefresh => ref _host.SqlForceStreamRefresh;
    private ref SqlWorldPopulationService? _sqlPopulationService => ref _host.SqlPopulationService;
    private ref WorldScene? _worldScene => ref _host.WorldScene;
    private ref string? _dbcBuild => ref _host.DbcBuild;
    private ref IDataSource? _dataSource => ref _host.DataSource;
    private void DrawToolbarPopupButton(string label, string summary, string popupId, Action drawContent) => _host.DrawToolbarPopupButton(label, summary, popupId, drawContent);
    private void ExportAnimationStateJson(IAnimationController animator, int currentSeq, string currentSeqName, float seqStart, float seqEnd) => _host.ExportAnimationStateJson(animator, currentSeq, currentSeqName, seqStart, seqEnd);
    private (int tileX, int tileY) GetCameraTile() => _host.GetCameraTile();

    private readonly WorldDialogueService _dialogueService = new();
    private readonly FakeChatWindowService _chatWindow = new();
    private readonly WorldEventRegistry _eventRegistry = new();
    private int _selectedEventId = 0; // 0 = Base World Only, -1 = Show All, >0 = specific holiday event
    private (WorldSpawnType Type, int SpawnId, int EntryId)? _lastSelectedSpawnKey;
    private bool _showChatOverlay = true;
    private bool _isLoadingFlavor;

    private WorldSpawnRecord? _selectedGossipSpawn = null;

    internal WorldDialogueService DialogueService => _dialogueService;
    internal FakeChatWindowService ChatWindow => _chatWindow;
    internal WorldEventRegistry EventRegistry => _eventRegistry;
    internal IReadOnlyList<WorldSpawnRecord>? CachedMapSpawns =>
        _sqlMapSpawnsCacheMapId == _currentMapId ? _sqlMapSpawnsCache : null;

    public enum PopulationDatasetMode
    {
        Auto = 0,
        Wrath335a = 1,
        Alpha053 = 2,
        Custom = 3
    }

    private PopulationDatasetMode _datasetMode = PopulationDatasetMode.Auto;
    private string _activeVersionDetected = "3.3.5a";
    private bool _sqlAutoLoadOnMapChange = true;
    private string _sqlAlphaCoreRoot = "";
    private bool _sqlIncludeCreatures = true;
    private bool _sqlIncludeGameObjects = true;
    private int _sqlMaxSpawns = 2000;
    private float _sqlGameObjectMdxScaleMultiplier = 1.0f;
    private bool _sqlUseAoiFilter = true;
    private int _sqlAoiTileRadius = 3;
    private bool _sqlStreamWithCamera = true;
    private string _sqlSpawnStatus = "Not loaded";
    private string _sqlServiceRoot = "";
    private List<WorldSpawnRecord>? _sqlMapSpawnsCache;
    private int _sqlMapSpawnsCacheMapId = -1;
    private (int tileX, int tileY)? _sqlLastCameraTile;
    private bool _isLoadingSpawns;
    private readonly HashSet<int> _lastAppliedSpawnIds = new();
    private IReadOnlyList<WorldSpawnRecord>? _lastAppliedSpawns;
    private bool _hasLocalBarkers;
    private string _spawnFilterText = string.Empty;
    private int _selectedSpawnListIndex = -1;

    internal string DetectActiveClientVersion()
    {
        string dbcBuild = _dbcBuild ?? _host.GetCurrentCaptureBuildVersion() ?? "";
        string dsPath = _dataSource?.Name ?? "";

        if (dbcBuild.Contains("0.5.3", StringComparison.OrdinalIgnoreCase) ||
            dbcBuild.Contains("0.5.4", StringComparison.OrdinalIgnoreCase) ||
            dbcBuild.Contains("0.5.5", StringComparison.OrdinalIgnoreCase) ||
            dbcBuild.Contains("3368", StringComparison.OrdinalIgnoreCase) ||
            dbcBuild.Contains("alpha", StringComparison.OrdinalIgnoreCase) ||
            dsPath.Contains("alpha", StringComparison.OrdinalIgnoreCase) ||
            dsPath.Contains("0.5.3", StringComparison.OrdinalIgnoreCase))
        {
            return "0.5.3";
        }

        return "3.3.5a";
    }

    private DbcModelResolver? _activeDbcResolver;
    private string? _activeDbcResolverClientVersion;
    private IDataSource? _activeDbcResolverDataSource;

    private DbcModelResolver? GetOrLoadDbcModelResolver(IDataSource? dataSource, string clientVersion)
    {
        if (dataSource == null)
            return null;

        if (_activeDbcResolver != null && 
            _activeDbcResolverDataSource == dataSource && 
            string.Equals(_activeDbcResolverClientVersion, clientVersion, StringComparison.OrdinalIgnoreCase))
        {
            return _activeDbcResolver;
        }

        try
        {
            byte[]? cdiBytes = dataSource.ReadFile("DBFilesClient\\CreatureDisplayInfo.dbc")
                ?? dataSource.ReadFile("DBFilesClient/CreatureDisplayInfo.dbc")
                ?? dataSource.ReadFile("CreatureDisplayInfo.dbc");
            byte[]? cdieBytes = dataSource.ReadFile("DBFilesClient\\CreatureDisplayInfoExtra.dbc")
                ?? dataSource.ReadFile("DBFilesClient/CreatureDisplayInfoExtra.dbc")
                ?? dataSource.ReadFile("CreatureDisplayInfoExtra.dbc");
            byte[]? cmdBytes = dataSource.ReadFile("DBFilesClient\\CreatureModelData.dbc")
                ?? dataSource.ReadFile("DBFilesClient/CreatureModelData.dbc")
                ?? dataSource.ReadFile("CreatureModelData.dbc");
            byte[]? gdiBytes = dataSource.ReadFile("DBFilesClient\\GameObjectDisplayInfo.dbc")
                ?? dataSource.ReadFile("DBFilesClient/GameObjectDisplayInfo.dbc")
                ?? dataSource.ReadFile("GameObjectDisplayInfo.dbc");
            byte[]? mapBytes = dataSource.ReadFile("DBFilesClient\\Map.dbc")
                ?? dataSource.ReadFile("DBFilesClient/Map.dbc")
                ?? dataSource.ReadFile("Map.dbc");

            if (cdiBytes != null || cmdBytes != null || gdiBytes != null)
            {
                var resolver = new DbcModelResolver { PreferredClientVersion = clientVersion };
                try
                {
                    var fileList = dataSource.GetFileList();
                    if (fileList != null && fileList.Count > 0)
                    {
                        resolver.SetAvailableFiles(fileList);
                    }
                }
                catch { }

                resolver.LoadData(cdiBytes, cmdBytes, gdiBytes, mapBytes, cdieBytes);
                _activeDbcResolver = resolver;
                _activeDbcResolverClientVersion = clientVersion;
                _activeDbcResolverDataSource = dataSource;
                return resolver;
            }
        }
        catch (Exception ex)
        {
            ViewerLog.Info(ViewerLog.Category.Dbc, $"[SqlSpawnStreaming] Failed to load DBCs from data source: {ex.Message}");
        }

        return null;
    }

    internal static string? ResolveDatasetPathForVersion(string version)
    {
        string? candidate = DialogueSpawnPolicy.ResolvePopulationDatasetRoot(version);
        if (candidate != null && SqlWorldPopulationService.DetectIsJsonDataset(candidate))
            return candidate;

        return null;
    }

    internal string ResolveTargetDatasetVersion() => _datasetMode switch
    {
        PopulationDatasetMode.Alpha053 => "0.5.3",
        PopulationDatasetMode.Wrath335a => "3.3.5a",
        _ => DetectActiveClientVersion(),
    };

    internal void EnsureFlavorDataLoadedForActiveVersion(bool forceReload = false)
    {
        string targetVersion = ResolveTargetDatasetVersion();
        if (!forceReload
            && _dialogueService.HasFlavorData
            && string.Equals(_dialogueService.LoadedVersion, targetVersion, StringComparison.OrdinalIgnoreCase))
        {
            return;
        }

        if (_isLoadingFlavor || _dialogueService.IsLoading)
            return;

        if (!forceReload
            && _dialogueService.LoadAttempted
            && !_dialogueService.HasFlavorData
            && string.Equals(_activeVersionDetected, targetVersion, StringComparison.OrdinalIgnoreCase))
        {
            return;
        }

        EnsureDatasetRootConfigured();
        string datasetRoot = _sqlAlphaCoreRoot;
        _activeVersionDetected = targetVersion;
        _isLoadingFlavor = true;

        _ = Task.Run(async () =>
        {
            try
            {
                await _dialogueService.LoadFlavorDataAsync(targetVersion, datasetRoot).ConfigureAwait(false);
            }
            finally
            {
                _isLoadingFlavor = false;
            }
        });
    }

    internal void EnsureDatasetRootConfigured()
    {
        if (_datasetMode == PopulationDatasetMode.Custom)
        {
            if (string.IsNullOrWhiteSpace(_sqlAlphaCoreRoot))
                TryAutoPopulateAlphaCoreRoot();
            return;
        }

        string targetVersion = ResolveTargetDatasetVersion();

        _activeVersionDetected = targetVersion;
        string? resolved = ResolveDatasetPathForVersion(targetVersion);
        if (resolved != null)
        {
            if (!string.Equals(_sqlAlphaCoreRoot, resolved, StringComparison.OrdinalIgnoreCase))
            {
                _sqlAlphaCoreRoot = resolved;
                _sqlSpawnStatus = $"Active population dataset: {targetVersion} ({resolved})";
            }
        }
        else if (string.IsNullOrWhiteSpace(_sqlAlphaCoreRoot))
        {
            TryAutoPopulateAlphaCoreRoot();
        }
    }

    internal void TryAutoPopulateAlphaCoreRoot()
    {
        EnsureDatasetRootConfigured();
        if (!string.IsNullOrWhiteSpace(_sqlAlphaCoreRoot))
            return;

        // Fallback to alpha-core SQL roots
        string[] candidates =
        {
            Path.GetFullPath(Path.Combine(Environment.CurrentDirectory, "..", "..", "external", "alpha-core")),
            Path.GetFullPath(Path.Combine(Environment.CurrentDirectory, "external", "alpha-core")),
            Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "external", "alpha-core")),
            @"I:\parp\parp-tools\wow-viewer\libs\alpha-core"
        };

        foreach (var candidate in candidates)
        {
            string worldDir = Path.Combine(candidate, "etc", "databases", "world");
            string dbcDir = Path.Combine(candidate, "etc", "databases", "dbc");
            if (Directory.Exists(worldDir) && Directory.Exists(dbcDir))
            {
                _sqlAlphaCoreRoot = candidate;
                _sqlSpawnStatus = $"Auto-detected alpha-core SQL root: {candidate}";
                return;
            }
        }
    }

    internal void DrawSelectedSqlGameObjectAnimationControls()
    {
        if (_worldScene == null || !_worldScene.Selection.SelectedInstance.HasValue)
            return;
        if (_worldScene.Selection.SelectedObjectType != Terrain.ObjectType.Mdx)
            return;

        var inst = _worldScene.Selection.SelectedInstance.Value;
        if (!DialogueSpawnPolicy.TryMatchSpawnForInstance(in inst, CachedMapSpawns, out WorldSpawnRecord? spawn) || spawn == null)
            return;

        EnsureFlavorDataLoadedForActiveVersion();

        var mdxRenderer = _worldScene.Assets.GetMdx(inst.ModelKey);
        var animator = mdxRenderer?.Animator;

        ImGui.Separator();
        string headerTitle = spawn.SpawnType == WorldSpawnType.Creature
            ? $"SQL NPC: {spawn.Name}" + (!string.IsNullOrEmpty(spawn.Subname) ? $" <{spawn.Subname}>" : "")
            : $"SQL GameObject: {spawn.Name}";
        ImGui.TextColored(new Vector4(0.85f, 1f, 0.85f, 1f), headerTitle);
        string typeDetail = spawn.SpawnType == WorldSpawnType.Creature
            ? $"SpawnId: {spawn.SpawnId}  Entry: {spawn.EntryId}  Type: NPC"
            : $"SpawnId: {spawn.SpawnId}  Entry: {spawn.EntryId}  Type: {spawn.GameObjectType}";
        ImGui.TextDisabled(typeDetail);

        if (spawn.EventId > 0 && !string.IsNullOrEmpty(spawn.EventName))
        {
            ImGui.TextColored(new Vector4(1f, 0.72f, 0.2f, 1f), $"Holiday Event: {spawn.EventName} (ID {spawn.EventId})");
        }

        // --- Animations Section ---
        if (animator != null && animator.HasAnimation && animator.Sequences.Count > 0)
        {
            int currentSeq = animator.CurrentSequence;
            string currentSeqName = currentSeq >= 0 && currentSeq < animator.Sequences.Count
                ? animator.Sequences[currentSeq].Name
                : "None";
            if (string.IsNullOrWhiteSpace(currentSeqName))
                currentSeqName = $"Sequence {currentSeq}";

            if (ImGui.BeginCombo("##sqlgo_anim_seq", currentSeqName))
            {
                for (int s = 0; s < animator.Sequences.Count; s++)
                {
                    bool selected = s == currentSeq;
                    string seqName = animator.Sequences[s].Name;
                    if (string.IsNullOrWhiteSpace(seqName))
                        seqName = $"Sequence {s}";
                    if (ImGui.Selectable(seqName, selected))
                        animator.SetSequence(s);
                    if (selected) ImGui.SetItemDefaultFocus();
                }
                ImGui.EndCombo();
            }

            var seq = animator.Sequences[animator.CurrentSequence];
            float seqStart = seq.Time.Start;
            float seqEnd = seq.Time.End;

            bool isPlaying = animator.IsPlaying;
            string animTag = spawn.SpawnType == WorldSpawnType.Creature ? "NPC" : "GO";
            if (ImGui.Button(isPlaying ? $"Pause {animTag} Anim" : $"Play {animTag} Anim"))
                animator.IsPlaying = !isPlaying;

            ImGui.SameLine();
            if (ImGui.Button($"Stop {animTag} Anim"))
            {
                animator.IsPlaying = false;
                animator.CurrentFrame = seqStart;
            }

            ImGui.SameLine();
            if (ImGui.Button("Prev Key"))
            {
                animator.IsPlaying = false;
                animator.StepToPrevKeyframe();
            }

            ImGui.SameLine();
            if (ImGui.Button("Next Key"))
            {
                animator.IsPlaying = false;
                animator.StepToNextKeyframe();
            }

            float currentFrame = Math.Clamp(animator.CurrentFrame, seqStart, seqEnd);
            if (ImGui.SliderFloat("GO Frame", ref currentFrame, seqStart, seqEnd, "%.0f"))
            {
                animator.IsPlaying = false;
                animator.CurrentFrame = currentFrame;
            }

            ImGui.SameLine();
            if (ImGui.Button("Export JSON##GO"))
                ExportAnimationStateJson(animator, currentSeq, currentSeqName, seqStart, seqEnd);
        }

        // --- Gossip & Quests Button ---
        int gossipCount = spawn.SpawnType == WorldSpawnType.Creature ? _dialogueService.GetGossipForCreature(spawn.EntryId).Count : 0;
        int barkCount = spawn.SpawnType == WorldSpawnType.Creature ? _dialogueService.GetBarksForCreature(spawn.EntryId).Count : 0;
        int questCount = spawn.SpawnType == WorldSpawnType.Creature
            ? _dialogueService.GetQuestsForCreature(spawn.EntryId).Count
            : _dialogueService.GetQuestsForGameObject(spawn.EntryId).Count;
        int totalDialogue = gossipCount + barkCount + questCount;

        if (totalDialogue > 0)
        {
            ImGui.Separator();
            string gossipLabel = $"Gossip ({totalDialogue})##OpenGossipDock";
            if (ImGui.Button(gossipLabel))
            {
                _selectedGossipSpawn = spawn;
                _host.UiManager.OpenViewer(Workbench.ViewerPanel.Gossip);
            }
            if (ImGui.IsItemHovered())
                ImGui.SetTooltip($"Open Gossip panel in right sidebar with {gossipCount} gossip, {barkCount} barks, and {questCount} quests.");
        }
    }

    internal void PostGossipLineToChat(string sender, string rawText, DialogueChatType chatType = DialogueChatType.Say)
    {
        string formatted = DialogueSpawnPolicy.FormatDialogueText(rawText);
        if (string.IsNullOrWhiteSpace(formatted))
            return;

        _showChatOverlay = true;
        _chatWindow.IsVisible = true;
        _chatWindow.PostNpcBark(sender, formatted, chatType);
        _host.UiManager.ExpandChat();
    }

    internal void PostQuestToChat(QuestTemplateRecord quest)
    {
        string details = DialogueSpawnPolicy.FormatDialogueText(
            !string.IsNullOrWhiteSpace(quest.Details) ? quest.Details : quest.Objectives);
        string line = string.IsNullOrWhiteSpace(details)
            ? $"Quest [{quest.QuestLevel}] {quest.Title}"
            : $"Quest [{quest.QuestLevel}] {quest.Title}: {details}";

        _showChatOverlay = true;
        _chatWindow.IsVisible = true;
        _chatWindow.PostSystemMessage(line);
        _host.UiManager.ExpandChat();
    }

    internal void SelectGossipSpawnFromCurrentSelection()
    {
        WorldSpawnRecord? resolved = ResolveCurrentSelectedSpawn();
        if (resolved != null)
            _selectedGossipSpawn = resolved;
    }

    internal void SpeakSelectedCreatureGreetingInChat()
    {
        WorldSpawnRecord? spawn = GetActiveGossipSpawn();
        if (spawn == null || spawn.SpawnType != WorldSpawnType.Creature)
            return;

        EnsureFlavorDataLoadedForActiveVersion();
        var gossip = _dialogueService.GetGossipForCreature(spawn.EntryId);
        if (gossip.Count > 0)
        {
            PostGossipLineToChat(spawn.Name, gossip[0], DialogueChatType.Say);
            return;
        }

        var barks = _dialogueService.GetBarksForCreature(spawn.EntryId);
        if (barks.Count > 0)
            PostGossipLineToChat(spawn.Name, barks[0].Text, barks[0].Type);
    }

    internal void DrawGossipPanelContent()
    {
        EnsureFlavorDataLoadedForActiveVersion();

        WorldSpawnRecord? spawn = GetActiveGossipSpawn();
        if (spawn == null)
        {
            SharedUiWidgets.DrawEmptyState(
                "No Dialogue Selected",
                "Select an NPC, creature, or game object in the world (or in Map Spawns) to view its gossip, ambient barks, and offered quests.");
            return;
        }

        string headerTitle = spawn.SpawnType == WorldSpawnType.Creature
            ? $"NPC: {spawn.Name}" + (!string.IsNullOrEmpty(spawn.Subname) ? $" <{spawn.Subname}>" : "")
            : $"GameObject: {spawn.Name}";
        ImGui.TextColored(UiTokens.Success, headerTitle);
        ImGui.TextDisabled($"SpawnId: {spawn.SpawnId}  Entry: {spawn.EntryId}  Dataset: {(_dialogueService.HasFlavorData ? _dialogueService.LoadedVersion : ResolveTargetDatasetVersion())}");
        ImGui.Separator();

        if (!_dialogueService.HasFlavorData)
        {
            if (_isLoadingFlavor || _dialogueService.IsLoading)
            {
                SharedUiWidgets.DrawEmptyState(
                    "Loading Dialogue Dataset",
                    $"Loading flavor data for {ResolveTargetDatasetVersion()}...");
            }
            else
            {
                SharedUiWidgets.DrawEmptyState(
                    "Dialogue Dataset Not Loaded",
                    $"Could not locate dialogue_flavor.json for {ResolveTargetDatasetVersion()}. Verify your population dataset path in Map Spawns.");
                if (SharedUiWidgets.ActionButton("Retry Load Flavor Data##RetryFlavor", small: true))
                    EnsureFlavorDataLoadedForActiveVersion(forceReload: true);
            }
            return;
        }

        var gossipList = spawn.SpawnType == WorldSpawnType.Creature
            ? _dialogueService.GetGossipForCreature(spawn.EntryId)
            : Array.Empty<string>();
        var barks = spawn.SpawnType == WorldSpawnType.Creature
            ? _dialogueService.GetBarksForCreature(spawn.EntryId)
            : Array.Empty<DialogueTextRecord>();
        var offeredQuests = spawn.SpawnType == WorldSpawnType.Creature
            ? _dialogueService.GetQuestsForCreature(spawn.EntryId)
            : _dialogueService.GetQuestsForGameObject(spawn.EntryId);

        if (gossipList.Count == 0 && barks.Count == 0 && offeredQuests.Count == 0)
        {
            SharedUiWidgets.DrawEmptyState(
                "No Recorded Dialogue",
                $"No gossip greetings, ambient barks, or offered quests are recorded in the {_dialogueService.LoadedVersion} dataset for {spawn.Name} (Entry {spawn.EntryId}).");
            return;
        }

        if (gossipList.Count > 0 && SharedUiWidgets.SectionHeader($"NPC Gossip & Dialogue ({gossipList.Count})", defaultOpen: true, id: "GossipGreetings"))
        {
            for (int i = 0; i < gossipList.Count; i++)
            {
                string formatted = DialogueSpawnPolicy.FormatDialogueText(gossipList[i]);
                ImGui.TextWrapped($"\"{formatted}\"");
                if (SharedUiWidgets.ActionButton($"Speak in Chat##gossip_{i}", small: true))
                    PostGossipLineToChat(spawn.Name, gossipList[i], DialogueChatType.Say);
                ImGui.Spacing();
            }
        }

        if (barks.Count > 0 && SharedUiWidgets.SectionHeader($"Ambient Barks ({barks.Count})", defaultOpen: true, id: "GossipBarks"))
        {
            for (int i = 0; i < Math.Min(barks.Count, 15); i++)
            {
                var b = barks[i];
                string formattedBark = DialogueSpawnPolicy.FormatDialogueText(b.Text);
                ImGui.TextWrapped($"[{b.Type}] \"{formattedBark}\"");
                if (SharedUiWidgets.ActionButton($"Bark in Chat##bark_{i}", small: true))
                    PostGossipLineToChat(spawn.Name, b.Text, b.Type);
                ImGui.Spacing();
            }
        }

        if (offeredQuests.Count > 0 && SharedUiWidgets.SectionHeader($"Offered Quests ({offeredQuests.Count})", defaultOpen: true, id: "GossipQuests"))
        {
            for (int i = 0; i < offeredQuests.Count; i++)
            {
                var q = offeredQuests[i];
                ImGui.BulletText($"[{q.QuestLevel}] {q.Title}");
                if (!string.IsNullOrEmpty(q.Objectives))
                    ImGui.TextDisabled($"   Objectives: {DialogueSpawnPolicy.FormatDialogueText(q.Objectives)}");
                if (!string.IsNullOrEmpty(q.Details))
                {
                    ImGui.TextWrapped($"   {DialogueSpawnPolicy.FormatDialogueText(q.Details)}");
                }
                if (SharedUiWidgets.ActionButton($"Post Quest Text##q_{q.QuestId}_{i}", small: true))
                    PostQuestToChat(q);
                ImGui.Spacing();
            }
        }
    }

    private WorldSpawnRecord? ResolveCurrentSelectedSpawn()
    {
        if (_worldScene != null && _worldScene.Selection.SelectedInstance.HasValue)
        {
            var inst = _worldScene.Selection.SelectedInstance.Value;
            if (DialogueSpawnPolicy.TryMatchSpawnForInstance(in inst, CachedMapSpawns, out WorldSpawnRecord? matched)
                && matched != null)
            {
                return matched;
            }
        }

        return null;
    }

    private WorldSpawnRecord? GetActiveGossipSpawn()
    {
        WorldSpawnRecord? matched = ResolveCurrentSelectedSpawn();
        if (matched != null)
        {
            _selectedGossipSpawn = matched;
            return matched;
        }

        return _selectedGossipSpawn;
    }

    private void UpdateSelectionDialogueState()
    {
        if (_worldScene == null || !_worldScene.Selection.SelectedInstance.HasValue)
        {
            _lastSelectedSpawnKey = null;
            return;
        }

        WorldSpawnRecord? spawn = ResolveCurrentSelectedSpawn();
        if (spawn == null)
        {
            _lastSelectedSpawnKey = null;
            return;
        }

        _selectedGossipSpawn = spawn;
        var key = (spawn.SpawnType, spawn.SpawnId, spawn.EntryId);
        if (_lastSelectedSpawnKey == key)
            return;

        EnsureFlavorDataLoadedForActiveVersion();
        if (!_dialogueService.HasFlavorData)
        {
            // Wait until flavor loading finishes (or definitively fails) before latching the key,
            // so clicking an NPC right after map load still speaks as soon as data arrives.
            if (_isLoadingFlavor || _dialogueService.IsLoading || !_dialogueService.LoadAttempted)
                return;
        }

        _lastSelectedSpawnKey = key;
        bool postedAny = false;

        if (spawn.SpawnType == WorldSpawnType.Creature)
        {
            var gossip = _dialogueService.GetGossipForCreature(spawn.EntryId);
            if (gossip.Count > 0)
            {
                _chatWindow.PostNpcBark(spawn.Name, DialogueSpawnPolicy.FormatDialogueText(gossip[0]), DialogueChatType.Say);
                postedAny = true;
            }

            var quests = _dialogueService.GetQuestsForCreature(spawn.EntryId);
            if (quests.Count > 0)
            {
                _chatWindow.PostSystemMessage($"[{spawn.Name}] offers {quests.Count} quest(s): {string.Join(", ", quests.Take(3).Select(q => q.Title))}");
                postedAny = true;
            }
        }
        else if (spawn.SpawnType == WorldSpawnType.GameObject)
        {
            var goQuests = _dialogueService.GetQuestsForGameObject(spawn.EntryId);
            if (goQuests.Count > 0)
            {
                _chatWindow.PostSystemMessage($"[{spawn.Name}] contains {goQuests.Count} quest(s): {string.Join(", ", goQuests.Take(3).Select(q => q.Title))}");
                postedAny = true;
            }
        }

        if (postedAny && _showChatOverlay && _chatWindow.IsVisible)
            _host.UiManager.ExpandChat();
    }

    internal void UpdateSqlSpawnStreaming()
    {
        if (_worldScene == null)
            return;

        UpdateSelectionDialogueState();

        // Proximity ambient barks for camera near NPCs
        if (_lastAppliedSpawns != null && _lastAppliedSpawns.Count > 0 && _sqlMapSpawnsCacheMapId == _currentMapId)
        {
            _dialogueService.UpdateProximityBarks(_camera.Position, _lastAppliedSpawns, _chatWindow);
        }

        if (!_sqlStreamWithCamera || !_sqlUseAoiFilter)
            return;

        if (_currentMapId < 0)
            return;

        // Auto-stream population when loading any map or switching maps
        if (_sqlAutoLoadOnMapChange && (_sqlMapSpawnsCache == null || _sqlMapSpawnsCacheMapId != _currentMapId))
        {
            EnsureDatasetRootConfigured();
            if (!string.IsNullOrWhiteSpace(_sqlAlphaCoreRoot))
            {
                LoadSqlSpawnsForCurrentMap();
            }
        }

        if (_sqlMapSpawnsCache == null || _sqlMapSpawnsCacheMapId != _currentMapId)
            return;

        var camTile = GetCameraTile();
        if (_sqlForceStreamRefresh || _sqlLastCameraTile == null || _sqlLastCameraTile.Value != camTile)
        {
            _sqlLastCameraTile = camTile;
            ApplySqlSpawnsToScene(_sqlMapSpawnsCache, updateStatus: false);
            _sqlForceStreamRefresh = false;
        }
    }

    internal bool ChatVisible => _showChatOverlay && _chatWindow.IsVisible;

    /// <summary>Clears the chat log from the chat tools panel.</summary>
    internal void ClearChat() => _chatWindow.Clear();

    /// <summary>
    /// True when the current map is loaded and the local spawn set contains at least one creature
    /// with ambient barks. The chat tools panel uses this to show the barker section only when it
    /// has something to say.
    /// </summary>
    internal bool HasLocalBarkers => _hasLocalBarkers;

    /// <summary>Map spawns body for the manager-owned Map Spawns window.</summary>
    internal void DrawMapSpawnsContent() => DrawPopulationSubTabContent();

    /// <summary>Chat body for the manager-owned bottom-left dock.</summary>
    internal void DrawChatContent(Action? drawHeaderControls = null)
    {
        if (!_showChatOverlay)
            return;

        _chatWindow.DrawContent(drawHeaderControls);
    }

    internal void ResetSqlSpawnStreamingState(bool clearSceneSpawns)
    {
        _sqlMapSpawnsCache = null;
        _sqlMapSpawnsCacheMapId = -1;
        _sqlLastCameraTile = null;
        _sqlForceStreamRefresh = false;
        _lastAppliedSpawns = null;
        _lastAppliedSpawnIds.Clear();
        _hasLocalBarkers = false;
        if (clearSceneSpawns && _worldScene != null)
            _worldScene.ExternalSpawns.ClearExternalSpawns();
    }

    private void LoadSqlSpawnsForCurrentMap()
    {
        if (_worldScene == null)
        {
            _sqlSpawnStatus = "No world loaded.";
            return;
        }

        if (_currentMapId < 0)
        {
            _sqlSpawnStatus = "Current map ID unavailable.";
            return;
        }

        if (string.IsNullOrWhiteSpace(_sqlAlphaCoreRoot))
        {
            _sqlSpawnStatus = "Enter population dataset root path first.";
            return;
        }

        if (_isLoadingSpawns)
            return;

        int targetMapId = _currentMapId;
        string root = _sqlAlphaCoreRoot;
        int requestedMax = (_sqlUseAoiFilter || _sqlStreamWithCamera) ? 0 : _sqlMaxSpawns;
        bool incCreatures = _sqlIncludeCreatures;
        bool incGos = _sqlIncludeGameObjects;

        string mapLabel = PopulationMapNames.TryGetMapName(targetMapId, out string? mName)
            ? $"{mName} ({targetMapId})"
            : $"map {targetMapId}";
        _isLoadingSpawns = true;
        _sqlSpawnStatus = $"Loading population partition for {mapLabel} in background...";

        Task.Run(async () =>
        {
            try
            {
                if (_sqlPopulationService == null ||
                    !string.Equals(_sqlServiceRoot, root, StringComparison.OrdinalIgnoreCase))
                {
                    _sqlPopulationService?.Dispose();
                    _sqlPopulationService = new SqlWorldPopulationService(root);
                    _sqlServiceRoot = root;
                }

                var (ok, message) = _sqlPopulationService.Validate();
                if (!ok)
                {
                    _sqlSpawnStatus = message;
                    _isLoadingSpawns = false;
                    return;
                }

                // Load events registry for holiday filtering
                await _eventRegistry.LoadAsync(root).ConfigureAwait(false);

                // Load dialogue & flavor dataset matching the selected population dataset version
                string clientVer = DetectActiveClientVersion();
                string datasetVer = ResolveTargetDatasetVersion();
                await _dialogueService.LoadFlavorDataAsync(datasetVer, root).ConfigureAwait(false);

                var mapSpawns = await _sqlPopulationService
                    .LoadMapSpawnsAsync(targetMapId, requestedMax, incCreatures, incGos)
                    .ConfigureAwait(false);

                var spawnList = mapSpawns.ToList();

                var dbcResolver = GetOrLoadDbcModelResolver(_dataSource, clientVer);

                // Target version normalization based on active client:
                // If active client is 0.5.3 Alpha, normalize any .m2 model paths to .mdx
                // If active client is 3.3.5a, normalize any .mdx model paths to .m2 (for non-WMO models)
                bool isAlpha053 = string.Equals(clientVer, "0.5.3", StringComparison.OrdinalIgnoreCase);
                bool is335 = string.Equals(clientVer, "3.3.5a", StringComparison.OrdinalIgnoreCase);

                for (int i = 0; i < spawnList.Count; i++)
                {
                    var sp = spawnList[i];
                    if (sp.SpawnType == WorldSpawnType.Creature && sp.DisplayId > 0 && dbcResolver != null)
                    {
                        if (dbcResolver.TryResolveCreature(sp.DisplayId, out var resModel, out var resScale, out var fdid, out var customTex))
                        {
                            if (!string.IsNullOrEmpty(resModel))
                                sp.ModelPath = resModel;
                            if (customTex != null && customTex.Length > 0)
                                sp.CustomTextures = customTex;
                            if (resScale > 0 && sp.DisplayScale <= 0)
                            {
                                sp.DisplayScale = resScale;
                                sp.EffectiveScale = sp.Scale * resScale;
                            }
                        }
                    }
                    else if (sp.SpawnType == WorldSpawnType.GameObject && sp.DisplayId > 0 && dbcResolver != null)
                    {
                        if (dbcResolver.TryResolveGameObject(sp.DisplayId, out var resModel, out var resScale, out var fdid))
                        {
                            if (!string.IsNullOrEmpty(resModel))
                                sp.ModelPath = resModel;
                        }
                    }

                    if (!string.IsNullOrEmpty(sp.ModelPath))
                    {
                        if (isAlpha053 && sp.ModelPath.EndsWith(".m2", StringComparison.OrdinalIgnoreCase))
                        {
                            sp.ModelPath = sp.ModelPath[..^3] + ".mdx";
                        }
                        else if (is335 && sp.ModelPath.EndsWith(".mdx", StringComparison.OrdinalIgnoreCase))
                        {
                            sp.ModelPath = sp.ModelPath[..^4] + ".m2";
                        }
                    }
                }

                _sqlMapSpawnsCache = spawnList;
                _sqlMapSpawnsCacheMapId = targetMapId;
                _sqlLastCameraTile = null;
                _sqlForceStreamRefresh = true;
                _isLoadingSpawns = false;
            }
            catch (Exception ex)
            {
                _sqlSpawnStatus = $"Error: {ex.Message}";
                _sqlMapSpawnsCache = new List<WorldSpawnRecord>();
                _sqlMapSpawnsCacheMapId = targetMapId;
                _isLoadingSpawns = false;
            }
        });
    }

    private void ApplySqlSpawnsToScene(IReadOnlyList<WorldSpawnRecord> mapSpawns, bool updateStatus)
    {
        if (_worldScene == null)
            return;

        _worldScene.ExternalSpawns.SqlGameObjectMdxScaleMultiplier = _sqlGameObjectMdxScaleMultiplier;

        // Apply holiday / event filter
        IReadOnlyList<WorldSpawnRecord> eventFilteredSpawns = mapSpawns;
        if (_eventRegistry.IsLoaded && _selectedEventId != -1)
        {
            eventFilteredSpawns = mapSpawns.Where(s => _eventRegistry.IsSpawnActive(s.SpawnId, s.SpawnType, _selectedEventId)).ToList();
        }

        IReadOnlyList<WorldSpawnRecord> finalSpawns = eventFilteredSpawns;
        if (_sqlUseAoiFilter)
            finalSpawns = FilterSpawnsToCameraAoi(eventFilteredSpawns, _sqlAoiTileRadius, _sqlMaxSpawns);
        else if (_sqlMaxSpawns > 0 && eventFilteredSpawns.Count > _sqlMaxSpawns)
            finalSpawns = eventFilteredSpawns.Take(_sqlMaxSpawns).ToList();

        _lastAppliedSpawns = finalSpawns;
        // The chat tools panel only shows the barker section when the local area actually has
        // creatures with ambient barks. Recompute here, where the applied set changes, instead of
        // scanning the spawn list every frame.
        _hasLocalBarkers = finalSpawns.Any(s =>
            s.SpawnType == WorldSpawnType.Creature && _dialogueService.HasBarkFor(s.EntryId));

        // Avoid re-dirtying scene graph and instance lists if spawn set has not changed
        bool changed = finalSpawns.Count != _lastAppliedSpawnIds.Count;
        if (!changed)
        {
            for (int i = 0; i < finalSpawns.Count; i++)
            {
                if (!_lastAppliedSpawnIds.Contains(finalSpawns[i].SpawnId))
                {
                    changed = true;
                    break;
                }
            }
        }

        if (changed)
        {
            _lastAppliedSpawnIds.Clear();
            for (int i = 0; i < finalSpawns.Count; i++)
                _lastAppliedSpawnIds.Add(finalSpawns[i].SpawnId);

            _worldScene.ExternalSpawns.SetExternalSpawns(finalSpawns);
        }

        if (updateStatus)
        {
            string mapLabel = PopulationMapNames.TryGetMapName(_currentMapId, out string? mName)
                ? $"{mName} ({_currentMapId})"
                : $"map {_currentMapId}";
            _sqlSpawnStatus = _sqlUseAoiFilter
                ? $"Loaded {finalSpawns.Count}/{mapSpawns.Count} spawns for {mapLabel} (AOI radius {_sqlAoiTileRadius} tiles{(_sqlStreamWithCamera ? ", streaming" : "")})."
                : $"Loaded {finalSpawns.Count} spawns for {mapLabel}.";
        }
    }

    private List<WorldSpawnRecord> FilterSpawnsToCameraAoi(IReadOnlyList<WorldSpawnRecord> spawns, int tileRadius, int maxCount)
    {
        if (spawns.Count == 0) return new List<WorldSpawnRecord>();

        float camTileX = (WoWConstants.MapOrigin - _camera.Position.X) / WoWConstants.ChunkSize;
        float camTileY = (WoWConstants.MapOrigin - _camera.Position.Y) / WoWConstants.ChunkSize;

        var inRange = new List<(WorldSpawnRecord spawn, float distSq)>();
        foreach (var spawn in spawns)
        {
            var pos = SqlSpawnCoordinateConverter.ToRendererPosition(spawn.PositionWow);
            float spawnTileX = (WoWConstants.MapOrigin - pos.X) / WoWConstants.ChunkSize;
            float spawnTileY = (WoWConstants.MapOrigin - pos.Y) / WoWConstants.ChunkSize;

            if (MathF.Abs(spawnTileX - camTileX) > tileRadius || MathF.Abs(spawnTileY - camTileY) > tileRadius)
                continue;

            float dx = pos.X - _camera.Position.X;
            float dy = pos.Y - _camera.Position.Y;
            float dz = pos.Z - _camera.Position.Z;
            inRange.Add((spawn, dx * dx + dy * dy + dz * dz));
        }

        inRange.Sort((a, b) => a.distSq.CompareTo(b.distSq));

        int take = maxCount > 0 ? Math.Min(maxCount, inRange.Count) : inRange.Count;
        var result = new List<WorldSpawnRecord>(take);
        for (int i = 0; i < take; i++)
            result.Add(inRange[i].spawn);

        return result;
    }

    internal bool HasSqlGameObjectForSelectedInstance()
    {
        if (_worldScene == null || !_worldScene.Selection.SelectedInstance.HasValue)
            return false;
        if (_worldScene.Selection.SelectedObjectType != Terrain.ObjectType.Mdx)
            return false;

        var inst = _worldScene.Selection.SelectedInstance.Value;
        return DialogueSpawnPolicy.TryMatchSpawnForInstance(in inst, CachedMapSpawns, out _);
    }

    internal void DrawPopulationSubTabContent()
    {
        if (_worldScene == null)
        {
            ImGui.TextDisabled("Load a world to use SQL Population.");
            return;
        }

        ImGui.TextDisabled("Authentic SQL world population (NPCs & Game Objects).");

        // Version / Dataset selector
        string currentModeLabel = _datasetMode switch
        {
            PopulationDatasetMode.Auto => $"Auto (Detected: {_activeVersionDetected})",
            PopulationDatasetMode.Wrath335a => "3.3.5a (TrinityCore Full World)",
            PopulationDatasetMode.Alpha053 => "0.5.3 (Alpha-Core)",
            PopulationDatasetMode.Custom => "Custom Path",
            _ => "Auto"
        };

        if (ImGui.BeginCombo("Dataset Version", currentModeLabel))
        {
            if (ImGui.Selectable($"Auto (Detect Active Client: {_activeVersionDetected})", _datasetMode == PopulationDatasetMode.Auto))
            {
                _datasetMode = PopulationDatasetMode.Auto;
                EnsureDatasetRootConfigured();
                ResetSqlSpawnStreamingState(clearSceneSpawns: true);
                LoadSqlSpawnsForCurrentMap();
            }
            if (ImGui.Selectable("3.3.5a (TrinityCore Full World - 113 Maps, 246k Spawns)", _datasetMode == PopulationDatasetMode.Wrath335a))
            {
                _datasetMode = PopulationDatasetMode.Wrath335a;
                EnsureDatasetRootConfigured();
                ResetSqlSpawnStreamingState(clearSceneSpawns: true);
                LoadSqlSpawnsForCurrentMap();
            }
            if (ImGui.Selectable("0.5.3 (Alpha-Core - 31 Maps, 92k Spawns)", _datasetMode == PopulationDatasetMode.Alpha053))
            {
                _datasetMode = PopulationDatasetMode.Alpha053;
                EnsureDatasetRootConfigured();
                ResetSqlSpawnStreamingState(clearSceneSpawns: true);
                LoadSqlSpawnsForCurrentMap();
            }
            if (ImGui.Selectable("Custom Path / Alpha-Core SQL", _datasetMode == PopulationDatasetMode.Custom))
            {
                _datasetMode = PopulationDatasetMode.Custom;
            }
            ImGui.EndCombo();
        }

        if (_datasetMode == PopulationDatasetMode.Custom)
        {
            ImGui.InputTextWithHint("##populationSqlRoot", "Path to dataset or alpha-core root", ref _sqlAlphaCoreRoot, 1024);
        }
        else
        {
            ImGui.TextDisabled($"Active Dataset Root: {_sqlAlphaCoreRoot}");
        }

        ImGui.Checkbox("Auto-Stream Spawns On Map Load", ref _sqlAutoLoadOnMapChange);
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Automatically loads and streams population data whenever a map is loaded or switched.");

        DrawToolbarPopupButton("SQL Actions", string.Empty, "##PopulationSqlActionsPopup", () =>
        {
            if (ImGui.Button("Reload Spawns (Current Map)"))
            {
                _sqlAutoLoadOnMapChange = true;
                EnsureDatasetRootConfigured();
                ResetSqlSpawnStreamingState(clearSceneSpawns: true);
                LoadSqlSpawnsForCurrentMap();
                ImGui.CloseCurrentPopup();
            }

            if (ImGui.Button("Use 3.3.5a Dataset"))
            {
                _datasetMode = PopulationDatasetMode.Wrath335a;
                EnsureDatasetRootConfigured();
                ResetSqlSpawnStreamingState(clearSceneSpawns: true);
                LoadSqlSpawnsForCurrentMap();
                ImGui.CloseCurrentPopup();
            }

            if (ImGui.Button("Use 0.5.3 Alpha Dataset"))
            {
                _datasetMode = PopulationDatasetMode.Alpha053;
                EnsureDatasetRootConfigured();
                ResetSqlSpawnStreamingState(clearSceneSpawns: true);
                LoadSqlSpawnsForCurrentMap();
                ImGui.CloseCurrentPopup();
            }

            if (ImGui.Button("Clear SQL Spawns"))
            {
                _sqlAutoLoadOnMapChange = false;
                ResetSqlSpawnStreamingState(clearSceneSpawns: true);
                _sqlSpawnStatus = "Cleared SQL spawns. Auto-load paused until next map.";
                ImGui.CloseCurrentPopup();
            }
        });

        bool settingsChanged = false;
        if (ImGui.Checkbox("NPC Spawns", ref _sqlIncludeCreatures))
        {
            ResetSqlSpawnStreamingState(clearSceneSpawns: true);
            LoadSqlSpawnsForCurrentMap();
        }
        ImGui.SameLine();
        if (ImGui.Checkbox("GameObject Spawns", ref _sqlIncludeGameObjects))
        {
            ResetSqlSpawnStreamingState(clearSceneSpawns: true);
            LoadSqlSpawnsForCurrentMap();
        }

        bool colorSpawns = _worldScene.ExternalSpawns.ColorSpawnBoundingBoxes;
        if (ImGui.Checkbox("Color Spawn BBs", ref colorSpawns))
            _worldScene.ExternalSpawns.ColorSpawnBoundingBoxes = colorSpawns;
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Colors NPC spawn bounding boxes lime green and GameObject spawns warm amber.");

        ImGui.SameLine();
        bool spawnsOnly = _worldScene.ExternalSpawns.ShowSpawnBoundingBoxesOnly;
        if (ImGui.Checkbox("Show Spawn BBs Only", ref spawnsOnly))
            { _worldScene.ExternalSpawns.ShowSpawnBoundingBoxesOnly = spawnsOnly; if (spawnsOnly) _worldScene.ShowBoundingBoxes = true; }
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Only render bounding boxes for SQL-spawned NPCs and GameObjects, hiding static MDDF/MODF boxes.");

        // Holiday / Event filter combo
        string currentEventLabel = _selectedEventId switch
        {
            0 => "Base World Only (No Holidays)",
            -1 => "Show All (All Holidays Overlaid)",
            _ => _eventRegistry.Events.FirstOrDefault(e => e.EventId == _selectedEventId)?.DisplayName ?? $"Event {_selectedEventId}"
        };

        if (ImGui.BeginCombo("Active Holiday / Event", currentEventLabel))
        {
            if (ImGui.Selectable("Base World Only (No Holidays)", _selectedEventId == 0))
            {
                _selectedEventId = 0;
                _sqlForceStreamRefresh = true;
                if (_sqlMapSpawnsCache != null)
                    ApplySqlSpawnsToScene(_sqlMapSpawnsCache, updateStatus: true);
            }
            if (ImGui.Selectable("Show All (All Holidays Overlaid)", _selectedEventId == -1))
            {
                _selectedEventId = -1;
                _sqlForceStreamRefresh = true;
                if (_sqlMapSpawnsCache != null)
                    ApplySqlSpawnsToScene(_sqlMapSpawnsCache, updateStatus: true);
            }

            if (_eventRegistry.Events.Count > 0)
            {
                ImGui.Separator();
                foreach (var ev in _eventRegistry.Events)
                {
                    bool isSelected = _selectedEventId == ev.EventId;
                    if (ImGui.Selectable(ev.DisplayName, isSelected))
                    {
                        _selectedEventId = ev.EventId;
                        _sqlForceStreamRefresh = true;
                        if (_sqlMapSpawnsCache != null)
                            ApplySqlSpawnsToScene(_sqlMapSpawnsCache, updateStatus: true);
                    }
                    if (isSelected)
                        ImGui.SetItemDefaultFocus();
                }
            }
            ImGui.EndCombo();
        }
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Filter out overlapping holiday decorations (Winter Veil, Hallow's End, Brewfest, etc.). Default: Base World Only.");

        // Dialogue & Chat Overlay controls
        ImGui.Checkbox("WoW Chat Overlay", ref _showChatOverlay);
        ImGui.SameLine();
        bool barksEnabled = _dialogueService.BarksEnabled;
        if (ImGui.Checkbox("NPC Proximity Barks", ref barksEnabled))
            _dialogueService.BarksEnabled = barksEnabled;
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Ambient dialogue and yells automatically posted to the chat window when the camera approaches NPCs.");

        settingsChanged |= ImGui.Checkbox("AOI Tile Filter", ref _sqlUseAoiFilter);
        if (_sqlUseAoiFilter)
            settingsChanged |= ImGui.SliderInt("AOI Tile Radius", ref _sqlAoiTileRadius, 1, 16);
        settingsChanged |= ImGui.Checkbox("Stream With Camera", ref _sqlStreamWithCamera);
        settingsChanged |= ImGui.SliderInt("Max SQL Spawns", ref _sqlMaxSpawns, 100, 20000);
        settingsChanged |= ImGui.SliderFloat("GO MDX Scale", ref _sqlGameObjectMdxScaleMultiplier, 0.10f, 3.00f, "%.2fx");
        _worldScene.ExternalSpawns.SqlGameObjectMdxScaleMultiplier = _sqlGameObjectMdxScaleMultiplier;
        if (settingsChanged && _sqlMapSpawnsCache != null)
        {
            _sqlForceStreamRefresh = true;
            if (!_sqlStreamWithCamera || !_sqlUseAoiFilter)
                ApplySqlSpawnsToScene(_sqlMapSpawnsCache, updateStatus: true);
        }

        ImGui.TextDisabled($"Status: {_sqlSpawnStatus}");
        ImGui.TextDisabled($"Injected: {_worldScene.ExternalSpawns.ExternalSpawnInstanceCount} total ({_worldScene.ExternalSpawns.ExternalSpawnMdxCount} MDX, {_worldScene.ExternalSpawns.ExternalSpawnWmoCount} WMO)");

        ImGui.Spacing();
        ImGui.Separator();
        if (ImGui.CollapsingHeader("Population Directory", ImGuiTreeNodeFlags.DefaultOpen))
        {
            var displaySpawns = _lastAppliedSpawns ?? _sqlMapSpawnsCache;
            if (displaySpawns == null || displaySpawns.Count == 0)
            {
                ImGui.TextDisabled("No spawns loaded for the current map/AOI.");
            }
            else
            {
                ImGui.InputTextWithHint("##searchSpawns", "Filter by name, ID or model...", ref _spawnFilterText, 128);
                ImGui.SameLine();
                if (ImGui.SmallButton("Clear##clearFilter"))
                    _spawnFilterText = string.Empty;

                ImGui.TextDisabled($"Showing spawns ({displaySpawns.Count} available). Double-click or click Goto to teleport camera.");

                if (ImGui.BeginTable("##SpawnsTable", 5, ImGuiTableFlags.Borders | ImGuiTableFlags.RowBg | ImGuiTableFlags.ScrollY | ImGuiTableFlags.Resizable, new Vector2(0f, 220f)))
                {
                    ImGui.TableSetupColumn("Type", ImGuiTableColumnFlags.WidthFixed, 45f);
                    ImGui.TableSetupColumn("Entry", ImGuiTableColumnFlags.WidthFixed, 55f);
                    ImGui.TableSetupColumn("Name", ImGuiTableColumnFlags.WidthStretch);
                    ImGui.TableSetupColumn("Coords (WoW)", ImGuiTableColumnFlags.WidthFixed, 140f);
                    ImGui.TableSetupColumn("Action", ImGuiTableColumnFlags.WidthFixed, 50f);
                    ImGui.TableHeadersRow();

                    string filter = _spawnFilterText.Trim();
                    int visibleCount = 0;

                    for (int i = 0; i < displaySpawns.Count && visibleCount < 300; i++)
                    {
                        var sp = displaySpawns[i];
                        if (!string.IsNullOrEmpty(filter))
                        {
                            bool matches = sp.Name.Contains(filter, StringComparison.OrdinalIgnoreCase)
                                || sp.EntryId.ToString().Contains(filter, StringComparison.OrdinalIgnoreCase)
                                || (!string.IsNullOrEmpty(sp.ModelPath) && sp.ModelPath.Contains(filter, StringComparison.OrdinalIgnoreCase));
                            if (!matches)
                                continue;
                        }

                        visibleCount++;
                        ImGui.TableNextRow();

                        ImGui.TableSetColumnIndex(0);
                        ImGui.TextUnformatted(sp.SpawnType == WorldSpawnType.Creature ? "NPC" : "GO");

                        ImGui.TableSetColumnIndex(1);
                        ImGui.TextUnformatted(sp.EntryId.ToString());

                        ImGui.TableSetColumnIndex(2);
                        bool isSelected = _selectedSpawnListIndex == sp.SpawnId;
                        if (ImGui.Selectable($"{sp.Name}##sp_{sp.SpawnId}", isSelected, ImGuiSelectableFlags.SpanAllColumns | ImGuiSelectableFlags.AllowDoubleClick))
                        {
                            _selectedSpawnListIndex = sp.SpawnId;
                            _selectedGossipSpawn = sp;
                        }

                        // Check the double-click on the item itself; inside a table row the
                        // Selectable's return value can be consumed by the row before the
                        // double-click is observed.
                        if (ImGui.IsItemHovered() && ImGui.IsMouseDoubleClicked(ImGuiMouseButton.Left))
                        {
                            _selectedGossipSpawn = sp;
                            TeleportCameraToSpawn(sp);
                        }

                        ImGui.TableSetColumnIndex(3);
                        ImGui.TextUnformatted($"{sp.PositionWow.X:F1}, {sp.PositionWow.Y:F1}, {sp.PositionWow.Z:F1}");

                        ImGui.TableSetColumnIndex(4);
                        if (ImGui.SmallButton($"Goto##btn_{sp.SpawnId}"))
                        {
                            _selectedGossipSpawn = sp;
                            TeleportCameraToSpawn(sp);
                        }
                    }

                    ImGui.EndTable();
                }
            }
        }
    }

    private void TeleportCameraToSpawn(WorldSpawnRecord sp)
    {
        var renderPos = SqlSpawnCoordinateConverter.ToRendererPosition(sp.PositionWow);
        _camera.Position = renderPos + new Vector3(-4f, 0f, 3f);
        _sqlForceStreamRefresh = true;
    }
}
