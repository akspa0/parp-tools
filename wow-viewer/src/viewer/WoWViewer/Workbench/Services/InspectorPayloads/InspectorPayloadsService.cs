using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using WowViewer.Core.Population;
using WowViewer.Core.Runtime.World.Inspection;
using WowViewer.Core.Runtime.World;
using WowViewer.Core.Wmo;
using WoWViewer.Population;
using WoWViewer.Rendering;
using WoWViewer.Terrain;
using WoWViewer.Terrain.Pm4;
using WoWViewer.Workbench;
using WoWViewer.Workbench.Services.Dialogue;
using ObjectInstance = WowViewer.Core.Runtime.World.WorldObjectInstance;
using static WoWViewer.ViewerApp;

namespace WoWViewer;

/// <summary>
/// Inspector payloads: builds the structured inspector content for selected scene objects.
/// Extracted verbatim from <see cref="ViewerApp"/> (Epic 251 U-01). World and app state it
/// needs comes only through <see cref="IViewerAppHost"/>; the bridge members below keep the
/// names the moved code used inside ViewerApp, so no moved body was edited.
/// </summary>
internal sealed partial class InspectorPayloadsService
{
    private readonly IViewerAppHost _host;

    internal InspectorPayloadsService(IViewerAppHost host)
    {
        _host = host;
    }

    // Host bridge: see InspectorPayloadsService.Host.cs.

    /// <summary>
    /// Builds the UI-agnostic <see cref="InspectorContent"/> payload describing the current selection
    /// or active camera/terrain context (Spec 223 Phase 1: US2a, US3).
    /// </summary>
    internal InspectorContent BuildInspectorContent()
    {
        var builder = new InspectorContentBuilder();

        // 1. PM4 Selection
        if (_worldScene?.Pm4Overlay.HasSelectedPm4Object == true && _worldScene.Pm4Overlay.SelectedPm4ObjectKey is { } pm4Key)
        {
            builder.ObjectType = "PM4";
            if (_worldScene.Pm4Overlay.TryGetSelectedPm4IdentitySnapshot(out Pm4ObjectIdentitySnapshot snap))
            {
                if (!string.IsNullOrEmpty(snap.MatchedAssetName))
                {
                    string shortAsset = System.IO.Path.GetFileName(snap.MatchedAssetName);
                    builder.Headline = $"{shortAsset} #{snap.MatchedAssetUniqueId} (PM4 {pm4Key.tileX:D2}_{pm4Key.tileY:D2})";
                }
                else if (snap.CompoundId >= 0)
                {
                    builder.Headline = snap.IsCompoundCrossTile
                        ? $"PM4 Cross-Tile Object #{snap.CompoundId} ({snap.CompoundTilesSummary})"
                        : $"PM4 Object #{snap.CompoundId} ({pm4Key.tileX:D2}_{pm4Key.tileY:D2})";
                }
                else
                {
                    builder.Headline = snap.HasPlacementZ
                        ? $"PM4 Object ({pm4Key.tileX:D2}_{pm4Key.tileY:D2}) part {pm4Key.objectPart} (Z {snap.PlacementZ:F2} yd)"
                        : $"PM4 Object ({pm4Key.tileX:D2}_{pm4Key.tileY:D2}) part {pm4Key.objectPart}";
                }

                var idSection = builder.AddSection("PM4 Object Identity");
                idSection.Row("Tile", $"{snap.TileX:D2}_{snap.TileY:D2}", isImportant: true);
                idSection.Row(
                    "Asset Match",
                    !string.IsNullOrEmpty(snap.MatchedAssetName)
                        ? $"{System.IO.Path.GetFileName(snap.MatchedAssetName)} #{snap.MatchedAssetUniqueId} (Z {snap.MatchedAssetPlacementZ:F2} yd)"
                        : "unmatched",
                    isImportant: true);
                idSection.Row(
                    "Compound",
                    snap.CompoundId >= 0
                        ? $"#{snap.CompoundId} ({snap.CompoundHullCount} hulls{(snap.IsCompoundCrossTile ? $", tiles {snap.CompoundTilesSummary}" : string.Empty)})"
                        : "standalone");
                idSection.Row("Viewer Part", $"{snap.ObjectPartId}");
                idSection.Row(
                    "Placement Z (MSUR 0x1C, WMO MODF height)",
                    snap.HasPlacementZ
                        ? $"{snap.PlacementZ:F3} yd (raw 0x{snap.RawMsur0x1C:X8})"
                        : $"none (raw 0x{snap.RawMsur0x1C:X8})",
                    isImportant: true);
                idSection.Row("Surface Class (MSUR 0x00)", snap.SurfaceClassSummary, isImportant: true);
                if (!string.IsNullOrEmpty(snap.SurfaceClassBreakdown))
                    idSection.Row("Surface Breakdown", snap.SurfaceClassBreakdown);
                idSection.Row(
                    "Geometry",
                    $"{snap.SurfaceCount} MSUR surfs, {snap.TriangleCount} floor tris{(snap.WallTriangleCount > 0 ? $", {snap.WallTriangleCount} wall tris" : string.Empty)}");
                idSection.Row("Dimensions", $"{snap.Dimensions.X:F1} x {snap.Dimensions.Y:F1} x {snap.Dimensions.Z:F1} yd");
                idSection.Row(
                    "MSLK Adjacency",
                    snap.MslkEntryCount == 0
                        ? "0 entries"
                        : $"{snap.MslkEntryCount} entries ({snap.MslkFlagsSummary}, {snap.MslkPortalQuadCount} portals, {snap.CrossTileLinkCount} cross-tile)");
                idSection.Row(
                    "MPRL Contacts",
                    snap.MprlContactCount == 0
                        ? "0 contacts"
                        : $"{snap.MprlContactCount} ({snap.MprlInteriorContactCount} interior, {snap.MprlEdgeContactCount} edge)");
                if (snap.DestructibleSurfaceCount > 0)
                {
                    idSection.Row(
                        "Destructible (MDOS/MDSF)",
                        $"{snap.DestructibleSurfaceCount} surfs, state {snap.FirstDestructionState?.ToString() ?? "?"}{(string.IsNullOrEmpty(snap.DestructibleModelName) ? string.Empty : $", {snap.DestructibleModelName}")}");
                }
                idSection.Row("MSHD Header (a/b/c)", snap.MshdSummary);
            }
            else
            {
                builder.Headline = $"PM4 Object ({pm4Key.tileX}, {pm4Key.tileY}) part {pm4Key.objectPart}";
                builder.AddSection("PM4 Object Identity")
                    .Row("Tile", $"({pm4Key.tileX}, {pm4Key.tileY})", isImportant: true)
                    .Row("Viewer Part", $"{pm4Key.objectPart}")
                    .Row("Object Z", pm4Key.ck24 == 0 ? "none" : $"{BitConverter.UInt32BitsToSingle(pm4Key.ck24 << 8):F3} yd", isImportant: true)
                    .Row("Raw MSUR._0x1C", $"0x{pm4Key.ck24:X6}");
            }

            builder.AddSection("PM4 Actions")
                .Action("clear_pm4_selection", "Clear PM4 Selection")
                .Action("open_pm4_workbench", "Open in PM4 Tools");

            _terrainInspection.AppendPinnedTerrainChunkInspection(builder);
            return builder.Build();
        }

        // 2. WL* Liquid Selection
        if (string.Equals(_selectedObjectType, "WL liquid", StringComparison.OrdinalIgnoreCase)
            && _investigation.TryFindWlLiquidBodyByKey(_wlLayerSelectedBodyKey, out WlLiquidBody? wlBody)
            && wlBody != null)
        {
            builder.ObjectType = "WL";
            builder.Headline = $"WL Liquid: {wlBody.Name}";

            var idSection = builder.AddSection("WL Liquid Identity");
            idSection.Row("Body Name", wlBody.Name, isImportant: true);
            idSection.Row("Source Path", wlBody.SourcePath);
            idSection.Row("File Type", wlBody.FileType.ToString(), isImportant: true);
            idSection.Row("Group", wlBody.GroupLabel);
            idSection.Row("Blocks", $"{wlBody.BlockCount}");
            idSection.Row("Vertices", $"{wlBody.Vertices.Length}");
            idSection.Row("Height Range", $"{wlBody.MinHeight:F2} .. {wlBody.MaxHeight:F2} yd", isImportant: true);
            idSection.Row("Coordinate Range X", $"{wlBody.CoordMinX:F1} .. {wlBody.CoordMaxX:F1}");
            idSection.Row("Coordinate Range Y", $"{wlBody.CoordMinY:F1} .. {wlBody.CoordMaxY:F1}");

            builder.AddSection("WL Actions")
                .Action("copy_asset_path", "Copy Source Path")
                .Action("clear_wl_selection", "Clear Selection")
                .Action("toggle_wl_liquids", "Toggle WL Liquids Visibility");

            _terrainInspection.AppendPinnedTerrainChunkInspection(builder);
            return builder.Build();
        }

        // 3. Placed World Object Selection
        if (_worldScene?.Selection.SelectedInstance.HasValue == true)
        {
            ObjectInstance inst = _worldScene.Selection.SelectedInstance.Value;
            ObjectType objType = _worldScene.Selection.SelectedObjectType;

            switch (objType)
            {
                case ObjectType.Wmo:
                    BuildWmoInspector(builder, inst);
                    break;
                case ObjectType.WmoDoodad:
                    BuildWmoDoodadInspector(builder, inst);
                    break;
                case ObjectType.Mdx:
                default:
                    BuildMdxInspector(builder, inst);
                    break;
            }

            _terrainInspection.AppendPinnedTerrainChunkInspection(builder);
            return builder.Build();
        }

        // 4. Standalone Model (no world object selected, but a standalone model is open)
        // The world scene is also an ISceneRenderer, so checking only _renderer here makes
        // terrain mode look like a standalone model and prevents the ADT/MCNK payload from
        // being built. A standalone payload is valid only when no world/terrain owner exists.
        if (_worldScene == null
            && _terrainManager == null
            && _vlmTerrainManager == null
            && (_renderer is IModelRenderer || _renderer is WmoRenderer))
        {
            BuildStandaloneModelInspector(builder);
            return builder.Build();
        }

        // 5. ADT / MCNK Chunk (Pinned, Hovered, or Camera)
        if (_terrainInspection.AppendPinnedTerrainChunkInspection(builder, primary: true))
        {
            return builder.Build();
        }

        // 6. Active world overview (for a loaded world with no resolved chunk under the
        // cursor/camera, such as a WMO-only map or a streaming gap).
        if (_terrainInspection.BuildWorldOverviewInspector(builder))
            return builder.Build();

        return builder.Build();
    }

    private void BuildWmoInspector(InspectorContentBuilder builder, ObjectInstance inst)
    {
        builder.ObjectType = !string.IsNullOrEmpty(inst.AssetKind) ? inst.AssetKind : "WMO";
        if (!string.IsNullOrEmpty(inst.DisplayName))
        {
            string sub = !string.IsNullOrEmpty(inst.Subname) ? $" <{inst.Subname}>" : "";
            builder.Headline = $"{inst.DisplayName}{sub} (WMO)";

            var entity = builder.AddSection("Entity Identity");
            entity.Row("Name", inst.DisplayName, isImportant: true);
            if (!string.IsNullOrEmpty(inst.Subname))
                entity.Row("Title / Subname", $"<{inst.Subname}>", isImportant: true);
            if (inst.SpawnEntryId.HasValue)
                entity.Row("Template Entry", $"{inst.SpawnEntryId.Value}", isImportant: true);
            if (!string.IsNullOrEmpty(inst.AssetKind))
                entity.Row("Entity Kind", inst.AssetKind);
            if (inst.SpawnId.HasValue)
                entity.Row("Spawn GUID", $"{inst.SpawnId.Value}", isImportant: true);
            if (inst.DisplayId.HasValue)
                entity.Row("Display ID", $"{inst.DisplayId.Value}");
            if (inst.FileDataId.HasValue)
                entity.Row("FileDataID", $"{inst.FileDataId.Value}");
        }
        else
        {
            builder.Headline = $"WMO '{Path.GetFileName(inst.ModelPath)}' (Index {inst.PlacementEntryIndex})";
        }

        var placement = builder.AddSection("Placement");
        placement.Row("Asset", inst.ModelPath, isImportant: true);
        float wowX = WoWConstants.MapOrigin - inst.PlacementPosition.Y;
        float wowY = WoWConstants.MapOrigin - inst.PlacementPosition.X;
        float wowZ = inst.PlacementPosition.Z;
        placement.Row("World Position", $"({inst.PlacementPosition.X:F2}, {inst.PlacementPosition.Y:F2}, {inst.PlacementPosition.Z:F2})");
        placement.Row("WoW Coordinates", $"({wowX:F2}, {wowY:F2}, {wowZ:F2})");
        placement.Row("Rotation", $"({inst.PlacementRotation.X:F1}°, {inst.PlacementRotation.Y:F1}°, {inst.PlacementRotation.Z:F1}°)");
        placement.Row("Scale", $"{inst.PlacementScale:F3}");
        if (!inst.SpawnId.HasValue && inst.UniqueId > 0)
            placement.Row("UniqueId", $"{inst.UniqueId}");
        placement.Row("Bounds", $"Min ({inst.BoundsMin.X:F1}, {inst.BoundsMin.Y:F1}, {inst.BoundsMin.Z:F1}) Max ({inst.BoundsMax.X:F1}, {inst.BoundsMax.Y:F1}, {inst.BoundsMax.Z:F1})");

        string normKey = WorldAssetManager.NormalizeKey(inst.ModelPath);
        WmoRenderer? wmo = _worldScene?.Assets.GetWmo(normKey);
        if (wmo != null)
        {
            var geo = builder.AddSection("WMO Geometry & Doodads");
            geo.Row("Group Count", $"{wmo.GroupRenderCount}", isImportant: true);
            geo.Row("Root Flags", $"0x{wmo.WmoData.Flags:X4} ({FormatFlagsDescriber.DescribeWmoRootFlags(wmo.WmoData.Flags)})");
            geo.Row("Doodad Definitions", $"{wmo.DoodadDefCount}");
            geo.Row("Doodad Instances", $"{wmo.DoodadInstanceCount}");
            geo.Row("Active Doodad Set", $"{wmo.ActiveDoodadSet} ({wmo.GetDoodadSetName(wmo.ActiveDoodadSet)})", isImportant: true);
            geo.Row("Total Doodad Sets", $"{wmo.DoodadSetCount}");

            if (wmo.DoodadSetCount > 0)
            {
                var setsSection = builder.AddSection("Doodad Sets (Live Switch)");
                for (int s = 0; s < wmo.DoodadSetCount; s++)
                {
                    string setName = wmo.GetDoodadSetName(s);
                    wmo.TryGetDoodadSetRange(s, out _, out int startIdx, out int count);
                    bool isActive = s == wmo.ActiveDoodadSet;
                    string status = isActive ? "[ACTIVE]" : "";
                    setsSection.Row($"Set {s}: {setName}", $"Start: {startIdx}, Count: {count} {status}", isActive);
                    if (!isActive)
                    {
                        setsSection.Action("switch_wmo_doodad_set", $"Activate Set {s}: {setName}", s);
                    }
                }
            }
        }

        AppendSpawnDialogueAndQuests(builder, inst);

        builder.AddSection("WMO Actions")
            .Action("frame_selection", "Frame in Camera")
            .Action("copy_asset_path", "Copy Asset Path");
    }

    private void BuildWmoDoodadInspector(InspectorContentBuilder builder, ObjectInstance inst)
    {
        builder.ObjectType = "WMO Doodad";
        builder.Headline = $"WMO Doodad '{Path.GetFileName(inst.ModelPath)}' (Index {inst.PlacementEntryIndex})";

        var placement = builder.AddSection("Placement");
        placement.Row("Asset", inst.ModelPath, isImportant: true);
        float wowX = WoWConstants.MapOrigin - inst.PlacementPosition.Y;
        float wowY = WoWConstants.MapOrigin - inst.PlacementPosition.X;
        float wowZ = inst.PlacementPosition.Z;
        placement.Row("World Position", $"({inst.PlacementPosition.X:F2}, {inst.PlacementPosition.Y:F2}, {inst.PlacementPosition.Z:F2})");
        placement.Row("WoW Coordinates", $"({wowX:F2}, {wowY:F2}, {wowZ:F2})");
        placement.Row("Rotation", $"({inst.PlacementRotation.X:F1}°, {inst.PlacementRotation.Y:F1}°, {inst.PlacementRotation.Z:F1}°)");
        placement.Row("Scale", $"{inst.PlacementScale:F3}");
        if (inst.SelectionBoundsResolved)
        {
            placement.Row("Local Bounds", $"Min ({inst.LocalBoundsMin.X:F2}, {inst.LocalBoundsMin.Y:F2}, {inst.LocalBoundsMin.Z:F2}) Max ({inst.LocalBoundsMax.X:F2}, {inst.LocalBoundsMax.Y:F2}, {inst.LocalBoundsMax.Z:F2})");
        }

        var parentSection = builder.AddSection("Parent WMO & Def");
        parentSection.Row("MODD Table Index", $"{inst.PlacementEntryIndex}", isImportant: true);

        if (_worldScene?.Selection.TryGetSelectedWmoDoodad(out WmoDoodadInfo doodadInfo, out _, out ObjectInstance parentWmo) == true)
        {
            parentSection.Row("Parent WMO Model", parentWmo.ModelPath, isImportant: true);
            parentSection.Row("Parent WMO Index", $"{_worldScene.Selection.SelectedWmoParentIndex}");

            string normKey = WorldAssetManager.NormalizeKey(parentWmo.ModelPath);
            WmoRenderer? wmoRenderer = _worldScene.Assets.GetWmo(normKey);
            if (wmoRenderer != null)
            {
                string defName = wmoRenderer.GetDoodadDefName(doodadInfo.DoodadDefIndex);
                if (!string.IsNullOrEmpty(defName))
                    parentSection.Row("MODN Def Name", defName);

                if (wmoRenderer.TryGetDoodadDef(doodadInfo.DoodadDefIndex, out var doodadDef))
                {
                    uint color = doodadDef.Color;
                    byte a = (byte)((color >> 24) & 0xFF);
                    byte r = (byte)((color >> 16) & 0xFF);
                    byte g = (byte)((color >> 8) & 0xFF);
                    byte b = (byte)(color & 0xFF);
                    parentSection.Row("Color (BGRA)", $"#{r:X2}{g:X2}{b:X2}{a:X2}");
                }

                var groups = wmoRenderer.GetRenderGroupsForDoodadDef(doodadInfo.DoodadDefIndex);
                if (groups.Count > 0)
                {
                    parentSection.Row("Referenced Groups", string.Join(", ", groups.Select(g => $"[{g}] {wmoRenderer.GetRenderGroupName(g)}")));
                }
            }
        }

        builder.AddSection("Doodad Actions")
            .Action("frame_selection", "Frame Doodad")
            .Action("copy_asset_path", "Copy Asset Path");
    }

    private void BuildMdxInspector(InspectorContentBuilder builder, ObjectInstance inst)
    {
        string kind = inst.ModelPath.EndsWith(".m2", StringComparison.OrdinalIgnoreCase) ? "M2" : "MDX";
        builder.ObjectType = !string.IsNullOrEmpty(inst.AssetKind) ? inst.AssetKind : kind;
        if (!string.IsNullOrEmpty(inst.DisplayName))
        {
            string sub = !string.IsNullOrEmpty(inst.Subname) ? $" <{inst.Subname}>" : "";
            builder.Headline = $"{inst.DisplayName}{sub} ({kind})";

            var entity = builder.AddSection("Entity Identity");
            entity.Row("Name", inst.DisplayName, isImportant: true);
            if (!string.IsNullOrEmpty(inst.Subname))
                entity.Row("Title / Subname", $"<{inst.Subname}>", isImportant: true);
            if (inst.SpawnEntryId.HasValue)
                entity.Row("Template Entry", $"{inst.SpawnEntryId.Value}", isImportant: true);
            if (!string.IsNullOrEmpty(inst.AssetKind))
                entity.Row("Entity Kind", inst.AssetKind);
            if (inst.SpawnId.HasValue)
                entity.Row("Spawn GUID", $"{inst.SpawnId.Value}", isImportant: true);
            if (inst.DisplayId.HasValue)
                entity.Row("Display ID", $"{inst.DisplayId.Value}");
            if (inst.FileDataId.HasValue)
                entity.Row("FileDataID", $"{inst.FileDataId.Value}");
        }
        else
        {
            builder.Headline = $"{kind} '{Path.GetFileName(inst.ModelPath)}' (Index {inst.PlacementEntryIndex})";
        }

        var placement = builder.AddSection("Placement");
        placement.Row("Asset", inst.ModelPath, isImportant: true);
        if (inst.CustomTextures is { Length: > 0 })
        {
            if (inst.CustomTextures.Length == 1)
            {
                placement.Row("NPC Skin / Bake", inst.CustomTextures[0], isImportant: true);
            }
            else
            {
                for (int t = 0; t < inst.CustomTextures.Length; t++)
                    placement.Row($"Skin Texture {t + 1}", inst.CustomTextures[t], isImportant: true);
            }
        }
        float wowX = WoWConstants.MapOrigin - inst.PlacementPosition.Y;
        float wowY = WoWConstants.MapOrigin - inst.PlacementPosition.X;
        float wowZ = inst.PlacementPosition.Z;
        placement.Row("World Position", $"({inst.PlacementPosition.X:F2}, {inst.PlacementPosition.Y:F2}, {inst.PlacementPosition.Z:F2})");
        placement.Row("WoW Coordinates", $"({wowX:F2}, {wowY:F2}, {wowZ:F2})");
        placement.Row("Rotation", $"({inst.PlacementRotation.X:F1}°, {inst.PlacementRotation.Y:F1}°, {inst.PlacementRotation.Z:F1}°)");
        placement.Row("Scale", $"{inst.PlacementScale:F3}");
        if (!inst.SpawnId.HasValue && inst.UniqueId > 0)
            placement.Row("UniqueId", $"{inst.UniqueId}");
        placement.Row("Bounds", $"Min ({inst.BoundsMin.X:F1}, {inst.BoundsMin.Y:F1}, {inst.BoundsMin.Z:F1}) Max ({inst.BoundsMax.X:F1}, {inst.BoundsMax.Y:F1}, {inst.BoundsMax.Z:F1})");

        string normKey = WorldAssetManager.NormalizeKey(inst.ModelPath);
        string lookupKey = !string.IsNullOrEmpty(inst.ModelKey) ? inst.ModelKey : normKey;
        IModelRenderer? modelRenderer = _worldScene?.Assets.GetMdx(lookupKey) ?? _worldScene?.Assets.GetMdx(normKey);
        if (modelRenderer != null)
        {
            var animSection = builder.AddSection("Sequences & Mesh");
            int seqCount = modelRenderer.Animator?.Sequences.Count ?? 0;
            int currSeq = modelRenderer.Animator?.CurrentSequence ?? 0;
            bool isPlaying = modelRenderer.Animator?.IsPlaying ?? false;
            animSection.Row("Sequence Count", $"{seqCount}", isImportant: true);
            animSection.Row("Current Sequence", $"{currSeq} ({(isPlaying ? "Playing" : "Stopped")})");
            animSection.Row("Sub-Objects / Geosets", $"{modelRenderer.SubObjectCount}");
            if (modelRenderer is M2Renderer m2 && m2.RuntimeModel != null)
            {
                uint modelFlags = m2.RuntimeModel.Model.Flags;
                animSection.Row("Model Flags", $"0x{modelFlags:X4} ({FormatFlagsDescriber.DescribeM2ModelFlags(modelFlags)})");
            }

            IReadOnlyList<string> loadedTextures = modelRenderer.LoadedTexturePaths;
            if (loadedTextures.Count > 0)
            {
                var texSection = builder.AddSection($"Resolved Textures ({loadedTextures.Count})");
                for (int t = 0; t < loadedTextures.Count; t++)
                    texSection.Row($"Slot {t}", loadedTextures[t]);
            }
        }

        AppendSpawnDialogueAndQuests(builder, inst);

        var actions = builder.AddSection("Model Actions")
            .Action("frame_selection", "Frame in Camera")
            .Action("copy_asset_path", "Copy Asset Path");
        if (inst.CustomTextures is { Length: > 0 })
            actions.Action("copy_skin_path", "Copy Skin Path");
        actions.Action("open_pm4_workbench", "Open in PM4 Tools");
        actions.Action("magnetize_to_pm4", "Magnetize / Snap to PM4 Template");
        actions.Action("fill_pm4_doodads", "Fill PM4 Doodads with Model");
        if (_pm4DoodadDuplication.CanUndo)
            actions.Action("undo_pm4_duplication", "Undo PM4 Operation");
    }

    private void AppendSpawnDialogueAndQuests(InspectorContentBuilder builder, ObjectInstance inst)
    {
        if (!DialogueSpawnPolicy.TryMatchSpawnForInstance(in inst, _sqlSpawnStreaming.CachedMapSpawns, out WorldSpawnRecord? spawn)
            || spawn == null)
        {
            return;
        }

        _sqlSpawnStreaming.EnsureFlavorDataLoadedForActiveVersion();
        WorldDialogueService dialogue = _sqlSpawnStreaming.DialogueService;

        if (!dialogue.HasFlavorData)
        {
            var loadingSection = builder.AddSection("Dialogue & Gossip");
            loadingSection.Row(
                "Dataset Status",
                dialogue.IsLoading ? "Loading flavor data..." : "Flavor dataset not loaded");
            loadingSection.Action("open_gossip_panel", "Open Gossip Panel");
            return;
        }

        if (spawn.SpawnType == WorldSpawnType.Creature)
        {
            IReadOnlyList<string> gossipList = dialogue.GetGossipForCreature(spawn.EntryId);
            IReadOnlyList<DialogueTextRecord> barks = dialogue.GetBarksForCreature(spawn.EntryId);

            var gossipSection = builder.AddSection("Dialogue & Gossip");
            if (gossipList.Count == 0 && barks.Count == 0)
            {
                gossipSection.Row("Gossip / Barks", "None recorded");
            }
            else
            {
                for (int i = 0; i < gossipList.Count; i++)
                {
                    string label = gossipList.Count == 1 ? "Greeting" : $"Greeting {i + 1}";
                    gossipSection.Row(label, $"\"{DialogueSpawnPolicy.FormatDialogueText(gossipList[i])}\"", isImportant: i == 0);
                }

                int barkPreviewCount = Math.Min(barks.Count, 5);
                for (int i = 0; i < barkPreviewCount; i++)
                {
                    DialogueTextRecord bark = barks[i];
                    gossipSection.Row($"Bark ({bark.Type})", $"\"{DialogueSpawnPolicy.FormatDialogueText(bark.Text)}\"");
                }

                if (barks.Count > barkPreviewCount)
                    gossipSection.Row("Additional Barks", $"+{barks.Count - barkPreviewCount} more in Gossip panel");

                gossipSection.Action("speak_greeting_in_chat", "Speak Greeting in Chat");
            }

            gossipSection.Action("open_gossip_panel", "Open Gossip Panel");
        }

        IReadOnlyList<QuestTemplateRecord> quests = spawn.SpawnType == WorldSpawnType.Creature
            ? dialogue.GetQuestsForCreature(spawn.EntryId)
            : dialogue.GetQuestsForGameObject(spawn.EntryId);

        if (quests.Count > 0 || spawn.SpawnType == WorldSpawnType.Creature)
        {
            var questSection = builder.AddSection("Quests Offered");
            if (quests.Count == 0)
            {
                questSection.Row("Offered Quests", "None recorded");
            }
            else
            {
                for (int i = 0; i < quests.Count; i++)
                {
                    QuestTemplateRecord quest = quests[i];
                    var detailRows = new List<InspectorRow>
                    {
                        new("Quest ID", $"{quest.QuestId}"),
                        new("Level", $"{quest.QuestLevel} (Min {quest.MinLevel})"),
                    };
                    if (!string.IsNullOrWhiteSpace(quest.Objectives))
                        detailRows.Add(new InspectorRow("Objectives", DialogueSpawnPolicy.FormatDialogueText(quest.Objectives)));
                    if (!string.IsNullOrWhiteSpace(quest.Details))
                        detailRows.Add(new InspectorRow("Details", DialogueSpawnPolicy.FormatDialogueText(quest.Details)));

                    questSection.Table($"[{quest.QuestLevel}] {quest.Title}", detailRows);
                }

                if (spawn.SpawnType == WorldSpawnType.GameObject)
                    questSection.Action("open_gossip_panel", "Open Gossip Panel");
            }
        }
    }

    private void BuildStandaloneModelInspector(InspectorContentBuilder builder)
    {
        string modelName = Path.GetFileName(_loadedFilePath ?? "Model");
        if (_renderer is WmoRenderer standaloneWmo)
        {
            builder.ObjectType = "WMO";
            builder.Headline = $"Standalone WMO: {modelName}";

            var info = builder.AddSection("WMO Information");
            info.Row("Asset Path", _loadedFilePath ?? "Unknown", isImportant: true);
            info.Row("Root Flags", $"0x{standaloneWmo.WmoData.Flags:X4} ({FormatFlagsDescriber.DescribeWmoRootFlags(standaloneWmo.WmoData.Flags)})");
            info.Row("Groups", $"{standaloneWmo.GroupRenderCount}");
            info.Row("Doodad Definitions", $"{standaloneWmo.DoodadDefCount}");
            info.Row("Active Doodad Set", $"{standaloneWmo.ActiveDoodadSet} ({standaloneWmo.GetDoodadSetName(standaloneWmo.ActiveDoodadSet)})", isImportant: true);
            info.Row("Total Sets", $"{standaloneWmo.DoodadSetCount}");

            if (standaloneWmo.DoodadSetCount > 0)
            {
                var setsSection = builder.AddSection("Doodad Sets (Live Switch)");
                for (int s = 0; s < standaloneWmo.DoodadSetCount; s++)
                {
                    string setName = standaloneWmo.GetDoodadSetName(s);
                    standaloneWmo.TryGetDoodadSetRange(s, out _, out int startIdx, out int count);
                    bool isActive = s == standaloneWmo.ActiveDoodadSet;
                    string status = isActive ? "[ACTIVE]" : "";
                    setsSection.Row($"Set {s}: {setName}", $"Start: {startIdx}, Count: {count} {status}", isActive);
                    if (!isActive)
                    {
                        setsSection.Action("switch_standalone_wmo_doodad_set", $"Activate Set {s}: {setName}", s);
                    }
                }
            }
        }
        else if (_renderer is IModelRenderer standaloneModel)
        {
            string kind = (_loadedFilePath ?? "").EndsWith(".m2", StringComparison.OrdinalIgnoreCase) ? "M2" : "MDX";
            builder.ObjectType = kind;
            builder.Headline = $"Standalone {kind}: {modelName}";

            var info = builder.AddSection("Model Information");
            info.Row("Asset Path", _loadedFilePath ?? "Unknown", isImportant: true);
            if (standaloneModel is M2Renderer m2 && m2.RuntimeModel != null)
            {
                uint modelFlags = m2.RuntimeModel.Model.Flags;
                info.Row("Model Flags", $"0x{modelFlags:X4} ({FormatFlagsDescriber.DescribeM2ModelFlags(modelFlags)})");
            }
            int seqCount = standaloneModel.Animator?.Sequences.Count ?? 0;
            int currSeq = standaloneModel.Animator?.CurrentSequence ?? 0;
            bool isPlaying = standaloneModel.Animator?.IsPlaying ?? false;
            info.Row("Sequences", $"{seqCount}", isImportant: true);
            info.Row("Current Sequence", $"{currSeq} ({(isPlaying ? "Playing" : "Stopped")})");
            info.Row("Sub-Objects / Geosets", $"{standaloneModel.SubObjectCount}");

            IReadOnlyList<string> loadedTextures = standaloneModel.LoadedTexturePaths;
            if (loadedTextures.Count > 0)
            {
                var texSection = builder.AddSection($"Resolved Textures ({loadedTextures.Count})");
                for (int t = 0; t < loadedTextures.Count; t++)
                    texSection.Row($"Slot {t}", loadedTextures[t]);
            }
        }

        builder.AddSection("Actions")
            .Action("frame_model", "Frame Model")
            .Action("copy_asset_path", "Copy Model Path");
    }

    internal void HandleInspectorAction(InspectorAction action)
    {
        switch (action.Id)
        {
            case "switch_wmo_doodad_set":
                if (_worldScene?.Selection.SelectedInstance.HasValue == true && _worldScene.Selection.SelectedObjectType == ObjectType.Wmo)
                {
                    ObjectInstance inst = _worldScene.Selection.SelectedInstance.Value;
                    string normKey = WorldAssetManager.NormalizeKey(inst.ModelPath);
                    WmoRenderer? wmo = _worldScene.Assets.GetWmo(normKey);
                    if (wmo != null)
                    {
                        int targetSet = WmoDoodadSetResolver.ResolveActiveSetIndex(action.Argument, wmo.DoodadSetCount);
                        wmo.SetActiveDoodadSet(targetSet);
                        _statusMessage = $"Switched WMO '{Path.GetFileName(inst.ModelPath)}' doodad set to {targetSet} ({wmo.GetDoodadSetName(targetSet)}).";
                    }
                }
                break;

            case "switch_standalone_wmo_doodad_set":
                if (_renderer is WmoRenderer standaloneWmo)
                {
                    int targetSet = WmoDoodadSetResolver.ResolveActiveSetIndex(action.Argument, standaloneWmo.DoodadSetCount);
                    standaloneWmo.SetActiveDoodadSet(targetSet);
                    _statusMessage = $"Switched standalone WMO doodad set to {targetSet} ({standaloneWmo.GetDoodadSetName(targetSet)}).";
                }
                break;

            case "frame_selection":
                if (_worldScene?.Selection.SelectedInstance.HasValue == true)
                {
                    ObjectInstance inst = _worldScene.Selection.SelectedInstance.Value;
                    if (inst.BoundsResolved)
                        _modelInspector.FrameBounds(inst.BoundsMin, inst.BoundsMax, mdxMirrorX: false);
                    else
                        _navigatorPanel.FramePoint(inst.PlacementPosition, radius: 5f);
                }
                break;

            case "frame_model":
                _modelInspector.FrameCurrentModel();
                break;

            case "copy_asset_path":
                if (_worldScene?.Selection.SelectedInstance.HasValue == true)
                    _navigatorPanel.CopyTextToClipboard(_worldScene.Selection.SelectedInstance.Value.ModelPath, "Asset Path");
                else if (string.Equals(_selectedObjectType, "WL liquid", StringComparison.OrdinalIgnoreCase)
                    && _investigation.TryFindWlLiquidBodyByKey(_wlLayerSelectedBodyKey, out var wl) && wl != null)
                    _navigatorPanel.CopyTextToClipboard(wl.SourcePath, "WL Source Path");
                else if (!string.IsNullOrEmpty(_loadedFilePath))
                    _navigatorPanel.CopyTextToClipboard(_loadedFilePath, "Model Path");
                break;

            case "copy_skin_path":
                if (_worldScene?.Selection.SelectedInstance.HasValue == true
                    && _worldScene.Selection.SelectedInstance.Value.CustomTextures is { Length: > 0 } skins)
                {
                    _navigatorPanel.CopyTextToClipboard(string.Join("; ", skins), "Skin Path");
                }
                break;

            case "copy_chunk_texture_summary":
                if (_terrainInspection.TryGetPinnedTerrainChunkInspectionTarget(out var chunkInfo, out _)
                    && _terrainInspection.TryResolvePinnedTerrainChunkInspectionData(chunkInfo, out var chunkData, out var tileTextures, out _)
                    && chunkData != null)
                {
                    string summary = InvestigationService.BuildTerrainChunkTextureSummary(chunkInfo, chunkData, tileTextures);
                    _navigatorPanel.CopyTextToClipboard(summary, "Chunk Texture Summary");
                }
                break;

            case "frame_terrain_chunk":
                if (_terrainInspection.TryGetPinnedTerrainChunkInspectionTarget(out var frameChunk, out _))
                    _modelInspector.FrameBounds(frameChunk.BoundsMin, frameChunk.BoundsMax, mdxMirrorX: false);
                break;

            case "copy_terrain_coordinates":
                if (_terrainInspection.TryGetPinnedTerrainChunkInspectionTarget(out var coordinateChunk, out _))
                    _navigatorPanel.CopyTextToClipboard(TerrainInspectionPanelService.BuildTerrainChunkCoordinates(coordinateChunk), "Chunk Coordinates");
                break;

            case "clear_terrain_chunk_selection":
                _terrainInspection.ClearSelectedTerrainChunk();
                break;

            case "magnetize_to_pm4":
                if (_worldScene?.Selection.SelectedInstance.HasValue == true)
                {
                    _pm4DoodadDuplication.MagnetizePlacementToPm4(_worldScene.Selection.SelectedInstance.Value);
                }
                break;

            case "fill_pm4_doodads":
                if (_worldScene?.Selection.SelectedInstance.HasValue == true)
                {
                    ObjectInstance selectedInst = _worldScene.Selection.SelectedInstance.Value;
                    int tileX = selectedInst.TileX;
                    int tileY = selectedInst.TileY;
                    if (!selectedInst.HasTileCoordinate && _terrainInspection.TryGetPinnedTerrainChunkInspectionTarget(out var pinnedChunk, out _))
                    {
                        tileX = pinnedChunk.TileX;
                        tileY = pinnedChunk.TileY;
                    }
                    _pm4DoodadDuplication.DuplicateModelToUnmatchedPm4Doodads(selectedInst, tileX, tileY);
                }
                break;

            case "undo_pm4_duplication":
                _pm4DoodadDuplication.UndoLastDuplication();
                break;

            case "clear_pm4_selection":
                _worldScene?.Pm4Overlay.ClearPm4ObjectSelection();
                break;

            case "open_gossip_panel":
                _sqlSpawnStreaming.SelectGossipSpawnFromCurrentSelection();
                _host.UiManager.OpenViewer(ViewerPanel.Gossip);
                break;

            case "speak_greeting_in_chat":
                _sqlSpawnStreaming.SpeakSelectedCreatureGreetingInChat();
                break;

            case "open_pm4_workbench":
                _pm4Workbench.OpenPm4Workbench(Pm4WorkbenchTab.Selection);
                break;

            case "clear_wl_selection":
                _investigation.ClearSelectedWlLiquidBody(clearListIsolation: true);
                break;

            case "toggle_wl_liquids":
                if (_worldScene != null)
                    _worldScene.ShowWlLiquids = !_worldScene.ShowWlLiquids;
                break;
        }
    }
}
