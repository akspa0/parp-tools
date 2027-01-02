using ImGuiNET;
using WoWViewer.Terrain;
using WoWViewer.UI;
using static WoWViewer.ViewerApp;

namespace WoWViewer;

internal sealed partial class MainMenuBarService
{
    private readonly TerrainFileOperationsService _terrainFiles;
    private readonly ModelWorldFileOperationsService _modelWorldFiles;
    public const string AboutPopupId = "About WoWViewer";
    public const string ManualPopupId = "Viewer Manual";
    public const string ForgetBasePopupId = "Confirm Forget Known-Good Base";
    public const string KeyboardShortcutsPopupId = "Keyboard Shortcuts";
    public const string UiReferencePopupId = "UI Reference";

    public void DrawTerrainFileOperationsContent() => _terrainFiles.DrawContent();
    public void DrawModelExportContent() => _modelWorldFiles.DrawModelExportContent();

    /// <summary>Inject into EditorConvertersPage to replace the legacy converter wrapper.</summary>
    public void DrawConvertersContent()
    {
        if (SharedUiWidgets.SectionHeader("Map Converter", defaultOpen: true, id: "EditorMapConverter"))
        {
            ImGui.TextWrapped("Convert maps using the existing converter service and its output manifest.");
            if (SharedUiWidgets.ActionButton("Launch Map Converter"))
            {
                PrepareMapConverterDialogInputs();
                _showMapConverterDialog = true;
            }
        }
        if (SharedUiWidgets.SectionHeader("WMO Converter", defaultOpen: true, id: "EditorWmoConverter"))
        {
            ImGui.TextWrapped("Convert WMO files using the existing converter service.");
            if (SharedUiWidgets.ActionButton("Launch WMO Converter"))
            {
                PrepareWmoConverterDialogInputs();
                _showWmoConverterDialog = true;
            }
        }
    }

    public void DrawWorldExportContent()
    {
        _modelWorldFiles.DrawWorldExportContent();
        if (SharedUiWidgets.SectionHeader("DAT Conversion", defaultOpen: false, id: "WorldDatExport"))
        {
            MapExportFormats.DrawCheckboxes("world_destination");
            if (SharedUiWidgets.ActionButton("Export Loaded DAT Map...", _terrainManager?.Adapter is AhdrTerrainAdapter && MapExportFormats.Any))
                RunDatExport(_cascAhdrSource.ExportLoadedDatMap);
            if (SharedUiWidgets.ActionButton("Export Nearby Tiles as DAT v26 (experimental)", _terrainManager?.Adapter is StandardTerrainAdapter && _dataSource != null))
                RunDatExport(() => _cascAhdrSource.ExportNearbyTilesAsDatV26(radius: 2));
            ImGui.TextDisabled("Uses the existing DAT exporter and its output/manifest status; runtime confirmation is operator-owned.");
        }
    }

    // The existing provider is a submenu: call inside a manager-owned world settings menu.
    public void DrawDatHeightScaleMenuContent() => _cascAhdrSource.DrawAhdrHeightScaleMenu();
    public void RequestAbout() => _openAboutPopup = true;
    public void RequestManual() => _openManualPopup = true;
    public void RequestKeyboardShortcuts() => _showKeyboardShortcutsWindow = true;
    public void RequestUiReference() => _showUiReferenceWindow = true;

    /// <summary>Drain at the manager popup root. IDs are content keys, not shell types.</summary>
    public bool TryTakePopupRequest(out string popupId)
    {
        if (_openForgetKnownGoodClientConfirm)
        {
            _openForgetKnownGoodClientConfirm = false;
            popupId = ForgetBasePopupId;
        }
        else if (_openAboutPopup)
        {
            _openAboutPopup = false;
            popupId = AboutPopupId;
        }
        else if (_openManualPopup)
        {
            _openManualPopup = false;
            popupId = ManualPopupId;
        }
        else if (_showKeyboardShortcutsWindow)
        {
            _showKeyboardShortcutsWindow = false;
            popupId = KeyboardShortcutsPopupId;
        }
        else if (_showUiReferenceWindow)
        {
            _showUiReferenceWindow = false;
            popupId = UiReferencePopupId;
        }
        else { popupId = ""; return false; }
        return true;
    }

    /// <summary>Draw inside the manager-owned popup. True requests closing it.</summary>
    public bool DrawPopupContent(string popupId)
    {
        switch (popupId)
        {
            case AboutPopupId:
                DrawAboutContent();
                return SharedUiWidgets.ActionButton("Close##about");
            case ManualPopupId:
                DrawManualContent();
                return SharedUiWidgets.ActionButton("Close##manual");
            case KeyboardShortcutsPopupId:
                DrawKeyboardShortcutsContent();
                return SharedUiWidgets.ActionButton("Close##shortcuts");
            case ForgetBasePopupId:
                string name = string.IsNullOrWhiteSpace(_pendingForgetKnownGoodClientDisplayName)
                    ? "this saved base" : _pendingForgetKnownGoodClientDisplayName!;
                ImGui.TextWrapped($"Remove saved base '{name}'?");
                if (!string.IsNullOrWhiteSpace(_pendingForgetKnownGoodClientPath)) ImGui.TextWrapped(_pendingForgetKnownGoodClientPath);
                if (SharedUiWidgets.ActionButton("Remove##saved_base"))
                {
                    if (!string.IsNullOrWhiteSpace(_pendingForgetKnownGoodClientPath))
                        _clientDialogs.ForgetKnownGoodClientPath(_pendingForgetKnownGoodClientPath);
                    OnPopupClosed(popupId);
                    return true;
                }
                ImGui.SameLine();
                if (SharedUiWidgets.ActionButton("Cancel##saved_base")) { OnPopupClosed(popupId); return true; }
                return false;
            default:
                throw new ArgumentOutOfRangeException(nameof(popupId), popupId, "Unknown main-menu popup content.");
        }
    }

    /// <summary>Also call on manager title-bar close and escape paths.</summary>
    public void OnPopupClosed(string popupId)
    {
        if (popupId == ForgetBasePopupId) _settings.ClearPendingForgetKnownGoodClientPath();
    }

    /// <summary>
    /// In-app manual: reference material that used to clutter the PM4 sidebar. Kept in one
    /// scrollable window so the sidebars stay focused on controls and selection state.
    /// </summary>
    private static void DrawManualContent()
    {
        ImGui.TextUnformatted("Viewer Manual");
        ImGui.TextDisabled("Reference material. For controls, see Help > UI Reference; for keys, Help > Keyboard Shortcuts.");
        ImGui.Spacing();

        if (!ImGui.TreeNodeEx("PM4 Format Reference##ManualPm4", ImGuiTreeNodeFlags.DefaultOpen))
            return;

        ImGui.TextWrapped("PM4 (per-ADT tile) and PD4 (per-WMO) are server-side navigation-mesh files. Authoritative reference: docs/wowdev-wiki/pm4-pd4-draft.md and Titi's PM4.md (github.com/T1ti/wowdecomp, 2027-01-01 delta).");
        ImGui.Spacing();

        if (ImGui.TreeNodeEx("Surfaces & meshes (MSUR / MSVT / MSVI)##ManualPm4Surfaces", ImGuiTreeNodeFlags.DefaultOpen))
        {
            ImGui.TextWrapped("MSUR (32 B) - walkable floor polygon. 0x00 PATHSURFACE_FLAGS (distinct from MPRR's PATHCELL_FLAGS): 0x10 WMO surface, 0x02 outdoor, 0x04 floor under WMO liquid only (under terrain water no floor has it), 0x01 tracks MOGP 0x8000, most likely 'counts as outdoors' (inferred). Class 0x03 is M2 doodads (key 0). 0x01 vertex count, 0x02 MSLK count, 0x04 Newell normal, 0x10 plane distance through vertex 0, 0x14 first MSVI index, 0x18 first MSLK index, 0x1C the WMO's MODF position[1] (height; 0 for M2s; liquid surface height on 0x04 floors).");
            ImGui.TextWrapped("MSVT (12 B) vertices and MSVI (4 B) polygon-fan indices use YXZ axis order. MSVI and MSLK windows are back to back in MSUR order; MSVT holds every vertex once, in first-use order.");
            ImGui.TreePop();
        }

        if (ImGui.TreeNodeEx("Links, portals & path points (MSLK / MSPV / MSPI / MSCN)##ManualPm4Links", ImGuiTreeNodeFlags.DefaultOpen))
        {
            ImGui.TextWrapped("MSLK (20 B) directed adjacency edge. 0x00 flags are bits: 0x01 fully shared edge, 0x02 partly shared collinear (2 yd portal quad), 0x04 non-collinear (gap 0.3-1.3 yd) are mutually exclusive; 0x08 height step (>2/3 yd at portal) only with 0x02 or 0x04; 0x10 destructible-building link with any (all 9,458 intra-tile links with both ends in MDSF, none of the other 1,248,104). 0x01 source edge ordinal, 0x04 connection id (dense from 0), 0x08..0x0B MSPI window, 0x0C..0x13 SMPathRef: u32 tile 0xFFFF0000 | y<<8 | x (0xFFFFFFFF in PD4), u30 target MSUR index + u2 type 2.");
            ImGui.TextWrapped("MSPV (12 B) / MSPI (4 B) are vertical 2-yard portal quads on partly shared, stepped or non-collinear edges. MSCN (12 B) are path-graph points: MSCN[i] for i < len(MSUR) is polygon i's point from the frame; MSCN[len(MSUR) + connection id] is the portal point (middle of a shared edge, or mean of portal corners in x/y with z on the polygon's plane).");
            ImGui.TreePop();
        }

        if (ImGui.TreeNodeEx("Terrain, quadtree & destructibles (MPRL / MPRR / MSHD / MDB*)##ManualPm4Terrain", ImGuiTreeNodeFlags.DefaultOpen))
        {
            ImGui.TextWrapped("MPRL (24 B) ground contact: 0x00..0x07 SMPathRef (same eight bytes as MSLK 0x0C..0x13): u32 tile 0xFFFF0000 | y<<8 | x, u30 touched MSUR index + u2 type 2; 0x08 placement-frame position; 0x14 i30 polygon edge (-1 inside) + u2 0, with 0x16 0x3FFF when interior. Each record is a terrain leaf to object polygon connection.");
            ImGui.TextWrapped("MPRR (16 B) implicit 512x512 quadtree: +0x03 PATHCELL_FLAGS bitfield (0 internal; 0x01 every cell, 0x02 walkable, 0x04 steep, 0x08 deep liquid >1.5 yd and then neither 0x02 nor 0x04, 0x10 closed under WMO / hole / impassable chunk / M2 on dry ground — not 'a WMO', 0x20 with 0x08 alone = M2 obstacle in water where the cell stays open). Observed leaves: 0x03 walkable, 0x05 steep, 0x09 deep liquid, 0x11 closed, 0x19 deep liquid + closed/hole/WMO (holes under deep liquid are 0x19, not 0x29), 0x29 deep liquid + M2 obstacle (open). +0x04 quarter-yard liquid height when bit 0x08 set. Terrain heights are not stored in PM4; they are the ADT's.");
            ImGui.TextWrapped("MSHD (32 B) header: a (0x00) and c (0x08) follow the object geometry extent; b (0x04) is constant over a group of neighbouring tiles (b = 1 marks an empty stub). MDBH/MDBI/MDBF/MDOS/MDSF are the destructible tables and per-surface state links. MVER is 0x3010 in a PM4 and 0x30 in a PD4 (0x30 is the high byte of 0x3010); PD4 chunk order is MVER MCRC MSHD MSPV MSPI MSCN MSLK MSVT MSVI MSUR, with MSUR flags 0x00/0x02 only and heights 0 (0x10 and the height are added when a tile places the model). Classic view (WoWEdit 'Data 1.9.0' Scholomance): opaque gray floors with white edges, dark blue under liquid, white portals, red step-up, cyan line on each link's point.");
            ImGui.TreePop();
        }

        if (ImGui.TreeNodeEx("Coordinates & viewer grouping##ManualPm4Coords", ImGuiTreeNodeFlags.DefaultOpen))
        {
            ImGui.TextWrapped("MSVT/MSPV/MSCN use YXZ: world = (17066.666 - x, 17066.666 - y, z). MPRL uses ZXY with height in Y: world = (17066.666 - z, 17066.666 - x, y).");
            ImGui.TextWrapped("MSUR 0x1C is the WMO's MODF position[1] (height), 0 for M2s. The viewer groups tiles into hulls by its top 24 bits (Ck24) plus connected components (Viewer Part).");
            ImGui.TreePop();
        }

        ImGui.TreePop();
    }

    private static void DrawAboutContent()
    {
        ImGui.TextUnformatted(ViewerProductName);
        ImGui.TextDisabled($"Version {GetViewerDisplayVersion()}");
        ImGui.Spacing();
        ImGui.TextWrapped("Interactive 3D world/model viewer, archaeology workbench, and PM4 restoration suite for WoW Alpha 0.5.3 through 5.x and WoW: Forever (CASC).");
        ImGui.Spacing();
        ImGui.TextWrapped("Author: github.com/akspa0/parp-tools");
        ImGui.Spacing();
        ImGui.TextUnformatted("In memory of Hayven Games");
        ImGui.TextWrapped("An inspiration for this project and a friend, whose short films explored World of Warcraft's secrets and little-known details through game footage.");
        ImGui.Spacing();
        ImGui.Separator();
        ImGui.TextWrapped("Thanks to...");
        ImGui.TextWrapped("Marlamin, schlumpf, Dovah, Pirate the Explorer, fean, implave, IS4, Mjollna, Adspartan (Noggit), and Skarn (Noggit-Red).");
        ImGui.TextWrapped("Special thanks to Kruithne for wow.export, whose tools and format research have been invaluable to the community.");
        ImGui.TextWrapped("Special thanks to Titi for PM4/PD4 decoding research and documentation (github.com/T1ti/wowdecomp), the naming and semantics authority for our PM4 work.");
        ImGui.TextWrapped("Without the WoW Exploration community, this project would not exist. Everyone named here contributed inspiration to this project in some way.");
        ImGui.TextDisabled("This tooling is about restoration, not touching up or polishing what we recover - it is the instrument for restoring what already exists. Noggit and Noggit-Red remain the preferred editors for fine-tuning the results this library and tooling produce.");
        ImGui.Spacing();
        ImGui.TextWrapped("Special thanks to WoWdev.wiki, Exploration Reboot, and The Alpha Project!");
        ImGui.Spacing();
    }

    private void LoadPickedFile(string path)
    {
        try
        {
            if (!File.Exists(path)) throw new FileNotFoundException("Selected file no longer exists.", path);
            _lastLooseOverlayPath = Path.GetDirectoryName(path);
            _statusMessage = "";
            _modelLoader.LoadFileFromDisk(path);
            // The loader catches failures and may defer world loading. Preserve its result;
            // never overwrite it with an unconditional 'Loaded' or claim async completion.
            string result = _statusMessage;
            _statusMessage = string.IsNullOrWhiteSpace(result) ? $"Load requested: {path}" : $"{result} — {path}";
        }
        catch (Exception ex) { _statusMessage = $"Open failed — {path}: {ex.Message}"; }
    }

    private void RunFolderAction(string path, Action action)
    {
        try
        {
            if (!Directory.Exists(path)) throw new DirectoryNotFoundException(path);
            _statusMessage = "";
            action();
            string result = _statusMessage;
            _statusMessage = string.IsNullOrWhiteSpace(result) ? $"Folder action requested: {path}" : $"{result} — {path}";
        }
        catch (Exception ex) { _statusMessage = $"Folder action failed — {path}: {ex.Message}"; }
    }

    private void RunDatExport(Action action)
    {
        try
        {
            _statusMessage = "Select DAT output; export completion will be reported by the existing exporter.";
            action();
            if (_statusMessage.StartsWith("DAT v26 export: 0 tiles", StringComparison.Ordinal))
                _statusMessage = $"DAT export failed: no artifacts written. {_statusMessage}";
        }
        catch (Exception ex) { _statusMessage = $"DAT export failed: {ex.Message}"; }
    }

    private void HandleFileOperationRequests()
    {
        if (_wantTerrainExport)
        {
            _wantTerrainExport = false;
            var kind = _terrainExportKind;
            _terrainExportKind = TerrainExportKind.None;
            _terrainFiles.RequestExport(kind);
        }
        if (_wantTerrainImport)
        {
            _wantTerrainImport = false;
            var kind = _terrainImportKind;
            _terrainImportKind = TerrainImportKind.None;
            _terrainFiles.RequestImport(kind);
        }
        if (_wantExportGlbCollision)
        {
            _wantExportGlbCollision = false;
            if (_loadedFilePath != null && _renderer != null) _modelWorldFiles.RequestModelExport(true);
            else _modelWorldFiles.RequestWorldExport(TerrainTileScope.CurrentTile, true);
        }
        if (_wantExportGlb)
        {
            _wantExportGlb = false;
            if (_loadedFilePath != null && _renderer != null) _modelWorldFiles.RequestModelExport(false);
            else _modelWorldFiles.RequestWorldExport(TerrainTileScope.CurrentTile, false);
        }
        if (_wantExportMapGlbTiles)
        {
            _wantExportMapGlbTiles = false;
            _modelWorldFiles.RequestWorldExport(_mapGlbScope, false);
        }
    }
}
