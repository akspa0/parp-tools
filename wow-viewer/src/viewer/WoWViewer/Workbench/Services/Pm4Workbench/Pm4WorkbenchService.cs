using System.Numerics;
using System.Text;
using System.Text.Json;
using System.Globalization;
using ImGuiNET;
using WoWViewer.Logging;
using WoWViewer.Terrain;
using WoWViewer.Terrain.Pm4;
using WoWViewer.Workbench;
using WoWViewer.UI;
using WoWViewer.Terrain.Pm4.UI;
using MslkEntry = WowViewer.Core.PM4.Models.Pm4MslkEntry;
using static WoWViewer.ViewerApp;
using ObjectInstance = WowViewer.Core.Runtime.World.WorldObjectInstance;

namespace WoWViewer;

/// <summary>
/// PM4 inspection: overlay, selection, info, outliner, object groups, and inspection exports.
/// Extracted verbatim from <see cref="ViewerApp"/> (Epic 251 U-01). World and app state it
/// needs comes only through <see cref="IViewerAppHost"/>; the bridge members below keep the
/// names the moved code used inside ViewerApp, so no moved body was edited.
/// </summary>
internal sealed partial class Pm4WorkbenchService
{
    private readonly IViewerAppHost _host;

    internal Pm4WorkbenchService(IViewerAppHost host)
    {
        _host = host;
    }

    // Host bridge: see Pm4WorkbenchService.Host.cs.

    private enum InspectionPage { Overlay, Selection, Info, Outliner, ObjectGroups }
    private static readonly string[] InspectionPageLabels = ["Overlay", "Selection", "Info", "Outliner", "Object Groups"];

    private string _loosePm4InputPath = string.Empty;

    /// <summary>Opens the shared path picker for a loose PM4/PD4 file (no typed path).</summary>
    private void RequestLoosePm4File()
    {
        ImGuiPathPicker.Instance.Open(
            "Select Loose PM4 / PD4 File",
            pickFolder: false,
            initialPath: string.IsNullOrWhiteSpace(_loosePm4InputPath) ? null : _loosePm4InputPath,
            filterExtension: ".pm4;.pd4",
            path =>
            {
                try
                {
                    if (!System.IO.File.Exists(path))
                        throw new System.IO.FileNotFoundException("Selected file no longer exists.", path);
                    if (_worldScene.Pm4Overlay.LoadLoosePm4File(path))
                    {
                        _loosePm4InputPath = path;
                        _statusMessage = $"Loaded loose PM4/PD4 file: {System.IO.Path.GetFileName(path)}";
                    }
                    else
                    {
                        _statusMessage = $"Failed to decode loose PM4/PD4 file: {path}";
                    }
                }
                catch (Exception ex)
                {
                    _statusMessage = $"Open PM4/PD4 failed - {path}: {ex.Message}";
                }
            });
    }

    internal void OpenPm4Workbench(Pm4WorkbenchTab tab)
    {
        _host.UiManager.OpenViewer(ViewerPanel.PM4);
        _pendingPm4WorkbenchTab = tab;
    }

    internal void DrawPm4WorkbenchInspector()
    {
        if (_worldScene == null)
        {
            ImGui.TextDisabled("PM4 workbench becomes available once a world scene is loaded.");
            return;
        }

        ImGui.TextDisabled("Hover stays lightweight. Click a PM4 object to inspect it here.");
        DrawPm4GlossarySummary();

        _pendingPm4WorkbenchTab = null;

        // 1. Core PM4 Overlay & Geometry Layer Controls
        DrawPm4OverlayWorkbenchContent();

        // 2. Live PM4 Alignment & Magnetization Widget
        DrawPm4AlignmentWidget();

        // 3. Selected PM4 Object Details & Exports
        if (SharedUiWidgets.SectionHeader("Selected PM4 Object Details & Exports", defaultOpen: true, id: "Pm4SelectedInspector"))
        {
            DrawPm4SelectionWorkbenchContent();
        }

        // 4. PM4 Outliner & Hierarchy
        if (SharedUiWidgets.SectionHeader("PM4 Outliner & Hierarchy", defaultOpen: false, id: "Pm4OutlinerWidget"))
        {
            DrawPm4Outliner();
        }

        // 5. PM4 Object Groups
        if (SharedUiWidgets.SectionHeader("PM4 Object Groups", defaultOpen: false, id: "Pm4ObjectGroupsWidget"))
        {
            DrawPm4ObjectGroups();
        }
    }

    private void DrawPm4AlignmentWidget()
    {
        if (_worldScene != null)
            Pm4WorkbenchSidebarService.Instance.DrawAlignmentAndDuplication(_worldScene.Pm4Overlay, _host, _worldScene);
    }

    private void DrawPm4GlossarySummary()
    {
        if (!SharedUiWidgets.SectionHeader("PM4 Glossary & Format Reference", defaultOpen: false, id: "Pm4Glossary"))
            return;

        ImGui.PushTextWrapPos(0f);
        ImGui.TextWrapped(
            "PM4 (per-ADT tile) and PD4 (per-WMO) are server-side navigation-mesh files. " +
            "Authoritative reference: docs/wowdev-wiki/pm4-pd4-draft.md & Titi's PM4.md.");
        ImGui.Spacing();

        if (ImGui.TreeNodeEx("Core Surface & Mesh Chunks (MSUR / MSVT / MSVI)##Pm4GlossarySurfaces", ImGuiTreeNodeFlags.DefaultOpen))
        {
            ImGui.TextColored(new Vector4(0.85f, 0.75f, 0.45f, 1f), "MSUR (32 B) - Walkable floor polygon record:");
            ImGui.TextWrapped(
                "  * 0x00 (flags / surface_class): 0x01 bit0, 0x02 outdoor, 0x04 steep, 0x10 WMO. 0x03 = M2 doodad / outdoor (Z=0); 0x10..0x15 = WMO interior/exterior/steep classes.\n" +
                "  * 0x01 (msvi_index_count) & 0x14 (MSVI_first_index): polygon fan MSVI[0x14 .. +0x01) into MSVT.\n" +
                "  * 0x02 (mslk_index_count) & 0x18 (mslk_first_index): contiguous adjacency window MSLK[0x18 .. +0x02).\n" +
                "  * 0x04..0x0C (normal) & 0x10 (plane_distance): plane equation (-dot(normal, v0) in raw MSVT space).\n" +
                "  * 0x1C (placement_z): IEEE-754 float equal to producing MODF Position.Z (0.0f for 0x03 M2/unattributed buckets).");
            ImGui.Spacing();
            ImGui.TextColored(new Vector4(0.85f, 0.75f, 0.45f, 1f), "MSVT (12 B) & MSVI (4 B) - Surface mesh:");
            ImGui.TextWrapped("Surface mesh vertices (C3Vector, YXZ axis order) and uint32 polygon-fan vertex indices.");
            ImGui.TreePop();
        }

        if (ImGui.TreeNodeEx("Adjacency, Wall Quads & Contours (MSLK / MSPV / MSPI / MSCN)##Pm4GlossaryLinks", ImGuiTreeNodeFlags.DefaultOpen))
        {
            ImGui.TextColored(new Vector4(0.85f, 0.75f, 0.45f, 1f), "MSLK (20 B) - Directed surface-adjacency edge:");
            ImGui.TextWrapped(
                "  * 0x00 (flags): 0x01 Full Edge, 0x02 Portal Quad (carries MSPI/MSPV vertical quad), 0x04 Non-Collinear, 0x08 Target Higher, 0x10 Local WMO.\n" +
                "  * 0x01 (group / edge_ordinal): per-surface edge/group byte.\n" +
                "  * 0x08..0x0B (MSPI_first_index int24 + MSPI_index_count uint8): MSPI vertical-quad window (-1 if none).\n" +
                "  * 0x0C (target_tile): packed tile address 0xFFFF0000 | (tileY << 8) | tileX.\n" +
                "  * 0x10 (RefIndex uint16) & 0x12 (SystemFlag uint16): MSUR polygon index (or MSCN anchor when flagged).");
            ImGui.Spacing();
            ImGui.TextColored(new Vector4(0.85f, 0.75f, 0.45f, 1f), "MSPV (12 B) & MSPI (4 B) - Vertical wall quads:");
            ImGui.TextWrapped("Vertical wall-quad vertices and indices referenced by portal-quad (0x02) MSLK entries.");
            ImGui.Spacing();
            ImGui.TextColored(new Vector4(0.85f, 0.75f, 0.45f, 1f), "MSCN (12 B) - Exterior boundary / collision normal anchors:");
            ImGui.TextWrapped("C3Vector exterior contour anchors (cyan) referenced by MSLK RefIndex / boundary sequences.");
            ImGui.TreePop();
        }

        if (ImGui.TreeNodeEx("Terrain Contact, Quadtree & Destructibles (MPRL / MPRR / MSHD / MDB*)##Pm4GlossaryTerrain", ImGuiTreeNodeFlags.DefaultOpen))
        {
            ImGui.TextColored(new Vector4(0.85f, 0.75f, 0.45f, 1f), "MPRL (24 B) - Terrain cell to object polygon contacts:");
            ImGui.TextWrapped("0x00 = tile id (y<<8|x); 0x04 = TouchedMsurIndex (< len(MSUR), plane-coincident); 0x08 = placement-frame position; 0x14 = PolygonEdgeIndex (-1 = interior, >=0 = edge); 0x16 = 0x3FFF when interior else 0.");
            ImGui.Spacing();
            ImGui.TextColored(new Vector4(0.85f, 0.75f, 0.45f, 1f), "MPRR (16 B) - Implicit 512x512 Terrain Quadtree:");
            ImGui.TextWrapped("Fixed 16-byte blocks: +0x03 nodeType (0 = internal 4 children; non-zero = leaf: 0x03 Walkable, 0x05 Too Steep, 0x09 Swim Liquid, 0x11 Object-Covered, 0x19 Liquid Under MSUR, 0x29 Liquid+Object; +0x04 quarter-yard liquid height when bit 0x08 set).");
            ImGui.Spacing();
            ImGui.TextColored(new Vector4(0.85f, 0.75f, 0.45f, 1f), "MSHD (32 B) - Tile Header:");
            ImGui.TextWrapped("0x00 & 0x08 = world-unit spans (<= 534); 0x04 (RegionId) == 1 marks an empty stub tile; 0x0C..0x1C are tile metadata/zeroes.");
            ImGui.Spacing();
            ImGui.TextColored(new Vector4(0.85f, 0.75f, 0.45f, 1f), "MDBH / MDBI / MDBF / MDOS / MDSF - Destructibles:");
            ImGui.TextWrapped("Destructible-building table and per-surface destruction state links (MDSF maps msur_index -> mdos_index -> MDBF filename).");
            ImGui.TreePop();
        }

        if (ImGui.TreeNodeEx("Coordinates & Viewer Grouping (Placement Z / Viewer Part)##Pm4GlossaryViewer", ImGuiTreeNodeFlags.DefaultOpen))
        {
            ImGui.TextColored(new Vector4(0.85f, 0.75f, 0.45f, 1f), "Coordinates:");
            ImGui.TextWrapped("MSVT/MSPV/MSCN use YXZ: world = (17066.666 - x, 17066.666 - y, z). MPRL uses ZXY with height in Y: world = (17066.666 - z, 17066.666 - x, y).");
            ImGui.Spacing();
            ImGui.TextColored(new Vector4(0.85f, 0.75f, 0.45f, 1f), "MSUR.0x1C (Placement Z & Ck24):");
            ImGui.TextWrapped("IEEE-754 float32 placement Z (0.0 for M2 0x03 surfaces). Viewer groups tiles into hulls using its top 24 bits (Ck24 = MSUR._0x1C >> 8) plus connected components (Viewer Part).");
            ImGui.TreePop();
        }
        ImGui.PopTextWrapPos();
    }

    internal void DrawPm4OverlayWorkbenchContent()
    {
        if (_worldScene == null)
            return;

        Pm4WorkbenchSidebarService.Instance.DrawOverlaySettings(
            _worldScene.Pm4Overlay,
            _loosePm4InputPath,
            RequestLoosePm4File,
            ExportPm4OverlayReport,
            () => _host.UiManager.OpenViewerDock(ViewerPanel.Exports));

        Pm4WorkbenchSidebarService.Instance.DrawPaletteAndLegend(
            _worldScene.Pm4Overlay,
            GetPm4ColorModeLabel);

        Pm4WorkbenchSidebarService.Instance.DrawSurfaceClassFilterMatrix(
            _worldScene.Pm4Overlay);

        if (_worldScene.Pm4Overlay.IsPm4Loading)
            ImGui.TextColored(new Vector4(1.0f, 0.85f, 0.35f, 1.0f), $"PM4 loading... {_worldScene.Pm4Overlay.Pm4Status}");
        else if (_worldScene.Pm4Overlay.Pm4LoadAttempted)
            ImGui.TextDisabled($"PM4: {_worldScene.Pm4Overlay.Pm4LoadedFiles}/{_worldScene.Pm4Overlay.Pm4TotalFiles} files, {_worldScene.Pm4Overlay.Pm4VisibleObjectCount}/{_worldScene.Pm4Overlay.Pm4ObjectCount} objects, {_worldScene.Pm4Overlay.Pm4VisibleLineCount}/{_worldScene.Pm4Overlay.Pm4LineCount} lines, {_worldScene.Pm4Overlay.Pm4VisibleTriangleCount}/{_worldScene.Pm4Overlay.Pm4TriangleCount} tris, {_worldScene.Pm4Overlay.Pm4VisiblePositionRefCount}/{_worldScene.Pm4Overlay.Pm4PositionRefCount} refs");
        else
            ImGui.TextDisabled("Toggle PM4 Overlay to lazy-load navmesh debug data.");

        if (_worldScene.Pm4Overlay.Pm4LoadAttempted)
        {
            int totalMsur = _worldScene.Pm4Overlay.Pm4TotalMsurCount;
            int shortIdx = _worldScene.Pm4Overlay.Pm4DroppedShortIndexCount;
            int oorMsvi = _worldScene.Pm4Overlay.Pm4DroppedOutOfRangeMsviCount;
            int emptyComp = _worldScene.Pm4Overlay.Pm4DroppedEmptyComponentCount;
            int longEdge = _worldScene.Pm4Overlay.Pm4RejectedLongEdges;
            int keptSurfaces = totalMsur - shortIdx - oorMsvi - emptyComp;
            ImGui.TextColored(new Vector4(1.0f, 0.85f, 0.35f, 1.0f),
                $"MSUR: {totalMsur} raw | kept: {keptSurfaces} | dropped: short-index={shortIdx}, out-of-range={oorMsvi}, empty={emptyComp}, long-edge-lines={longEdge}");
            ImGui.TextDisabled($"Status: {_worldScene.Pm4Overlay.Pm4Status}");
        }
    }

    internal void DrawPm4SelectionWorkbenchContent()
    {
        if (_worldScene == null)
            return;

        if (SharedUiWidgets.SectionHeader("PM4 Exports", defaultOpen: false, id: "Pm4InspectionExports"))
        {
            if (SharedUiWidgets.ActionButton("Open Export Workbench...##Pm4JumpExport"))
                _host.UiManager.OpenViewerDock(ViewerPanel.Exports);
            DrawPm4ExportCommandSet();
        }

        if (!_worldScene.Pm4Overlay.HasSelectedPm4Object || !_worldScene.Pm4Overlay.SelectedPm4ObjectKey.HasValue)
        {
            ImGui.TextDisabled("No PM4 object selected. Left-click PM4 geometry to inspect one object at a time.");
            DrawPm4ObjectCollectionSummary("WorkbenchSelection");
            return;
        }

        if (ImGui.CollapsingHeader("Selected PM4", ImGuiTreeNodeFlags.DefaultOpen))
        {
            var selectedPm4 = _worldScene.Pm4Overlay.SelectedPm4ObjectKey.Value;
            if (_worldScene.Pm4Overlay.TryGetSelectedPm4IdentitySnapshot(out Pm4ObjectIdentitySnapshot snap))
            {
                if (!string.IsNullOrEmpty(snap.MatchedAssetName))
                    ImGui.TextColored(new Vector4(0.45f, 0.90f, 0.55f, 1f), $"{Path.GetFileName(snap.MatchedAssetName)} #{snap.MatchedAssetUniqueId}");

                string compTag = snap.CompoundId >= 0 ? $"Compound #{snap.CompoundId} ({snap.CompoundHullCount} hulls)" : $"Part {selectedPm4.objectPart}";
                ImGui.Text($"Tile {snap.TileX:D2}_{snap.TileY:D2}  |  {compTag}  |  {snap.SurfaceClassSummary}");
                ImGui.TextDisabled($"Dimensions: {snap.Dimensions.X:F1} x {snap.Dimensions.Y:F1} x {snap.Dimensions.Z:F1} yd  ({snap.SurfaceCount} MSUR surfs, {snap.TriangleCount} floor tris)");

                if (ImGui.CollapsingHeader("PM4 Identity & Chunks##RawPm4Inspector"))
                {
                    ImGui.TextDisabled(snap.HasPlacementZ
                        ? $"MSUR.0x1C Placement Z = {snap.PlacementZ:F3} yd (raw 0x{snap.RawMsur0x1C:X8})"
                        : $"MSUR.0x1C Placement Z = none (raw 0x{snap.RawMsur0x1C:X8})");
                    ImGui.TextDisabled($"MSUR.0x00 Breakdown: {snap.SurfaceClassBreakdown}");
                    ImGui.TextDisabled($"MSLK: {snap.MslkEntryCount} entries ({snap.MslkFlagsSummary}), {snap.MslkPortalQuadCount} portals, {snap.CrossTileLinkCount} cross-tile");
                    ImGui.TextDisabled($"MPRL: {snap.MprlContactCount} contacts ({snap.MprlInteriorContactCount} interior, {snap.MprlEdgeContactCount} edge)");
                    if (snap.DestructibleSurfaceCount > 0)
                        ImGui.TextDisabled($"Destructible: {snap.DestructibleSurfaceCount} surfs, state {snap.FirstDestructionState?.ToString() ?? "?"} {snap.DestructibleModelName ?? string.Empty}");
                    ImGui.TextDisabled($"MSHD: {snap.MshdSummary}");

                    if (_worldScene.Pm4Overlay.TryGetSelectedPm4ObjectResearchInfo(out var ri) && ri.MslkRawEntries.Count > 0)
                    {
                        ImGui.Separator();
                        ImGui.TextDisabled($"MSLK raw entries ({ri.MslkRawEntries.Count}):");
                        foreach (string line in ri.MslkRawEntries.Take(5))
                            ImGui.TextUnformatted(line);
                        if (ri.MslkRawEntries.Count > 5)
                            ImGui.TextDisabled($"+ {ri.MslkRawEntries.Count - 5} more");
                    }
                }
            }
            else if (_worldScene.Pm4Overlay.TryGetSelectedPm4ObjectDebugInfo(out Pm4ObjectDebugInfo debugInfo))
            {
                Vector3 span = debugInfo.BoundsMax - debugInfo.BoundsMin;
                ImGui.Text($"Tile ({selectedPm4.tileX}, {selectedPm4.tileY})  Part {selectedPm4.objectPart}");
                ImGui.TextDisabled($"Dimensions: {span.X:F1} x {span.Y:F1} x {span.Z:F1} yd  ({debugInfo.SurfaceCount} surfaces)");
            }

            if (ImGui.Button("Clear PM4 Selection"))
                _worldScene.Pm4Overlay.ClearPm4ObjectSelection();
        }

        DrawSelectedPm4RegionSummary("WorkbenchSelectedRegion");
    }

    // -- PM4 outliner: Region -> Tile -> Object -------------------------------
    private string _pm4OutlinerFilter = string.Empty;
    private bool _pm4OutlinerNamedOnly;
    private IReadOnlyList<Pm4OutlineRegion>? _pm4OutlineCache;

    // -- PM4 object groups: MPRL TouchedMsurIndex (Titi's 0x04, the MSUR polygon touched) per tile --
    // https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md
    // wow-viewer/specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md
    private string _pm4ObjectGroupFilter = string.Empty;
    private bool _pm4ObjectGroupConsistentOnly;
    private string? _pm4ObjectGroupSourcePath;
    private IReadOnlyList<WowViewer.Core.PM4.Research.Pm4ObjectGroupEntry>? _pm4ObjectGroupCache;

    /// <summary>
    /// Hierarchical PM4 scene graph, grouped by MSHD region.
    /// </summary>
    /// <remarks>
    /// Objects are labelled by the placed asset that produced them where that resolves, which is
    /// possible because MSUR._0x1C is the producing placement's Z rather than an opaque key.
    /// Unresolved objects are still listed, labelled by value - an outliner that hides what it
    /// cannot name is not an inventory.
    /// </remarks>
    private Pm4SceneFacts? _pm4SceneFacts;

    /// <summary>
    /// Live PM4 measurements for the loaded scene, so the corpus findings are checkable here.
    /// </summary>
    private void DrawPm4SceneFacts()
    {
        if (_worldScene == null)
        {
            ImGui.TextDisabled("Load a world to measure PM4 objects.");
            return;
        }

        if (ImGui.Button("Measure loaded PM4##Pm4Facts"))
            _pm4SceneFacts = _worldScene.Pm4Overlay.BuildPm4SceneFacts();
        ImGui.SameLine();
        ImGui.TextDisabled("counts every visible PM4 object; respects the class filters above");

        if (_pm4SceneFacts is not { } f)
            return;

        ImGui.Separator();
        ImGui.TextUnformatted($"objects {f.Objects}    with a placement height {f.ObjectsWithHeight}    without {f.ObjectsWithoutHeight}");
        ImGui.TextUnformatted($"resolved to a placed asset: {f.ObjectsResolvedToAsset}");
        ImGui.Separator();

        // The cross-check: MSUR._0x00 == 0x03 and MSUR._0x1C == 0 are unrelated fields that pick out
        // the same objects. Corpus-wide they disagree once in 1,929.
        if (f.ClassHeightDisagreements == 0)
        {
            ImGui.TextColored(new Vector4(0.45f, 0.9f, 0.5f, 1f),
                "class and height agree on every object");
        }
        else
        {
            ImGui.TextColored(new Vector4(1.0f, 0.7f, 0.25f, 1f),
                $"{f.ClassHeightDisagreements} object(s) where class and height DISAGREE");
            if (ImGui.IsItemHovered())
            {
                ImGui.BeginTooltip();
                ImGui.TextUnformatted("Class 0x03 should never carry a placement height, and every");
                ImGui.TextUnformatted("other class should always carry one. Corpus-wide these two");
                ImGui.TextUnformatted("unrelated fields disagree on 1 object in 1,929.");
                ImGui.TextUnformatted("Anything counted here is worth inspecting directly.");
                ImGui.EndTooltip();
            }
        }

        ImGui.Separator();
        ImGui.TextDisabled("surface class      with height   without");
        foreach (Pm4SceneClassFact c in f.Classes)
        {
            bool expectedDoodad = c.SurfaceClass == 0x03;
            bool clean = expectedDoodad ? c.WithHeight == 0 : c.WithoutHeight == 0;
            Vector4 colour = clean
                ? new Vector4(0.72f, 0.76f, 0.84f, 1f)
                : new Vector4(1.0f, 0.7f, 0.25f, 1f);
            SceneHoverAndPickService.TextColoredUnformatted(colour, $"  0x{c.SurfaceClass:X2}{(expectedDoodad ? " (doodad)" : "")}".PadRight(20)
                + $"{c.WithHeight,10}   {c.WithoutHeight,7}");
        }
    }

    internal void DrawPm4Outliner()
    {
        if (_worldScene == null)
        {
            ImGui.TextDisabled("Load a world to use the PM4 outliner.");
            return;
        }

        WoWViewer.UI.SharedUiWidgets.SetNextItemWidth(240f);
        ImGui.InputText("Filter##Pm4Outliner", ref _pm4OutlinerFilter, 128);
        ImGui.SameLine();
        ImGui.Checkbox("Named only##Pm4Outliner", ref _pm4OutlinerNamedOnly);
        ImGui.SameLine();
        if (ImGui.Button("Refresh##Pm4Outliner"))
            _pm4OutlineCache = null;

        // Built on demand and cached: the asset resolve is O(objects x WMO instances), which is far
        // too much to repeat every frame. Cleared by InvalidatePm4DerivedReports when the PM4 data
        // behind it changes.
        _pm4OutlineCache ??= _worldScene.Pm4Overlay.BuildPm4Outline();
        IReadOnlyList<Pm4OutlineRegion> regions = _pm4OutlineCache;

        if (ImGui.CollapsingHeader("Scene measurements##Pm4Facts"))
            DrawPm4SceneFacts();
        ImGui.Separator();
        int totalObjects = regions.Sum(static r => r.ObjectCount);
        int totalNamed = regions.Sum(static r => r.NamedObjectCount);
        ImGui.TextDisabled($"{regions.Count} regions | {totalObjects} objects | {totalNamed} resolved to an asset");
        ImGui.Separator();

        string filter = _pm4OutlinerFilter.Trim();
        bool hasFilter = filter.Length > 0;

        if (!ImGui.BeginChild("##Pm4OutlinerTree", Vector2.Zero, true))
        {
            ImGui.EndChild();
            return;
        }

        foreach (Pm4OutlineRegion region in regions)
        {
            if (!ImGui.TreeNodeEx(
                    $"Region {region.RegionId}##pm4region{region.RegionId}",
                    ImGuiTreeNodeFlags.SpanAvailWidth))
            {
                continue;
            }

            ImGui.SameLine();
            ImGui.TextDisabled($"  {region.ObjectCount} objects / {region.Tiles.Count} tiles / {region.NamedObjectCount} named");

            foreach (Pm4OutlineTile tile in region.Tiles)
            {
                var shown = tile.Objects
                    .Where(o => !_pm4OutlinerNamedOnly || o.AssetName is not null)
                    .Where(o => !hasFilter
                        || (o.AssetName?.Contains(filter, StringComparison.OrdinalIgnoreCase) ?? false)
                        || $"0x{o.Ck24:X6}".Contains(filter, StringComparison.OrdinalIgnoreCase))
                    .ToList();

                if (shown.Count == 0)
                    continue;

                if (!ImGui.TreeNodeEx(
                        $"Tile ({tile.TileX}, {tile.TileY})##pm4tile{region.RegionId}_{tile.TileX}_{tile.TileY}",
                        ImGuiTreeNodeFlags.SpanAvailWidth))
                {
                    continue;
                }

                ImGui.SameLine();
                ImGui.TextDisabled($"  {shown.Count} objects");

                foreach (Pm4OutlineObject obj in shown)
                {
                    string label = obj.AssetName is not null
                        ? $"{System.IO.Path.GetFileName(obj.AssetName)}  #{obj.UniqueId}"
                        : $"(unresolved) Object Z {obj.PlacementZ:F3} (raw 0x{obj.Ck24:X6})";

                    bool selected = _worldScene.Pm4Overlay.SelectedPm4ObjectKey.HasValue
                        && _worldScene.Pm4Overlay.SelectedPm4ObjectKey.Value.Equals(obj.Key);

                    if (ImGui.Selectable(
                            $"{label}##pm4obj{region.RegionId}_{obj.Key.tileX}_{obj.Key.tileY}_{obj.Ck24}_{obj.Key.objectPart}",
                            selected))
                    {
                        _worldScene.Pm4Overlay.SelectPm4Object(obj.Key);
                    }

                    if (ImGui.IsItemHovered())
                    {
                        ImGui.BeginTooltip();
                        ImGui.Text(obj.AssetName ?? "(no asset resolved)");
                        ImGui.TextDisabled($"placement Z = {obj.PlacementZ:F4}   surfaces = {obj.SurfaceCount}");
                        ImGui.TextDisabled($"Raw MSUR._0x1C 0x{obj.Ck24:X6}  exp 0x{obj.Ck24Type:X2}  part {obj.Key.objectPart}");
                        if (obj.MatchDelta.HasValue)
                            ImGui.TextDisabled($"asset match delta = {obj.MatchDelta.Value:F4}");
                        ImGui.EndTooltip();
                    }

                    if (ImGui.IsItemHovered() && ImGui.IsMouseDoubleClicked(ImGuiMouseButton.Left))
                        FocusCameraOnBounds(obj.BoundsMin, obj.BoundsMax);
                }

                ImGui.TreePop();
            }

            ImGui.TreePop();
        }

        ImGui.EndChild();
    }

    /// <summary>
    /// Lists the MPRL object groups keyed by Titi's 0x04 "the MSUR polygon touched"
    /// (<see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/>; receipt
    /// <c>wow-viewer/specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md</c>) of the selected PM4
    /// tile, with point/surface counts, ground-surface class, nearest authored model and a
    /// class-consistency flag. Clicking a group focuses the camera on its bounds.
    /// </summary>
    internal void DrawPm4ObjectGroups()
    {
        if (_worldScene == null)
        {
            ImGui.TextDisabled("Load a world to inspect PM4 object groups.");
            return;
        }

        string? sourcePath = _worldScene.Pm4Overlay.GetSelectedPm4SourcePath();
        if (string.IsNullOrWhiteSpace(sourcePath))
        {
            ImGui.TextDisabled("Select a PM4 object in the scene or outliner to inspect its object groups.");
            return;
        }

        ImGui.TextDisabled($"Source: {System.IO.Path.GetFileName(sourcePath)}");
        ImGui.SameLine();
        if (ImGui.Button("Refresh##Pm4ObjectGroups"))
            _pm4ObjectGroupCache = null;

        if (_pm4ObjectGroupCache is null || !string.Equals(_pm4ObjectGroupSourcePath, sourcePath, StringComparison.OrdinalIgnoreCase))
        {
            _pm4ObjectGroupSourcePath = sourcePath;
            _pm4ObjectGroupCache = _worldScene.Pm4Overlay.BuildPm4ObjectGroups(sourcePath);
        }
        IReadOnlyList<WowViewer.Core.PM4.Research.Pm4ObjectGroupEntry> groups = _pm4ObjectGroupCache;

        WoWViewer.UI.SharedUiWidgets.SetNextItemWidth(240f);
        ImGui.InputText("Filter##Pm4ObjectGroups", ref _pm4ObjectGroupFilter, 128);
        ImGui.SameLine();
        ImGui.Checkbox("Consistent only##Pm4ObjectGroups", ref _pm4ObjectGroupConsistentOnly);

        int consistent = groups.Count(static g => g.Consistent);
        ImGui.TextDisabled($"{groups.Count} groups | {consistent} consistent | {groups.Sum(static g => g.PointCount)} points");
        ImGui.Separator();

        if (!ImGui.BeginChild("##Pm4ObjectGroupsList", Vector2.Zero, true))
        {
            ImGui.EndChild();
            return;
        }

        string filter = _pm4ObjectGroupFilter.Trim();
        bool hasFilter = filter.Length > 0;
        foreach (var group in groups)
        {
            if (_pm4ObjectGroupConsistentOnly && !group.Consistent)
                continue;
            if (hasFilter
                && !group.GroupObjectId.ToString().Contains(filter, StringComparison.OrdinalIgnoreCase)
                && !(group.NearestModel?.Contains(filter, StringComparison.OrdinalIgnoreCase) ?? false))
            {
                continue;
            }

            string model = group.NearestModel is null ? "(no model)" : System.IO.Path.GetFileName(group.NearestModel);
            string label = $"#{group.GroupObjectId}  {group.PointCount} pts / {group.SurfaceCount} surf  {group.SurfaceClass} -> {model} @ {group.NearestDistance:F1}";
            if (ImGui.Selectable($"{label}##pm4group{group.GroupObjectId}"))
                FocusCameraOnBounds(group.BoundsMin, group.BoundsMax);

            if (ImGui.IsItemHovered())
            {
                ImGui.BeginTooltip();
                ImGui.Text(group.NearestModel ?? "(no nearest model)");
                ImGui.TextDisabled($"consistent = {group.Consistent}  surface class = {group.SurfaceClass}");
                ImGui.TextDisabled($"centroid = ({group.Centroid.X:F2}, {group.Centroid.Y:F2}, {group.Centroid.Z:F2})");
                ImGui.EndTooltip();
            }
        }

        ImGui.EndChild();
    }

    /// <summary>
    /// Saves the current PM4 selection as a human-curated object → model match. Called from the
    /// object library and from the PM4 Selection tab.
    /// </summary>
}
