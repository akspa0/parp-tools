using System.Numerics;
using ImGuiNET;
using WoWViewer.UI;
using WoWViewer.Workbench;

namespace WoWViewer;

/// <summary>
/// Small, anchored icon rails that open independent tool windows instead of permanently
/// displaying full-height data sidebars (Spec 283 operator amendment, 2026-10-21).
/// Tool content remains owned by its existing provider.
/// </summary>
internal sealed class ViewerActionBarsService
{
    private enum IconKind { Workspace, Open, Assets, Taxi, Capture, Inspector, World, Model, Gossip, Pm4, Maps, Diagnostics, Export, Audio, Spawns, Layers, Reconstruction, Archaeology, Editor, Options }

    private readonly IViewerAppHost _host;

    internal ViewerActionBarsService(IViewerAppHost host) => _host = host;

    internal bool IsCaptureOpen => _host.UiManager.LeftDockOpen && _host.UiManager.ActiveLeftPanel == LeftPanel.Capture;
    internal bool IsOptionsOpen => _host.UiManager.LeftDockOpen && _host.UiManager.ActiveLeftPanel == LeftPanel.Options;
    internal bool IsLayersOpen => _host.UiManager.LeftDockOpen && _host.UiManager.ActiveLeftPanel == LeftPanel.Layers;
    internal void OpenLayersWindow() => _host.UiManager.OpenLeftDock(LeftPanel.Layers);
    internal void ToggleLayersWindow() => _host.UiManager.ToggleLeftDock(LeftPanel.Layers);
    internal bool IsMapsOpen => _host.UiManager.LeftDockOpen && _host.UiManager.ActiveLeftPanel == LeftPanel.Maps;
    internal void OpenMapsWindow() => _host.UiManager.OpenLeftDock(LeftPanel.Maps);
    internal void CloseMapsWindow() { if (_host.UiManager.ActiveLeftPanel == LeftPanel.Maps) _host.UiManager.CloseLeftDock(); }
    internal void OpenOptionsWindow() => _host.UiManager.OpenLeftDock(LeftPanel.Options);
    internal void ToggleOptionsWindow() => _host.UiManager.ToggleLeftDock(LeftPanel.Options);
    internal void CloseAll()
    {
        _host.UiManager.CloseLeftDock();
        _host.UiManager.CloseRightDock();
    }

    internal void OpenViewerPanel(ViewerPanel panel) => _host.UiManager.OpenViewerDock(panel);

    internal void OpenSceneTool(int page) => _host.UiManager.OpenLeftDock(page == 1 ? LeftPanel.Capture : LeftPanel.Taxi);
    internal void ToggleSceneTool(int page) => _host.UiManager.ToggleLeftDock(page == 1 ? LeftPanel.Capture : LeftPanel.Taxi);

    internal void OpenDestinationWindow()
    {
        if (_host.ActiveTopTab == WorkbenchTab.Viewer)
            OpenViewerPanel(_host.UiManager.ViewerPanel);
        else
            _host.UiManager.Navigate(_host.ActiveTopTab);
    }
    internal void OpenWorkspaceWindow() => _host.UiManager.OpenLeftDock(LeftPanel.Workspace);

    internal void DrawLeftBar()
    {
        float scale = MathF.Max(1f, _host.UiManager.Layout.Scale);
        var size = new Vector2(34f * scale, 34f * scale);
        bool dockOpen = _host.UiManager.LeftDockOpen;
        LeftPanel active = _host.UiManager.ActiveLeftPanel;
        DrawActionBarIcon("Workspace", "ActionWorkspace", IconKind.Workspace, size, "Open camera, fog, lighting, sky, and source controls", () => _host.UiManager.ToggleLeftDock(LeftPanel.Workspace), dockOpen && active == LeftPanel.Workspace);
        DrawActionBarIcon("File Browser", "ActionFiles", IconKind.Open, size, "Browse files in the active client", () => _host.UiManager.ToggleLeftDock(LeftPanel.Files), dockOpen && active == LeftPanel.Files);
        DrawActionBarIcon("Maps", "ActionMaps", IconKind.Maps, size, "Browse maps and choose a spawn point", () => _host.UiManager.ToggleLeftDock(LeftPanel.Maps), dockOpen && active == LeftPanel.Maps);
        DrawActionBarIcon("Assets", "ActionAssets", IconKind.Assets, size, "Browse and preview assets", () => _host.UiManager.ToggleLeftDock(LeftPanel.Assets), dockOpen && active == LeftPanel.Assets);
        DrawActionBarIcon("Texture Masks", "ActionLayers", IconKind.Layers, size, "Open the Texture Masks panel: per-layer visibility, opacity, and alpha-mask blending", () => _host.UiManager.ToggleLeftDock(LeftPanel.Layers), dockOpen && active == LeftPanel.Layers);
        ImGui.Separator();
        DrawActionBarIcon("Taxi", "ActionTaxi", IconKind.Taxi, size, "Open taxi and route tools", () => _host.UiManager.ToggleLeftDock(LeftPanel.Taxi), dockOpen && active == LeftPanel.Taxi);
        DrawActionBarIcon("Capture", "ActionCapture", IconKind.Capture, size, "Open camera and capture tools", () => _host.UiManager.ToggleLeftDock(LeftPanel.Capture), dockOpen && active == LeftPanel.Capture);
        DrawActionBarIcon("Diagnostics", "ActionDiagnostics", IconKind.Diagnostics, size, "Open runtime statistics, logs, and performance controls", () => _host.UiManager.ToggleLeftDock(LeftPanel.Diagnostics), dockOpen && active == LeftPanel.Diagnostics);
        DrawActionBarIcon("Audio", "ActionAudio", IconKind.Audio, size, "Open audio controls, volumes, and emitter diagnostics", () => _host.UiManager.ToggleLeftDock(LeftPanel.Audio), dockOpen && active == LeftPanel.Audio);
        DrawActionBarIcon("Options", "ActionOptions", IconKind.Options, size, "Open display, overlay, grid, object, and simulation options", () => _host.UiManager.ToggleLeftDock(LeftPanel.Options), dockOpen && active == LeftPanel.Options);
    }

    internal void DrawRightBar()
    {
        float scale = MathF.Max(1f, _host.UiManager.Layout.Scale);
        var size = new Vector2(34f * scale, 34f * scale);
        bool dockOpen = _host.UiManager.RightDockOpen;
        WorkbenchTab destination = _host.UiManager.Destination;
        bool isViewer = destination == WorkbenchTab.Viewer;
        ViewerPanel active = _host.UiManager.ViewerPanel;
        // One line per call: the UI control scanner reads source line-by-line.
        DrawActionBarIcon("Inspector", "ActionInspector", IconKind.Inspector, size, "Inspect the selected scene asset (I)", () => _host.UiManager.ToggleRightDock(ViewerPanel.Inspector), dockOpen && isViewer && active == ViewerPanel.Inspector);
        DrawActionBarIcon("World", "ActionWorld", IconKind.World, size, "Inspect objects, placements, and world data", () => _host.UiManager.ToggleRightDock(ViewerPanel.World), dockOpen && isViewer && active == ViewerPanel.World);
        DrawActionBarIcon("Gossip", "ActionGossip", IconKind.Gossip, size, "Inspect creature gossip, quests, and dialogue", () => _host.UiManager.ToggleRightDock(ViewerPanel.Gossip), dockOpen && isViewer && active == ViewerPanel.Gossip);
        DrawActionBarIcon("PM4", "ActionPm4", IconKind.Pm4, size, "Inspect PM4 navigation and object data (P)", () => _host.UiManager.ToggleRightDock(ViewerPanel.PM4), dockOpen && isViewer && active == ViewerPanel.PM4);
        DrawActionBarIcon("Reconstruction", "ActionReconstruction", IconKind.Reconstruction, size, "Open the Reconstruction Workbench map layers panel", () => _host.UiManager.ToggleRightDock(ViewerPanel.Reconstruction), dockOpen && isViewer && active == ViewerPanel.Reconstruction);
        DrawActionBarIcon("Exports", "ActionExports", IconKind.Export, size, "Export PM4 OBJ/JSON models, placement ledgers, and reports", () => _host.UiManager.ToggleRightDock(ViewerPanel.Exports), dockOpen && isViewer && active == ViewerPanel.Exports);
        DrawActionBarIcon("Spawns", "ActionSpawns", IconKind.Spawns, size, "Browse map spawns and population points", () => _host.UiManager.ToggleRightDock(ViewerPanel.Spawns), dockOpen && isViewer && active == ViewerPanel.Spawns);
        ImGui.Separator();
        DrawActionBarIcon("Editor", "ActionEditor", IconKind.Editor, size, "Open the Editor workbench: placement authoring, terrain tools, data I/O, and converters", () => _host.UiManager.ToggleDestinationDock(WorkbenchTab.Editor), dockOpen && destination == WorkbenchTab.Editor);
        DrawActionBarIcon("Archaeology", "ActionArchaeology", IconKind.Archaeology, size, "Open the Archaeology workbench: weak signal, UniqueId timeline, layers, playback, and cartography", () => _host.UiManager.ToggleDestinationDock(WorkbenchTab.Archaeology), dockOpen && destination == WorkbenchTab.Archaeology);
        DrawActionBarIcon("Weak Signal", "ActionWeakSignal", IconKind.Diagnostics, size, "Open Archaeology page 0: Weak Signal & Stratigraphy (amplifier, restore, Z range, auto-scale, factor presets)", () => _host.UiManager.OpenDestinationPage(WorkbenchTab.Archaeology, 0), dockOpen && destination == WorkbenchTab.Archaeology && _host.ActiveBottomTabIndex == 0);
    }

    internal void DrawToolWindows()
    {
        // Spec 291: all left tools, options, and destinations dock inside UiRegion.LeftDock and UiRegion.RightDock.
    }

    private void DrawActionBarIcon(string label, string id, IconKind icon, Vector2 size,
        string help, Action action, bool selected = false)
    {
        Vector2 position = ImGui.GetCursorScreenPos();
        if (SharedUiWidgets.IconButton(label, id, size, help, selected)) action();

        ImDrawListPtr draw = ImGui.GetWindowDrawList();
        Vector2 center = position + size * 0.5f;
        float unit = MathF.Min(size.X, size.Y);
        float half = unit * 0.28f;
        float stroke = MathF.Max(1.5f, unit * 0.055f);
        uint ink = ImGui.ColorConvertFloat4ToU32(UiTokens.Brass);
        uint muted = ImGui.ColorConvertFloat4ToU32(UiTokens.BrassDim);
        Vector2 a, b, c, d;

        switch (icon)
        {
            case IconKind.Workspace:
                for (int i = -1; i <= 1; i++)
                {
                    float y = center.Y + i * unit * 0.18f;
                    draw.AddLine(new(center.X - half, y), new(center.X + half, y), ink, stroke);
                    float knob = center.X + (i == 0 ? -unit * 0.08f : unit * 0.12f);
                    draw.AddCircleFilled(new(knob, y), unit * 0.07f, muted, 8);
                }
                break;
            case IconKind.Open:
                a = new(center.X - half, center.Y - unit * 0.12f);
                b = new(center.X - unit * 0.12f, center.Y - unit * 0.12f);
                c = new(center.X - unit * 0.04f, center.Y - unit * 0.22f);
                d = new(center.X + half, center.Y - unit * 0.22f);
                draw.AddRectFilled(new(center.X - half, center.Y - unit * 0.12f), new(center.X + half, center.Y + unit * 0.26f), muted, unit * 0.04f);
                draw.AddRect(new(center.X - half, center.Y - unit * 0.12f), new(center.X + half, center.Y + unit * 0.26f), ink, unit * 0.04f, ImDrawFlags.None, stroke);
                draw.AddLine(a, b, ink, stroke); draw.AddLine(b, c, ink, stroke); draw.AddLine(c, d, ink, stroke);
                break;
            case IconKind.Assets:
                draw.AddRect(new(center.X - half, center.Y - half), new(center.X + half, center.Y + half), ink, 0f, ImDrawFlags.None, stroke);
                draw.AddRect(new(center.X - unit * 0.16f, center.Y - unit * 0.16f), new(center.X + unit * 0.16f, center.Y + unit * 0.16f), muted, 0f, ImDrawFlags.None, stroke);
                break;
            case IconKind.Taxi:
                a = new(center.X - half, center.Y + unit * 0.2f);
                b = center;
                c = new(center.X + half, center.Y - unit * 0.2f);
                draw.AddLine(a, b, ink, stroke); draw.AddLine(b, c, ink, stroke);
                draw.AddCircleFilled(a, unit * 0.08f, muted, 10); draw.AddCircleFilled(c, unit * 0.08f, muted, 10);
                break;
            case IconKind.Capture:
                draw.AddRect(new(center.X - half, center.Y - unit * 0.2f), new(center.X + half, center.Y + unit * 0.24f), ink, unit * 0.06f, ImDrawFlags.None, stroke);
                draw.AddCircle(center, unit * 0.14f, muted, 16, stroke);
                draw.AddLine(new(center.X - unit * 0.16f, center.Y - unit * 0.2f), new(center.X + unit * 0.12f, center.Y - unit * 0.2f), ink, stroke);
                break;
            case IconKind.Inspector:
                draw.AddCircle(new(center.X - unit * 0.06f, center.Y - unit * 0.05f), unit * 0.21f, ink, 16, stroke);
                draw.AddLine(new(center.X + unit * 0.1f, center.Y + unit * 0.11f), new(center.X + half, center.Y + half), muted, stroke * 1.4f);
                break;
            case IconKind.World:
                draw.AddCircle(center, half, ink, 20, stroke);
                draw.AddLine(new(center.X - half, center.Y), new(center.X + half, center.Y), muted, stroke);
                draw.AddLine(new(center.X, center.Y - half), new(center.X, center.Y + half), muted, stroke);
                draw.AddCircle(center, unit * 0.16f, muted, 16, stroke);
                break;
            case IconKind.Model:
                a = new(center.X, center.Y - half); b = new(center.X + half, center.Y - unit * 0.14f);
                c = new(center.X + half, center.Y + unit * 0.24f); d = new(center.X, center.Y + half);
                Vector2 leftTop = new(center.X - half, center.Y - unit * 0.14f);
                Vector2 leftBottom = new(center.X - half, center.Y + unit * 0.24f);
                draw.AddLine(a, b, ink, stroke); draw.AddLine(b, c, ink, stroke); draw.AddLine(c, d, ink, stroke);
                draw.AddLine(d, leftBottom, ink, stroke); draw.AddLine(leftBottom, leftTop, ink, stroke); draw.AddLine(leftTop, a, ink, stroke);
                draw.AddLine(a, center, muted, stroke); draw.AddLine(b, center, muted, stroke); draw.AddLine(center, d, muted, stroke);
                break;
            case IconKind.Gossip:
                Vector2 bMin = new(center.X - half * 0.9f, center.Y - half * 0.8f);
                Vector2 bMax = new(center.X + half * 0.9f, center.Y + half * 0.35f);
                draw.AddRect(bMin, bMax, ink, unit * 0.12f, ImDrawFlags.None, stroke);
                Vector2 t1 = new(center.X - half * 0.35f, bMax.Y);
                Vector2 t2 = new(center.X - half * 0.7f, center.Y + half * 0.9f);
                Vector2 t3 = new(center.X - half * 0.05f, bMax.Y);
                draw.AddLine(t1, t2, ink, stroke);
                draw.AddLine(t2, t3, ink, stroke);
                draw.AddLine(new(bMin.X + unit * 0.14f, center.Y - unit * 0.10f), new(bMax.X - unit * 0.14f, center.Y - unit * 0.10f), muted, stroke);
                draw.AddLine(new(bMin.X + unit * 0.14f, center.Y + unit * 0.08f), new(bMax.X - unit * 0.28f, center.Y + unit * 0.08f), muted, stroke);
                break;
            case IconKind.Pm4:
                for (int i = -1; i <= 1; i++)
                {
                    float offset = i * unit * 0.18f;
                    draw.AddLine(new(center.X - half, center.Y + offset), new(center.X + half, center.Y + offset), i == 0 ? ink : muted, stroke);
                    draw.AddLine(new(center.X + offset, center.Y - half), new(center.X + offset, center.Y + half), i == 0 ? ink : muted, stroke);
                }
                break;
            case IconKind.Maps:
                a = new(center.X - half, center.Y - half);
                b = new(center.X - unit * 0.08f, center.Y - unit * 0.18f);
                c = new(center.X + unit * 0.08f, center.Y - half);
                d = new(center.X + half, center.Y - unit * 0.18f);
                draw.AddLine(a, b, ink, stroke); draw.AddLine(b, c, ink, stroke); draw.AddLine(c, d, ink, stroke);
                draw.AddLine(a, a + new Vector2(0f, half * 2f), ink, stroke);
                draw.AddLine(b, b + new Vector2(0f, half * 2f), muted, stroke);
                draw.AddLine(c, c + new Vector2(0f, half * 2f), muted, stroke);
                draw.AddLine(d, d + new Vector2(0f, half * 2f), ink, stroke);
                draw.AddLine(a + new Vector2(0f, half * 2f), b + new Vector2(0f, half * 2f), ink, stroke);
                draw.AddLine(b + new Vector2(0f, half * 2f), c + new Vector2(0f, half * 2f), ink, stroke);
                draw.AddLine(c + new Vector2(0f, half * 2f), d + new Vector2(0f, half * 2f), ink, stroke);
                break;
            case IconKind.Diagnostics:
                draw.AddLine(new(center.X - half, center.Y + half), new(center.X + half, center.Y + half), ink, stroke);
                for (int i = 0; i < 3; i++)
                {
                    float x = center.X - half + (i + 0.5f) * unit * 0.18f;
                    draw.AddLine(new(x, center.Y + half), new(x, center.Y + half - (i + 1) * unit * 0.16f), ink, stroke * 2f);
                }
                break;
            case IconKind.Audio:
                draw.AddRect(new(center.X - half, center.Y - half * 0.4f), new(center.X - half * 0.3f, center.Y + half * 0.4f), ink, 0f, ImDrawFlags.None, stroke);
                draw.AddLine(new(center.X - half * 0.3f, center.Y - half * 0.4f), new(center.X + half * 0.2f, center.Y - half * 0.8f), ink, stroke);
                draw.AddLine(new(center.X + half * 0.2f, center.Y - half * 0.8f), new(center.X + half * 0.2f, center.Y + half * 0.8f), ink, stroke);
                draw.AddLine(new(center.X + half * 0.2f, center.Y + half * 0.8f), new(center.X - half * 0.3f, center.Y + half * 0.4f), ink, stroke);
                draw.AddLine(new(center.X + half * 0.5f, center.Y - half * 0.4f), new(center.X + half * 0.5f, center.Y + half * 0.4f), muted, stroke);
                draw.AddLine(new(center.X + half * 0.8f, center.Y - half * 0.7f), new(center.X + half * 0.8f, center.Y + half * 0.7f), muted, stroke);
                break;
            case IconKind.Spawns:
                draw.AddCircle(new(center.X, center.Y - half * 0.3f), half * 0.5f, ink, 12, stroke);
                draw.AddLine(new(center.X, center.Y + half * 0.2f), new(center.X, center.Y + half), ink, stroke);
                draw.AddLine(new(center.X - half * 0.4f, center.Y - half * 0.3f), new(center.X + half * 0.4f, center.Y - half * 0.3f), muted, stroke);
                break;
            case IconKind.Export:
                draw.AddLine(new(center.X - half, center.Y), new(center.X - half, center.Y + half), ink, stroke);
                draw.AddLine(new(center.X - half, center.Y + half), new(center.X + half, center.Y + half), ink, stroke);
                draw.AddLine(new(center.X + half, center.Y + half), new(center.X + half, center.Y), ink, stroke);
                draw.AddLine(new(center.X, center.Y + half * 0.4f), new(center.X, center.Y - half), ink, stroke);
                draw.AddLine(new(center.X, center.Y - half), new(center.X - unit * 0.14f, center.Y - half * 0.3f), muted, stroke);
                draw.AddLine(new(center.X, center.Y - half), new(center.X + unit * 0.14f, center.Y - half * 0.3f), muted, stroke);
                break;
            case IconKind.Layers:
                draw.AddRect(new(center.X - half * 0.9f, center.Y - half * 0.8f), new(center.X + half * 0.5f, center.Y - half * 0.1f), muted, 0f, ImDrawFlags.None, stroke);
                draw.AddRect(new(center.X - half * 0.7f, center.Y - half * 0.4f), new(center.X + half * 0.7f, center.Y + half * 0.3f), muted, 0f, ImDrawFlags.None, stroke);
                draw.AddRect(new(center.X - half * 0.5f, center.Y), new(center.X + half * 0.9f, center.Y + half * 0.7f), ink, 0f, ImDrawFlags.None, stroke);
                break;
            case IconKind.Reconstruction:
                // Stacked phase-map diamond plates.
                for (int i = -1; i <= 1; i++)
                {
                    float offsetY = i * unit * 0.16f;
                    uint plateColor = i == -1 ? ink : muted;
                    draw.AddLine(new(center.X, center.Y - half * 0.55f + offsetY), new(center.X + half, center.Y + offsetY), plateColor, stroke);
                    draw.AddLine(new(center.X + half, center.Y + offsetY), new(center.X, center.Y + half * 0.55f + offsetY), plateColor, stroke);
                    draw.AddLine(new(center.X, center.Y + half * 0.55f + offsetY), new(center.X - half, center.Y + offsetY), plateColor, stroke);
                    draw.AddLine(new(center.X - half, center.Y + offsetY), new(center.X, center.Y - half * 0.55f + offsetY), plateColor, stroke);
                }
                break;
            case IconKind.Archaeology:
                // Trowel over a stratigraphy column: three stacked strata with a diagonal tool.
                draw.AddLine(new(center.X - half, center.Y + half * 0.2f), new(center.X + half * 0.2f, center.Y + half * 0.2f), muted, stroke);
                draw.AddLine(new(center.X - half, center.Y + half * 0.6f), new(center.X + half * 0.2f, center.Y + half * 0.6f), muted, stroke);
                draw.AddLine(new(center.X - half, center.Y + half), new(center.X + half * 0.2f, center.Y + half), muted, stroke);
                draw.AddLine(new(center.X + half * 0.1f, center.Y - half), new(center.X + half, center.Y - half * 0.1f), ink, stroke * 1.4f);
                draw.AddCircleFilled(new(center.X + half * 0.1f, center.Y - half), unit * 0.07f, ink, 8);
                break;
            case IconKind.Editor:
                // Diagonal stylus/pen over an authoring baseline.
                draw.AddLine(new(center.X - half, center.Y + half), new(center.X + half, center.Y + half), muted, stroke);
                draw.AddLine(new(center.X - half * 0.65f, center.Y + half * 0.65f), new(center.X + half * 0.75f, center.Y - half * 0.75f), ink, stroke * 1.5f);
                draw.AddCircleFilled(new(center.X - half * 0.75f, center.Y + half * 0.75f), unit * 0.06f, ink, 8);
                break;
            case IconKind.Options:
                // Crisp 8-spoke cog/gear ring.
                draw.AddCircle(center, half * 0.68f, ink, 16, stroke * 1.2f);
                draw.AddCircle(center, half * 0.28f, muted, 12, stroke);
                for (int i = 0; i < 8; i++)
                {
                    float angle = i * MathF.PI * 0.25f;
                    Vector2 dir = new(MathF.Cos(angle), MathF.Sin(angle));
                    draw.AddLine(center + dir * (half * 0.68f), center + dir * half, ink, stroke * 1.2f);
                }
                break;
        }
    }
}
