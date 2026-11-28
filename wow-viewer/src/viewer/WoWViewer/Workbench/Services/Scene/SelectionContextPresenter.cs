using System.Numerics;
using ImGuiNET;
using WoWViewer.Terrain;
using ObjectInstance = WowViewer.Core.Runtime.World.WorldObjectInstance;

namespace WoWViewer;

/// <summary>
/// Renders the top-middle viewport contextual selection identity bar and supplies shared
/// category colors for hover cards (Spec 286 U3/U4, FR-016/FR-017/FR-018).
/// </summary>
internal sealed class SelectionContextPresenter
{
    private const float TitleFontScale = 1.24f;
    private readonly IViewerAppHost _host;

    internal SelectionContextPresenter(IViewerAppHost host)
    {
        _host = host;
    }

    internal SelectionPresentation BuildCurrentPresentation()
    {
        WorldScene? scene = _host.WorldScene;
        if (scene == null)
            return SelectionPresentation.Empty;

        if (scene.Selection.SelectedInstance is ObjectInstance inst)
        {
            string objectKind = scene.Selection.SelectedObjectType switch
            {
                ObjectType.Wmo => "WMO",
                ObjectType.WmoDoodad => "WMO Doodad",
                _ => string.IsNullOrWhiteSpace(inst.AssetKind) ? "M2/MDX" : inst.AssetKind,
            };

            return SelectionPresentation.FromWorldObject(
                selectionKey: $"{scene.Selection.SelectedObjectType}:{_host.SelectedObjectIndex}:{inst.UniqueId}",
                displayName: inst.DisplayName,
                subname: inst.Subname,
                modelName: inst.ModelName,
                modelPath: inst.ModelPath,
                assetKind: objectKind,
                isNpcSpawn: ExternalSpawnLayer.IsNpcSpawn(in inst),
                isGameObjectSpawn: ExternalSpawnLayer.IsGameObjectSpawn(in inst),
                fileDataId: inst.FileDataId,
                uniqueId: inst.UniqueId);
        }

        if (scene.Pm4Overlay.SelectedCompoundObject is { } comp)
        {
            string tileScope = comp.IsCrossTile
                ? string.Join("+", comp.SpanningTiles.OrderBy(t => t.TileX).ThenBy(t => t.TileY).Select(t => $"{t.TileX:D2}_{t.TileY:D2}"))
                : $"{comp.TileX:D2}_{comp.TileY:D2}";
            string title = comp.IsCrossTile
                ? $"[{tileScope}] Cross-Tile Whole Obj #{comp.CompoundId}"
                : $"[{tileScope}] Whole Obj #{comp.CompoundId}";
            string detail = $"{comp.ConstituentHulls.Count} hulls · {comp.Dimensions.X:F1}×{comp.Dimensions.Y:F1}×{comp.Dimensions.Z:F1} yd";
            return SelectionPresentation.FromNamedTarget(
                selectionKey: $"PM4Compound:{tileScope}:{comp.CompoundId}",
                assetKind: "PM4",
                title: title,
                detail: detail);
        }

        if (scene.Pm4Overlay.SelectedPm4ObjectKey is { } pm4Key)
        {
            float z = pm4Key.ck24 != 0 ? BitConverter.UInt32BitsToSingle(pm4Key.ck24 << 8) : 0f;
            return SelectionPresentation.FromNamedTarget(
                selectionKey: $"PM4:{pm4Key.tileX}_{pm4Key.tileY}:{pm4Key.objectPart}",
                assetKind: "PM4",
                title: $"[{pm4Key.tileX:D2}_{pm4Key.tileY:D2}] Obj #{pm4Key.objectPart}",
                detail: $"Z = {z:F2} yd");
        }

        if (!string.IsNullOrWhiteSpace(_host.SelectedObjectType) && !string.IsNullOrWhiteSpace(_host.SelectedObjectInfo))
        {
            string firstLine = ExtractFirstLine(_host.SelectedObjectInfo);
            return SelectionPresentation.FromNamedTarget(
                selectionKey: $"Other:{_host.SelectedObjectType}:{_host.SelectedObjectIndex}",
                assetKind: _host.SelectedObjectType,
                title: firstLine);
        }

        return SelectionPresentation.Empty;
    }

    internal static SelectionCategoryStyle ResolveHoverStyle(in HoveredAssetInfo info)
    {
        return SelectionCategoryPolicy.Resolve(
            assetKind: info.AssetKind,
            assetPath: info.SourcePath,
            modelName: info.DisplayName);
    }

    internal void DrawViewportSelectionHeader()
    {
        if (_host.HideUiChrome || _host.FullscreenMinimap)
        {
            _host.UiManager.ReportHostedRegion(UiRegion.SelectionHeader, default, visible: false);
            return;
        }

        SelectionPresentation presentation = BuildCurrentPresentation();
        if (!presentation.HasSelection)
        {
            _host.UiManager.ReportHostedRegion(UiRegion.SelectionHeader, default, visible: false);
            return;
        }

        if (!_host.TryGetSceneViewportRect(out float vpX, out float vpY, out float vpW, out float vpH))
        {
            _host.UiManager.ReportHostedRegion(UiRegion.SelectionHeader, default, visible: false);
            return;
        }

        // Respect left/right docks and top-right minimap when computing the visible scene band.
        UiLayout layout = _host.UiManager.Layout;
        float leftEdge = vpX;
        float rightEdge = vpX + vpW;
        if (layout[UiRegion.LeftSidebar].Visible)
            leftEdge = MathF.Max(leftEdge, layout[UiRegion.LeftSidebar].Rect.Right);
        if (layout[UiRegion.LeftDock].Visible)
            leftEdge = MathF.Max(leftEdge, layout[UiRegion.LeftDock].Rect.Right);
        if (layout[UiRegion.RightDock].Visible)
            rightEdge = MathF.Min(rightEdge, layout[UiRegion.RightDock].Rect.X);
        else if (layout[UiRegion.RightSidebar].Visible)
            rightEdge = MathF.Min(rightEdge, layout[UiRegion.RightSidebar].Rect.X);
        if (layout[UiRegion.Minimap].Visible && layout[UiRegion.Minimap].Rect.Y < vpY + 80f * layout.Scale)
            rightEdge = MathF.Min(rightEdge, layout[UiRegion.Minimap].Rect.X);

        float usableWidth = MathF.Max(1f, rightEdge - leftEdge);
        if (usableWidth < 120f)
        {
            _host.UiManager.ReportHostedRegion(UiRegion.SelectionHeader, default, visible: false);
            return;
        }

        var visibleSceneRect = new UiRect(leftEdge, vpY, usableWidth, vpH);
        float scale = MathF.Max(1f, layout.Scale);
        int maxTitleChars = Math.Clamp((int)(usableWidth / (9f * scale)), 18, SelectionContextLayout.DefaultMaxTitleChars);
        string shownTitle = SelectionContextLayout.TruncateMiddle(presentation.PrimaryTitle, maxTitleChars);
        string shownSubtitle = SelectionContextLayout.TruncateMiddle(presentation.Subtitle, maxTitleChars + 10);

        Vector2 baseTitleSize = ImGui.CalcTextSize(shownTitle) * TitleFontScale;
        Vector2 subtitleSize = ImGui.CalcTextSize(shownSubtitle);
        Vector2 displaySize = _host.UiManager.DisplaySize;

        UiRect barRect = SelectionContextLayout.ComputeHeaderRect(
            visibleSceneRect,
            displaySize,
            scale,
            baseTitleSize,
            subtitleSize);

        if (barRect.Width <= 0f || barRect.Height <= 0f)
        {
            _host.UiManager.ReportHostedRegion(UiRegion.SelectionHeader, default, visible: false);
            return;
        }

        _host.UiManager.ReportHostedRegion(UiRegion.SelectionHeader, barRect, visible: true);

        ImGui.SetNextWindowPos(barRect.Position, ImGuiCond.Always);
        ImGui.SetNextWindowSize(barRect.Size, ImGuiCond.Always);
        ImGui.PushStyleVar(ImGuiStyleVar.WindowPadding, new Vector2(SelectionContextLayout.PaddingX * scale, SelectionContextLayout.PaddingY * scale));
        ImGui.PushStyleVar(ImGuiStyleVar.WindowRounding, UiTokens.WindowRounding * scale);
        ImGui.PushStyleVar(ImGuiStyleVar.WindowBorderSize, MathF.Max(1.5f, 1.5f * scale));
        ImGui.PushStyleColor(ImGuiCol.WindowBg, new Vector4(UiTokens.Surface0.X, UiTokens.Surface0.Y, UiTokens.Surface0.Z, 0.92f));
        ImGui.PushStyleColor(ImGuiCol.Border, presentation.CategoryStyle.HeaderColor);

        const ImGuiWindowFlags flags = ImGuiWindowFlags.NoTitleBar
            | ImGuiWindowFlags.NoResize
            | ImGuiWindowFlags.NoMove
            | ImGuiWindowFlags.NoScrollbar
            | ImGuiWindowFlags.NoScrollWithMouse
            | ImGuiWindowFlags.NoCollapse
            | ImGuiWindowFlags.NoSavedSettings
            | ImGuiWindowFlags.NoDocking
            | ImGuiWindowFlags.NoFocusOnAppearing
            | ImGuiWindowFlags.NoNav;

        if (ImGui.Begin("##SelectionContextBar", flags))
        {
            float windowWidth = ImGui.GetWindowSize().X;
            ImGui.SetWindowFontScale(TitleFontScale);
            Vector2 actualTitleSize = ImGui.CalcTextSize(shownTitle);
            ImGui.SetCursorPosX(MathF.Max(SelectionContextLayout.PaddingX * scale, (windowWidth - actualTitleSize.X) * 0.5f));
            SceneHoverAndPickService.TextColoredUnformatted(presentation.CategoryStyle.HeaderColor, shownTitle);
            ImGui.SetWindowFontScale(1.0f);

            if (!string.IsNullOrEmpty(shownSubtitle))
            {
                Vector2 actualSubtitleSize = ImGui.CalcTextSize(shownSubtitle);
                ImGui.SetCursorPosX(MathF.Max(SelectionContextLayout.PaddingX * scale, (windowWidth - actualSubtitleSize.X) * 0.5f));
                SceneHoverAndPickService.TextColoredUnformatted(UiTokens.TextMuted, shownSubtitle);
            }

            if (ImGui.IsWindowHovered())
            {
                ImGui.BeginTooltip();
                SceneHoverAndPickService.TextColoredUnformatted(presentation.CategoryStyle.HeaderColor, presentation.PrimaryTitle);
                SceneHoverAndPickService.TextColoredUnformatted(UiTokens.Text, $"Category: {presentation.CategoryStyle.Label} ({presentation.CategoryStyle.EvidenceReason})");
                if (!string.IsNullOrEmpty(presentation.AssetPath))
                    SceneHoverAndPickService.TextColoredUnformatted(UiTokens.TextMuted, $"Asset: {presentation.AssetPath}");
                if (presentation.IsFallbackIdentifier)
                    ImGui.TextDisabled("Identifier source: asset fallback (no authored display name)");
                ImGui.TextDisabled("Press I to inspect or Esc to clear selection.");
                ImGui.EndTooltip();
            }
        }
        ImGui.End();
        ImGui.PopStyleColor(2);
        ImGui.PopStyleVar(3);
    }

    private static string ExtractFirstLine(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return string.Empty;
        int newline = text.IndexOfAny(['\r', '\n']);
        return (newline >= 0 ? text[..newline] : text).Trim();
    }
}
