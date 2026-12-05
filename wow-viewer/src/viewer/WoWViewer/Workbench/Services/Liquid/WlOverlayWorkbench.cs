using ImGuiNET;
using WoWViewer.Terrain;
using WoWViewer.UI;
using WowViewer.Core.Editor.Liquids;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WoWViewer.Workbench.Services.Liquid;

/// <summary>
/// WL* overlay and WoWEdit-style weld editor. Owns all of its state; no members are added to
/// <c>ViewerApp</c> or <c>WorldScene</c>. All controls use <see cref="SharedUiWidgets"/> primitives.
/// </summary>
internal sealed class WlOverlayWorkbench
{
    private readonly WlEditService _edit = new();

    private string _wlPath = "";
    private string _savePath = "";
    private string _adtPath = "";
    private string _status = "Load a .wlw / .wlm / .wll file to begin.";
    private readonly HashSet<int> _selectedBlocks = new();
    private int _displayModeIndex;
    private int _coordinateModeIndex;
    private float _targetZ;
    private bool _propagateHeight = true;
    private float _adtMeanHeight = float.NaN;
    private int _adtLiquidChunks;

    private static readonly string[] DisplayModeLabels = ["Raw project planes", "Skirt dimmed", "Clipped above terrain"];
    private static readonly string[] CoordinateModeLabels = ["WoW world aligned", "Legacy unswapped (diagnostic)"];

    internal void Draw()
    {
        DrawFileSection();
        ImGui.Spacing();
        DrawDisplaySection();
        ImGui.Spacing();
        DrawBlockSection();
        ImGui.Spacing();
        DrawEditSection();
        ImGui.Spacing();
        DrawAdtDeltaSection();
        ImGui.Spacing();
        SharedUiWidgets.StatusReadout("WL* status", _status);
    }

    private void DrawFileSection()
    {
        if (!SharedUiWidgets.SectionHeader("WL* Source", defaultOpen: true, id: "WlSourceSection"))
            return;

        SharedUiWidgets.BodyText("Loose water-level project file (.wlw / .wlm / .wll / .wlq)", muted: true);
        SharedUiWidgets.SetNextItemWidth(-90f);
        ImGui.InputText("##WlSourcePath", ref _wlPath, 1024);
        ImGui.SameLine();
        if (SharedUiWidgets.ActionButton("Load##WlLoad", small: true))
            LoadDocument();

        SharedUiWidgets.SetNextItemWidth(-90f);
        ImGui.InputTextWithHint("##WlSavePath", "Save path (blank = source path)", ref _savePath, 1024);
        ImGui.SameLine();
        if (SharedUiWidgets.ActionButton("Save##WlSave", small: true, enabled: _edit.Document is not null))
            SaveDocument();

        if (_edit.Document is { } doc)
        {
            SharedUiWidgets.StatusReadout("Format", $"{doc.Format} v{doc.Version}");
            SharedUiWidgets.StatusReadout("Blocks", doc.Blocks.Count.ToString());
            SharedUiWidgets.StatusReadout("Liquid", doc.LiquidType.ToString());
        }
    }

    private void DrawDisplaySection()
    {
        if (!SharedUiWidgets.SectionHeader("Display & Coordinates", defaultOpen: true, id: "WlDisplaySection"))
            return;

        SharedUiWidgets.SetNextItemWidth(-1f);
        if (ImGui.Combo("Display mode##WlDisplayMode", ref _displayModeIndex, DisplayModeLabels, DisplayModeLabels.Length))
        {
            WlLiquidLoader.TransformSettings.DisplayMode = (WlDisplayMode)_displayModeIndex;
            _status = $"Display mode: {DisplayModeLabels[_displayModeIndex]} (reload WL bodies to rebuild geometry).";
        }

        SharedUiWidgets.SetNextItemWidth(-1f);
        if (ImGui.Combo("Coordinates##WlCoordinateMode", ref _coordinateModeIndex, CoordinateModeLabels, CoordinateModeLabels.Length))
        {
            WlLiquidLoader.TransformSettings.CoordinateMode = (WlCoordinateMode)_coordinateModeIndex;
            _status = $"Coordinate mode: {CoordinateModeLabels[_coordinateModeIndex]} (reload WL bodies to rebuild geometry).";
        }

        SharedUiWidgets.BodyTextWrapped(
            "Display modes are non-destructive: the source WlFileDocument is never modified. " +
            "Terrain skirt modes require a loaded terrain height sampler from the host.", muted: true);
    }

    private void DrawBlockSection()
    {
        if (!SharedUiWidgets.SectionHeader("Blocks & Weld Seams", defaultOpen: true, id: "WlBlocksSection"))
            return;

        WlFileDocument? doc = _edit.Document;
        if (doc is null)
        {
            SharedUiWidgets.DrawEmptyState("No WL* document", "Load a WL* file to inspect its blocks and weld links.");
            return;
        }

        SharedUiWidgets.BodyText($"Selected: {_selectedBlocks.Count} / {doc.Blocks.Count}", muted: true);
        if (!ImGui.BeginChild("##WlBlockList", new System.Numerics.Vector2(0f, 180f), true))
            return;

        for (int index = 0; index < doc.Blocks.Count; index++)
        {
            WlBlockRecord block = doc.Blocks[index];
            bool selected = _selectedBlocks.Contains(index);
            int welded = block.WeldLinks.Count(static link => !link.IsUnwelded);
            string label = $"[{index:D3}] Z {block.WorldPosition.Z,8:F2}  links {welded,2}  grid ({block.CoordX:F1}, {block.CoordY:F1})";
            if (ImGui.Checkbox(label, ref selected))
            {
                if (selected)
                    _selectedBlocks.Add(index);
                else
                    _selectedBlocks.Remove(index);
            }
        }

        ImGui.EndChild();

        IReadOnlyList<WlWeldSeam> seams = _edit.GetWeldSeams(doc);
        SharedUiWidgets.StatusReadout("Weld seams", seams.Count.ToString());
        foreach (WlWeldSeam seam in seams.Take(12))
        {
            SharedUiWidgets.BodyText(
                $"#{seam.BlockIndex} slot {seam.Slot} -> #{seam.NeighborBlockIndex} sub {seam.SubIndex} @ ({seam.Midpoint.X:F1}, {seam.Midpoint.Y:F1}, {seam.Midpoint.Z:F1})",
                muted: true);
        }
    }

    private void DrawEditSection()
    {
        if (!SharedUiWidgets.SectionHeader("Weld / Unweld & Height", defaultOpen: true, id: "WlEditSection"))
            return;

        bool hasSelection = _selectedBlocks.Count > 0 && _edit.Document is not null;
        SharedUiWidgets.DrawButtonRow(
            SharedUiWidgets.Btn("Weld selected##WlWeld", () =>
            {
                int count = _edit.WeldBlocks(_edit.Document!, _selectedBlocks.ToArray());
                _status = count > 0 ? $"Welded {count} edge pair(s)." : "No coincident axial edges found to weld.";
            }, enabled: _selectedBlocks.Count >= 2, small: true),
            SharedUiWidgets.Btn("Unweld selected##WlUnweld", () =>
            {
                int count = _edit.UnweldBlocks(_edit.Document!, _selectedBlocks.ToArray());
                _status = $"Cleared {count} weld link(s).";
            }, enabled: hasSelection, small: true));

        SharedUiWidgets.DrawButtonRow(
            SharedUiWidgets.Btn("Undo##WlUndo", () => _status = _edit.Undo() ? "Undid last edit." : "Nothing to undo.",
                enabled: _edit.CanUndo, small: true),
            SharedUiWidgets.Btn("Redo##WlRedo", () => _status = _edit.Redo() ? "Redid last edit." : "Nothing to redo.",
                enabled: _edit.CanRedo, small: true));

        SharedUiWidgets.SetNextItemWidth(140f);
        ImGui.InputFloat("Target Z##WlTargetZ", ref _targetZ, 0.1f, 1f, "%.2f");
        ImGui.Checkbox("Propagate across welded links##WlPropagate", ref _propagateHeight);
        if (SharedUiWidgets.ActionButton("Apply Z to first selected block##WlApplyZ", enabled: hasSelection, small: true))
        {
            int first = _selectedBlocks.OrderBy(static i => i).First();
            int changed = _edit.SetBlockHeight(_edit.Document!, first, _targetZ, _propagateHeight);
            _status = $"Updated Z on {changed} block(s).";
        }
    }

    private void DrawAdtDeltaSection()
    {
        if (!SharedUiWidgets.SectionHeader("ADT MH2O / MCLQ Height Delta", defaultOpen: false, id: "WlAdtDeltaSection"))
            return;

        SharedUiWidgets.SetNextItemWidth(-90f);
        ImGui.InputText("##WlAdtPath", ref _adtPath, 1024);
        ImGui.SameLine();
        if (SharedUiWidgets.ActionButton("Read##WlAdtRead", small: true))
            ReadAdtLiquid();

        if (float.IsFinite(_adtMeanHeight))
        {
            SharedUiWidgets.StatusReadout("ADT liquid chunks", _adtLiquidChunks.ToString());
            SharedUiWidgets.StatusReadout("ADT mean liquid Z", _adtMeanHeight.ToString("F3"));
            if (_edit.Document is not null && _selectedBlocks.Count > 0)
            {
                float wlZ = _edit.Document.Blocks[_selectedBlocks.First()].WorldPosition.Z;
                SharedUiWidgets.StatusReadout("WL* - ADT ΔZ", (wlZ - _adtMeanHeight).ToString("F3"));
            }
        }
        else
        {
            SharedUiWidgets.BodyText("Read a root ADT to compare its liquid height with the selected WL* block.", muted: true);
        }
    }

    private void LoadDocument()
    {
        try
        {
            WlFileDocument doc = WlFileReader.Read(_wlPath);
            _edit.Load(doc, _wlPath);
            _selectedBlocks.Clear();
            _savePath = _wlPath;
            _status = $"Loaded {doc.Blocks.Count} block(s) from {Path.GetFileName(_wlPath)}.";
        }
        catch (Exception ex)
        {
            _status = $"Load failed: {ex.Message}";
        }
    }

    private void SaveDocument()
    {
        string target = string.IsNullOrWhiteSpace(_savePath) ? _wlPath : _savePath;
        try
        {
            _edit.Save(target);
            _status = $"Saved WL* document to {target}.";
        }
        catch (Exception ex)
        {
            _status = $"Save failed: {ex.Message}";
        }
    }

    private void ReadAdtLiquid()
    {
        try
        {
            AdtLiquidFile liquid = AdtLiquidReader.Read(_adtPath);
            var heights = new List<float>();
            foreach (AdtLiquidChunk chunk in liquid.Chunks)
            {
                foreach (AdtLiquidLayer layer in chunk.Layers)
                {
                    if (layer.Heights is null)
                        continue;
                    heights.AddRange(layer.Heights.Where(float.IsFinite));
                }
            }

            _adtLiquidChunks = liquid.Chunks.Count(static c => c.Layers.Count > 0);
            _adtMeanHeight = heights.Count > 0 ? heights.Average() : float.NaN;
            _status = $"Read {_adtLiquidChunks} liquid chunk(s) from {Path.GetFileName(_adtPath)}.";
        }
        catch (Exception ex)
        {
            _adtMeanHeight = float.NaN;
            _status = $"ADT liquid read failed: {ex.Message}";
        }
    }
}
