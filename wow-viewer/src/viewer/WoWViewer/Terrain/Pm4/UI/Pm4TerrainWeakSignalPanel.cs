using System;
using System.Collections.Generic;
using System.Numerics;
using ImGuiNET;
using WoWViewer.Terrain.Pm4;
using WoWViewer.Terrain.Pm4.Services;
using WoWViewer.UI;

namespace WoWViewer.Terrain.Pm4.UI;

/// <summary>
/// Interactive GPU Z-band amplifier controls and live tile band telemetry for the
/// PM4 Terrain Overlay. Band presets are visualization windows around a chosen Z datum
/// (MPRL ground contacts, MPRR liquid median, tile min Z, or manual Z), not decoded PM4 constants.
/// </summary>
internal static class Pm4TerrainWeakSignalPanel
{
    private static readonly string[] AnchorLabels =
    [
        "Tile Min Z (lowest floor)",
        "Sea Level (0.0 yd)",
        "MPRR Liquid Median",
        "Manual Anchor Z",
    ];

    private static readonly string[] PlacementLabels =
    [
        "Centered (+/- half around anchor)",
        "Above Floor ([anchor .. anchor + full])",
    ];

    private static readonly string[] BoundaryLabels =
    [
        "Continuous (piecewise, no seam tear)",
        "Isolate Band Only (raw outside)",
        "Whole Tile (uniform scale)",
    ];

    private static readonly (string Label, float Gain)[] GainPresets =
    [
        ("1x", 1f),
        ("10x", 10f),
        ("16x", 16f),
        ("33.334x", 33.334f),
        ("64x", 64f),
        ("100x", 100f),
        ("192x", 192f),
        ("256x", 256f),
        ("512x", 512f),
    ];

    public static void Draw(Pm4OverlayScene overlay)
    {
        ArgumentNullException.ThrowIfNull(overlay);

        Pm4TerrainOverlayService terrain = overlay.TerrainOverlay;
        Pm4TerrainWeakSignalSettings settings = terrain.WeakSignal;

        bool enabled = settings.Enabled;
        if (ImGui.Checkbox("Enable PM4 Terrain Z-Band Amplifier##Pm4WeakSigEnable", ref enabled))
        {
            settings.Enabled = enabled;
            if (enabled)
                overlay.ShowPm4TerrainLayer = true;
        }
        if (ImGui.IsItemHovered())
            ImGui.SetTooltip("Amplifies subtle relief on the loaded PM4 terrain mesh around the selected Z datum in real time on the GPU.");

        ImGui.SameLine();
        bool ampMprl = settings.AmplifyMprlMarkers;
        if (ImGui.Checkbox("Amplify MPRL Pins##Pm4WeakSigMprl", ref ampMprl))
            settings.AmplifyMprlMarkers = ampMprl;

        ImGui.PushTextWrapPos(0f);
        ImGui.TextDisabled("Visualization windows around a Z datum (MPRL ground contacts / MPRR liquid / tile min Z); presets are display gains, not decoded PM4 constants.");
        ImGui.PopTextWrapPos();
        ImGui.Spacing();

        int anchorIndex = (int)settings.AnchorMode;
        SharedUiWidgets.SetNextItemWidth(230f);
        if (ImGui.Combo("Datum Anchor##Pm4WeakSigAnchor", ref anchorIndex, AnchorLabels, AnchorLabels.Length))
            settings.AnchorMode = (Pm4TerrainBandAnchorMode)anchorIndex;

        if (settings.AnchorMode == Pm4TerrainBandAnchorMode.ManualZ)
        {
            float manualAnchorZ = settings.ManualAnchorZ;
            SharedUiWidgets.SetNextItemWidth(140f);
            if (ImGui.DragFloat("Manual Anchor Z (yd)##Pm4WeakSigManualAnchor", ref manualAnchorZ, 0.25f, -4096f, 4096f, "%.3f"))
                settings.ManualAnchorZ = manualAnchorZ;
        }

        int placementIndex = (int)settings.BandPlacement;
        SharedUiWidgets.SetNextItemWidth(230f);
        if (ImGui.Combo("Band Placement##Pm4WeakSigPlacement", ref placementIndex, PlacementLabels, PlacementLabels.Length))
            settings.BandPlacement = (Pm4TerrainBandPlacement)placementIndex;

        ImGui.TextDisabled("Band Presets:");
        ImGui.SameLine();
        if (ImGui.SmallButton("+/-2.778 (5.556 yd)##Pm4WeakSigBand2778"))
            settings.BandHalfWidth = Pm4TerrainWeakSignalSettings.PresetHalfWidth2778;
        ImGui.SameLine();
        if (ImGui.SmallButton("+/-2.667 (5.333 yd)##Pm4WeakSigBand5333"))
            settings.BandHalfWidth = Pm4TerrainWeakSignalSettings.PresetHalfWidth5333;
        ImGui.SameLine();
        if (ImGui.SmallButton("+/-2.700 (5.400 yd)##Pm4WeakSigBand5400"))
            settings.BandHalfWidth = Pm4TerrainWeakSignalSettings.PresetHalfWidth5400;

        float halfWidth = settings.BandHalfWidth;
        SharedUiWidgets.SetNextItemWidth(140f);
        if (ImGui.DragFloat("Band Half-Width (yd)##Pm4WeakSigHalfWidth", ref halfWidth, 0.05f, 0.05f, 256f, "%.3f"))
            settings.BandHalfWidth = Math.Clamp(halfWidth, 0.05f, 256f);

        int boundaryIndex = (int)settings.BoundaryMode;
        SharedUiWidgets.SetNextItemWidth(230f);
        if (ImGui.Combo("Band Boundary##Pm4WeakSigBoundary", ref boundaryIndex, BoundaryLabels, BoundaryLabels.Length))
            settings.BoundaryMode = (Pm4TerrainBandBoundaryMode)boundaryIndex;

        bool highlightBand = settings.HighlightBandFootprint;
        if (ImGui.Checkbox("Highlight Band Footprint##Pm4WeakSigHighlight", ref highlightBand))
            settings.HighlightBandFootprint = highlightBand;

        ImGui.SameLine();
        bool maskOutside = settings.MaskOutsideBand;
        if (ImGui.Checkbox("Mask Outside Band##Pm4WeakSigMask", ref maskOutside))
            settings.MaskOutsideBand = maskOutside;

        ImGui.Spacing();
        float gain = settings.Gain;
        SharedUiWidgets.SetNextItemWidth(200f);
        if (ImGui.SliderFloat("Gain##Pm4WeakSigGain", ref gain, 1f, 512f, "%.3fx", ImGuiSliderFlags.Logarithmic))
            settings.Gain = Math.Clamp(gain, 1f, 512f);

        if (ImGui.SmallButton("-10x##Pm4WeakSigDec10")) settings.Gain = Math.Clamp(settings.Gain - 10f, 1f, 512f);
        ImGui.SameLine();
        if (ImGui.SmallButton("-1x##Pm4WeakSigDec1")) settings.Gain = Math.Clamp(settings.Gain - 1f, 1f, 512f);
        ImGui.SameLine();
        if (ImGui.SmallButton("+1x##Pm4WeakSigInc1")) settings.Gain = Math.Clamp(settings.Gain + 1f, 1f, 512f);
        ImGui.SameLine();
        if (ImGui.SmallButton("+10x##Pm4WeakSigInc10")) settings.Gain = Math.Clamp(settings.Gain + 10f, 1f, 512f);

        for (int i = 0; i < GainPresets.Length; i++)
        {
            if (i > 0 && i != 5)
                ImGui.SameLine();

            (string label, float presetGain) = GainPresets[i];
            if (ImGui.SmallButton($"{label}##Pm4WeakSigGainPreset_{i}"))
                settings.Gain = presetGain;
        }

        ImGui.Separator();
        DrawLoadedTileBandTelemetry(terrain, settings);
    }

    private static void DrawLoadedTileBandTelemetry(
        Pm4TerrainOverlayService terrain,
        Pm4TerrainWeakSignalSettings settings)
    {
        IReadOnlyList<Pm4TerrainTileMesh> tiles = terrain.GetLoadedTilesSnapshot();
        if (tiles.Count == 0)
        {
            ImGui.TextDisabled("No loaded PM4 terrain tiles in current camera window.");
            return;
        }

        ImGui.TextColored(new Vector4(0.85f, 0.85f, 0.65f, 1f), $"Loaded PM4 Terrain Band Stats ({tiles.Count} tiles):");
        int count = Math.Min(tiles.Count, 9);
        for (int i = 0; i < count; i++)
        {
            Pm4TerrainTileMesh tile = tiles[i];
            Pm4TerrainHeightStats stats = tile.HeightStats;
            Pm4TerrainBandWindow window = Pm4TerrainWeakSignalAmplifier.ResolveWindow(settings, in stats);
            Pm4TerrainBandMetrics metrics = Pm4TerrainWeakSignalAmplifier.MeasureBandCoverage(
                tile.Vertices,
                tile.MprlContacts,
                in window);

            float pct = metrics.TotalVertices > 0
                ? metrics.InBandVertices * 100f / metrics.TotalVertices
                : 0f;
            float inBandSpan = metrics.InBandVertices > 0
                ? metrics.InBandMaxZ - metrics.InBandMinZ
                : 0f;
            string backing = stats.IsDonorBacked ? "Donor" : "Fallback";

            ImGui.Text($"Tile {tile.TileX:D2}_{tile.TileY:D2} [{backing}]  Z {stats.MinZ:F2}..{stats.MaxZ:F2} yd");
            ImGui.TextDisabled(
                $"  Anchor={window.AnchorZ:F2}  Band=[{window.BandMinZ:F2}..{window.BandMaxZ:F2}]  InBand={metrics.InBandVertices}/{metrics.TotalVertices} ({pct:F1}%) span={inBandSpan:F3} yd  MPRL={metrics.InBandMprl}/{metrics.TotalMprl}");
            if (stats.LiquidMedianZ.HasValue)
                ImGui.TextDisabled($"  MPRR Liquid med={stats.LiquidMedianZ.Value:F2} ({stats.LiquidMinZ:F2}..{stats.LiquidMaxZ:F2} yd)");
        }
    }
}
