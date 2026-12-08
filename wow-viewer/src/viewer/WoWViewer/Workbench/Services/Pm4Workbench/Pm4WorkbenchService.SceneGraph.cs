using System.IO;
using WoWViewer.Terrain;
using WoWViewer.Terrain.Pm4;

namespace WoWViewer;

// Pm4WorkbenchService: PM4 overlay Markdown report export.
internal sealed partial class Pm4WorkbenchService
{
    internal void ExportPm4OverlayReport()
    {
        if (_worldScene == null) return;

        string timestamp = DateTime.UtcNow.ToString("yyyyMMdd_HHmmss");
        string outputDir = Path.GetFullPath(ViewerApp.ExportDir);
        Directory.CreateDirectory(outputDir);
        string mdPath = Path.Combine(outputDir, $"pm4_overlay_{timestamp}.md");

        using var sw = new StreamWriter(mdPath);
        sw.WriteLine("# PM4 Overlay Report");
        sw.WriteLine();
        sw.WriteLine($"- Generated: `{DateTime.UtcNow:yyyy-MM-dd HH:mm:ss} UTC`");
        sw.WriteLine($"- Objects: `{_worldScene.Pm4Overlay.Pm4VisibleObjectCount}` loaded, `{_worldScene.Pm4Overlay.Pm4LoadedFiles}` files");
        sw.WriteLine();

        Pm4ColorLegendInfo legend = _worldScene.Pm4Overlay.GetPm4ColorLegend();
        sw.WriteLine($"Color mode: `{_worldScene.Pm4Overlay.Pm4ColorMode}` — {legend.Description}");
        sw.WriteLine();
        if (legend.Entries.Count > 0)
        {
            sw.WriteLine("| Label | Count |");
            sw.WriteLine("|-------|-------|");
            foreach (var entry in legend.Entries)
                sw.WriteLine($"| {entry.Label} | {entry.ObjectCount} |");
            sw.WriteLine();
        }

        Pm4VisibleOverlaySummaryInfo summary = _worldScene.Pm4Overlay.GetPm4VisibleOverlaySummary(10, 4);
        if (summary.Regions.Count > 0)
        {
            sw.WriteLine("## MSHD Regions");
            sw.WriteLine();
            sw.WriteLine("| Region | Objects | Tiles | Height Bands | MSLK Groups | Avg Z (yd) |");
            sw.WriteLine("|--------|---------|-------|--------------|-------------|------------|");
            foreach (var r in summary.Regions)
            {
                string marker = r.IsSelectedRegion ? " ← selected" : "";
                sw.WriteLine($"| {r.RegionId} | {r.ObjectCount} | {r.TileCount} | {r.UniqueCk24Count} | {r.UniqueLinkGroupCount} | {r.AverageCenterHeight:F1}{marker} |");
            }
            sw.WriteLine();
        }

        if (_worldScene.Pm4Overlay.TryGetSelectedPm4ObjectDebugInfo(out Pm4ObjectDebugInfo debug))
        {
            float z = debug.Ck24 != 0 ? BitConverter.UInt32BitsToSingle(debug.Ck24 << 8) : 0f;
            sw.WriteLine("## Selected Object");
            sw.WriteLine();
            sw.WriteLine($"- Tile: `({debug.TileX}, {debug.TileY})`");
            sw.WriteLine($"- Placement Z: `{z:F2} yd` (Part `{debug.ObjectPartId}`, raw 0x{debug.Ck24:X6})");
            sw.WriteLine($"- MSHD: F00=`{debug.MshdField00}` region=`{debug.MshdRegionId}` F08=`{debug.MshdField08}`");
            sw.WriteLine($"- Surfaces=`{debug.SurfaceCount}` class=`0x{debug.DominantGroupKey:X2}` ({Pm4SemanticLabels.DescribeSurfaceClass(debug.DominantGroupKey)}) attr=`0x{debug.DominantAttributeMask:X2}` avgH=`{debug.AverageSurfaceHeight:F2}`");
            sw.WriteLine($"- Center: `({debug.Center.X:F2}, {debug.Center.Y:F2}, {debug.Center.Z:F2})`");
            sw.WriteLine($"- Bounds: `({debug.BoundsMin.X:F2},{debug.BoundsMin.Y:F2},{debug.BoundsMin.Z:F2})` .. `({debug.BoundsMax.X:F2},{debug.BoundsMax.Y:F2},{debug.BoundsMax.Z:F2})`");
            sw.WriteLine();

            if (_worldScene.Pm4Overlay.TryGetSelectedPm4ObjectResearchInfo(out Pm4SelectedObjectResearchInfo rinfo))
            {
                if (rinfo.MshdRawFields != null)
                    sw.WriteLine($"- {rinfo.MshdRawFields}");
                if (rinfo.MslkRawEntries.Count > 0)
                {
                    sw.WriteLine();
                    sw.WriteLine("### MSLK Entries");
                    sw.WriteLine();
                    foreach (string mslkLine in rinfo.MslkRawEntries)
                        sw.WriteLine($"  {mslkLine}");
                    sw.WriteLine();
                }
            }
        }

        sw.Flush();
        _statusMessage = $"Wrote PM4 overlay report: {mdPath}";
    }
}
