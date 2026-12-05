using System.Text;
using System.Text.Json;

namespace WowViewer.Core.IO.PM4Investigation;

/// <summary>Writes a source/topology receipt as Markdown plus a machine-readable JSON sidecar.</summary>
public static class ReceiptWriter
{
    public static void Write(string outputDirectory, string baseName, IReadOnlyList<TileWitness> witnesses)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);
        ArgumentNullException.ThrowIfNull(witnesses);

        Directory.CreateDirectory(outputDirectory);
        string markdownPath = Path.Combine(outputDirectory, baseName + ".md");
        string jsonPath = Path.Combine(outputDirectory, baseName + ".json");

        File.WriteAllText(markdownPath, RenderMarkdown(witnesses), Encoding.UTF8);
        File.WriteAllText(jsonPath, JsonSerializer.Serialize(witnesses, new JsonSerializerOptions { WriteIndented = true }), Encoding.UTF8);
    }

    private static string RenderMarkdown(IReadOnlyList<TileWitness> witnesses)
    {
        var sb = new StringBuilder();
        sb.AppendLine("# Phase 0 Source and Topology Receipt");
        sb.AppendLine();
        sb.AppendLine("| Tile | Viewer | Topology | Triangles | Class cells | Native samples | Fallback samples | Missing heights |");
        sb.AppendLine("|---|---|---|---:|---:|---:|---:|---|");
        foreach (TileWitness w in witnesses)
        {
            sb.AppendLine($"| {w.TileLabel} | ({w.ViewerTileX},{w.ViewerTileY}) | {w.Topology} | {w.TriangleCount} | " +
                          $"{w.ClassificationCoverage} | {w.NativeSampleCount} | {w.FallbackSampleCount} | " +
                          $"{(w.MissingHeightMask.Count == 0 ? "none" : string.Join(", ", w.MissingHeightMask))} |");
        }

        sb.AppendLine();
        sb.AppendLine("## Sources");
        sb.AppendLine();
        sb.AppendLine("| Tile | Role | Path | SHA-256 | Bytes | Availability |");
        sb.AppendLine("|---|---|---|---|---:|---|");
        foreach (TileWitness w in witnesses)
        {
            foreach (SourceAsset s in w.Sources)
            {
                sb.AppendLine($"| {w.TileLabel} | {s.Role} | `{s.ResolvedPath}` | `{s.Sha256}` | {s.LengthBytes} | {s.Availability} |");
            }
        }

        sb.AppendLine();
        sb.AppendLine("## Pass state");
        sb.AppendLine();
        foreach (TileWitness w in witnesses)
            sb.AppendLine($"- `{w.TileLabel}`: camera `{w.CameraState}`, layers `{w.LayerState}`, hole-mask digest `{w.HoleMaskDigest}`.");

        return sb.ToString();
    }
}
