using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>Isolate the rebuilt T012 ghosts from their context anchors and the donor search.</summary>
public static class DonorGhostInspection
{
    public static string[] Export(string ghostRoot, string output)
    {
        string manifest = Path.Combine(ghostRoot, "ghost-portal-coverage.json");
        using var doc = JsonDocument.Parse(File.ReadAllBytes(manifest));
        var root = doc.RootElement;
        if (root.GetProperty("mapName").GetString() != "development" || root.GetProperty("problemTiles").GetInt32() != 0)
            throw new InvalidDataException($"Unexpected or incomplete ghost manifest: {manifest}");

        string folder = Path.Combine(output, "ghost-inspection");
        string mapDir = Path.Combine(folder, "World", "Maps", "development");
        var ids = new SortedSet<string>(StringComparer.Ordinal);
        var coords = new HashSet<(int, int)>();
        var heights = new List<WdlHeightTile>();
        var files = new Dictionary<string, byte[]>(StringComparer.OrdinalIgnoreCase);
        var audit = new List<object>();
        foreach (var tile in root.GetProperty("tiles").EnumerateArray())
        {
            int x = tile.GetProperty("TileX").GetInt32(), y = tile.GetProperty("TileY").GetInt32();
            string id = $"{x}_{y}", file = $"development_{id}.adt";
            if ((uint)x >= 64 || (uint)y >= 64 || !ids.Add(id) || tile.GetProperty("Tile").GetString() != id ||
                tile.GetProperty("AdtFile").GetString() != file || !tile.GetProperty("Rebuilt").GetBoolean())
                throw new InvalidDataException($"Invalid rebuilt ghost entry: {id}");
            byte[] bytes = File.ReadAllBytes(Path.Combine(ghostRoot, file));
            files.Add(file, bytes);
            coords.Add((x, y));
            heights.Add(WdlWriter.ExtractTileHeightsFromLk(LkAdtReader.Read(bytes, null, null, x, y)));
            // The producer hashes before sanitizing the ADT tail. Record the actual exported bytes separately.
            audit.Add(new { id, file, sha256 = Convert.ToHexStringLower(SHA256.HashData(bytes)),
                producerSha256 = tile.GetProperty("Sha256").GetString() });
        }

        var omitted = root.GetProperty("noGeometryTileIds").Deserialize<string[]>() ?? [];
        foreach (string id in omitted)
        {
            var parts = id.Split('_');
            if (parts.Length != 2 || !int.TryParse(parts[0], out int x) || !int.TryParse(parts[1], out int y) ||
                (uint)x >= 64 || (uint)y >= 64 || id != $"{x}_{y}" || !ids.Add(id))
                throw new InvalidDataException($"Invalid no-geometry ghost entry: {id}");
        }
        if (coords.Count != root.GetProperty("rebuiltTiles").GetInt32() ||
            omitted.Length != root.GetProperty("noGeometryTiles").GetInt32() ||
            ids.Count != root.GetProperty("referencedAbsentTiles").GetInt32())
            throw new InvalidDataException("Ghost coverage counts disagree with the manifest rows.");

        Directory.CreateDirectory(mapDir);
        if (Directory.EnumerateFiles(mapDir, "*.adt").Any(path => !files.ContainsKey(Path.GetFileName(path))))
            throw new IOException($"Unexpected ADTs in {mapDir}. Choose a clean output directory.");
        foreach (var (name, bytes) in files)
            File.WriteAllBytes(Path.Combine(mapDir, name), bytes);
        LkWdtWriter.Write(Path.Combine(mapDir, "development.wdt"), coords);
        WdlWriter.Write(Path.Combine(mapDir, "development.wdl"), heights);
        File.WriteAllText(Path.Combine(folder, "ghost-inspection.json"), JsonSerializer.Serialize(new
        {
            source = Path.GetFullPath(manifest),
            sourceWarnings = root.GetProperty("warnings"),
            excludedTiles = ids.Count, rebuiltTiles = coords.Count, noGeometryTiles = omitted.Length,
            noGeometryTileIds = omitted, tiles = audit
        }, new JsonSerializerOptions { WriteIndented = true }));
        return ids.ToArray();
    }
}
