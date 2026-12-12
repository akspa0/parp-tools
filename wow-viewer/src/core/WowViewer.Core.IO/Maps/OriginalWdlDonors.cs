using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Files;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>Replays the operator's ADT inventory against the untouched original WDL.</summary>
public static class OriginalWdlDonors
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);
    private sealed record Donor(string Map, int X, int Y, string VirtualPath, string Sha256, string Signal,
        short[] OuterHeights);
    private static string Id(WdlTileSummary t) => $"{t.TileX}_{t.TileY}";
    private static void Save(string path, object data)
    {
        using var stream = File.Open(path, FileMode.CreateNew, FileAccess.Write);
        JsonSerializer.Serialize(stream, data, Json);
    }

    public static void Run(string originalRoot, string inventory, string ghostRoot, string output)
    {
        output = Path.GetFullPath(output);
        if (Directory.Exists(output) && Directory.EnumerateFileSystemEntries(output).Any())
            throw new IOException("Use a fresh output folder to isolate the original WDL run.");
        string source = Path.GetFullPath(Path.Combine(originalRoot, "World", "Maps", "development", "development.wdl"));
        if (!string.Equals(new DirectoryInfo(originalRoot).Name, "original_development", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("The source must be the original_development directory.");
        byte[] bytes = File.ReadAllBytes(source);
        string targetSha256 = Convert.ToHexString(SHA256.HashData(bytes));
        var targets = WdlSummaryReader.Read(new MemoryStream(bytes), source).Tiles;
        if (targets.Count == 0) throw new InvalidDataException("Empty original WDL.");

        using var doc = JsonDocument.Parse(File.ReadAllBytes(inventory));
        var metadata = doc.RootElement.GetProperty("metadata");
        var raw = doc.RootElement.GetProperty("tiles");
        string fingerprint = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(raw.GetRawText())));
        var donors = raw.Deserialize<Donor[]>(Json)!;
        if (fingerprint != metadata.GetProperty("fingerprint").GetString() || donors.Length == 0 ||
            metadata.GetProperty("failures").GetArrayLength() != 0 ||
            new[] { "found", "indexed", "derived" }.Any(key => metadata.GetProperty(key).GetInt32() != donors.Length) ||
            donors.Any(d => d.Signal != "adt" || d.OuterHeights.Length != 289 ||
                !string.Equals(d.VirtualPath, $@"World\Maps\{d.Map}\{d.Map}_{d.X}_{d.Y}.adt", StringComparison.OrdinalIgnoreCase)))
            throw new InvalidDataException("A complete fingerprinted ADT-derived inventory is required.");
        string build = metadata.GetProperty("build").GetString()!;
        string client = metadata.GetProperty("root").GetString()!;
        var hashes = donors.ToDictionary(d => d.VirtualPath, d => d.Sha256, StringComparer.OrdinalIgnoreCase);
        Directory.CreateDirectory(output);
        Save(Path.Combine(output, "original-wdl-index.json"), new { source, targetSha256, divisor = 1,
            tiles = targets.Select(t => new { tile = Id(t), t.OuterHeights, t.InnerHeights }) });
        Console.WriteLine($"Original WDL: {source} sha256={targetSha256} tiles={targets.Count}");

        var ghosts = DonorGhostInspection.Export(ghostRoot, output).ToHashSet(StringComparer.Ordinal);
        var lanes = new[] {
            (Root: Path.Combine(output, "main"), Tiles: targets.Where(t => !ghosts.Contains(Id(t))).ToArray()),
            (Root: Path.Combine(output, "ghost-wdl"), Tiles: targets.Where(t => ghosts.Contains(Id(t))).ToArray())
        };
        foreach (var lane in lanes)
        {
            if (lane.Tiles.Length == 0) continue;
            OriginalWdlTerrain.Write(lane.Root, lane.Tiles);
            Console.WriteLine($"Low-resolution ADTs: {lane.Tiles.Length} in {lane.Root}");
        }

        // The inventory binds WDL lookups to available mesh sources. No target coordinate
        // participates in indexing the donor collection.
        using var catalog = new MpqArchiveCatalog();
        catalog.LoadArchives([client]);
        var matcher = new WdlCellMatcher();
        var native = new List<object>();
        int indexed = 0;
        foreach (var group in donors.GroupBy(d => d.Map, StringComparer.OrdinalIgnoreCase))
        {
            string path = $@"World\Maps\{group.Key}\{group.Key}.wdl";
            byte[]? wdl = catalog.ReadFile(path);
            int count = 0;
            if (wdl is { Length: > 0 })
            {
                var summary = WdlSummaryReader.Read(new MemoryStream(wdl), path);
                foreach (var d in group)
                {
                    if (!summary.TryGetTile(d.X, d.Y, out var t) || t == null) continue;
                    matcher.Add(group.Key, t);
                    count++;
                }
            }
            indexed += count;
            native.Add(new { path, sha256 = wdl == null ? null : Convert.ToHexString(SHA256.HashData(wdl)),
                matchedAdts = count, withoutNativeWdl = group.Count() - count });
        }
        Save(Path.Combine(output, "donor-wdl-sources.json"), new { build, inventory, fingerprint, native });
        Console.WriteLine($"Native donor WDL grids with ADT meshes={indexed}/{donors.Length} cells={indexed * 256}");
        if (indexed != donors.Length) throw new InvalidDataException("Incomplete native WDL coverage; see donor-wdl-sources.json.");
        var resolver = new OriginalDonorReview(catalog, hashes);
        foreach (var lane in lanes)
            if (lane.Tiles.Length > 0)
                WdlCellTransfer.Preview(lane.Root, lane.Tiles, matcher, resolver.Resolve);
    }
}
