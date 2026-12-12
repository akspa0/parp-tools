using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.Chunks;
using WowViewer.Core.IO.Chunked;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

public static class ClientDonorCorpus
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);
    private sealed record SourceTile(string Map, int X, int Y, string VirtualPath, string Archive,
        string Sha256, string Signal, int? NativeMaxDeltaYd, short[] OuterHeights);
    private sealed record MapCount(string Map, int Found, int Indexed, int Derived,
        int NativeCompared, int NativeDifferent);
    private static string Hash(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes));

    public static void Build(string root, string build, string developmentWdl, string output,
        string? listfileCache = null, bool legacyTileDiagnostic = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(build);
        root = Path.GetFullPath(root);
        Directory.CreateDirectory(output);
        string ledger = Path.Combine(output, "ledger.json");
        using var runLock = new FileStream(Path.Combine(output, "run.lock"), FileMode.OpenOrCreate,
            FileAccess.Write, FileShare.None);
        if (File.Exists(ledger) || (!legacyTileDiagnostic && File.Exists(Path.Combine(output, "inventory.json"))))
            throw new IOException("An inventory or ledger already exists. Use a fresh output directory.");

        byte[] targetBytes = File.ReadAllBytes(developmentWdl);
        var targets = WdlSummaryReader.Read(new MemoryStream(targetBytes)).Tiles;
        if (targets.Count == 0) throw new InvalidDataException("Empty development WDL.");
        using var catalog = new MpqArchiveCatalog();
        catalog.LoadArchives([root]);
        byte[] dbc = catalog.ReadFile(@"DBFilesClient\Map.dbc")
            ?? throw new InvalidDataException("No donor Map.dbc in MPQs.");
        var directories = DonorTileInventory.ReadMapNames(dbc).ToArray();
        var entries = new HashSet<string>(catalog.ExtractInternalListfiles(), StringComparer.OrdinalIgnoreCase);
        if (listfileCache != null)
        {
            using var cache = JsonDocument.Parse(File.ReadAllBytes(listfileCache));
            if (!cache.RootElement.GetProperty("ArchiveRoots").EnumerateArray().Any(r =>
                string.Equals(Path.GetFullPath(r.GetString()!), root, StringComparison.OrdinalIgnoreCase)))
                throw new InvalidDataException("Listfile cache belongs to another client.");
            foreach (var entry in cache.RootElement.GetProperty("AllEntries").EnumerateArray())
                entries.Add(entry.GetString()!.Replace('/', '\\'));
        }
        var listed = DonorTileInventory.DiscoverMaps(entries);
        if (directories.Length == 0 || listed.Length == 0)
            throw new InvalidDataException("Missing map directories from Map.dbc or MPQ listfiles.");
        var names = directories.Union(listed, StringComparer.OrdinalIgnoreCase)
            .Order(StringComparer.OrdinalIgnoreCase).ToArray();

        var counts = new List<MapCount>();
        var inventory = new List<SourceTile>();
        var failures = new List<string>();
        var signals = new Dictionary<string, List<WdlHeightTile>>();
        foreach (string map in names)
        {
            var donors = new List<WdlHeightTile>();
            int found = 0, compared = 0, different = 0;
            WdlSummary? native = null;
            string wdlPath = $@"World\Maps\{map}\{map}.wdl";
            try
            {
                if (catalog.ReadFile(wdlPath) is { Length: > 0 } bytes)
                    native = WdlSummaryReader.Read(new MemoryStream(bytes), wdlPath);
            }
            catch (InvalidDataException e)
            {
                Console.Error.WriteLine($"{map}: deriving heights from ADTs ({e.Message})");
            }

            // A named ADT missing from the live catalog is a discrepancy, never a silent skip.
            foreach (var tile in DonorTileInventory.Enumerate([map], p => catalog.FileExists(p) || entries.Contains(p)))
            {
                found++;
                try
                {
                    if (catalog.ReadFile(tile.Path) is not { Length: > 0 } adt ||
                        !catalog.TryResolveFileSource(tile.Path, out string archive))
                        throw new InvalidDataException("Missing bytes or source archive.");
                    var sample = Derive(adt, tile.Path, tile.X, tile.Y);
                    int? delta = null;
                    if (native != null && native.TryGetTile(tile.X, tile.Y, out var cell) && cell != null)
                    {
                        delta = sample.OuterHeights.Zip(cell.OuterHeights, (a, b) => Math.Abs(a - b)).Max();
                        compared++;
                        if (delta > 0) different++;
                    }
                    inventory.Add(new(map, tile.X, tile.Y, tile.Path, archive, Hash(adt), "adt", delta, sample.OuterHeights));
                    donors.Add(sample);
                }
                catch (Exception e) when (e is not OutOfMemoryException)
                {
                    failures.Add($"{tile.Path}: {e.Message}");
                }
            }
            counts.Add(new(map, found, donors.Count, donors.Count, compared, different));
            if (found > 0) Console.WriteLine($"{map}: {donors.Count}/{found} ADT lattices derived, " +
                $"{compared} native WDL comparisons, {different} different");
            if (donors.Count > 0) signals.Add(map, donors);
        }

        var fingerprint = Hash(JsonSerializer.SerializeToUtf8Bytes(inventory, Json));
        var metadata = new { root, build, fingerprint, mapDbcSha256 = Hash(dbc), targetSha256 = Hash(targetBytes),
            maps = counts, found = counts.Sum(m => m.Found), indexed = inventory.Count,
            derived = counts.Sum(m => m.Derived), nativeCompared = counts.Sum(m => m.NativeCompared),
            nativeDifferent = counts.Sum(m => m.NativeDifferent), failures };
        Write(Path.Combine(output, "inventory.json"), new { metadata, tiles = inventory });
        if (failures.Count != 0 || inventory.Count == 0)
            throw new InvalidDataException($"Indexed {inventory.Count}, failures {failures.Count}. See inventory.json.");
        if (!legacyTileDiagnostic)
        {
            Console.WriteLine($"Inventory only: maps={names.Length} terrainMaps={signals.Count} ADTs={inventory.Count} " +
                $"derived={metadata.derived} sha256={fingerprint}. No target matches or patches written.");
            return;
        }

        var candidates = new List<DonorLedgerRow>();
        string parts = Directory.CreateDirectory(Path.Combine(output, "parts")).FullName;
        foreach (var (map, donors) in signals)
        {
            // Resume only when the source, target, scoring code and actual lattice values agree.
            var key = Hash(JsonSerializer.SerializeToUtf8Bytes(new { root, build, map,
                metadata.targetSha256, fingerprint, algorithm = typeof(DonorTileMatcher).Module.ModuleVersionId,
                heights = donors.Select(d => d.OuterHeights) }, Json));
            string part = Path.Combine(parts, key + ".json");
            var rows = File.Exists(part)
                ? JsonSerializer.Deserialize<DonorLedgerRow[]>(File.ReadAllBytes(part), Json)!
                : DonorTileMatcher.Match(map, build, donors, targets);
            if (rows.Length != targets.Count || rows.Any(r => r.DonorMap != map || r.DonorBuild != build))
                throw new InvalidDataException($"Invalid map results for {map}.");
            if (!File.Exists(part)) Write(part, rows);
            candidates.AddRange(rows);
            Console.WriteLine($"{map}: matched {rows.Length} targets");
        }
        var winners = candidates.GroupBy(r => r.DevelopmentTile)
            .Select(g => g.OrderBy(r => r.Ssd).ThenBy(r => r.DonorMap, StringComparer.Ordinal).First()).ToArray();
        if (winners.Length != targets.Count) throw new InvalidDataException("Incomplete target coverage.");
        var scores = winners.ToDictionary(r => r.DevelopmentTile, r => r.Ssd);
        var ties = candidates.Where(r => r.Ssd == scores[r.DevelopmentTile])
            .GroupBy(r => r.DevelopmentTile).Where(g => g.Count() > 1)
            .Select(g => new { developmentTile = g.Key, maps = g.Select(r => r.DonorMap).ToArray() }).ToArray();
        Write(ledger, new { clientRoot = root, donorBuild = build, pitch = 16, outer = 17,
            metadata, maps = counts, tiles = winners, candidates, ties });
        Console.WriteLine($"maps={names.Length} terrainMaps={signals.Count} donors={inventory.Count} " +
            $"targets={winners.Length} candidates={candidates.Count} crossMapTies={ties.Length} sha256={fingerprint}");
    }

    // The LK reader can return a zero-filled array when the MCVT offset is absent.
    // Verify the actual payload it will read before trusting a flat result.
    private static WdlHeightTile Derive(byte[] adt, string path, int x, int y)
    {
        using var stream = new MemoryStream(adt);
        var summary = MapFileSummaryReader.Read(stream, path);
        foreach (var chunk in summary.Chunks.Where(c => c.Id == MapChunkIds.Mcnk))
        {
            var payload = adt.AsSpan(checked((int)chunk.DataOffset), checked((int)chunk.Size));
            int offset = payload.Length >= 128 ? BinaryPrimitives.ReadInt32LittleEndian(payload[0x14..]) : 0;
            if (offset < 128 + ChunkHeader.SizeInBytes || offset > payload.Length - 145 * sizeof(float) ||
                !ChunkHeaderReader.TryRead(payload.Slice(offset - ChunkHeader.SizeInBytes, ChunkHeader.SizeInBytes), out var header) ||
                header.Id != AdtChunkIds.Mcvt || header.Size != 145 * sizeof(float))
                throw new InvalidDataException($"Invalid MCVT at MCNK byte {chunk.HeaderOffset}.");
        }
        var decoded = LkAdtReader.Read(adt, null, null, x, y);
        if (decoded.Chunks.Count != 256 || decoded.Chunks.Where((c, i) =>
            c.IndexX != i % 16 || c.IndexY != i / 16 || c.Heights.Length != 145 ||
            !float.IsFinite(c.BaseHeight) || c.Heights.Any(h => !float.IsFinite(h))).Any())
            throw new InvalidDataException("Incomplete or invalid ADT lattice.");
        return WdlWriter.ExtractTileHeightsFromLk(decoded);
    }

    private static void Write(string path, object value)
    {
        using (var file = File.Create(path + ".partial")) JsonSerializer.Serialize(file, value, Json);
        File.Move(path + ".partial", path, true);
    }
}
