using System.Text.Json;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

public static class WdlCellTransfer
{
    private sealed record Patch(int X, int Y, CellHit Source, float[] Mesh);
    internal static readonly (int X, int Y)[] Local = Enumerable.Range(0, 145)
        .Select(i => DonorHeight257Sampler.McvtToLocalDense(i)).ToArray();

    // Coordinates are global half-steps. Duplicate the common edge into both owning ADTs.
    internal static IEnumerable<(int Tile, int Local)> Owners(int value)
    {
        if (value < 64 * 256) yield return (value / 256, value % 256);
        if (value > 0 && value % 256 == 0) yield return (value / 256 - 1, 256);
    }

    public static void Preview(string root, IReadOnlyList<WdlTileSummary> tiles, WdlCellMatcher matcher,
        Func<CellHit, float[]> resolve)
    {
        var matches = new List<Patch>();
        int flat = 0, ambiguous = 0, absent = 0;
        var cells = new List<(int X, int Y, CellHit Hit)>();
        foreach (var tile in tiles)
        for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++)
        {
            var hit = matcher.Find(tile, x, y, 1, out int count);
            if (hit != null) cells.Add((tile.TileX * 16 + x, tile.TileY * 16 + y, hit));
            else if (count < 0) flat++;
            else if (count == 0) absent++;
            else ambiguous++;
        }
        Console.WriteLine($"{Path.GetFileName(root)}: WDL cells={tiles.Count * 256} unique={cells.Count} " +
            $"flat={flat} ambiguous={ambiguous} absent={absent}");

        var edges = new Dictionary<(int, int), (float Height, int Owner)>();
        var conflicts = new HashSet<int>();
        foreach (var (x, y, hit) in cells.OrderBy(c => c.Hit.Map, StringComparer.Ordinal)
                     .ThenBy(c => c.Hit.Y / 16).ThenBy(c => c.Hit.X / 16))
        {
            float[] mesh = resolve(hit);
            int index = matches.Count;
            matches.Add(new(x, y, hit, mesh));
            for (int i = 0; i < Local.Length; i++)
            {
                var (u, v) = Local[i];
                if (u != 0 && u != 16 && v != 0 && v != 16) continue;
                var key = (x * 16 + u, y * 16 + v);
                if (edges.TryGetValue(key, out var previous) && Math.Abs(previous.Height - mesh[i]) > 0.0001f)
                {
                    conflicts.Add(previous.Owner);
                    conflicts.Add(index);
                }
                else edges.TryAdd(key, (mesh[i], index));
            }
        }

        var edits = tiles.ToDictionary(t => (t.TileX, t.TileY), _ => new Dictionary<int, float>());
        var patches = new List<object>();
        for (int n = 0; n < matches.Count; n++)
        {
            var p = matches[n];
            var h = p.Source;
            patches.Add(new { target = $"{p.X / 16}_{p.Y / 16}", chunkX = p.X % 16, chunkY = p.Y % 16,
                donorMap = h.Map, donorTile = $"{h.X / 16}_{h.Y / 16}", donorChunkX = h.X % 16,
                donorChunkY = h.Y % 16, transform = h.Transform.ToString(),
                status = conflicts.Contains(n) ? "edge-conflict" : "preview" });
            if (conflicts.Contains(n)) continue;
            for (int i = 0; i < Local.Length; i++)
            {
                var (u, v) = Local[i];
                foreach (var (tx, lx) in Owners(p.X * 16 + u))
                foreach (var (ty, ly) in Owners(p.Y * 16 + v))
                    if (edits.TryGetValue((tx, ty), out var grid))
                        grid[ly * 257 + lx] = p.Mesh[i];
            }
        }

        var preview = Path.Combine(root, "donor-preview", "World", "Maps", "development");
        Directory.CreateDirectory(preview);
        var overview = new List<WdlHeightTile>();
        int modified = 0, verified = 0;
        var selected = matches.Where((_, i) => !conflicts.Contains(i)).ToLookup(p => (p.X / 16, p.Y / 16));
        foreach (var tile in tiles)
        {
            var key = (tile.TileX, tile.TileY);
            string file = $"development_{tile.TileX}_{tile.TileY}.adt";
            string frame = Path.Combine(root, "World", "Maps", "development", file);
            string output = Path.Combine(preview, file);
            if (edits[key].Count == 0)
            {
                File.Copy(frame, output);
                overview.Add(new(tile.TileX, tile.TileY, tile.OuterHeights, tile.InnerHeights));
                continue;
            }
            var field = OriginalWdlTerrain.Expand(tile);
            bool changed = false;
            foreach (var (i, z) in edits[key])
            {
                changed |= Math.Abs(field[i] - z) > 0.0001f;
                field[i] = z;
            }
            if (changed) modified++;
            FillMixedParity(field, edits[key].Keys);
            File.WriteAllBytes(output, AdtTerrainWriter.ApplyHeightmap(File.ReadAllBytes(frame), frame, field));
            var decoded = LkAdtReader.Read(File.ReadAllBytes(output), null, null, tile.TileX, tile.TileY);
            foreach (var p in selected[key])
            {
                VerifyMeshReadBack(decoded, p.X, p.Y, p.Mesh, file);
                verified++;
            }
            short[] Grid(int side, int offset) => Enumerable.Range(0, side * side).Select(i =>
                checked((short)Math.Round(field[(i / side * 16 + offset) * 257 + i % side * 16 + offset]))).ToArray();
            overview.Add(new(tile.TileX, tile.TileY, Grid(17, 0), Grid(16, 8)));
        }
        LkWdtWriter.Write(Path.Combine(preview, "development.wdt"), edits.Keys.ToHashSet());
        WdlWriter.Write(Path.Combine(preview, "development.wdl"), overview);
        File.WriteAllText(Path.Combine(root, "cell-transfers.json"), JsonSerializer.Serialize(new
        {
            decision = "pending", targets = tiles.Count * 256, flat, ambiguous, absent, unique = cells.Count,
            conflicts = conflicts.Count, verified, modifiedAdts = modified, patches
        }));
        Console.WriteLine($"Preview: verified MCNK meshes={verified} changed ADTs={modified} conflicts={conflicts.Count} accepted=0");
    }

    /// <summary>
    /// Mixed-parity lattice locations are normal-estimation samples, never MCVT vertices. After the
    /// same-parity vertices are written, average each mixed-parity neighbour from its two same-parity
    /// endpoints so the 257 lattice has no zero holes.
    /// </summary>
    internal static void FillMixedParity(float[] field, IEnumerable<int> editedIndices)
    {
        ArgumentNullException.ThrowIfNull(field);
        ArgumentNullException.ThrowIfNull(editedIndices);
        foreach (var i in editedIndices)
        {
            int x = i % 257, y = i / 257;
            if ((x & 1) != 0) continue;
            if (x > 0) field[i - 1] = (field[i] + field[i - 2]) / 2;
            if (x < 256) field[i + 1] = (field[i] + field[i + 2]) / 2;
            if (y > 0) field[i - 257] = (field[i] + field[i - 514]) / 2;
            if (y < 256) field[i + 257] = (field[i] + field[i + 514]) / 2;
        }
    }

    /// <summary>Verify a written chunk's absolute MCVT mesh matches the resolved donor mesh.</summary>
    internal static void VerifyMeshReadBack(LkAdtData decoded, int globalX, int globalY, float[] mesh, string file)
    {
        ArgumentNullException.ThrowIfNull(decoded);
        ArgumentNullException.ThrowIfNull(mesh);
        var chunk = decoded.Chunks[(globalY % 16) * 16 + globalX % 16];
        for (int i = 0; i < 145; i++)
        {
            float actual = chunk.BaseHeight + chunk.Heights[i];
            // base + relative is stored as float32; at ~1,250 yd one ULP is
            // 0.000122 yd, so a fixed 0.0001 tolerance rejects a correct write.
            float tolerance = Math.Max(0.0001f, Math.Abs(mesh[i]) * 1e-6f);
            if (Math.Abs(actual - mesh[i]) > tolerance)
                throw new InvalidDataException(
                    $"Mesh read-back failed at {file} {globalX},{globalY} vertex {i}: " +
                    $"expected {mesh[i]:R}, got {actual:R}, delta {Math.Abs(actual - mesh[i]):R}, " +
                    $"base {chunk.BaseHeight:R}, tolerance {tolerance:R}");
        }
    }
}
