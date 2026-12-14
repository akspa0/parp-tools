using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// One accepted cell match to transfer: global target chunk coordinates
/// (<c>tileIndex * 16 + chunkIndex</c>) and the donor candidate to resolve.
/// </summary>
public sealed record BrushTransferMatch(int TargetX, int TargetY, CellCandidate Candidate);

/// <summary>
/// Review-gated brush transfer (T018). Writes accepted matches into the base development ADTs through
/// the proven <see cref="MuseumPm4MapMerger.PatchTileTerrainFromHeight257"/> byte-level writer, reusing
/// <see cref="WdlCellTransfer"/>'s edge-conflict, mixed-parity fill and read-back verification. No
/// writer forks: only MCVT/MCNR of chunks whose heights actually change are rewritten, so every other
/// byte of the base ADT is preserved.
/// </summary>
public static class DonorBrushTransfer
{
    /// <summary>
    /// Applies <paramref name="matches"/> to the base ADTs under <paramref name="baseRoot"/> and writes
    /// the bounded tile set to <paramref name="outputRoot"/>. Tiles with no accepted match are copied
    /// byte-for-byte. Returns the number of matches written, skipped (edge conflict or unknown tile)
    /// and the number of conflicting matches.
    /// </summary>
    public static (int Written, int Skipped, int Conflicts) Apply(
        string baseRoot,
        IReadOnlyList<WdlTileSummary> tiles,
        IReadOnlyList<BrushTransferMatch> matches,
        Func<CellCandidate, float[]> resolve,
        string outputRoot,
        Action<BrushTransferMatch>? onWritten = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseRoot);
        ArgumentNullException.ThrowIfNull(tiles);
        ArgumentNullException.ThrowIfNull(matches);
        ArgumentNullException.ThrowIfNull(resolve);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputRoot);
        if (tiles.Count == 0) throw new ArgumentException("At least one tile is required.", nameof(tiles));

        var tileKeys = new HashSet<(int X, int Y)>(tiles.Select(t => (t.TileX, t.TileY)));
        if (tileKeys.Count != tiles.Count)
            throw new InvalidDataException("Duplicate target tiles.");
        var edits = tiles.ToDictionary(t => (t.TileX, t.TileY), _ => new Dictionary<int, float>());

        // Deterministic order: target chunk, then donor identity.
        var ordered = matches
            .OrderBy(m => m.TargetX).ThenBy(m => m.TargetY)
            .ThenBy(m => m.Candidate.Map, StringComparer.Ordinal)
            .ThenBy(m => m.Candidate.X).ThenBy(m => m.Candidate.Y)
            .ThenBy(m => m.Candidate.Transform)
            .ToArray();

        var meshes = new float[ordered.Length][];
        for (int i = 0; i < ordered.Length; i++)
            meshes[i] = resolve(ordered[i].Candidate);

        // Edge-conflict detection over global half-step coordinates (same rule as WdlCellTransfer).
        var edges = new Dictionary<(int, int), (float Height, int Owner)>();
        var conflicts = new HashSet<int>();
        for (int i = 0; i < ordered.Length; i++)
        {
            var mesh = meshes[i];
            for (int v = 0; v < WdlCellTransfer.Local.Length; v++)
            {
                var (u, w) = WdlCellTransfer.Local[v];
                if (u != 0 && u != 16 && w != 0 && w != 16) continue;
                var key = (ordered[i].TargetX * 16 + u, ordered[i].TargetY * 16 + w);
                if (edges.TryGetValue(key, out var previous) && Math.Abs(previous.Height - mesh[v]) > 0.0001f)
                {
                    conflicts.Add(previous.Owner);
                    conflicts.Add(i);
                }
                else edges.TryAdd(key, (mesh[v], i));
            }
        }

        var applied = new List<(BrushTransferMatch Match, float[] Mesh)>();
        // Written chunk indices per tile (row-major cy*16+cx). The feather step needs to know which
        // chunks are authoritative so it never moves their own vertices.
        var writtenChunksByTile = new Dictionary<(int X, int Y), HashSet<int>>();
        int skipped = 0;
        for (int i = 0; i < ordered.Length; i++)
        {
            if (conflicts.Contains(i)) { skipped++; continue; }
            var m = ordered[i];
            if (!edits.TryGetValue((m.TargetX / 16, m.TargetY / 16), out var grid)) { skipped++; continue; }
            for (int v = 0; v < WdlCellTransfer.Local.Length; v++)
            {
                var (u, w) = WdlCellTransfer.Local[v];
                foreach (var (tx, lx) in WdlCellTransfer.Owners(m.TargetX * 16 + u))
                foreach (var (ty, ly) in WdlCellTransfer.Owners(m.TargetY * 16 + w))
                    if (edits.TryGetValue((tx, ty), out var target))
                        target[ly * 257 + lx] = meshes[i][v];
            }
            var tileKey = (m.TargetX / 16, m.TargetY / 16);
            if (!writtenChunksByTile.TryGetValue(tileKey, out var writtenSet))
                writtenChunksByTile[tileKey] = writtenSet = new HashSet<int>();
            writtenSet.Add(((m.TargetY % 16) * 16) + (m.TargetX % 16));
            applied.Add((m, meshes[i]));
            onWritten?.Invoke(m);
        }

        var appliedByTile = applied.ToLookup(a => (a.Match.TargetX / 16, a.Match.TargetY / 16));

        Directory.CreateDirectory(outputRoot);
        var overview = new List<WdlHeightTile>(tiles.Count);
        int modified = 0, verified = 0;
        foreach (var tile in tiles.OrderBy(t => t.TileY).ThenBy(t => t.TileX))
        {
            var key = (tile.TileX, tile.TileY);
            string file = $"development_{tile.TileX}_{tile.TileY}.adt";
            string frame = Path.Combine(baseRoot, file);
            string output = Path.Combine(outputRoot, file);
            if (edits[key].Count == 0)
            {
                if (!string.Equals(Path.GetFullPath(frame), Path.GetFullPath(output), StringComparison.OrdinalIgnoreCase))
                    File.Copy(frame, output, overwrite: true);
                overview.Add(new(tile.TileX, tile.TileY, tile.OuterHeights, tile.InnerHeights));
                continue;
            }

            // Start from the base ADT's own 257 lattice so non-target chunks round-trip unchanged.
            float[,] lattice = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(frame);
            var field = new float[257 * 257];
            var baseField = new float[257 * 257];
            for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
            {
                field[y * 257 + x] = lattice[y, x];
                baseField[y * 257 + x] = lattice[y, x];
            }

            bool changed = false;
            foreach (var (i, z) in edits[key])
            {
                changed |= Math.Abs(field[i] - z) > 0.0001f;
                field[i] = z;
            }
            if (changed) modified++;
            WdlCellTransfer.FillMixedParity(field, edits[key].Keys);
            // The shared 257 lattice means a written chunk's perimeter is also its neighbours'
            // perimeter. Without this step the neighbours keep the donor edge but their base
            // interior, which is the "chunk spike" defect. Feather the one-chunk ring so the
            // donor perimeter meets the base terrain smoothly; written chunks stay fixed and the
            // ring's far edge stays at the base height, so nothing two chunks away moves.
            if (writtenChunksByTile.TryGetValue(key, out var writtenChunks))
                FeatherNeighbourRing(field, baseField, writtenChunks);
            for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                lattice[y, x] = field[y * 257 + x];

            var warnings = new List<string>();
            MuseumPm4MapMerger.PatchTileTerrainFromHeight257(frame, lattice, output, warnings);
            if (warnings.Count > 0)
                throw new InvalidDataException($"{file}: {string.Join("; ", warnings)}");

            var decoded = LkAdtReader.Read(File.ReadAllBytes(output), null, null, tile.TileX, tile.TileY);
            foreach (var a in appliedByTile[key])
            {
                WdlCellTransfer.VerifyMeshReadBack(decoded, a.Match.TargetX, a.Match.TargetY, a.Mesh, file);
                verified++;
            }
            short[] Grid(int side, int offset) => Enumerable.Range(0, side * side).Select(i =>
                checked((short)Math.Round(field[(i / side * 16 + offset) * 257 + i % side * 16 + offset]))).ToArray();
            overview.Add(new(tile.TileX, tile.TileY, Grid(17, 0), Grid(16, 8)));
        }

        LkWdtWriter.Write(Path.Combine(outputRoot, "development.wdt"), tileKeys);
        WdlWriter.Write(Path.Combine(outputRoot, "development.wdl"), overview);
        return (applied.Count, skipped, conflicts.Count);
    }

    /// <summary>
    /// Feathers the one-chunk ring of non-written neighbours around the written chunks so the donor
    /// perimeter meets the base terrain without a cliff. Written chunks keep their own vertices; each
    /// ring chunk's interior is a Coons patch of its four edge deltas, so the shared edge keeps the
    /// donor height, the far edge stays at the base height, and the interior transitions smoothly.
    /// Because the far edge is unchanged, chunks two or more chunks away are never touched.
    /// </summary>
    /// <param name="field">The tile's 257x257 lattice after the written chunks were applied.</param>
    /// <param name="baseField">The same lattice before any edit, used as the feather datum.</param>
    /// <param name="writtenChunks">Row-major chunk indices (<c>cy*16+cx</c>) that are authoritative.</param>
    internal static void FeatherNeighbourRing(
        float[] field, float[] baseField, IReadOnlySet<int> writtenChunks)
    {
        ArgumentNullException.ThrowIfNull(field);
        ArgumentNullException.ThrowIfNull(baseField);
        ArgumentNullException.ThrowIfNull(writtenChunks);
        if (writtenChunks.Count == 0) return;

        var delta = new float[field.Length];
        for (int i = 0; i < delta.Length; i++) delta[i] = field[i] - baseField[i];

        var affected = new HashSet<int>();
        foreach (int chunk in writtenChunks)
        {
            int cx = chunk % 16, cy = chunk / 16;
            for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
            {
                int nx = cx + dx, ny = cy + dy;
                if ((uint)nx < 16u && (uint)ny < 16u) affected.Add((ny * 16) + nx);
            }
        }

        foreach (int chunk in affected)
        {
            if (writtenChunks.Contains(chunk)) continue;
            int cx = chunk % 16, cy = chunk / 16;
            int x0 = cx * 16, y0 = cy * 16;
            for (int ly = 1; ly <= 15; ly++)
            for (int lx = 1; lx <= 15; lx++)
            {
                float u = lx / 16f, v = ly / 16f;
                float dW = delta[((y0 + ly) * 257) + x0];
                float dE = delta[((y0 + ly) * 257) + x0 + 16];
                float dN = delta[(y0 * 257) + x0 + lx];
                float dS = delta[((y0 + 16) * 257) + x0 + lx];
                float p00 = delta[(y0 * 257) + x0];
                float p10 = delta[(y0 * 257) + x0 + 16];
                float p01 = delta[((y0 + 16) * 257) + x0];
                float p11 = delta[((y0 + 16) * 257) + x0 + 16];
                float coons = ((1f - v) * dN) + (v * dS) + ((1f - u) * dW) + (u * dE)
                    - (((1f - u) * (1f - v) * p00) + (u * (1f - v) * p10)
                       + ((1f - u) * v * p01) + (u * v * p11));
                int index = ((y0 + ly) * 257) + x0 + lx;
                field[index] = baseField[index] + coons;
            }
        }
    }
}
