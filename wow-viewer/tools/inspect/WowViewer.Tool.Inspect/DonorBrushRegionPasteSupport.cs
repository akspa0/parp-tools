using System.Globalization;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// <c>inspect brush-region-paste</c>: uses the cell-level brush library as the precise location
/// mapping and pastes the <b>whole donor region</b> of each brush onto its target region, not just
/// the matched member chunks. The cell matches tell us where a donor region maps; the region paste
/// fills the gaps between members so the result is a contiguous donor swath, and
/// <see cref="DonorBrushTransfer"/> feathers the outer ring so the swath meets the base smoothly.
/// </summary>
internal static class DonorBrushRegionPasteSupport
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    private const string Usage =
        "inspect brush-region-paste --ledger <cell-matches-grouped.json> --brush-library <brush-library.json> " +
        "--base <development-adt-dir> --out <output-dir> --from-datastore <archive> --rev-id <rev> " +
        "[--tiles <tx_ty,...>] [--max-mae <yd>] [--provenance <csv>]";

    internal sealed record Options(
        string Ledger, string BrushLibrary, string Base, string Out,
        string Archive, string RevId, IReadOnlyList<(int X, int Y)>? Tiles,
        float? MaxMae, string? Provenance);

    internal sealed record BrushRegion(
        string BrushId, string Map, int S0X, int S0Y, int S1X, int S1Y,
        int T0X, int T0Y, int T1X, int T1Y,
        DonorDihedralTransform Transform, float ZScale, float ZOffset, int[] Members);

    public static int Run(string[] args)
    {
        if (!TryParseArgs(args, out Options? options, out string? error))
        {
            Console.Error.WriteLine(error);
            Console.Error.WriteLine(Usage);
            return 2;
        }

        try
        {
            var rows = DonorBrushApplySupport.LoadLedger(options!.Ledger);
            var brushes = LoadBrushLibrary(options.BrushLibrary);
            if (brushes.Count == 0)
                throw new InvalidDataException("brush library has no brushes");

            var tiles = DonorBrushApplySupport.LoadTiles(options.Base, rows);
            var tileSet = new HashSet<(int X, int Y)>(tiles.Select(t => (t.TileX, t.TileY)));
            if (options.Tiles is not null)
            {
                var wanted = new HashSet<(int X, int Y)>(options.Tiles);
                tileSet.IntersectWith(wanted);
                tiles = tiles.Where(t => wanted.Contains((t.TileX, t.TileY))).ToArray();
            }

            var resolver = new DonorBrushApplySupport.DatastoreMeshResolver(options.Archive, options.RevId);
            var matches = ExpandRegions(brushes, rows, tileSet, options.MaxMae, out int expanded, out int skipped);

            var writtenMatches = new List<BrushTransferMatch>(matches.Count);
            var (written, skippedCount, conflicts) = DonorBrushTransfer.Apply(
                options.Base, tiles, matches, resolver.Resolve, options.Out,
                m => writtenMatches.Add(m));

            if (!string.IsNullOrWhiteSpace(options.Provenance))
                WriteProvenance(options.Provenance!, writtenMatches);

            var writtenChunks = writtenMatches
                .GroupBy(m => (m.TargetX / 16, m.TargetY / 16))
                .ToDictionary(g => g.Key,
                    g => new HashSet<int>(g.Select(m => (m.TargetY % 16) * 16 + (m.TargetX % 16))));
            var validate = DonorBrushApplySupport.RunValidateGate(options.Out);
            var mcvt = DonorBrushApplySupport.RunMcvtGate(options.Out, options.Base, writtenChunks, null);
            var determinism = DonorBrushApplySupport.RunDeterminismGate(
                options.Out, options.Base, tiles, matches, resolver.Resolve);
            bool ok = validate.Ok && mcvt.Ok && determinism.Ok;

            Console.WriteLine($"brush-region-paste: brushes={brushes.Count} expanded={expanded} " +
                $"skipped={skipped} matches={matches.Count} written={written} " +
                $"skippedWrite={skippedCount} conflicts={conflicts}");
            Console.WriteLine($"  validate: files={validate.Files} passed={validate.Passed} " +
                $"failed={validate.Failed} ok={validate.Ok}");
            Console.WriteLine($"  mcvt: files={mcvt.Files} nonFinite={mcvt.NonFinite} " +
                $"newInnerZero={mcvt.NewInnerZero} spikeTiles={mcvt.SpikeTiles} ok={mcvt.Ok}");
            Console.WriteLine($"  determinism: files={determinism.Files} identical={determinism.Identical} " +
                $"ok={determinism.Ok}");
            return ok ? 0 : 1;
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"brush-region-paste: {e.Message}");
            Console.Error.WriteLine(e.StackTrace);
            return 2;
        }
    }

    /// <summary>
    /// Expands each brush's target region to every chunk in its bounding box. The donor chunk for a
    /// target chunk is the nearest matched member's donor offset, so the mapping follows the brush's
    /// transform without re-deriving the inverse D4 transform.
    /// </summary>
    internal static List<BrushTransferMatch> ExpandRegions(
        IReadOnlyList<BrushRegion> brushes,
        IReadOnlyList<DonorBrushApplySupport.LedgerRow> rows,
        IReadOnlySet<(int X, int Y)> tiles,
        float? maxMae,
        out int expanded,
        out int skipped)
    {
        var matches = new List<BrushTransferMatch>();
        expanded = 0;
        skipped = 0;
        foreach (BrushRegion brush in brushes)
        {
            // Member rows with a complete donor payload.
            var members = new List<(int Tx, int Ty, int Dx, int Dy)>();
            foreach (int index in brush.Members)
            {
                if (index < 0 || index >= rows.Count) continue;
                var row = rows[index];
                if (row.DonorMap is null || row.DonorTile is null ||
                    row.DonorChunkX is null || row.DonorChunkY is null) continue;
                if (!TryParseTile(row.Target, out int tx, out int ty)) continue;
                if (!TryParseTile(row.DonorTile, out int dtx, out int dty)) continue;
                members.Add((tx * 16 + row.ChunkX, ty * 16 + row.ChunkY,
                    dtx * 16 + row.DonorChunkX.Value, dty * 16 + row.DonorChunkY.Value));
            }
            if (members.Count == 0) { skipped++; continue; }

            for (int ty = brush.T0Y; ty <= brush.T1Y; ty++)
            for (int tx = brush.T0X; tx <= brush.T1X; tx++)
            {
                if (!tiles.Contains((tx / 16, ty / 16))) continue;
                // Nearest member by target chunk distance.
                int best = 0;
                int bestDistance = int.MaxValue;
                for (int i = 0; i < members.Count; i++)
                {
                    int distance = Math.Abs(members[i].Tx - tx) + Math.Abs(members[i].Ty - ty);
                    if (distance < bestDistance) { bestDistance = distance; best = i; }
                }
                var (mtx, mty, mdx, mdy) = members[best];
                int donorX = mdx + (tx - mtx);
                int donorY = mdy + (ty - mty);
                var candidate = new CellCandidate(brush.Map, donorX, donorY,
                    brush.Transform, 0f, brush.ZScale, brush.ZOffset);
                if (maxMae is not null && candidate.HeightMaeYd > maxMae.Value) { skipped++; continue; }
                matches.Add(new BrushTransferMatch(tx, ty, candidate));
                expanded++;
            }
        }
        return matches;
    }

    internal static List<BrushRegion> LoadBrushLibrary(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        if (!doc.RootElement.TryGetProperty("brushes", out var brushesNode) ||
            brushesNode.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException("brush library has no brushes array");

        var brushes = new List<BrushRegion>(brushesNode.GetArrayLength());
        foreach (var node in brushesNode.EnumerateArray())
        {
            var source = node.GetProperty("sourceRegion");
            var target = node.GetProperty("targetRegion");
            var members = node.GetProperty("members").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            brushes.Add(new BrushRegion(
                node.GetProperty("brushId").GetString()!,
                source.GetProperty("map").GetString()!,
                source.GetProperty("tile0x").GetInt32(), source.GetProperty("tile0y").GetInt32(),
                source.GetProperty("tile1x").GetInt32(), source.GetProperty("tile1y").GetInt32(),
                target.GetProperty("tile0x").GetInt32(), target.GetProperty("tile0y").GetInt32(),
                target.GetProperty("tile1x").GetInt32(), target.GetProperty("tile1y").GetInt32(),
                DonorHeight257Sampler.ParseTransform(node.GetProperty("transform").GetString()!),
                node.GetProperty("zScale").GetSingle(),
                node.GetProperty("zOffset").GetSingle(),
                members));
        }
        return brushes;
    }

    private static void WriteProvenance(string path, IReadOnlyList<BrushTransferMatch> written)
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine("targetTile,targetChunkX,targetChunkY,donorMap,donorTile,donorChunkX,donorChunkY,transform,zScale,zOffset");
        foreach (var match in written.OrderBy(m => m.TargetX).ThenBy(m => m.TargetY))
        {
            int targetTileX = match.TargetX / 16, targetChunkX = match.TargetX % 16;
            int targetTileY = match.TargetY / 16, targetChunkY = match.TargetY % 16;
            int donorTileX = match.Candidate.X / 16, donorChunkX = match.Candidate.X % 16;
            int donorTileY = match.Candidate.Y / 16, donorChunkY = match.Candidate.Y % 16;
            sb.Append(targetTileX).Append('_').Append(targetTileY).Append(',')
              .Append(targetChunkX).Append(',').Append(targetChunkY).Append(',')
              .Append(match.Candidate.Map).Append(',')
              .Append(donorTileX).Append('_').Append(donorTileY).Append(',')
              .Append(donorChunkX).Append(',').Append(donorChunkY).Append(',')
              .Append(match.Candidate.Transform).Append(',')
              .Append(match.Candidate.ZScale.ToString("0.######", CultureInfo.InvariantCulture)).Append(',')
              .Append(match.Candidate.ZOffset.ToString("0.######", CultureInfo.InvariantCulture))
              .AppendLine();
        }
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        File.WriteAllText(path, sb.ToString());
    }

    private static bool TryParseTile(string? tile, out int x, out int y)
    {
        x = 0; y = 0;
        if (string.IsNullOrWhiteSpace(tile)) return false;
        string[] parts = tile.Split('_');
        return parts.Length == 2 &&
            int.TryParse(parts[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out x) &&
            int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out y);
    }

    private static bool TryParseArgs(string[] args, out Options? options, out string? error)
    {
        options = null;
        error = null;
        string? ledger = null, library = null, baseRoot = null, outDir = null;
        string? archive = null, revId = null, tiles = null, maxMae = null, provenance = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--ledger": ledger = Next(args, ref i); break;
                case "--brush-library": library = Next(args, ref i); break;
                case "--base": baseRoot = Next(args, ref i); break;
                case "--out": outDir = Next(args, ref i); break;
                case "--from-datastore": archive = Next(args, ref i); break;
                case "--rev-id": revId = Next(args, ref i); break;
                case "--tiles": tiles = Next(args, ref i); break;
                case "--max-mae": maxMae = Next(args, ref i); break;
                case "--provenance": provenance = Next(args, ref i); break;
                default: error = $"Unknown option '{args[i]}'"; return false;
            }
        }
        if (string.IsNullOrWhiteSpace(ledger) || string.IsNullOrWhiteSpace(library) ||
            string.IsNullOrWhiteSpace(baseRoot) || string.IsNullOrWhiteSpace(outDir) ||
            string.IsNullOrWhiteSpace(archive) || string.IsNullOrWhiteSpace(revId))
        {
            error = "--ledger, --brush-library, --base, --out, --from-datastore and --rev-id are required";
            return false;
        }

        IReadOnlyList<(int X, int Y)>? tileList = null;
        if (!string.IsNullOrWhiteSpace(tiles))
        {
            var parsed = new List<(int, int)>();
            foreach (string token in tiles!.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                if (!TryParseTile(token, out int x, out int y)) { error = "--tiles entries must be x_y"; return false; }
                parsed.Add((x, y));
            }
            tileList = parsed;
        }

        float? max = null;
        if (!string.IsNullOrWhiteSpace(maxMae))
        {
            if (!float.TryParse(maxMae, NumberStyles.Float, CultureInfo.InvariantCulture, out float value) || value < 0)
            { error = "--max-mae must be a non-negative number"; return false; }
            max = value;
        }

        options = new Options(ledger!, library!, baseRoot!, outDir!, archive!, revId!, tileList, max, provenance);
        return true;
    }

    private static string? Next(string[] args, ref int i) => ++i < args.Length ? args[i] : null;
}
