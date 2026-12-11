using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Files;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// One chosen cell-ledger row. Field names mirror the real ledger's <c>tiles</c> array exactly
/// (<c>developmentTile, windowY, windowX, ssd, meanAbsZd, wdlDeltaYd, transform, exact, donorMap,
/// donorBuild</c>). The ledger carries no ADT payload; it is a candidate generator only.
/// </summary>
public sealed record DonorLedgerRow(
    string DevelopmentTile,
    int WindowY,
    int WindowX,
    double Ssd,
    double MeanAbsZd,
    double WdlDeltaYd,
    string Transform,
    bool Exact,
    string DonorMap,
    string DonorBuild);

/// <summary>
/// A resolved real donor ADT plus the final development-frame 257x257 lattice sampled from it.
/// Every provenance field names the actual byte source; no stand-in or synthetic donor is permitted.
/// </summary>
public sealed record DonorAdtSample(
    string Tile,
    string DonorMap,
    string DonorBuild,
    string VirtualPath,
    string ArchivePath,
    string Transform,
    int WindowX,
    int WindowY,
    float[,] Height257,
    string ClientRoot,
    string StagedAdtPath);

/// <summary>
/// Slice D2: resolves a chosen cell-ledger row to a real approved-client ADT (MPQ) or to the loose
/// original-development ADT (self-donor), stages the extracted bytes under a project-managed cache,
/// and samples the ledger window into a development-frame 257x257 absolute-Z lattice.
///
/// <para><b>No stand-in donors.</b> A missing anchor ADT throws; it never falls back to a byte copy,
/// a generated lattice, or any other client. Client roots are runtime arguments, never source defaults.</para>
///
/// <para><b>Transform direction (derived, not empirically proven).</b> The ledger transform was applied
/// to the <i>development</i> patch before matching, so <c>donor_window ~= T(development)</c>.
/// <see cref="DonorHeight257Sampler.SampleFromTileNeighborhood"/> computes
/// <c>result[target] = donor[S(target)]</c>; recovering development Z therefore needs <c>S = T^-1</c>.
/// For D4, rot90 and rot270 are mutual inverses and identity/rot180/mirrorH/mirrorV/transpose/
/// antiTranspose are self-inverse. The bounded proof uses identity rows only, so this direction is a
/// source-derived rule, not a measured result. <c>invertLedgerTransform</c> makes it testable.</para>
/// </summary>
public static class ApprovedClientAdtAdapter
{
    public const double DefaultToleranceYd = 133.0;
    public const string LooseOriginalDevelopmentArchive = "<loose-original-development>";

    private const string SelfDonorMap = "development";
    private const string SelfDonorBuild = "original-development";
    private const int WindowPitch = 16;
    private const int DensePitch = DonorHeight257Sampler.TilePitch; // 256

    // Anchor first; the remaining cells cover a 17-cell window that can straddle into the +1 tiles
    // and any D4 transform that can reach the -1 tiles. Missing non-anchor tiles are tolerated by
    // DonorHeight257Sampler.SampleFromTileNeighborhood (counted in MissingTileSampleCount).
    private static readonly (int Dx, int Dy)[] NeighborhoodOffsets =
    [
        (0, 0), (1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1), (1, -1), (-1, 1),
    ];

    /// <summary>Reads the <c>tiles</c> array of a cell ledger. No candidates are read.</summary>
    public static IReadOnlyList<DonorLedgerRow> ReadLedgerRows(string ledgerPath)
        => ReadLedgerArray(ledgerPath, "tiles");

    /// <summary>
    /// Reads the full <c>candidates</c> array (all donor rows per tile), used for fallback when the
    /// single best <c>tiles</c> row cannot be resolved because its anchor ADT is missing or empty.
    /// </summary>
    public static IReadOnlyList<DonorLedgerRow> ReadCandidateRows(string ledgerPath)
        => ReadLedgerArray(ledgerPath, "candidates");

    private static IReadOnlyList<DonorLedgerRow> ReadLedgerArray(string ledgerPath, string arrayName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(ledgerPath);
        if (!File.Exists(ledgerPath))
            throw new FileNotFoundException("cell ledger", ledgerPath);

        var rows = new List<DonorLedgerRow>();
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(ledgerPath));
        if (!doc.RootElement.TryGetProperty(arrayName, out JsonElement tiles)
            || tiles.ValueKind != JsonValueKind.Array)
            return rows;

        foreach (JsonElement el in tiles.EnumerateArray())
        {
            if (el.ValueKind != JsonValueKind.Object) continue;
            string? tile = ReadString(el, "developmentTile");
            if (string.IsNullOrWhiteSpace(tile)) continue;
            rows.Add(new DonorLedgerRow(
                tile,
                ReadInt(el, "windowY"),
                ReadInt(el, "windowX"),
                ReadDouble(el, "ssd"),
                ReadDouble(el, "meanAbsZd"),
                ReadDouble(el, "wdlDeltaYd"),
                ReadString(el, "transform") ?? "identity",
                ReadBool(el, "exact"),
                ReadString(el, "donorMap") ?? SelfDonorMap,
                ReadString(el, "donorBuild") ?? SelfDonorBuild));
        }
        return rows;
    }

    /// <summary>
    /// Chooses one row for a tile: <c>developmentTile == tile</c>, <c>wdlDeltaYd <= tolerance</c>,
    /// prefer <c>exact:true</c>, then lowest <c>ssd</c>. Returns null when no row passes the gate.
    /// </summary>
    public static DonorLedgerRow? SelectRow(
        string ledgerPath, string tile, double toleranceYd = DefaultToleranceYd)
        => SelectRowsForTile(ledgerPath, tile, toleranceYd).FirstOrDefault();

    /// <summary>
    /// All candidate rows for a tile that pass the tolerance gate, in preference order
    /// (exact first, then lowest SSD). The first row can be a self-donor whose anchor ADT is
    /// missing or zero-byte in the base corpus; consumers use the full list to fall back to the
    /// next real donor row instead of failing the tile.
    /// </summary>
    public static IReadOnlyList<DonorLedgerRow> SelectRowsForTile(
        string ledgerPath, string tile, double toleranceYd = DefaultToleranceYd)
    {
        IReadOnlyList<DonorLedgerRow> candidates = ReadCandidateRows(ledgerPath);
        IReadOnlyList<DonorLedgerRow> source = candidates.Count > 0 ? candidates : ReadLedgerRows(ledgerPath);
        return source
            .Where(r => string.Equals(r.DevelopmentTile, tile, StringComparison.Ordinal)
                        && r.WdlDeltaYd <= toleranceYd)
            .OrderByDescending(static r => r.Exact)
            .ThenBy(static r => r.Ssd)
            .ToList();
    }

    /// <summary>One best row per selected tile, ordered by tile id for deterministic output.</summary>
    public static IReadOnlyList<DonorLedgerRow> SelectRows(
        string ledgerPath,
        double toleranceYd = DefaultToleranceYd,
        IReadOnlyList<string>? tileFilter = null)
    {
        HashSet<string>? filter = tileFilter is { Count: > 0 }
            ? new HashSet<string>(tileFilter, StringComparer.Ordinal)
            : null;
        return ReadLedgerRows(ledgerPath)
            .Where(r => r.WdlDeltaYd <= toleranceYd
                        && (filter is null || filter.Contains(r.DevelopmentTile)))
            .GroupBy(static r => r.DevelopmentTile, StringComparer.Ordinal)
            .Select(static g => g.OrderByDescending(static r => r.Exact).ThenBy(static r => r.Ssd).First())
            .OrderBy(static r => r.DevelopmentTile, StringComparer.Ordinal)
            .ToList();
    }

    /// <summary>Convenience overload: select a row by tile, then resolve and sample it.</summary>
    public static DonorAdtSample ResolveAndSample(
        string ledgerPath,
        string tile,
        string clientRoot,
        string baseDirectory,
        double toleranceYd = DefaultToleranceYd,
        bool invertLedgerTransform = true,
        string? cacheDirectory = null)
    {
        DonorLedgerRow? row = SelectRow(ledgerPath, tile, toleranceYd)
            ?? throw new InvalidOperationException(
                $"No cell-ledger row for tile '{tile}' with wdlDeltaYd <= {toleranceYd:0.##} in '{ledgerPath}'.");
        return ResolveAndSample(row, clientRoot, baseDirectory, invertLedgerTransform, cacheDirectory);
    }

    /// <summary>
    /// Resolves a row to real donor ADT bytes, stages them, and returns the final development-frame
    /// lattice with full provenance. Suitable for
    /// <see cref="MuseumPm4MapMerger.PatchTileTerrainFromHeight257"/>.
    /// </summary>
    public static DonorAdtSample ResolveAndSample(
        DonorLedgerRow row,
        string clientRoot,
        string baseDirectory,
        bool invertLedgerTransform = true,
        string? cacheDirectory = null)
    {
        ArgumentNullException.ThrowIfNull(row);
        ArgumentException.ThrowIfNullOrWhiteSpace(clientRoot);
        ArgumentException.ThrowIfNullOrWhiteSpace(baseDirectory);

        bool selfDonor = string.Equals(row.DonorMap, SelfDonorMap, StringComparison.OrdinalIgnoreCase)
                         && string.Equals(row.DonorBuild, SelfDonorBuild, StringComparison.OrdinalIgnoreCase);

        // The ledger's windowX/windowY are ABSOLUTE positions in the donor WDL field, so the anchor
        // tile is the tile containing that window for EVERY row — including self-donor rows. Forcing
        // the development tile for self-donor rows sampled the wrong ADT whenever the window tile
        // differed from the development tile (709 of 1,095 self-donor rows).
        int anchorX = FloorDiv(row.WindowX, WindowPitch);
        int anchorY = FloorDiv(row.WindowY, WindowPitch);

        string cache = cacheDirectory ?? DefaultCacheDirectory();
        Directory.CreateDirectory(cache);

        var neighborhood = new Dictionary<(int TileX, int TileY), float[,]>();
        string anchorVirtualPath = string.Empty;
        string anchorArchivePath = string.Empty;
        string anchorStagedPath = string.Empty;

        if (selfDonor)
        {
            string looseDir = Path.Combine(baseDirectory, "World", "Maps", SelfDonorMap);
            foreach ((int dx, int dy) in NeighborhoodOffsets)
            {
                int tx = anchorX + dx, ty = anchorY + dy;
                string path = Path.Combine(looseDir, $"{SelfDonorMap}_{tx}_{ty}.adt");
                if (!File.Exists(path))
                {
                    if (dx == 0 && dy == 0)
                        throw new FileNotFoundException(
                            $"Self-donor ADT missing for tile {row.DevelopmentTile}: {path} (base root '{baseDirectory}'). "
                            + "No stand-in donors are permitted.", path);
                    continue;
                }

                string staged = StageLoose(path, cache, row.DonorBuild, row.DonorMap, tx, ty);
                neighborhood[(tx, ty)] = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(staged);
                if (dx == 0 && dy == 0)
                {
                    anchorStagedPath = staged;
                    anchorVirtualPath = BuildVirtualPath(SelfDonorMap, tx, ty);
                    anchorArchivePath = LooseOriginalDevelopmentArchive;
                }
            }
        }
        else
        {
            using var catalog = new MpqArchiveCatalog();
            catalog.LoadArchives([clientRoot]);
            foreach ((int dx, int dy) in NeighborhoodOffsets)
            {
                int tx = anchorX + dx, ty = anchorY + dy;
                string virtualPath = BuildVirtualPath(row.DonorMap, tx, ty);
                byte[]? bytes = catalog.ReadFile(virtualPath);
                if (bytes is null || bytes.Length == 0)
                {
                    if (dx == 0 && dy == 0)
                        throw new InvalidOperationException(
                            $"Donor ADT '{virtualPath}' was not found in approved client root '{clientRoot}'. "
                            + "No stand-in donors are permitted.");
                    continue;
                }

                string archivePath;
                if (!catalog.TryResolveFileSource(virtualPath, out archivePath)
                    || string.IsNullOrWhiteSpace(archivePath))
                {
                    if (dx == 0 && dy == 0)
                        throw new InvalidOperationException(
                            $"Donor ADT '{virtualPath}' was read but its source archive could not be resolved "
                            + $"in approved client root '{clientRoot}'.");
                    archivePath = "<unresolved-neighbor>";
                }

                string staged = StageBytes(bytes, cache, row.DonorBuild, row.DonorMap, tx, ty);
                neighborhood[(tx, ty)] = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(staged);
                if (dx == 0 && dy == 0)
                {
                    anchorStagedPath = staged;
                    anchorVirtualPath = virtualPath;
                    anchorArchivePath = archivePath;
                }
            }
        }

        float[,] finalLattice = SampleWindowFromNeighborhood(
            neighborhood, anchorX, anchorY, row.WindowX, row.WindowY, row.Transform, invertLedgerTransform);

        return new DonorAdtSample(
            row.DevelopmentTile,
            row.DonorMap,
            row.DonorBuild,
            anchorVirtualPath,
            anchorArchivePath,
            row.Transform,
            row.WindowX,
            row.WindowY,
            finalLattice,
            selfDonor ? baseDirectory : clientRoot,
            anchorStagedPath);
    }

    /// <summary>
    /// Samples a ledger window from a donor-tile neighborhood into a development-frame 257x257
    /// absolute-Z lattice. <paramref name="invertLedgerTransform"/> defaults to true because the
    /// ledger transform was applied to development before matching (see the class comment).
    /// </summary>
    public static float[,] SampleWindowFromNeighborhood(
        IReadOnlyDictionary<(int TileX, int TileY), float[,]> donorTiles,
        int anchorDonorTileX,
        int anchorDonorTileY,
        int windowX,
        int windowY,
        string transformName,
        bool invertLedgerTransform = true)
    {
        ArgumentNullException.ThrowIfNull(donorTiles);
        if (!DonorHeight257Sampler.TryParseTransform(transformName, out DonorDihedralTransform ledgerTransform))
            throw new ArgumentException($"Unknown ledger transform '{transformName}'.", nameof(transformName));

        // One WDL outer cell = 16 dense MCVT half-steps (DonorHeight257Sampler.cs:86-87).
        float offsetCellX = Mod(windowX, WindowPitch) * (DensePitch / (float)WindowPitch);
        float offsetCellY = Mod(windowY, WindowPitch) * (DensePitch / (float)WindowPitch);

        DonorDihedralTransform samplingTransform = invertLedgerTransform
            ? Inverse(ledgerTransform)
            : ledgerTransform;

        DonorSampledTile sampled = DonorHeight257Sampler.SampleFromTileNeighborhood(
            donorTiles,
            anchorDonorTileX,
            anchorDonorTileY,
            offsetCellX,
            offsetCellY,
            samplingTransform);

        return DonorHeight257Sampler.ChunksToHeight257(sampled.Chunks);
    }

    /// <summary>D4 inverse: rot90 <-> rot270; all other six elements are self-inverse.</summary>
    public static DonorDihedralTransform Inverse(DonorDihedralTransform transform) => transform switch
    {
        DonorDihedralTransform.Identity => DonorDihedralTransform.Identity,
        DonorDihedralTransform.Rot90 => DonorDihedralTransform.Rot270,
        DonorDihedralTransform.Rot180 => DonorDihedralTransform.Rot180,
        DonorDihedralTransform.Rot270 => DonorDihedralTransform.Rot90,
        DonorDihedralTransform.FlipX => DonorDihedralTransform.FlipX,
        DonorDihedralTransform.FlipY => DonorDihedralTransform.FlipY,
        DonorDihedralTransform.Transpose => DonorDihedralTransform.Transpose,
        DonorDihedralTransform.AntiTranspose => DonorDihedralTransform.AntiTranspose,
        _ => throw new ArgumentOutOfRangeException(nameof(transform), transform, null),
    };

    private static string BuildVirtualPath(string donorMap, int tx, int ty)
        => $"World\\Maps\\{donorMap}\\{donorMap}_{tx}_{ty}.adt";

    private static string StageBytes(byte[] bytes, string cache, string build, string map, int tx, int ty)
    {
        string path = Path.Combine(cache, CacheFileName(build, map, tx, ty));
        File.WriteAllBytes(path, bytes);
        return path;
    }

    private static string StageLoose(string source, string cache, string build, string map, int tx, int ty)
    {
        string path = Path.Combine(cache, CacheFileName(build, map, tx, ty));
        File.Copy(source, path, overwrite: true);
        return path;
    }

    private static string CacheFileName(string build, string map, int tx, int ty)
        => $"{Sanitize(build)}_{Sanitize(map)}_{tx}_{ty}.adt";

    private static string Sanitize(string value)
    {
        var sb = new StringBuilder(value.Length);
        foreach (char ch in value)
            sb.Append(char.IsAsciiLetterOrDigit(ch) ? ch : '-');
        return sb.Length == 0 ? "unknown" : sb.ToString();
    }

    private static string DefaultCacheDirectory()
    {
        string root = FindWowViewerRoot() ?? Directory.GetCurrentDirectory();
        return Path.Combine(root, "output", "tmp", "donor-adt-cache");
    }

    private static string? FindWowViewerRoot()
    {
        foreach (DirectoryInfo start in new[]
                 {
                     new DirectoryInfo(AppContext.BaseDirectory),
                     new DirectoryInfo(Directory.GetCurrentDirectory()),
                 })
        {
            for (DirectoryInfo? dir = start; dir is not null; dir = dir.Parent)
            {
                if (File.Exists(Path.Combine(dir.FullName, "WowViewer.slnx")))
                    return dir.FullName;
            }
        }
        return null;
    }

    private static int FloorDiv(int a, int b)
    {
        int q = a / b, r = a % b;
        return r != 0 && ((r < 0) ^ (b < 0)) ? q - 1 : q;
    }

    private static int Mod(int a, int b) => ((a % b) + b) % b;

    private static string? ReadString(JsonElement obj, string name)
        => obj.TryGetProperty(name, out JsonElement el) && el.ValueKind == JsonValueKind.String
            ? el.GetString()
            : null;

    private static int ReadInt(JsonElement obj, string name)
        => obj.TryGetProperty(name, out JsonElement el) && el.ValueKind == JsonValueKind.Number
           && el.TryGetInt32(out int value)
            ? value
            : 0;

    private static double ReadDouble(JsonElement obj, string name)
        => obj.TryGetProperty(name, out JsonElement el) && el.ValueKind == JsonValueKind.Number
           && el.TryGetDouble(out double value)
            ? value
            : 0d;

    private static bool ReadBool(JsonElement obj, string name)
        => obj.TryGetProperty(name, out JsonElement el)
           && el.ValueKind is JsonValueKind.True or JsonValueKind.False
            && el.GetBoolean();
}
