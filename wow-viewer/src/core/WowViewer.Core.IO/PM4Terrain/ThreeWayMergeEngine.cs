using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>Inputs for the review-file generation phase. No ADT is written by <c>Propose</c>.</summary>
public sealed record ThreeWayProposeOptions(
    string BaseDirectory,
    string Pm4Directory,
    string CellLedgerPath,
    string DonorAdtDirectory,
    string OutputDirectory,
    string Map,
    string DonorClientBuild,
    string DonorMap,
    string DonorArchive,
    string DonorWdlVirtualPath,
    IReadOnlyList<string>? TileFilter = null);

/// <summary>Inputs for the operator-gated write phase.</summary>
public sealed record ThreeWayApplyOptions(
    string ProposalsDirectory,
    string BaseDirectory,
    string OutputDirectory,
    string Map,
    string? DonorAdtDirectory = null,
    string? Pm4Directory = null);

public sealed record ThreeWayProposeResult(
    int ReviewFilesWritten,
    int AdtFilesWritten,
    IReadOnlyList<string> Tiles,
    IReadOnlyList<string> Warnings);

public sealed record ThreeWayApplyResult(
    int AdtFilesWritten,
    int AcceptedTerrainProposals,
    int DeferredPm4Proposals,
    int SkippedProposals,
    IReadOnlyList<string> Tiles,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Epic 311 E-05 two-phase merge engine.
///
/// <para><c>Propose</c> reads a regenerated cell ledger (never its <c>donorWdl</c> metadata field),
/// an explicit donor ADT directory and an explicit PM4 directory, and writes one review JSON per
/// base tile. It writes ZERO ADTs.</para>
///
/// <para><c>Apply</c> reads operator decisions and writes only <c>decision: accept</c> terrain
/// proposals through <see cref="MuseumPm4MapMerger.PatchTileTerrainFromHeight257"/>, the existing
/// byte-level MCVT/MCNR writer. Every other byte of the base ADT is preserved. PM4 proposals never
/// carry raw height (MPRR has no ground Z); accepted PM4 MH2O proposals use the existing
/// <see cref="MuseumPm4MapMerger.FillMissingMh2oFromPm4"/> byte-level helper.</para>
/// </summary>
public static class ThreeWayMergeEngine
{
    private sealed record LedgerRow(string Tile, double? CellSsd, double? WdlDeltaYd, string Transform);

    public static ThreeWayProposeResult Propose(ThreeWayProposeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var warnings = new List<string>();

        if (!Directory.Exists(options.BaseDirectory)) throw new DirectoryNotFoundException($"base: {options.BaseDirectory}");
        if (!Directory.Exists(options.Pm4Directory)) throw new DirectoryNotFoundException($"pm4-src: {options.Pm4Directory}");
        if (!Directory.Exists(options.DonorAdtDirectory)) throw new DirectoryNotFoundException($"donor-adt: {options.DonorAdtDirectory}");
        if (!File.Exists(options.CellLedgerPath)) throw new FileNotFoundException("cell-ledger", options.CellLedgerPath);

        Directory.CreateDirectory(options.OutputDirectory);
        Dictionary<string, LedgerRow> ledger = ReadLedger(options.CellLedgerPath, warnings);

        IEnumerable<string> tiles = options.TileFilter is { Count: > 0 }
            ? options.TileFilter.Where(static t => !string.IsNullOrWhiteSpace(t)).Distinct(StringComparer.Ordinal).OrderBy(static t => t, StringComparer.Ordinal)
            : ledger.Keys.OrderBy(static t => t, StringComparer.Ordinal);

        var written = new List<string>();
        foreach (string tile in tiles)
        {
            if (!IsTileId(tile))
            {
                warnings.Add($"{tile}: invalid tile id, skipped");
                continue;
            }

            string baseAdt = Path.Combine(options.BaseDirectory, $"{options.Map}_{tile}.adt");
            if (!File.Exists(baseAdt))
            {
                warnings.Add($"{tile}: base ADT missing, skipped");
                continue;
            }

            if (!ledger.TryGetValue(tile, out LedgerRow? row))
            {
                warnings.Add($"{tile}: no cell-ledger row, skipped");
                continue;
            }

            string? donorAdt = FindDonorAdt(options.DonorAdtDirectory, tile);
            if (donorAdt is null)
                warnings.Add($"{tile}: donor ADT missing, terrain proposals omitted");

            string pm4Path = Path.Combine(options.Pm4Directory, $"{options.Map}_{tile}.pm4");
            bool hasPm4 = File.Exists(pm4Path);

            var proposals = new List<ThreeWayProposalItem>();
            if (donorAdt is not null)
            {
                string suffix = DonorIdSuffix(options.DonorMap, options.DonorClientBuild);
                var evidence = new ThreeWayProposalEvidence(
                    row.CellSsd, row.WdlDeltaYd, NormalizeTransform(row.Transform), null);
                proposals.Add(new ThreeWayProposalItem(
                    $"donor-mcv-{tile}-{suffix}", "MCVT", "donor", "replace", evidence, ThreeWayProposalFile.DecisionPending));
                proposals.Add(new ThreeWayProposalItem(
                    $"donor-mcnr-{tile}-{suffix}", "MCNR", "donor", "replace", evidence, ThreeWayProposalFile.DecisionPending));
            }

            if (hasPm4)
            {
                byte[] baseBytes = File.ReadAllBytes(baseAdt);
                bool hasMh2o = HasChunk(baseBytes, "MH2O");
                bool hasMcNK = HasChunk(baseBytes, "MCNK");
                var pm4Evidence = new ThreeWayProposalEvidence(null, null, "none", null);
                if (!hasMh2o)
                    proposals.Add(new ThreeWayProposalItem(
                        $"pm4-mh2o-{tile}", "MH2O", "pm4", "fill", pm4Evidence, ThreeWayProposalFile.DecisionPending));
                if (!hasMcNK)
                    proposals.Add(new ThreeWayProposalItem(
                        $"pm4-ghost-geometry-{tile}", "ghost-geometry", "pm4", "add", pm4Evidence, ThreeWayProposalFile.DecisionPending));
            }

            if (proposals.Count == 0)
            {
                warnings.Add($"{tile}: no proposals, no review file written");
                continue;
            }

            var file = new ThreeWayProposalFile(
                ThreeWayProposalFile.CurrentSchemaVersion,
                options.Map,
                new ThreeWayProposalSources(
                    options.BaseDirectory,
                    options.Pm4Directory,
                    new ThreeWayDonorSource(
                        options.DonorClientBuild,
                        options.DonorMap,
                        options.DonorArchive,
                        options.DonorWdlVirtualPath)),
                tile,
                proposals);

            IReadOnlyList<string> errors = ThreeWayProposalFile.Validate(file);
            if (errors.Count > 0)
            {
                warnings.Add($"{tile}: generated review failed validation: {string.Join("; ", errors)}");
                continue;
            }

            string outPath = Path.Combine(options.OutputDirectory, $"{tile}.json");
            File.WriteAllText(outPath, ThreeWayProposalFile.ToJson(file), new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
            written.Add(tile);
        }

        int adtCount = Directory.EnumerateFiles(options.OutputDirectory, "*.adt", SearchOption.AllDirectories).Count();
        return new ThreeWayProposeResult(written.Count, adtCount, written, warnings);
    }

    public static ThreeWayApplyResult Apply(ThreeWayApplyOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var warnings = new List<string>();

        if (!Directory.Exists(options.ProposalsDirectory)) throw new DirectoryNotFoundException($"proposals: {options.ProposalsDirectory}");
        if (!Directory.Exists(options.BaseDirectory)) throw new DirectoryNotFoundException($"base: {options.BaseDirectory}");

        Directory.CreateDirectory(options.OutputDirectory);
        int adtsWritten = 0, terrainApplied = 0, pm4Deferred = 0, skipped = 0;
        var tiles = new List<string>();

        foreach (string path in Directory.EnumerateFiles(options.ProposalsDirectory, "*.json", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => p, StringComparer.Ordinal))
        {
            ThreeWayProposalFile? file;
            try
            {
                file = ThreeWayProposalFile.FromJson(File.ReadAllText(path));
            }
            catch (JsonException ex)
            {
                warnings.Add($"{Path.GetFileName(path)}: unparseable JSON ({ex.Message}), skipped");
                skipped++;
                continue;
            }

            IReadOnlyList<string> errors = ThreeWayProposalFile.Validate(file);
            if (errors.Count > 0)
            {
                warnings.Add($"{Path.GetFileName(path)}: schema violation ({string.Join("; ", errors)}), skipped");
                skipped++;
                continue;
            }

            var accepted = file!.Proposals
                .Where(static p => string.Equals(p.Decision, ThreeWayProposalFile.DecisionAccept, StringComparison.Ordinal))
                .ToList();
            if (accepted.Count == 0)
            {
                skipped++;
                continue;
            }

            string tile = file.Tile;
            string baseAdt = Path.Combine(options.BaseDirectory, $"{options.Map}_{tile}.adt");
            if (!File.Exists(baseAdt))
            {
                warnings.Add($"{tile}: base ADT missing, skipped");
                skipped++;
                continue;
            }

            var terrain = accepted.Where(static p => p.Source == "donor" && p.Field is "MCVT" or "MCNR").ToList();
            var pm4 = accepted.Where(static p => p.Source == "pm4").ToList();
            string outAdt = Path.Combine(options.OutputDirectory, $"{options.Map}_{tile}.adt");

            if (terrain.Count > 0)
            {
                string? donorAdt = options.DonorAdtDirectory is null
                    ? null
                    : FindDonorAdt(options.DonorAdtDirectory, tile);
                if (donorAdt is null)
                {
                    warnings.Add($"{tile}: accepted terrain proposal but no donor ADT (--donor-adt), skipped");
                    skipped++;
                }
                else
                {
                    float[,] donorHeight = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(donorAdt);
                    string stage = terrain.Count > 0 && pm4.Count > 0
                        ? Path.Combine(options.OutputDirectory, $".{tile}.terrain-stage.bin")
                        : outAdt;
                    MuseumPm4MapMerger.PatchTileTerrainFromHeight257(baseAdt, donorHeight, stage, warnings);
                    terrainApplied += terrain.Count;
                    if (!string.Equals(stage, outAdt, StringComparison.Ordinal))
                        File.Move(stage, outAdt, overwrite: true);
                    adtsWritten++;
                    tiles.Add(tile);
                }
            }

            if (pm4.Count > 0)
            {
                foreach (ThreeWayProposalItem item in pm4)
                {
                    if (item.Field == "MH2O" && item.Action == "fill" && options.Pm4Directory is not null)
                    {
                        string pm4Path = Path.Combine(options.Pm4Directory, $"{options.Map}_{tile}.pm4");
                        if (!File.Exists(pm4Path))
                        {
                            warnings.Add($"{tile}: accepted MH2O fill but PM4 file missing, skipped");
                            skipped++;
                            continue;
                        }
                        string source = File.Exists(outAdt) ? outAdt : baseAdt;
                        bool filled = MuseumPm4MapMerger.FillMissingMh2oFromPm4(source, pm4Path, outAdt, warnings);
                        if (filled && !tiles.Contains(tile, StringComparer.Ordinal))
                        {
                            tiles.Add(tile);
                            adtsWritten++;
                        }
                        continue;
                    }

                    warnings.Add($"{tile}: accepted PM4 field '{item.Field}' has no byte-level writer in Slice B, deferred");
                    pm4Deferred++;
                }
            }
        }

        return new ThreeWayApplyResult(adtsWritten, terrainApplied, pm4Deferred, skipped, tiles, warnings);
    }

    /// <summary>SHA-256 of a file, lowercase hex. Used by receipts and determinism checks.</summary>
    public static string Sha256(string path)
        => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();

    private static Dictionary<string, LedgerRow> ReadLedger(string path, List<string> warnings)
    {
        var result = new Dictionary<string, LedgerRow>(StringComparer.Ordinal);
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        if (!doc.RootElement.TryGetProperty("tiles", out JsonElement rows) || rows.ValueKind != JsonValueKind.Array)
        {
            warnings.Add($"{Path.GetFileName(path)}: no 'tiles' array");
            return result;
        }

        foreach (JsonElement row in rows.EnumerateArray())
        {
            if (row.ValueKind != JsonValueKind.Object) continue;
            if (!row.TryGetProperty("developmentTile", out JsonElement tileEl) || tileEl.ValueKind != JsonValueKind.String) continue;
            string tile = tileEl.GetString() ?? string.Empty;
            if (!IsTileId(tile)) continue;

            double? ssd = ReadDouble(row, "ssd") ?? ReadDouble(row, "cellSsd");
            double? delta = ReadDouble(row, "wdlDeltaYd") ?? ReadDouble(row, "meanAbsZd");
            string transform = row.TryGetProperty("transform", out JsonElement t) && t.ValueKind == JsonValueKind.String
                ? t.GetString() ?? "none"
                : "none";
            result[tile] = new LedgerRow(tile, ssd, delta, transform);
        }

        return result;
    }

    private static double? ReadDouble(JsonElement obj, string name)
        => obj.TryGetProperty(name, out JsonElement el) && el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out double value)
            ? value
            : null;

    private static string NormalizeTransform(string? transform)
        => string.IsNullOrWhiteSpace(transform) ? "none" : transform;

    private static bool IsTileId(string tile)
    {
        if (string.IsNullOrWhiteSpace(tile)) return false;
        int underscore = tile.IndexOf('_');
        return underscore > 0
               && underscore < tile.Length - 1
               && tile.AsSpan(0, underscore).IndexOfAnyExceptInRange('0', '9') < 0
               && tile.AsSpan(underscore + 1).IndexOfAnyExceptInRange('0', '9') < 0;
    }

    private static string DonorIdSuffix(string donorMap, string clientBuild)
    {
        static string Clean(string value)
        {
            var sb = new StringBuilder(value.Length);
            foreach (char ch in value)
                if (char.IsAsciiLetterOrDigit(ch)) sb.Append(char.ToLowerInvariant(ch));
            return sb.ToString();
        }
        return $"{Clean(donorMap)}-{Clean(clientBuild)}";
    }

    private static string? FindDonorAdt(string directory, string tile)
    {
        string direct = Path.Combine(directory, $"{tile}.adt");
        if (File.Exists(direct)) return direct;

        string suffix = $"_{tile}.adt";
        return Directory.EnumerateFiles(directory, "*.adt", SearchOption.TopDirectoryOnly)
            .Where(p => p.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))
            .OrderBy(static p => p, StringComparer.Ordinal)
            .FirstOrDefault();
    }

    /// <summary>True when the ADT contains the chunk (on-disk tags may be reversed).</summary>
    private static bool HasChunk(byte[] adt, string tag)
    {
        string reversed = new string(tag.Reverse().ToArray());
        int pos = 0;
        while (pos + 8 <= adt.Length)
        {
            string found = Encoding.ASCII.GetString(adt, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(adt.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > adt.Length) break;
            if (found == tag || found == reversed) return true;
            pos += 8 + size;
        }
        return false;
    }
}
