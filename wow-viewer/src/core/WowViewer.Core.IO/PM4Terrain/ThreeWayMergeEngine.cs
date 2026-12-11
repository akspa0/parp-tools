using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Maps;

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
    IReadOnlyList<string>? TileFilter = null,
    double ToleranceYd = 133.0);

/// <summary>
/// Inputs for the Slice E MCCV propose phase: one review file per tile that has both a base ADT
/// and a minimap PNG. No ADT is written.
/// </summary>
public sealed record ThreeWayMccvProposeOptions(
    string BaseDirectory,
    string MinimapDirectory,
    string OutputDirectory,
    string Map,
    IReadOnlyList<string>? TileFilter = null);

/// <summary>
/// Inputs for the Epic 311 T023 unified propose phase: one review file per tile covering every
/// field resolved from the terrain and field harvest manifests. No ADT is written.
/// </summary>
public sealed record UnifiedProposeOptions(
    string TerrainManifestPath, string FieldManifestPath, string BaseDirectory,
    string OutputDirectory, string Map, IReadOnlyList<string>? TileFilter = null);

/// <summary>Inputs for the operator-gated write phase.</summary>
public sealed record ThreeWayApplyOptions(
    string ProposalsDirectory,
    string BaseDirectory,
    string OutputDirectory,
    string Map,
    string? DonorAdtDirectory = null,
    string? Pm4Directory = null,
    string? MinimapDirectory = null);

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
    IReadOnlyList<string> Warnings,
    int MccvBakesApplied = 0);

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
    /// <summary>
    /// One cell-ledger row. <see cref="GateDeltaYd"/> is the WDL gate metric (max |dZ| in yards
    /// between the base tile lattice and the matched donor window); <see cref="EvidenceDeltaYd"/>
    /// is what review-file evidence reports (falls back to the older RMS field for legacy rows).
    /// </summary>
    private sealed record LedgerRow(
        string Tile, double? CellSsd, double? GateDeltaYd, double? EvidenceDeltaYd, string Transform);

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

            // WDL gate as a candidate filter (Slice D1): rows above tolerance never enter
            // proposals. They stay visible in the ledger and the provenance atlas records them
            // as over-tolerance; the per-tile review file remains the real gate.
            if (row.GateDeltaYd is double gateDelta && gateDelta > options.ToleranceYd)
            {
                warnings.Add($"{tile}: wdlDeltaYd {gateDelta:0.##} yd > tolerance {options.ToleranceYd:0.##} yd, skipped (over-tolerance)");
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
                    row.CellSsd, row.EvidenceDeltaYd, NormalizeTransform(row.Transform), null);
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

    /// <summary>
    /// Epic 311 Slice E: MCCV propose phase. Writes one review file per tile that has both a base
    /// ADT and a minimap PNG, each carrying a single <c>field: "MCCV", source: "minimap",
    /// action: "replace"</c> proposal. Writes ZERO ADTs.
    /// </summary>
    public static ThreeWayProposeResult ProposeMccv(ThreeWayMccvProposeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var warnings = new List<string>();

        if (!Directory.Exists(options.BaseDirectory)) throw new DirectoryNotFoundException($"base: {options.BaseDirectory}");
        if (!Directory.Exists(options.MinimapDirectory)) throw new DirectoryNotFoundException($"minimap: {options.MinimapDirectory}");

        Directory.CreateDirectory(options.OutputDirectory);

        IEnumerable<string> tiles = options.TileFilter is { Count: > 0 }
            ? options.TileFilter.Where(static t => !string.IsNullOrWhiteSpace(t)).Distinct(StringComparer.Ordinal).OrderBy(static t => t, StringComparer.Ordinal)
            : EnumerateMinimapTiles(options.MinimapDirectory, options.Map);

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

            string png = Path.Combine(options.MinimapDirectory, $"{options.Map}_{tile}.png");
            if (!File.Exists(png))
            {
                warnings.Add($"{tile}: minimap PNG missing, skipped");
                continue;
            }

            var file = new ThreeWayProposalFile(
                ThreeWayProposalFile.CurrentSchemaVersion,
                options.Map,
                new ThreeWayProposalSources(options.BaseDirectory, null, null, options.MinimapDirectory),
                tile,
                [
                    new ThreeWayProposalItem(
                        $"minimap-mccv-{tile}", "MCCV", "minimap", "replace",
                        new ThreeWayProposalEvidence(null, null, "none", null),
                        ThreeWayProposalFile.DecisionPending)
                ]);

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

    private static IEnumerable<string> EnumerateMinimapTiles(string minimapDirectory, string map)
    {
        foreach (string path in Directory.EnumerateFiles(minimapDirectory, $"{map}_*_*.png", SearchOption.TopDirectoryOnly))
        {
            string stem = Path.GetFileNameWithoutExtension(path);
            string[] parts = stem.Split('_');
            if (parts.Length != 3) continue;
            if (!int.TryParse(parts[1], out int x) || !int.TryParse(parts[2], out int y)) continue;
            yield return $"{x}_{y}";
        }
    }

    public static ThreeWayApplyResult Apply(ThreeWayApplyOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var warnings = new List<string>();

        if (!Directory.Exists(options.ProposalsDirectory)) throw new DirectoryNotFoundException($"proposals: {options.ProposalsDirectory}");
        if (!Directory.Exists(options.BaseDirectory)) throw new DirectoryNotFoundException($"base: {options.BaseDirectory}");

        Directory.CreateDirectory(options.OutputDirectory);
        int adtsWritten = 0, terrainApplied = 0, pm4Deferred = 0, skipped = 0, mccvBakes = 0;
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

            var mccv = accepted.Where(static p => p.Source == "minimap" && p.Field == "MCCV" && p.Action == "replace").ToList();
            if (mccv.Count > 0)
            {
                string? minimapDir = options.MinimapDirectory ?? file.Sources.Minimap;
                if (string.IsNullOrWhiteSpace(minimapDir))
                {
                    warnings.Add($"{tile}: accepted MCCV proposal but no minimap directory (--minimap or sources.minimap), skipped");
                    skipped++;
                }
                else
                {
                    string png = Path.Combine(minimapDir, $"{options.Map}_{tile}.png");
                    if (!File.Exists(png))
                    {
                        warnings.Add($"{tile}: minimap PNG missing ({png}), skipped");
                        skipped++;
                    }
                    else
                    {
                        // Bake last so MCCV lands on the final terrain/liquid state of the tile.
                        string source = File.Exists(outAdt) ? outAdt : baseAdt;
                        // Operator directive 2026-12-11: output MCCV must be full brightness
                        // (the viewer renders MCCV without a 2x multiply; Halved baked dark).
                        MccvBakeTileResult bake = MccvMinimapBaker.BakeTileFile(
                            source, png, outAdt, MccvBrightnessMode.Full, warnings);
                        if (bake.Baked)
                        {
                            mccvBakes++;
                            if (!tiles.Contains(tile, StringComparer.Ordinal))
                            {
                                tiles.Add(tile);
                                adtsWritten++;
                            }
                        }
                        else
                        {
                            skipped++;
                        }
                    }
                }
            }
        }

        return new ThreeWayApplyResult(adtsWritten, terrainApplied, pm4Deferred, skipped, tiles, warnings, mccvBakes);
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
            double? gateDelta = ReadDouble(row, "wdlDeltaYd");
            double? evidenceDelta = gateDelta ?? ReadDouble(row, "meanAbsZd");
            string transform = row.TryGetProperty("transform", out JsonElement t) && t.ValueKind == JsonValueKind.String
                ? t.GetString() ?? "none"
                : "none";
            result[tile] = new LedgerRow(tile, ssd, gateDelta, evidenceDelta, transform);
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

    /// <summary>
    /// Epic 311 T023: manifest-driven unified propose. Resolves one winner per field per tile via
    /// <see cref="UnifiedMergeService.ResolveFromManifests"/> and emits ONE
    /// <see cref="ThreeWayProposalFile"/> per tile covering ALL resolved fields (one item per
    /// winner). Every item is <c>decision: pending</c>. Writes ZERO ADTs; the returned
    /// <see cref="ThreeWayProposeResult.AdtFilesWritten"/> is a real on-disk <c>*.adt</c> count.
    /// </summary>
    public static ThreeWayProposeResult ProposeUnified(UnifiedProposeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.TerrainManifestPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(options.FieldManifestPath);
        if (!File.Exists(options.TerrainManifestPath)) throw new FileNotFoundException("terrain-manifest", options.TerrainManifestPath);
        if (!File.Exists(options.FieldManifestPath)) throw new FileNotFoundException("field-manifest", options.FieldManifestPath);

        var warnings = new List<string>();
        IReadOnlyList<UnifiedFieldWinner> winners = UnifiedMergeService.ResolveFromManifests(
            options.TerrainManifestPath, options.FieldManifestPath, options.TileFilter);

        Directory.CreateDirectory(options.OutputDirectory);

        // The review schema requires non-empty provenance for whichever sources the items use.
        // The manifests are the only provenance available at propose time, so they are recorded
        // verbatim; no ADT, PM4 or minimap payload is read or written here.
        string baseSource = string.IsNullOrWhiteSpace(options.BaseDirectory) ? "." : options.BaseDirectory;
        var sources = new ThreeWayProposalSources(
            baseSource,
            options.TerrainManifestPath,
            new ThreeWayDonorSource(
                "unified-manifest", options.Map, options.TerrainManifestPath, options.FieldManifestPath),
            options.FieldManifestPath);

        var byTile = new Dictionary<string, List<UnifiedFieldWinner>>(StringComparer.Ordinal);
        foreach (UnifiedFieldWinner winner in winners)
        {
            if (winner is null) continue;
            if (!byTile.TryGetValue(winner.Tile, out List<UnifiedFieldWinner>? list))
                byTile[winner.Tile] = list = [];
            list.Add(winner);
        }

        var written = new List<string>();
        foreach (string tile in byTile.Keys.OrderBy(static t => t, StringComparer.Ordinal))
        {
            if (!IsTileId(tile))
            {
                warnings.Add($"{tile}: invalid tile id, skipped");
                continue;
            }

            var items = new List<ThreeWayProposalItem>();
            foreach (UnifiedFieldWinner winner in byTile[tile])
            {
                string source = MapUnifiedSource(winner.Source);
                string action = MapUnifiedAction(winner.Decision);
                string id = SanitizeProposalId($"{winner.Field}-{tile}");

                if (!ThreeWayProposalFile.AllowedFields.Contains(winner.Field, StringComparer.Ordinal)
                    || !ThreeWayProposalFile.AllowedSources.Contains(source, StringComparer.Ordinal)
                    || !ThreeWayProposalFile.AllowedActions.Contains(action, StringComparer.Ordinal))
                {
                    warnings.Add($"{tile}/{winner.Field}: invalid row (field={winner.Field}, source={source}, action={action}), skipped");
                    continue;
                }

                // The review evidence schema has no free-form string member, so the winner's
                // reason and hashes are not representable here; the standard null evidence with
                // transform "none" is used, matching the existing PM4/MCCV propose paths.
                items.Add(new ThreeWayProposalItem(
                    id, winner.Field, source, action,
                    new ThreeWayProposalEvidence(null, null, "none", null),
                    ThreeWayProposalFile.DecisionPending));
            }

            if (items.Count == 0)
            {
                warnings.Add($"{tile}: no valid rows, no review file written");
                continue;
            }

            var file = new ThreeWayProposalFile(
                ThreeWayProposalFile.CurrentSchemaVersion, options.Map, sources, tile, items);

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

    /// <summary>Winner sources are already allowed values; fall back to <c>base</c> defensively.</summary>
    private static string MapUnifiedSource(string? source)
        => source is not null && ThreeWayProposalFile.AllowedSources.Contains(source, StringComparer.Ordinal)
            ? source
            : "base";

    /// <summary>Maps a precedence decision to an allowed review action.</summary>
    private static string MapUnifiedAction(string? decision)
        => decision switch
        {
            "replaced" => "replace",
            "filled-missing" => "fill",
            "kept-base" => "keep",
            "deferred" => "preserve",
            _ => "keep"
        };

    /// <summary>Keeps only <c>[A-Za-z0-9_.-]</c> in a proposal id.</summary>
    private static string SanitizeProposalId(string value)
    {
        var sb = new StringBuilder(value.Length);
        foreach (char ch in value)
            sb.Append(char.IsAsciiLetterOrDigit(ch) || ch is '_' or '.' or '-' ? ch : '_');
        return sb.ToString();
    }
}
