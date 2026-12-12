using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Slice D2 CLI: resolves real approved-client donor ADT bytes through
/// <see cref="ApprovedClientAdtAdapter"/>, stages them for the existing
/// <see cref="ThreeWayMergeEngine"/> propose/apply review gate, and writes only accepted terrain
/// proposals through the unchanged byte-level <see cref="MuseumPm4MapMerger.PatchTileTerrainFromHeight257"/>
/// path. No writer fork, no LkAdtReader->LkAdtWriter round-trip, no stand-in donors.
/// </summary>
public static class DonorAdtTransferSupport
{
    private const double DefaultToleranceYd = 133.0;

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
        ReadCommentHandling = JsonCommentHandling.Disallow,
        AllowTrailingCommas = false,
    };

    private sealed record ProvenanceEntry(
        [property: JsonPropertyName("tile")] string Tile,
        [property: JsonPropertyName("clientBuild")] string ClientBuild,
        [property: JsonPropertyName("donorMap")] string DonorMap,
        [property: JsonPropertyName("virtualPath")] string VirtualPath,
        [property: JsonPropertyName("archivePath")] string ArchivePath,
        [property: JsonPropertyName("transform")] string Transform,
        [property: JsonPropertyName("windowX")] int WindowX,
        [property: JsonPropertyName("windowY")] int WindowY,
        [property: JsonPropertyName("wdlDeltaYd")] double WdlDeltaYd,
        [property: JsonPropertyName("exact")] bool Exact,
        [property: JsonPropertyName("ssd")] double Ssd,
        [property: JsonPropertyName("stagedAdtPath")] string StagedAdtPath);

    private sealed record ManifestEntry(
        [property: JsonPropertyName("developmentTile")] string DevelopmentTile,
        [property: JsonPropertyName("donorMap")] string DonorMap,
        [property: JsonPropertyName("donorBuild")] string DonorBuild,
        [property: JsonPropertyName("virtualPath")] string VirtualPath,
        [property: JsonPropertyName("archivePath")] string ArchivePath,
        [property: JsonPropertyName("transform")] string Transform,
        [property: JsonPropertyName("windowX")] int WindowX,
        [property: JsonPropertyName("windowY")] int WindowY,
        [property: JsonPropertyName("wdlDeltaYd")] double WdlDeltaYd,
        [property: JsonPropertyName("exact")] bool Exact,
        [property: JsonPropertyName("ssd")] double Ssd,
        [property: JsonPropertyName("stagedAdtPath")] string StagedAdtPath,
        [property: JsonPropertyName("outputAdtPath")] string OutputAdtPath,
        [property: JsonPropertyName("sha256")] string Sha256);

    public static void RunDonorAdtTransfer(string[] args)
    {
        string? ledger = null, clientRoot = null, baseDir = null, output = null;
        double toleranceYd = DefaultToleranceYd;
        string map = "development";
        bool accept = false;
        var tiles = new List<string>();

        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--ledger": ledger = Next(args, ref i); break;
                case "--client-root": clientRoot = Next(args, ref i); break;
                case "--base": baseDir = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--tolerance":
                    if (!double.TryParse(Next(args, ref i), out toleranceYd) || toleranceYd < 0)
                    {
                        Console.Error.WriteLine("donor-adt-transfer: --tolerance requires a non-negative number (yards).");
                        Environment.ExitCode = 1;
                        return;
                    }
                    break;
                case "--map": map = Next(args, ref i) ?? map; break;
                case "--tile":
                    string? tile = Next(args, ref i);
                    if (!string.IsNullOrWhiteSpace(tile)) tiles.Add(tile);
                    break;
                case "--accept": accept = true; break;
                default:
                    Console.Error.WriteLine($"donor-adt-transfer: unknown option {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(ledger) || string.IsNullOrWhiteSpace(clientRoot)
            || string.IsNullOrWhiteSpace(baseDir) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("donor-adt-transfer: --ledger, --client-root, --base and --out are required.");
            Environment.ExitCode = 1;
            return;
        }
        if (!File.Exists(ledger))
        {
            Console.Error.WriteLine($"donor-adt-transfer: ledger not found: {ledger}");
            Environment.ExitCode = 1;
            return;
        }
        if (!Directory.Exists(clientRoot))
        {
            Console.Error.WriteLine($"donor-adt-transfer: client root not found: {clientRoot}");
            Environment.ExitCode = 1;
            return;
        }
        if (!Directory.Exists(baseDir))
        {
            Console.Error.WriteLine($"donor-adt-transfer: base root not found: {baseDir}");
            Environment.ExitCode = 1;
            return;
        }

        string baseMapDir = Path.Combine(baseDir, "World", "Maps", map);
        if (!Directory.Exists(baseMapDir))
        {
            Console.Error.WriteLine($"donor-adt-transfer: base map directory not found: {baseMapDir}");
            Environment.ExitCode = 1;
            return;
        }

        Directory.CreateDirectory(output);
        string donorDir = Path.Combine(output, "donor-adt");
        string proposalsDir = Path.Combine(output, "proposals");
        string emptyPm4Dir = Path.Combine(output, "pm4-empty");
        string outMapDir = Path.Combine(output, "World", "Maps", map);
        Directory.CreateDirectory(donorDir);
        Directory.CreateDirectory(proposalsDir);
        Directory.CreateDirectory(emptyPm4Dir);
        Directory.CreateDirectory(outMapDir);

        IReadOnlyList<DonorLedgerRow> selected;
        try
        {
            selected = ApprovedClientAdtAdapter.SelectRows(ledger, toleranceYd, tiles);
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"donor-adt-transfer: ledger read failed: {ex.Message}");
            Environment.ExitCode = 1;
            return;
        }

        var warnings = new List<string>();
        var provenance = new List<ProvenanceEntry>();
        var manifest = new List<ManifestEntry>();
        var realDonorTiles = new HashSet<string>(StringComparer.Ordinal);
        int rejected = 0;
        bool failed = false;

        int heldOut = 0;
        foreach (DonorLedgerRow row in selected)
        {
            // Hold out tiles that already carry real full-resolution MCVT: never overwrite real
            // terrain with a donor reconstruction. This is the same guard the mixed-signal base
            // builder uses (UnifiedMergeService.AdtHasRealZ).
            string baseAdtPath = Path.Combine(baseMapDir, $"{map}_{row.DevelopmentTile}.adt");
            if (File.Exists(baseAdtPath) && UnifiedMergeService.AdtHasRealZ(File.ReadAllBytes(baseAdtPath)))
            {
                heldOut++;
                continue;
            }

            DonorAdtSample sample;
            try
            {
                // Throws when the anchor ADT is missing: no stand-in, byte copy or synthetic donor.
                sample = ApprovedClientAdtAdapter.ResolveAndSample(row, clientRoot, baseDir);
            }
            catch (Exception ex)
            {
                rejected++;
                failed = true;
                warnings.Add($"{row.DevelopmentTile}: donor resolution failed: {ex.Message}");
                continue;
            }

            // Stage a donor ADT whose height lattice is the final sampled development-frame lattice.
            // The template is the real extracted donor bytes from the adapter cache, so non-mesh bytes
            // keep donor lineage; the unchanged byte-level writer rebases onto the template's base
            // heights. ThreeWayMergeEngine.Apply then reads this file via its existing donor lookup.
            string stagedDonor = Path.Combine(donorDir, $"{row.DevelopmentTile}.adt");
            try
            {
                MuseumPm4MapMerger.PatchTileTerrainFromHeight257(
                    sample.StagedAdtPath, sample.Height257, stagedDonor, warnings);
            }
            catch (Exception ex)
            {
                rejected++;
                failed = true;
                warnings.Add($"{row.DevelopmentTile}: donor staging failed: {ex.Message}");
                continue;
            }

            provenance.Add(new ProvenanceEntry(
                row.DevelopmentTile, row.DonorBuild, row.DonorMap, sample.VirtualPath,
                sample.ArchivePath, row.Transform, row.WindowX, row.WindowY,
                row.WdlDeltaYd, row.Exact, row.Ssd, sample.StagedAdtPath));
            manifest.Add(new ManifestEntry(
                row.DevelopmentTile, row.DonorMap, row.DonorBuild, sample.VirtualPath,
                sample.ArchivePath, row.Transform, row.WindowX, row.WindowY,
                row.WdlDeltaYd, row.Exact, row.Ssd, sample.StagedAdtPath, string.Empty, string.Empty));
            realDonorTiles.Add(row.DevelopmentTile);
        }

        try
        {
            File.WriteAllText(
                Path.Combine(donorDir, "donor-provenance.json"),
                JsonSerializer.Serialize(provenance, JsonOptions),
                new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"donor-adt-transfer: provenance write failed: {ex.Message}");
            Environment.ExitCode = 1;
            return;
        }

        // Copy WDT and WDL verbatim so the output root is self-contained. Never touch _tex0/_obj0.
        foreach (string ext in new[] { "wdt", "wdl" })
        {
            string src = Path.Combine(baseMapDir, $"{map}.{ext}");
            if (File.Exists(src))
                File.Copy(src, Path.Combine(outMapDir, $"{map}.{ext}"), overwrite: true);
            else
                warnings.Add($"missing {map}.{ext} in base map directory: {src}");
        }

        ProvenanceEntry? first = provenance.FirstOrDefault();
        ThreeWayProposeResult propose;
        try
        {
            propose = ThreeWayMergeEngine.Propose(new ThreeWayProposeOptions(
                BaseDirectory: baseMapDir,
                Pm4Directory: emptyPm4Dir,
                CellLedgerPath: ledger,
                DonorAdtDirectory: donorDir,
                OutputDirectory: proposalsDir,
                Map: map,
                DonorClientBuild: first?.ClientBuild ?? "unspecified",
                DonorMap: first?.DonorMap ?? "unspecified",
                DonorArchive: first?.ArchivePath ?? "unspecified",
                DonorWdlVirtualPath: first?.VirtualPath ?? "unspecified",
                TileFilter: selected.Select(static r => r.DevelopmentTile).ToList(),
                ToleranceYd: toleranceYd));
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"donor-adt-transfer: propose failed: {ex.Message}");
            Environment.ExitCode = 1;
            return;
        }
        warnings.AddRange(propose.Warnings);

        // Review gate: --accept flips only terrain proposals, and only for rows whose donor bytes
        // were really resolved. Without --accept every proposal stays pending and Apply writes nothing.
        if (accept)
        {
            try
            {
                foreach (string path in Directory.EnumerateFiles(proposalsDir, "*.json", SearchOption.TopDirectoryOnly))
                {
                    ThreeWayProposalFile? file = ThreeWayProposalFile.FromJson(File.ReadAllText(path));
                    if (file is null || !realDonorTiles.Contains(file.Tile)) continue;
                    var items = file.Proposals
                        .Select(static p => p.Source == "donor" && p.Field is "MCVT" or "MCNR"
                            ? p with { Decision = ThreeWayProposalFile.DecisionAccept }
                            : p)
                        .ToList();
                    File.WriteAllText(
                        path,
                        ThreeWayProposalFile.ToJson(file with { Proposals = items }),
                        new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
                }
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"donor-adt-transfer: review update failed: {ex.Message}");
                Environment.ExitCode = 1;
                return;
            }
        }

        ThreeWayApplyResult apply;
        try
        {
            apply = ThreeWayMergeEngine.Apply(new ThreeWayApplyOptions(
                ProposalsDirectory: proposalsDir,
                BaseDirectory: baseMapDir,
                OutputDirectory: outMapDir,
                Map: map,
                DonorAdtDirectory: donorDir));
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"donor-adt-transfer: apply failed: {ex.Message}");
            Environment.ExitCode = 1;
            return;
        }
        warnings.AddRange(apply.Warnings);

        for (int i = 0; i < manifest.Count; i++)
        {
            string outAdt = Path.Combine(outMapDir, $"{map}_{manifest[i].DevelopmentTile}.adt");
            if (File.Exists(outAdt))
                manifest[i] = manifest[i] with
                {
                    OutputAdtPath = outAdt,
                    Sha256 = ThreeWayMergeEngine.Sha256(outAdt),
                };
        }

        try
        {
            File.WriteAllText(
                Path.Combine(output, "donor-transfer-manifest.json"),
                JsonSerializer.Serialize(manifest, JsonOptions),
                new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"donor-adt-transfer: manifest write failed: {ex.Message}");
            Environment.ExitCode = 1;
            return;
        }

        Console.WriteLine($"donor-adt-transfer: rows selected={selected.Count} "
                          + $"held-out-real-mcvt={heldOut} real-donor-bytes={realDonorTiles.Count} "
                          + $"rejected={rejected} tiles written={apply.AdtFilesWritten} warnings={warnings.Count}");
        Console.WriteLine($"  output: {output}");
        Console.WriteLine($"  review files: {propose.ReviewFilesWritten} (decision={(accept ? "accept" : "pending")})");
        foreach (string warning in warnings)
            Console.WriteLine($"  warning: {warning}");

        Environment.ExitCode = failed ? 1 : 0;
    }

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}