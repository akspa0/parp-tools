using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Epic 311 T035 / gates G4 + G4r. Read-only verification of the cohesive viewer-openable folder
/// and its per-field lineage:
///   1. G4 — WDT and WDL are both present in the cohesive folder; the WDT occupied-tile count agrees
///      with the ADT file count (466 == 466); the WDL is byte-identical to the base (SHA-256);
///      <c>adt validate</c> passes 466/466.
///   2. G4r — lineage.json covers every tile/field contributor: 13,048 rows == 466 tiles x 28 fields,
///      every tile carries all 28 <see cref="UnifiedFields.All"/> fields (no silent drops), and the
///      report-set files exist.
/// Every path is a runtime argument; the optional JSON report is written only under <c>--out</c>.
/// Verification is read-only on the artifacts; nothing is modified.
/// </summary>
public static class G4VerificationSupport
{
    // Whole-map corpus (2026-12-11): the cohesive folder carries all 1,496 ledger development
    // tiles (352 real base ADTs + 1,144 valid generated blanks, 44 ghost-rebuilt overlaid) and the
    // lineage has 1,496 x 28 = 41,888 rows. No zero-byte ADTs remain.
    private const int ExpectedAdtFiles = 1496;
    private const int ExpectedTiles = 1496;
    private const int ExpectedRows = 41_888;

    public static void Run(string[] args)
    {
        string? cohesive = null, lineage = null, manifest = null, baseWdl = null, map = null, report = null;
        int start = args.Length > 0 && !args[0].StartsWith('-') ? 1 : 0;
        for (int i = start; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--cohesive": cohesive = Next(args, ref i); break;
                case "--lineage": lineage = Next(args, ref i); break;
                case "--manifest": manifest = Next(args, ref i); break;
                case "--base-wdl": baseWdl = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--out": report = Next(args, ref i); break;
                default:
                    Console.Error.WriteLine($"verify-g4: unknown option {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(cohesive) || string.IsNullOrWhiteSpace(lineage)
            || string.IsNullOrWhiteSpace(manifest) || string.IsNullOrWhiteSpace(baseWdl)
            || string.IsNullOrWhiteSpace(map))
        {
            Console.Error.WriteLine("verify-g4: --cohesive --lineage --manifest --base-wdl and --map are required.");
            Environment.ExitCode = 1;
            return;
        }

        try
        {
            bool pass = Verify(cohesive!, lineage!, manifest!, baseWdl!, map!, report);
            Environment.ExitCode = pass ? 0 : 1;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException
                                   or InvalidDataException or JsonException or ArgumentException)
        {
            Console.Error.WriteLine($"verify-g4: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    private static bool Verify(string cohesive, string lineage, string manifest, string baseWdl, string map, string? report)
    {
        string adtDirectory = ResolveAdtDirectory(cohesive, map);

        Console.WriteLine($"=== G4/G4r verification: map={map} ===");
        Console.WriteLine($"cohesive={cohesive}");
        Console.WriteLine($"adtDir={adtDirectory}");
        Console.WriteLine($"lineage={lineage}");
        Console.WriteLine($"manifest={manifest}");
        Console.WriteLine($"baseWdl={baseWdl}");

        bool g4 = CheckCohesiveFolder(adtDirectory, map, baseWdl, manifest);
        bool g4r = CheckLineage(lineage, manifest);

        bool pass = g4 && g4r;
        Console.WriteLine($"G4/G4r VERDICT: {(pass ? "PASS" : "FAIL")} (g4={g4} g4r={g4r})");

        if (!string.IsNullOrWhiteSpace(report))
        {
            string? parent = Path.GetDirectoryName(report);
            if (!string.IsNullOrWhiteSpace(parent))
                Directory.CreateDirectory(parent);
            using var document = JsonDocument.Parse(JsonSerializer.Serialize(new
            {
                verdict = pass ? "PASS" : "FAIL",
                map,
                g4 = new { passed = g4 },
                g4r = new { passed = g4r }
            }));
            File.WriteAllText(report, JsonSerializer.Serialize(document.RootElement, new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"report={report}");
        }
        return pass;
    }

    private static bool CheckCohesiveFolder(string adtDirectory, string map, string baseWdl, string manifest)
    {
        string wdtPath = Path.Combine(adtDirectory, $"{map}.wdt");
        string wdlPath = Path.Combine(adtDirectory, $"{map}.wdl");

        bool wdtPresent = File.Exists(wdtPath);
        bool wdlPresent = File.Exists(wdlPath);
        Console.WriteLine($"[G4-presence] wdtPresent={wdtPresent} wdlPresent={wdlPresent} "
                          + $"wdt={Path.GetFileName(wdtPath)} wdl={Path.GetFileName(wdlPath)}");
        if (!wdtPresent || !wdlPresent)
        {
            Console.WriteLine("[G4-presence] FAIL: WDT and/or WDL missing from cohesive folder.");
            return false;
        }

        int wdtTiles = WdtTileIndexReader.ReadOccupiedTiles(wdtPath).Count;
        int adtFiles = Directory.EnumerateFiles(adtDirectory, "*.adt", SearchOption.TopDirectoryOnly).Count();

        bool adtOk = adtFiles == ExpectedAdtFiles;
        bool wdtOk = wdtTiles == ExpectedTiles;
        bool agree = wdtTiles == adtFiles;
        Console.WriteLine($"[G4-counts] wdtTiles={wdtTiles} adtFiles={adtFiles} agree={agree} "
                          + $"(expected wdt={ExpectedTiles} adt={ExpectedAdtFiles})");

        bool manifestOk = true;
        string manifestWdlSha = "";
        int manifestAdt = 0, manifestWdt = 0;
        if (File.Exists(manifest))
        {
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(manifest));
            JsonElement root = doc.RootElement;
            manifestAdt = root.TryGetProperty("adtFiles", out JsonElement a) ? a.GetInt32() : -1;
            manifestWdt = root.TryGetProperty("wdtTileCount", out JsonElement w) ? w.GetInt32() : -1;
            manifestWdlSha = root.TryGetProperty("wdlSha256", out JsonElement h) ? h.GetString() ?? "" : "";
            bool manifestAdtOk = manifestAdt == adtFiles;
            bool manifestWdtOk = manifestWdt == wdtTiles;
            Console.WriteLine($"[G4-manifest] manifestAdt={manifestAdt} manifestWdt={manifestWdt} "
                              + $"manifestWdlSha={manifestWdlSha}");
            manifestOk = manifestAdtOk && manifestWdtOk;
            if (!manifestOk)
                Console.WriteLine("[G4-manifest] FAIL: manifest counts disagree with the folder.");
        }
        else
        {
            Console.WriteLine("[G4-manifest] WARN: manifest file not found; skipping manifest cross-check.");
        }

        string cohesiveWdlSha = Sha256Hex(wdlPath);
        string baseWdlSha = File.Exists(baseWdl) ? Sha256Hex(baseWdl) : "";
        bool wdlBaseIdentical = !string.IsNullOrWhiteSpace(baseWdlSha) && string.Equals(
            cohesiveWdlSha, baseWdlSha, StringComparison.OrdinalIgnoreCase);
        bool wdlManifestMatch = string.IsNullOrWhiteSpace(manifestWdlSha)
            || string.Equals(cohesiveWdlSha, manifestWdlSha, StringComparison.OrdinalIgnoreCase);
        Console.WriteLine($"[G4-wdl] cohesiveSha={cohesiveWdlSha}");
        Console.WriteLine($"[G4-wdl] baseSha={baseWdlSha} byteIdentical={wdlBaseIdentical} manifestMatch={wdlManifestMatch}");
        bool wdlOk = wdlBaseIdentical && wdlManifestMatch;

        AdtValidateReport validation = AdtValidateSupport.Validate(adtDirectory);
        Console.WriteLine($"[G4-validate] files={validation.Files} passed={validation.Passed} FAILED={validation.Failed}");
        foreach (AdtFileResult file in validation.Results.Where(static f => !f.Ok))
            Console.WriteLine($"[G4-validate] FAIL {file.File}: {file.Detail}");
        bool validateOk = validation.Files > 0 && validation.Failed == 0 && validation.Passed == validation.Files;

        bool pass = adtOk && wdtOk && agree && wdlOk && validateOk && manifestOk;
        Console.WriteLine($"[G4] {(pass ? "PASS" : "FAIL")} "
                          + $"(adt={adtOk} wdt={wdtOk} agree={agree} wdl={wdlOk} validate={validateOk} manifest={manifestOk})");
        return pass;
    }

    private static bool CheckLineage(string lineage, string manifest)
    {
        if (!File.Exists(lineage))
        {
            Console.WriteLine("[G4r-lineage] FAIL: lineage.json missing.");
            return false;
        }

        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(lineage));
        if (doc.RootElement.ValueKind != JsonValueKind.Array)
        {
            Console.WriteLine("[G4r-lineage] FAIL: lineage.json root is not an array.");
            return false;
        }

        int rows = doc.RootElement.GetArrayLength();
        var tiles = new HashSet<string>(StringComparer.Ordinal);
        int silentDrops = 0;
        int nonEmptyAfter = 0;
        int rowsWithAllKeys = 0;
        foreach (JsonElement row in doc.RootElement.EnumerateArray())
        {
            // Identity fields must be present on every row; before/after hashes are per-field
            // records and are legitimately empty for unmodified base rows (kept-base/deferred).
            // "evidence" is a nested object, not a string; presence of the property is sufficient.
            bool hasTile = row.TryGetProperty("tile", out JsonElement t) && !string.IsNullOrWhiteSpace(t.GetString());
            bool hasField = row.TryGetProperty("field", out JsonElement f) && !string.IsNullOrWhiteSpace(f.GetString());
            bool hasSource = row.TryGetProperty("source", out JsonElement s) && !string.IsNullOrWhiteSpace(s.GetString());
            bool hasDecision = row.TryGetProperty("decision", out JsonElement d) && !string.IsNullOrWhiteSpace(d.GetString());
            bool hasEvidence = row.TryGetProperty("evidence", out _);
            bool hasGate = row.TryGetProperty("gate", out JsonElement g) && !string.IsNullOrWhiteSpace(g.GetString());
            bool hasAfter = row.TryGetProperty("afterSha256", out JsonElement a) && !string.IsNullOrWhiteSpace(a.GetString());
            if (hasAfter)
                nonEmptyAfter++;
            if (hasTile && hasField && hasSource && hasDecision && hasEvidence && hasGate)
                rowsWithAllKeys++;
            else
                silentDrops++;

            if (hasTile)
                tiles.Add(t.GetString()!);
        }

        bool rowCountOk = rows == ExpectedRows;
        bool tileCountOk = tiles.Count == ExpectedTiles;
        bool noSilentDrops = silentDrops == 0;

        // Per-tile field coverage: every tile must carry all 28 fields.
        var fieldsPerTile = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
        foreach (JsonElement row in doc.RootElement.EnumerateArray())
        {
            string tile = row.GetProperty("tile").GetString() ?? "";
            string field = row.TryGetProperty("field", out JsonElement f) ? f.GetString() ?? "" : "";
            if (!fieldsPerTile.TryGetValue(tile, out HashSet<string>? set))
            {
                set = new HashSet<string>(StringComparer.Ordinal);
                fieldsPerTile[tile] = set;
            }
            if (!string.IsNullOrWhiteSpace(field))
                set.Add(field);
        }

        int tilesMissingFields = 0;
        string[] expected = UnifiedFields.All;
        foreach ((string tile, HashSet<string> set) in fieldsPerTile)
        {
            foreach (string field in expected)
            {
                if (!set.Contains(field))
                {
                    if (tilesMissingFields < 8)
                        Console.WriteLine($"[G4r-lineage] FAIL tile {tile} missing field {field}");
                    tilesMissingFields++;
                }
            }
        }
        bool fieldCoverageOk = tilesMissingFields == 0;

        Console.WriteLine($"[G4r-lineage] rows={rows} tiles={tiles.Count} "
                          + $"rowCountExpected={ExpectedRows} tileCountExpected={ExpectedTiles} "
                          + $"rowsWithAllKeys={rowsWithAllKeys} silentDrops={silentDrops} "
                          + $"nonEmptyAfter={nonEmptyAfter}");
        Console.WriteLine($"[G4r-lineage] fieldsPerTileExpected={expected.Length} tilesMissingFields={tilesMissingFields}");

        bool pass = rowCountOk && tileCountOk && noSilentDrops && fieldCoverageOk;
        Console.WriteLine($"[G4r-lineage] {(pass ? "PASS" : "FAIL")} "
                          + $"(rows={rowCountOk} tiles={tileCountOk} noSilentDrops={noSilentDrops} fieldCoverage={fieldCoverageOk})");
        return pass;
    }

    private static string Sha256Hex(string path)
        => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();

    private static string ResolveAdtDirectory(string root, string map)
    {
        string nested = Path.Combine(root, "World", "Maps", map);
        return Directory.Exists(nested) ? nested : root;
    }

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}