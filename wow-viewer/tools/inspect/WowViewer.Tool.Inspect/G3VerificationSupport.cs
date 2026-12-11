using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Epic 311 T027 / gate G3. Read-only verification of a unified-merge output pair:
///   1. <c>adt validate</c> passes 100% of the merged ADTs;
///   2. two independent apply runs produce byte-identical ADTs (SHA-256 per tile);
///   3. one review file per merged tile, each covering all 28 <see cref="UnifiedFields.All"/> fields;
///   4. G3s structural validity of every merged ADT against its base.
/// Every path is a runtime argument. The optional JSON report is written only under the supplied
/// <c>--out</c> path; no source default or machine-local root is embedded.
/// </summary>
public static class G3VerificationSupport
{
    public static void Run(string[] args)
    {
        string? run1 = null, run2 = null, baseDirectory = null, reviews = null, map = null, report = null;
        int start = args.Length > 0 && !args[0].StartsWith('-') ? 1 : 0;
        for (int i = start; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--run1": run1 = Next(args, ref i); break;
                case "--run2": run2 = Next(args, ref i); break;
                case "--base": baseDirectory = Next(args, ref i); break;
                case "--reviews": reviews = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--out": report = Next(args, ref i); break;
                default:
                    Console.Error.WriteLine($"verify-g3: unknown option {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(run1) || string.IsNullOrWhiteSpace(run2)
            || string.IsNullOrWhiteSpace(baseDirectory) || string.IsNullOrWhiteSpace(reviews)
            || string.IsNullOrWhiteSpace(map))
        {
            Console.Error.WriteLine("verify-g3: --run1 --run2 --base --reviews and --map are required.");
            Environment.ExitCode = 1;
            return;
        }

        try
        {
            bool pass = Verify(run1!, run2!, baseDirectory!, reviews!, map!, report);
            Environment.ExitCode = pass ? 0 : 1;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException
                                   or InvalidDataException or JsonException or ArgumentException)
        {
            Console.Error.WriteLine($"verify-g3: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    private static bool Verify(string run1, string run2, string baseDirectory, string reviews, string map, string? report)
    {
        string run1Adts = ResolveAdtDirectory(run1, map);
        string run2Adts = ResolveAdtDirectory(run2, map);
        string baseAdts = ResolveAdtDirectory(baseDirectory, map);

        Console.WriteLine($"=== G3 verification: map={map} ===");
        Console.WriteLine($"run1={run1Adts}");
        Console.WriteLine($"run2={run2Adts}");
        Console.WriteLine($"base={baseAdts}");
        Console.WriteLine($"reviews={reviews}");

        bool validate = CheckValidate(run1Adts);
        bool determinism = CheckDeterminism(run1Adts, run2Adts, out int determinismTiles, out int determinismMismatches);
        bool review = CheckReviews(reviews, run1Adts, map, out int reviewFiles, out int reviewFieldChecks, out int reviewFailures);
        HashSet<string> rebuildTiles = RebuildAppliedTiles(reviews);
        bool structural = CheckStructural(run1Adts, baseAdts, map, rebuildTiles, out int structuralTiles, out int structuralViolations);

        bool pass = validate && determinism && review && structural;
        Console.WriteLine($"G3 VERDICT: {(pass ? "PASS" : "FAIL")} "
                          + $"(validate={validate} determinism={determinism} reviews={review} structural={structural})");

        if (!string.IsNullOrWhiteSpace(report))
        {
            string? parent = Path.GetDirectoryName(report);
            if (!string.IsNullOrWhiteSpace(parent))
                Directory.CreateDirectory(parent);
            using var document = JsonDocument.Parse(JsonSerializer.Serialize(new
            {
                verdict = pass ? "PASS" : "FAIL",
                map,
                run1 = run1Adts,
                run2 = run2Adts,
                adtValidate = new { passed = validate },
                determinism = new { tiles = determinismTiles, mismatches = determinismMismatches, passed = determinism },
                reviews = new { files = reviewFiles, fieldChecks = reviewFieldChecks, failures = reviewFailures, passed = review },
                structural = new { tiles = structuralTiles, violations = structuralViolations, passed = structural }
            }));
            File.WriteAllText(report, JsonSerializer.Serialize(document.RootElement, new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"report={report}");
        }
        return pass;
    }

    private static bool CheckValidate(string adtDirectory)
    {
        AdtValidateReport result = AdtValidateSupport.Validate(adtDirectory);
        Console.WriteLine($"[G3-validate] files={result.Files} passed={result.Passed} FAILED={result.Failed}");
        foreach (AdtFileResult file in result.Results.Where(static f => !f.Ok))
            Console.WriteLine($"[G3-validate] FAIL {file.File}: {file.Detail}");
        bool pass = result.Files > 0 && result.Failed == 0 && result.Passed == result.Files;
        Console.WriteLine($"[G3-validate] {(pass ? "PASS" : "FAIL")}");
        return pass;
    }

    private static bool CheckDeterminism(
        string run1, string run2, out int tiles, out int mismatches)
    {
        Dictionary<string, string> a = Hashes(run1);
        Dictionary<string, string> b = Hashes(run2);
        tiles = a.Count;
        mismatches = 0;
        foreach ((string name, string hash) in a)
        {
            if (!b.TryGetValue(name, out string? other))
            {
                mismatches++;
                Console.WriteLine($"[G3-determinism] FAIL missing in run2: {name}");
            }
            else if (!string.Equals(hash, other, StringComparison.OrdinalIgnoreCase))
            {
                mismatches++;
                Console.WriteLine($"[G3-determinism] FAIL hash {name}: run1={hash} run2={other}");
            }
        }
        foreach (string name in b.Keys)
            if (!a.ContainsKey(name))
            {
                mismatches++;
                Console.WriteLine($"[G3-determinism] FAIL extra in run2: {name}");
            }
        Console.WriteLine($"[G3-determinism] tiles={tiles} mismatches={mismatches}");
        bool pass = tiles > 0 && mismatches == 0;
        Console.WriteLine($"[G3-determinism] {(pass ? "PASS" : "FAIL")}");
        return pass;
    }

    private static bool CheckReviews(
        string reviews, string adtDirectory, string map,
        out int files, out int fieldChecks, out int failures)
    {
        files = fieldChecks = failures = 0;
        if (!Directory.Exists(reviews))
        {
            Console.WriteLine($"[G3-reviews] FAIL reviews directory missing: {reviews}");
            return false;
        }

        var reviewTiles = new HashSet<string>(StringComparer.Ordinal);
        foreach (string path in Directory.EnumerateFiles(reviews, "*.json", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => p, StringComparer.Ordinal))
        {
            files++;
            ThreeWayProposalFile? file = ThreeWayProposalFile.FromJson(File.ReadAllText(path));
            if (file is null)
            {
                failures++;
                Console.WriteLine($"[G3-reviews] FAIL unparseable: {Path.GetFileName(path)}");
                continue;
            }
            IReadOnlyList<string> errors = ThreeWayProposalFile.Validate(file);
            if (errors.Count > 0)
            {
                failures++;
                Console.WriteLine($"[G3-reviews] FAIL invalid {Path.GetFileName(path)}: {string.Join("; ", errors)}");
                continue;
            }
            reviewTiles.Add(file.Tile);
            var seen = new HashSet<string>(StringComparer.Ordinal);
            foreach (ThreeWayProposalItem item in file.Proposals)
                seen.Add(item.Field);
            fieldChecks += seen.Count;
            foreach (string field in UnifiedFields.All)
            {
                if (seen.Contains(field))
                    continue;
                failures++;
                Console.WriteLine($"[G3-reviews] FAIL {Path.GetFileName(path)} missing field {field}");
            }
        }

        var mergedTiles = new HashSet<string>(
            Directory.EnumerateFiles(adtDirectory, "*.adt", SearchOption.TopDirectoryOnly)
                .Select(static p => Path.GetFileNameWithoutExtension(p))
                .Select(name => name.StartsWith("development_", StringComparison.Ordinal)
                    ? name["development_".Length..]
                    : name)
                .Where(name => !string.IsNullOrWhiteSpace(name)),
            StringComparer.Ordinal);
        foreach (string tile in mergedTiles)
            if (!reviewTiles.Contains(tile))
            {
                failures++;
                Console.WriteLine($"[G3-reviews] FAIL no review file for merged tile {tile}");
            }

        Console.WriteLine($"[G3-reviews] files={files} fieldChecks={fieldChecks} "
                          + $"mergedTiles={mergedTiles.Count} failures={failures} fieldsPerTile={UnifiedFields.All.Length}");
        bool pass = files > 0 && failures == 0 && reviewTiles.SetEquals(mergedTiles);
        Console.WriteLine($"[G3-reviews] {(pass ? "PASS" : "FAIL")}");
        return pass;
    }

    private static bool CheckStructural(
        string adtDirectory, string baseDirectory, string map, HashSet<string> rebuildTiles,
        out int tiles, out int violations)
    {
        tiles = violations = 0;
        foreach (string path in Directory.EnumerateFiles(adtDirectory, "*.adt", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => p, StringComparer.Ordinal))
        {
            string name = Path.GetFileName(path);
            string basePath = Path.Combine(baseDirectory, name);
            if (!File.Exists(basePath))
            {
                violations++;
                Console.WriteLine($"[G3s] FAIL base ADT missing: {basePath}");
                continue;
            }
            tiles++;
            string tile = Path.GetFileNameWithoutExtension(name);
            int separator = tile.IndexOf('_');
            if (separator >= 0 && tile.StartsWith(map + "_", StringComparison.Ordinal))
                tile = tile[(separator + 1)..];
            // A tile that went through the LkAdtRebuild stage legitimately gains per-MCNK
            // MCLY/MCAL/MCSH/MCRF, a writer-emitted MTXF top-level chunk and a matching NLayers
            // change, so it is validated under the rebuild contract. Other tiles keep the strict
            // byte-level contract.
            bool rebuildApplied = rebuildTiles.Contains(tile);
            StructuralValidationResult result = AdtStructuralValidator.Validate(
                File.ReadAllBytes(basePath), File.ReadAllBytes(path), tile, rebuildApplied);
            if (!result.Valid)
            {
                violations += result.Violations.Count;
                foreach (string violation in result.Violations.Take(8))
                    Console.WriteLine($"[G3s] FAIL {violation}");
            }
            else
            {
                Console.WriteLine($"[G3s] ok tile={tile} mcnk={result.ChunksChecked} "
                                  + $"fields={result.FieldsChecked} subchunks={result.SubchunksChecked} "
                                  + $"skyboxRows={result.SkyboxRowsChecked}");
            }
        }
        Console.WriteLine($"[G3s] tiles={tiles} violations={violations}");
        bool pass = tiles > 0 && violations == 0;
        Console.WriteLine($"[G3s] {(pass ? "PASS" : "FAIL")}");
        return pass;
    }

    /// <summary>
    /// The rebuild stage runs only for tiles whose review accepted a texture or objects field
    /// (Mtex/Mcly/Mcal/Mcsh or Mddf/Modf/Mmdx/Mmid/Mwmo/Mwid/ObjectAnchor). Those tiles are validated
    /// under the rebuild structural contract; every other tile under the strict byte-level contract.
    /// </summary>
    private static HashSet<string> RebuildAppliedTiles(string reviews)
    {
        var rebuildTiles = new HashSet<string>(StringComparer.Ordinal);
        if (!Directory.Exists(reviews))
            return rebuildTiles;

        string[] textureFields = [UnifiedFields.Mtex, UnifiedFields.Mcly, UnifiedFields.Mcal, UnifiedFields.Mcsh];
        string[] objectsFields =
            [UnifiedFields.Mddf, UnifiedFields.Modf, UnifiedFields.Mmdx,
             UnifiedFields.Mmid, UnifiedFields.Mwmo, UnifiedFields.Mwid, UnifiedFields.ObjectAnchor];

        foreach (string path in Directory.EnumerateFiles(reviews, "*.json", SearchOption.TopDirectoryOnly))
        {
            ThreeWayProposalFile? file;
            try { file = ThreeWayProposalFile.FromJson(File.ReadAllText(path)); }
            catch { continue; }
            if (file is null)
                continue;

            bool acceptedTextureOrObjects = file.Proposals.Any(item =>
                string.Equals(item.Decision, ThreeWayProposalFile.DecisionAccept, StringComparison.Ordinal)
                && (Array.IndexOf(textureFields, item.Field) >= 0 || Array.IndexOf(objectsFields, item.Field) >= 0));
            if (acceptedTextureOrObjects)
                rebuildTiles.Add(file.Tile);
        }
        return rebuildTiles;
    }

    private static Dictionary<string, string> Hashes(string directory)
    {
        var result = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string path in Directory.EnumerateFiles(directory, "*.adt", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => p, StringComparer.Ordinal))
            result[Path.GetFileName(path)] = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();
        return result;
    }

    private static string ResolveAdtDirectory(string root, string map)
    {
        string nested = Path.Combine(root, "World", "Maps", map);
        return Directory.Exists(nested) ? nested : root;
    }

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}
