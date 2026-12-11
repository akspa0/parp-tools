using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Epic 311 T047 mixed-signal base builder (operator directive 2026-12-11: "mix the signals, don't
/// fuck the signals"). Rebuilds the full-corpus base root so each tile's TERRAIN is the best
/// available signal, in strict precedence:
///
/// <list type="number">
/// <item><description><b>original</b> — the original-development ADT when it carries real-Z terrain
/// (<see cref="UnifiedMergeService.AdtHasRealZ"/>); copied verbatim. A flat original frame is also
/// kept verbatim (its objects/textures/structural signals are real and are never discarded).</description></item>
/// <item><description><b>museum-terrain</b> — when the original is missing/flat and the Museum ADT
/// carries real-Z terrain, TERRAIN ONLY (MCVT floats + MCNR bytes + MCNK BaseHeight per MCNK) is
/// transplanted byte-level into the original/blank structural frame via
/// <see cref="MuseumPm4MapMerger.TransplantTerrainOnly"/>. Museum objects, textures, MCCV and
/// liquid are NEVER copied (Museum is a detail reference, not a fountain of youth).</description></item>
/// <item><description><b>blank</b> — when neither source carries terrain and the original is
/// missing/zero-byte, a valid empty LK ADT is written via <see cref="BlankAdtFactory"/>. No terrain
/// is fabricated.</description></item>
/// </list>
///
/// A per-tile manifest (<c>mixed-base-manifest.json</c>) records the terrain source of every tile.
/// All writes stay under <c>--out</c>.
/// </summary>
public static class MixedSignalBaseBuilder
{
    public static int Run(string[] args)
    {
        if (args.Length != 5 || args.Any(static a => a is "--help" or "-h"))
        {
            Console.Error.WriteLine(
                "usage: build-mixed-base <ledger.json> <original-dir> <museum-dir> <out-dir> <map>");
            return 2;
        }

        string ledgerPath = args[0], originalDir = args[1], museumDir = args[2], outDir = args[3], map = args[4];
        if (!File.Exists(ledgerPath))
        {
            Console.Error.WriteLine($"build-mixed-base: ledger not found: {ledgerPath}");
            return 1;
        }

        var tiles = new SortedSet<string>(StringComparer.Ordinal);
        using (JsonDocument doc = JsonDocument.Parse(File.ReadAllText(ledgerPath)))
        {
            if (doc.RootElement.TryGetProperty("tiles", out JsonElement arr) && arr.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement el in arr.EnumerateArray())
                {
                    if (el.TryGetProperty("developmentTile", out JsonElement t) && t.ValueKind == JsonValueKind.String)
                        tiles.Add(t.GetString()!);
                }
            }
        }

        string originalMapDir = Path.Combine(originalDir, "World", "Maps", map);
        string museumMapDir = Path.Combine(museumDir, "World", "Maps", map);
        string outMapDir = Path.Combine(outDir, "World", "Maps", map);
        Directory.CreateDirectory(outMapDir);

        var warnings = new List<string>();
        var entries = new List<Dictionary<string, object?>>(tiles.Count);
        int originalRealZ = 0, originalFlat = 0, museumTerrain = 0, blank = 0, skipped = 0;

        foreach (string tile in tiles)
        {
            string[] parts = tile.Split('_');
            if (parts.Length != 2 || !int.TryParse(parts[0], out int tx) || !int.TryParse(parts[1], out int ty))
            {
                warnings.Add($"{tile}: invalid tile id, skipped");
                skipped++;
                continue;
            }

            string dst = Path.Combine(outMapDir, $"{map}_{tile}.adt");
            string? originalAdt = NonEmpty(Path.Combine(originalMapDir, $"{map}_{tile}.adt"));
            string? museumAdt = NonEmpty(Path.Combine(museumMapDir, $"{map}_{tile}.adt"));

            string source;
            bool realZ;
            if (originalAdt is not null && UnifiedMergeService.AdtHasRealZ(File.ReadAllBytes(originalAdt)))
            {
                File.Copy(originalAdt, dst, overwrite: true);
                source = "original";
                realZ = true;
                originalRealZ++;
            }
            else if (museumAdt is not null && UnifiedMergeService.AdtHasRealZ(File.ReadAllBytes(museumAdt)))
            {
                // Frame: the original ADT when it exists (its own signals stay), else a blank frame.
                string frame = Path.Combine(outDir, ".mixed-work", $"{map}_{tile}.frame.adt");
                Directory.CreateDirectory(Path.GetDirectoryName(frame)!);
                if (originalAdt is not null)
                    File.Copy(originalAdt, frame, overwrite: true);
                else
                    File.WriteAllBytes(frame, LkAdtWriter.Build(BlankAdtFactory.CreateBlank(map, tx, ty)));

                int chunks = MuseumPm4MapMerger.TransplantTerrainOnly(museumAdt, frame, dst, warnings);
                if (chunks == 0)
                    warnings.Add($"{tile}: Museum terrain transplant wrote 0 chunks; tile kept as frame only");
                source = "museum-terrain";
                realZ = chunks > 0;
                museumTerrain++;
                try { File.Delete(frame); } catch (IOException) { /* best-effort cleanup */ }
            }
            else if (originalAdt is not null)
            {
                // Flat original frame: keep verbatim. Its structural/object/texture signals are
                // real; no terrain signal exists anywhere permitted, and none is fabricated.
                File.Copy(originalAdt, dst, overwrite: true);
                source = "original";
                realZ = false;
                originalFlat++;
            }
            else
            {
                LkAdtWriter.Write(dst, BlankAdtFactory.CreateBlank(map, tx, ty));
                source = "blank";
                realZ = false;
                blank++;
            }

            entries.Add(new Dictionary<string, object?>
            {
                ["tile"] = tile,
                ["terrainSource"] = source,
                ["realZ"] = realZ,
                ["hadOriginal"] = originalAdt is not null,
                ["hadMuseum"] = museumAdt is not null
            });
        }

        var manifest = new Dictionary<string, object?>
        {
            ["map"] = map,
            ["originalDir"] = originalDir,
            ["museumDir"] = museumDir,
            ["rule"] = "terrain: original real-Z -> Museum TERRAIN-ONLY transplant (MCVT/MCNR/BaseHeight) -> blank; never Museum objects/textures/MCCV/liquid",
            ["counts"] = new Dictionary<string, object?>
            {
                ["tiles"] = tiles.Count,
                ["originalRealZ"] = originalRealZ,
                ["originalFlat"] = originalFlat,
                ["museumTerrain"] = museumTerrain,
                ["blank"] = blank,
                ["skipped"] = skipped
            },
            ["tiles"] = entries
        };
        string manifestPath = Path.Combine(outDir, "mixed-base-manifest.json");
        File.WriteAllText(manifestPath, JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true }));

        Console.WriteLine(
            $"build-mixed-base: tiles={tiles.Count} originalRealZ={originalRealZ} originalFlat={originalFlat} "
            + $"museumTerrain={museumTerrain} blank={blank} skipped={skipped} out={outMapDir}");
        Console.WriteLine($"manifest: {manifestPath}");
        foreach (string warning in warnings)
            Console.Error.WriteLine($"warning: {warning}");
        return 0;
    }

    private static string? NonEmpty(string path)
        => File.Exists(path) && new FileInfo(path).Length > 0 ? path : null;
}
