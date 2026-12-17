using System;
using System.IO;
using SereniaBLPLib;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Converter;

internal static class ExtractMinimapTilesCommand
{
    public static void Run(string[] args)
    {
        string? clientRoot = GetOption(args, "--client-root", "-c");
        string map = GetOption(args, "--map", "-m") ?? "Northrend";
        string? outputDir = GetOption(args, "--output-dir", "-o");

        if (string.IsNullOrWhiteSpace(clientRoot) || string.IsNullOrWhiteSpace(outputDir))
        {
            Console.Error.WriteLine("Error: extract-minimap-tiles requires --client-root <dir> and --output-dir <dir>.");
            Environment.ExitCode = 1;
            return;
        }

        Directory.CreateDirectory(outputDir);
        using IArchiveCatalog catalog = new MpqArchiveCatalog();
        catalog.LoadArchives([clientRoot]);

        byte[]? wdtBytes = catalog.ReadFile($"World\\Maps\\{map}\\{map}.wdt");
        if (wdtBytes is null)
        {
            // The development map ships its WDT loose while its minimaps live in the MPQ.
            string looseWdt = Path.Combine(clientRoot, "World", "Maps", map, $"{map}.wdt");
            if (File.Exists(looseWdt))
                wdtBytes = File.ReadAllBytes(looseWdt);
        }
        if (wdtBytes is null)
        {
            Console.Error.WriteLine($"Error: Could not read World\\Maps\\{map}\\{map}.wdt");
            return;
        }

        using MemoryStream wdtStream = new(wdtBytes, writable: false);
        MapFileSummary wdtSummary = MapFileSummaryReader.Read(wdtStream, $"World\\Maps\\{map}\\{map}.wdt");
        var occupiedTiles = WdtTileIndexReader.ReadOccupiedTiles(wdtStream, wdtSummary);
        Console.WriteLine($"{map}.wdt has {occupiedTiles.Count} occupied tiles.");

        Md5TranslateResolver.TryLoad(
            [clientRoot],
            catalog.FileExists,
            catalog.ReadFile,
            out Md5TranslateIndex? md5Index);

        Console.WriteLine($"md5translate loaded: {md5Index != null} ({md5Index?.PlainToHash.Count ?? 0} entries)");

        int extracted = 0;
        int swappedFallback = 0;

        foreach (var tile in occupiedTiles)
        {
            int x = tile.TileX;
            int y = tile.TileY;
            string mapLower = map.ToLowerInvariant();

            // Client minimap names follow the ADT tile order: map<X>_<Y>.blp is the same tile as
            // <map>_<X>_<Y>.adt (verified against real ADT terrain: tile x_y correlates with
            // map<x>_<y> at rot0, r = 0.63..0.97). The swapped order is a DIFFERENT tile's image, so
            // it is only a last-resort fallback and is counted on the summary line.
            string[] primaryCandidates =
            [
                $"Textures/Minimap/{map}/map{x:D2}_{y:D2}.blp",
                $"Textures/Minimap/{mapLower}/map{x:D2}_{y:D2}.blp",
                $"Textures/Minimap/{map}/map{x}_{y}.blp",
                $"{map}/map{x:D2}_{y:D2}.blp",
                $"{mapLower}/map{x:D2}_{y:D2}.blp",
            ];
            string[] fallbackCandidates =
            [
                $"Textures/Minimap/{map}/map{y:D2}_{x:D2}.blp",
                $"Textures/Minimap/{mapLower}/map{y:D2}_{x:D2}.blp",
                $"Textures/Minimap/{map}/map{y}_{x}.blp",
                $"{map}/map{y:D2}_{x:D2}.blp",
                $"{mapLower}/map{y:D2}_{x:D2}.blp",
            ];

            byte[]? blpBytes = Resolve(primaryCandidates, md5Index, catalog, out _);
            bool swapped = false;
            if (blpBytes is null)
            {
                blpBytes = Resolve(fallbackCandidates, md5Index, catalog, out _);
                swapped = blpBytes is not null;
                if (swapped)
                    Console.Error.WriteLine($"[WARN] tile ({x},{y}): only the swapped-order minimap name exists; using it");
            }
            if (blpBytes is null)
                continue;

            if (swapped)
                swappedFallback++;

            try
            {
                using MemoryStream stream = new(blpBytes, writable: false);
                using BlpFile blp = new(stream);
                using Image<Rgba32> image = blp.GetImage(0);

                if (image.Width != 256 || image.Height != 256)
                {
                    image.Mutate(ctx => ctx.Resize(256, 256));
                }

                string outPath = Path.Combine(outputDir, $"{map}_{x}_{y}.png");
                image.SaveAsPng(outPath);
                extracted++;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"[WARN] Failed decoding tile ({x}, {y}): {ex.Message}");
            }
        }

        Console.WriteLine(
            $"Extracted {extracted} minimap tile(s) for map '{map}' (swapped-name fallback {swappedFallback}).");
    }

    private static byte[]? Resolve(
        string[] plainCandidates,
        Md5TranslateIndex? md5Index,
        IArchiveCatalog catalog,
        out string? resolvedPath)
    {
        resolvedPath = null;
        if (md5Index != null)
        {
            foreach (string plain in plainCandidates)
            {
                foreach (string hash in md5Index.GetHashCandidates(plain))
                {
                    string[] hashPaths =
                    [
                        hash,
                        $"Textures\\Minimap\\{hash}",
                        $"Textures\\Minimap\\{hash}.blp",
                        $"{hash}.blp",
                    ];

                    foreach (string hp in hashPaths)
                    {
                        if (catalog.FileExists(hp))
                        {
                            byte[]? bytes = catalog.ReadFile(hp);
                            if (bytes is { Length: > 0 })
                            {
                                resolvedPath = hp;
                                return bytes;
                            }
                        }
                    }
                }
            }
        }

        foreach (string cand in plainCandidates)
        {
            string diskCand = cand.Replace('/', '\\');
            if (catalog.FileExists(diskCand))
            {
                byte[]? bytes = catalog.ReadFile(diskCand);
                if (bytes is { Length: > 0 })
                {
                    resolvedPath = diskCand;
                    return bytes;
                }
            }
        }

        return null;
    }

    private static string? GetOption(string[] args, string longName, string shortName)
    {
        for (int i = 0; i < args.Length; i++)
        {
            if (string.Equals(args[i], longName, StringComparison.OrdinalIgnoreCase) ||
                string.Equals(args[i], shortName, StringComparison.OrdinalIgnoreCase))
            {
                if (i + 1 < args.Length && !args[i + 1].StartsWith('-'))
                    return args[i + 1];
            }
        }
        return null;
    }
}
