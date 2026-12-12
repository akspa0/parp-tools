using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

/// <summary>
/// Generates a map <c>.wdl</c> from an existing directory of LK <c>.adt</c> files by sampling each
/// ADT's MCVT heights through <see cref="WdlWriter.ExtractTileHeightsFromLk"/> and serializing with
/// <see cref="WdlWriter.Write"/>. This is the C# terrain-to-WDL path; no Python.
/// </summary>
/// <remarks>
/// The client needs a WDL to spawn distant terrain. When a map is rebuilt from donor ADTs the base
/// map may have no WDL, so this command derives one from the rebuilt ADTs themselves. Tile
/// coordinates are parsed from the <c><map>_<x>_<y>.adt</c> filename.
/// </remarks>
internal static class AdtWdlWriterSupport
{
    public static void Run(string[] args)
    {
        string? input = GetOpt(args, "--input", "-i") ?? args.FirstOrDefault(static a => !a.StartsWith('-'));
        string? output = GetOpt(args, "--output", "-o");
        if (string.IsNullOrWhiteSpace(input) || !Directory.Exists(input))
        {
            Console.Error.WriteLine("Error: --input <map-dir> is required (a directory of .adt files).");
            Environment.ExitCode = 1;
            return;
        }

        string mapName = Path.GetFileName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(input)));
        output ??= Path.Combine(input, $"{mapName}.wdl");

        var tiles = new List<WdlHeightTile>();
        int read = 0, skipped = 0;
        foreach (string adtPath in Directory.EnumerateFiles(input, "*.adt").OrderBy(static p => p, StringComparer.Ordinal))
        {
            string stem = Path.GetFileNameWithoutExtension(adtPath);
            string[] parts = stem.Split('_');
            if (parts.Length < 3
                || !int.TryParse(parts[^2], out int tx)
                || !int.TryParse(parts[^1], out int ty))
            {
                Console.Error.WriteLine($"  skip {Path.GetFileName(adtPath)}: cannot parse tile coords from filename");
                skipped++;
                continue;
            }

            try
            {
                byte[] bytes = File.ReadAllBytes(adtPath);
                LkAdtData adt = LkAdtReader.Read(bytes, null, null, tx, ty);
                tiles.Add(WdlWriter.ExtractTileHeightsFromLk(adt));
                read++;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"  skip {Path.GetFileName(adtPath)}: {ex.Message}");
                skipped++;
            }
        }

        WdlWriter.Write(output, tiles);
        Console.WriteLine($"adt wdl: read={read} skipped={skipped} tiles={tiles.Count} -> {Path.GetFullPath(output)}");
    }

    private static string? GetOpt(string[] args, params string[] names)
    {
        for (int i = 0; i < args.Length - 1; i++)
            if (names.Contains(args[i], StringComparer.OrdinalIgnoreCase))
                return args[i + 1];
        return null;
    }
}
