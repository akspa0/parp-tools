using WowViewer.Core.IO.Dbc;

namespace WowViewer.Core.IO.Maps;

/// <summary>Discover map names from metadata, then query the archive for actual root ADTs.</summary>
public static class DonorTileInventory
{
    public static string[] DiscoverMaps(IEnumerable<string> entries)
    {
        const string prefix = @"World\Maps\";
        var names = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string entry in entries)
        {
            string path = entry.Trim().Replace('/', '\\').TrimStart('\\');
            if (!path.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                continue;

            int end = path.IndexOf('\\', prefix.Length);
            if (end <= prefix.Length)
                continue;

            string name = path[prefix.Length..end];
            if (IsDirectoryName(name))
                names.Add(name);
        }
        return names.Order(StringComparer.OrdinalIgnoreCase).ToArray();
    }

    /// <summary>Wrath Map.dbc column 1 is the directory, independent of localized display names.</summary>
    public static IEnumerable<string> ReadMapNames(byte[] dbc)
    {
        var table = DbcReader.Load(dbc);
        if (table.Header.FieldCount < 2 || table.Header.RecordSize < 8 ||
            20L + (long)table.Header.RecordSize * table.Header.RecordCount + table.Header.StringBlockSize > dbc.LongLength)
            throw new InvalidDataException("Incomplete Map.dbc directory table.");

        return Enumerable.Range(0, table.Rows.Count)
            .Select(i => table.GetString(i, 1))
            .Where(IsDirectoryName)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Order(StringComparer.OrdinalIgnoreCase);
    }

    // Listfiles may omit individual tiles. Neither WDT flags nor WDL coverage constrain the probe.
    public static IEnumerable<(string Map, int X, int Y, string Path)> Enumerate(
        IEnumerable<string> maps, Func<string, bool> exists)
    {
        foreach (string map in maps.Distinct(StringComparer.OrdinalIgnoreCase).Order(StringComparer.OrdinalIgnoreCase))
        {
            if (!IsDirectoryName(map))
                throw new InvalidDataException($"Invalid donor map directory '{map}'.");

            for (int y = 0; y < 64; y++)
            for (int x = 0; x < 64; x++)
            {
                string path = $@"World\Maps\{map}\{map}_{x}_{y}.adt";
                if (exists(path))
                    yield return (map, x, y, path);
            }
        }
    }

    private static bool IsDirectoryName(string name) =>
        !string.IsNullOrWhiteSpace(name) && name is not ("." or "..") && name.IndexOfAny(['/', '\\', ':', '\0']) < 0;
}
