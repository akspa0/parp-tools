using DBCD;
using DBCD.Providers;
using WowViewer.Core.IO.Files;

namespace WowViewer.Tool.MinimapLab;

internal sealed record DbcMapEntry(int MapId, string Directory, string DisplayName);

/// <summary>
/// Best-effort <c>Map.dbc</c> reader backed by <see cref="DbClientFileReader"/> and DBCD.
/// Silently returns an empty list if <c>Map.dbc</c> or its DBD definition is unavailable.
/// </summary>
internal static class MapDbcDiscovery
{
    private static readonly string[] DefaultDbcBuilds =
    [
        "3.3.5.12340",
        "3.0.1.8303",
        "0.5.3.3368",
    ];

    public static IReadOnlyList<DbcMapEntry> TryReadMapEntries(
        Func<string, byte[]?> readVirtualFile,
        IArchiveReader fallbackCatalog,
        string? buildVersion)
    {
        string? dbdDir = ResolveDefinitionsDirectory();
        if (string.IsNullOrEmpty(dbdDir))
            return Array.Empty<DbcMapEntry>();

        if (TryReadTableBytes(readVirtualFile, fallbackCatalog, "Map") is null)
            return Array.Empty<DbcMapEntry>();

        List<string> buildsToTry = [];
        if (!string.IsNullOrWhiteSpace(buildVersion))
            buildsToTry.Add(buildVersion.Trim());

        foreach (string fallback in DefaultDbcBuilds)
        {
            if (!buildsToTry.Contains(fallback, StringComparer.OrdinalIgnoreCase))
                buildsToTry.Add(fallback);
        }

        CallbackDbcProvider dbcProvider = new(name => TryReadTableBytes(readVirtualFile, fallbackCatalog, name));
        FilesystemDBDProvider dbdProvider = new(dbdDir);
        DBCD.DBCD dbcd = new(dbcProvider, dbdProvider);

        IDBCDStorage? storage = null;
        foreach (string candidateBuild in buildsToTry)
        {
            storage = TryLoadStorage(dbcd, "Map", candidateBuild, Locale.EnUS)
                ?? TryLoadStorage(dbcd, "Map", candidateBuild, Locale.None);
            if (storage is not null)
                break;
        }

        if (storage is null)
            return Array.Empty<DbcMapEntry>();

        string idCol = FindColumn(storage, ["ID", "Id", "MapID", "MapId", "m_ID"]);
        string nameCol = FindColumn(storage, ["MapName_lang", "MapName", "MapName_Lang", "m_MapName_lang", "Name_lang", "Name"]);

        List<DbcMapEntry> entries = [];
        foreach (int key in storage.Keys)
        {
            dynamic row = storage[key];
            string? dir = Sanitize(TryGetString(row, "Directory"));
            if (string.IsNullOrWhiteSpace(dir))
                continue;

            int id = !string.IsNullOrEmpty(idCol) ? (TryGetInt(row, idCol) ?? key) : key;
            string? name = Sanitize(!string.IsNullOrEmpty(nameCol) ? TryGetString(row, nameCol) : null);
            entries.Add(new DbcMapEntry(id, dir, string.IsNullOrWhiteSpace(name) ? dir : name));
        }

        return entries;
    }

    public static string? ResolveDefinitionsDirectory()
    {
        string baseDir = AppContext.BaseDirectory;
        string[] directCandidates =
        [
            Path.Combine(baseDir, "definitions"),
            Path.Combine(Directory.GetCurrentDirectory(), "definitions"),
        ];

        foreach (string candidate in directCandidates)
        {
            if (File.Exists(Path.Combine(candidate, "Map.dbd")))
                return candidate;
        }

        DirectoryInfo? cursor = new(baseDir);
        for (int depth = 0; depth < 8 && cursor is not null; depth++, cursor = cursor.Parent)
        {
            string libsDbd = Path.Combine(cursor.FullName, "libs", "wowdev", "WoWDBDefs", "definitions");
            if (File.Exists(Path.Combine(libsDbd, "Map.dbd")))
                return libsDbd;
        }

        return null;
    }

    private static byte[]? TryReadTableBytes(
        Func<string, byte[]?> readVirtualFile,
        IArchiveReader fallbackCatalog,
        string tableName)
    {
        foreach (string path in DbClientFileReader.EnumerateTablePaths(tableName))
        {
            byte[]? data = readVirtualFile(path);
            if (data is { Length: > 0 })
                return data;
        }

        return DbClientFileReader.TryReadTable(fallbackCatalog, tableName);
    }

    private static IDBCDStorage? TryLoadStorage(DBCD.DBCD dbcd, string table, string build, Locale locale)
    {
        try
        {
            return dbcd.Load(table, build, locale);
        }
        catch
        {
            return null;
        }
    }

    private static string FindColumn(IDBCDStorage storage, string[] preferred)
    {
        string[] cols = storage.AvailableColumns ?? Array.Empty<string>();
        foreach (string name in preferred)
        {
            string? match = cols.FirstOrDefault(c => string.Equals(c, name, StringComparison.OrdinalIgnoreCase));
            if (!string.IsNullOrEmpty(match))
                return match;
        }

        return string.Empty;
    }

    private static string? TryGetString(dynamic row, string fieldName)
    {
        try
        {
            object? value = row[fieldName];
            return value as string ?? value?.ToString();
        }
        catch
        {
            return null;
        }
    }

    private static int? TryGetInt(dynamic row, string fieldName)
    {
        try
        {
            object? value = row[fieldName];
            return value switch
            {
                int i => i,
                uint u => (int)u,
                short s => s,
                ushort us => us,
                _ => int.TryParse(value?.ToString(), out int parsed) ? parsed : null,
            };
        }
        catch
        {
            return null;
        }
    }

    private static string? Sanitize(string? value)
    {
        if (string.IsNullOrEmpty(value))
            return value;

        int nullIndex = value.IndexOf('\0');
        if (nullIndex >= 0)
            value = value[..nullIndex];

        return new string(value.Where(static c => !char.IsControl(c)).ToArray()).Trim();
    }

    private sealed class CallbackDbcProvider(Func<string, byte[]?> reader) : IDBCProvider
    {
        public Stream StreamForTableName(string tableName, string build)
        {
            byte[]? data = reader(tableName);
            if (data is { Length: > 0 })
                return new MemoryStream(data, writable: false);

            throw new FileNotFoundException($"DBC/DB2 table not found: {tableName}");
        }
    }
}
