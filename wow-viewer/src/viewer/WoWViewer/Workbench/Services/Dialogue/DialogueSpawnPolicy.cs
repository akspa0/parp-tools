using System.Text.RegularExpressions;
using WowViewer.Core.Runtime.World;
using WoWViewer.Population;

namespace WoWViewer.Workbench.Services.Dialogue;

/// <summary>
/// Pure spawn-matching, path-discovery, and WoW dialogue text formatting rules shared between
/// <see cref="WorldDialogueService"/>, <see cref="SqlSpawnStreamingService"/>, Inspector payloads,
/// and headless unit tests.
/// </summary>
internal static partial class DialogueSpawnPolicy
{
    [GeneratedRegex(@"\$[Gg]([^:;]+):([^;]+);")]
    private static partial Regex GenderTokenRegex();

    internal static bool TryInferSpawnType(in WorldObjectInstance inst, out WorldSpawnType spawnType)
    {
        if (string.Equals(inst.AssetKind, "NPC Spawn", StringComparison.OrdinalIgnoreCase))
        {
            spawnType = WorldSpawnType.Creature;
            return true;
        }

        if (string.Equals(inst.AssetKind, "GameObject Spawn", StringComparison.OrdinalIgnoreCase))
        {
            spawnType = WorldSpawnType.GameObject;
            return true;
        }

        spawnType = default;
        return false;
    }

    /// <summary>
    /// Matches a selected <see cref="WorldObjectInstance"/> back to its <see cref="WorldSpawnRecord"/>
    /// without failing when canonical model path resolution swaps <c>.mdx</c>, <c>.m2</c>, or <c>.mdl</c>
    /// extensions, and disambiguating Creature vs GameObject GUIDs that share numeric <c>SpawnId</c>s.
    /// </summary>
    internal static bool TryMatchSpawnForInstance(
        in WorldObjectInstance inst,
        IReadOnlyList<WorldSpawnRecord>? cachedSpawns,
        out WorldSpawnRecord? matched,
        bool allowSynthesizedFallback = true)
    {
        bool hasInferredType = TryInferSpawnType(in inst, out WorldSpawnType inferredType);

        // Static ADT MDDF/MODF placements carry neither SpawnId, SpawnEntryId, nor a spawn AssetKind.
        // Never allow their UniqueId to collide with a SQL SpawnId.
        if (!hasInferredType && !inst.SpawnId.HasValue && !inst.SpawnEntryId.HasValue)
        {
            matched = null;
            return false;
        }

        if (cachedSpawns is { Count: > 0 } && inst.SpawnId.HasValue)
        {
            int targetSpawnId = inst.SpawnId.Value;

            if (hasInferredType && inst.SpawnEntryId.HasValue)
            {
                int targetEntryId = inst.SpawnEntryId.Value;
                for (int i = 0; i < cachedSpawns.Count; i++)
                {
                    WorldSpawnRecord candidate = cachedSpawns[i];
                    if (candidate.SpawnId == targetSpawnId
                        && candidate.SpawnType == inferredType
                        && candidate.EntryId == targetEntryId)
                    {
                        matched = candidate;
                        return true;
                    }
                }
            }

            if (hasInferredType)
            {
                for (int i = 0; i < cachedSpawns.Count; i++)
                {
                    WorldSpawnRecord candidate = cachedSpawns[i];
                    if (candidate.SpawnId == targetSpawnId && candidate.SpawnType == inferredType)
                    {
                        matched = candidate;
                        return true;
                    }
                }
            }

            if (inst.SpawnEntryId.HasValue)
            {
                int targetEntryId = inst.SpawnEntryId.Value;
                for (int i = 0; i < cachedSpawns.Count; i++)
                {
                    WorldSpawnRecord candidate = cachedSpawns[i];
                    if (candidate.SpawnId == targetSpawnId && candidate.EntryId == targetEntryId)
                    {
                        matched = candidate;
                        return true;
                    }
                }
            }

            string instStem = Path.GetFileNameWithoutExtension(inst.ModelName ?? string.Empty);
            for (int i = 0; i < cachedSpawns.Count; i++)
            {
                WorldSpawnRecord candidate = cachedSpawns[i];
                if (candidate.SpawnId != targetSpawnId)
                    continue;

                string candidateStem = Path.GetFileNameWithoutExtension(candidate.ModelPath ?? string.Empty);
                if (string.IsNullOrEmpty(candidateStem)
                    || string.IsNullOrEmpty(instStem)
                    || string.Equals(candidateStem, instStem, StringComparison.OrdinalIgnoreCase))
                {
                    matched = candidate;
                    return true;
                }
            }

            for (int i = 0; i < cachedSpawns.Count; i++)
            {
                if (cachedSpawns[i].SpawnId == targetSpawnId)
                {
                    matched = cachedSpawns[i];
                    return true;
                }
            }
        }

        if (allowSynthesizedFallback && inst.SpawnEntryId is > 0)
        {
            matched = new WorldSpawnRecord
            {
                EntryId = inst.SpawnEntryId.Value,
                SpawnId = inst.SpawnId ?? inst.UniqueId,
                SpawnType = hasInferredType ? inferredType : WorldSpawnType.Creature,
                Name = !string.IsNullOrWhiteSpace(inst.DisplayName)
                    ? inst.DisplayName
                    : (!string.IsNullOrWhiteSpace(inst.ModelName) ? inst.ModelName : $"Entry {inst.SpawnEntryId.Value}"),
                Subname = inst.Subname,
                ModelPath = inst.ModelPath,
                DisplayId = inst.DisplayId ?? 0,
                FileDataId = inst.FileDataId,
            };
            return true;
        }

        matched = null;
        return false;
    }

    /// <summary>
    /// Walks ancestor directories from the supplied probe roots (defaulting to current working
    /// directory and application base directory) to locate <c>data/population/{version}</c>
    /// portably across IDE debug outputs, published builds, and repository layouts.
    /// </summary>
    internal static string? ResolvePopulationDatasetRoot(string version, params string?[] probeStarts)
        => ResolvePopulationDatasetRoot(version, includeDefaultRoots: true, probeStarts);

    internal static string? ResolvePopulationDatasetRoot(string version, bool includeDefaultRoots, params string?[] probeStarts)
    {
        if (string.IsNullOrWhiteSpace(version))
            return null;

        foreach (string candidateDir in EnumeratePopulationDirectories(version, probeStarts, includeDefaultRoots))
        {
            if (IsPopulationDatasetDirectory(candidateDir))
                return candidateDir;
        }

        return null;
    }

    /// <summary>
    /// Walks ancestor directories from the supplied probe roots (and by default the current working
    /// directory and application base directory) to locate an <c>alpha-core</c> checkout containing
    /// <c>etc/databases/world</c> and <c>etc/databases/dbc</c>.
    /// </summary>
    internal static string? ResolveAlphaCoreSqlRoot(params string?[] probeStarts)
        => ResolveAlphaCoreSqlRoot(includeDefaultRoots: true, probeStarts);

    internal static string? ResolveAlphaCoreSqlRoot(bool includeDefaultRoots, params string?[] probeStarts)
    {
        var yielded = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string current in EnumerateAncestorDirectories(probeStarts, includeDefaultRoots))
        {
            string[] candidates =
            [
                Path.Combine(current, "external", "alpha-core"),
                Path.Combine(current, "libs", "alpha-core"),
                Path.Combine(current, "wow-viewer", "external", "alpha-core"),
                Path.Combine(current, "wow-viewer", "libs", "alpha-core"),
            ];

            foreach (string candidate in candidates)
            {
                if (yielded.Add(candidate) && IsAlphaCoreSqlRoot(candidate))
                    return candidate;
            }
        }

        return null;
    }

    /// <summary>
    /// Resolves <c>dialogue_flavor.json</c> for <paramref name="version"/> while preserving strict
    /// version isolation (never crossing <c>0.5.3</c> and <c>3.3.5a</c> folders).
    /// </summary>
    internal static string? ResolveFlavorFilePath(string version, string? datasetRoot = null, params string?[] probeStarts)
    {
        if (string.IsNullOrWhiteSpace(version))
            return null;

        if (!string.IsNullOrWhiteSpace(datasetRoot) && !IsConflictingVersionDirectory(datasetRoot, version))
        {
            string direct = Path.Combine(datasetRoot, "dialogue_flavor.json");
            if (File.Exists(direct))
                return Path.GetFullPath(direct);
        }

        IEnumerable<string?> starts = string.IsNullOrWhiteSpace(datasetRoot)
            ? probeStarts
            : new string?[] { datasetRoot }.Concat(probeStarts ?? Array.Empty<string?>());

        foreach (string candidateDir in EnumeratePopulationDirectories(version, starts))
        {
            string candidateFile = Path.Combine(candidateDir, "dialogue_flavor.json");
            if (File.Exists(candidateFile))
                return Path.GetFullPath(candidateFile);
        }

        return null;
    }

    /// <summary>
    /// Replaces WoW server gossip/quest escape tokens (<c>$B</c>, <c>$N</c>, <c>$R</c>, <c>$C</c>,
    /// <c>$Gmale:female;</c>) with readable viewer text.
    /// </summary>
    internal static string FormatDialogueText(string? rawText, string playerName = "Adventurer")
    {
        if (string.IsNullOrWhiteSpace(rawText))
            return string.Empty;

        string text = rawText
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Replace("$B", "\n", StringComparison.Ordinal)
            .Replace("$b", "\n", StringComparison.Ordinal)
            .Replace("$N", playerName, StringComparison.Ordinal)
            .Replace("$n", playerName, StringComparison.Ordinal)
            .Replace("$R", "Traveler", StringComparison.Ordinal)
            .Replace("$r", "traveler", StringComparison.Ordinal)
            .Replace("$C", "Adventurer", StringComparison.Ordinal)
            .Replace("$c", "adventurer", StringComparison.Ordinal);

        text = GenderTokenRegex().Replace(text, "$1/$2");
        return text.Trim();
    }

    private static bool IsConflictingVersionDirectory(string path, string requestedVersion)
    {
        string leaf = Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        if (string.IsNullOrEmpty(leaf))
            return false;

        if (string.Equals(leaf, "0.5.3", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(requestedVersion, "0.5.3", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        if (string.Equals(leaf, "3.3.5a", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(requestedVersion, "3.3.5a", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        return false;
    }

    private static bool IsAlphaCoreSqlRoot(string directory)
    {
        string worldDir = Path.Combine(directory, "etc", "databases", "world");
        string dbcDir = Path.Combine(directory, "etc", "databases", "dbc");
        return Directory.Exists(worldDir) && Directory.Exists(dbcDir);
    }

    private static bool IsPopulationDatasetDirectory(string directory)
    {
        if (!Directory.Exists(directory))
            return false;

        if (File.Exists(Path.Combine(directory, "manifest.json"))
            || File.Exists(Path.Combine(directory, "dialogue_flavor.json")))
        {
            return true;
        }

        try
        {
            return Directory.EnumerateFiles(directory, "map_*.json").Any();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    private static IEnumerable<string> EnumeratePopulationDirectories(
        string version,
        IEnumerable<string?>? probeStarts,
        bool includeDefaultRoots = true)
    {
        var yielded = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (string current in EnumerateAncestorDirectories(probeStarts, includeDefaultRoots))
        {
            string direct = Path.Combine(current, "data", "population", version);
            if (yielded.Add(direct))
                yield return direct;

            string nested = Path.Combine(current, "wow-viewer", "data", "population", version);
            if (yielded.Add(nested))
                yield return nested;
        }
    }

    private static IEnumerable<string> EnumerateAncestorDirectories(
        IEnumerable<string?>? probeStarts,
        bool includeDefaultRoots)
    {
        IEnumerable<string?> starts = probeStarts ?? Array.Empty<string?>();
        if (includeDefaultRoots)
            starts = starts.Concat([Environment.CurrentDirectory, AppContext.BaseDirectory]);

        var seenAncestors = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (string? rawStart in starts)
        {
            if (string.IsNullOrWhiteSpace(rawStart))
                continue;

            string? current;
            try
            {
                current = Path.GetFullPath(rawStart);
            }
            catch
            {
                continue;
            }

            for (int depth = 0; depth <= 8 && !string.IsNullOrEmpty(current); depth++)
            {
                if (seenAncestors.Add(current))
                    yield return current;

                current = Directory.GetParent(current)?.FullName;
            }
        }
    }
}
