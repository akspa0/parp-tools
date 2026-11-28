using System.Numerics;

namespace WoWViewer;

/// <summary>
/// Deterministic semantic category classification for contextual selection headers, hover cards,
/// and enabled object bounding boxes (Spec 286 U4, FR-017/FR-018).
/// </summary>
public enum SelectionSemanticCategory
{
    Unknown = 0,
    Tree,
    Wmo,
    WmoDoodad,
    NpcSpawn,
    GameObjectSpawn,
    Pm4,
    Liquid,
    Navigation,
}

/// <summary>
/// Resolved visual style and explicit provenance reason for a scene selection or bounds entry.
/// Emphasis (selected/hovered) stays independent from category color.
/// </summary>
public readonly record struct SelectionCategoryStyle(
    SelectionSemanticCategory Category,
    string Label,
    Vector3 BoundsColor,
    Vector4 HeaderColor,
    string EvidenceReason);

/// <summary>
/// Pure category resolver and shared palette (Spec 286 U4).
/// Never infers tree semantics from M2/MDX/WMO format family alone; requires explicit metadata
/// or bounded client foliage directory/filename conventions, falling back honestly to Unknown.
/// </summary>
public static class SelectionCategoryPolicy
{
    private static readonly string[] TreeDirectorySegments =
    [
        "trees",
        "tree",
        "bushes",
        "shrubs",
        "canopy",
    ];

    private static readonly string[] TreeNameTokens =
    [
        "tree",
        "treecanopy",
        "sapling",
        "evergreen",
        "pine",
        "oak",
        "willow",
        "palm",
        "birch",
        "cypress",
        "redwood",
        "teldrassil",
        "worldtree",
    ];

    public static SelectionCategoryStyle Resolve(
        string? assetKind,
        string? assetPath = null,
        string? modelName = null,
        bool isNpcSpawn = false,
        bool isGameObjectSpawn = false,
        bool colorSpawns = true)
    {
        string kind = assetKind?.Trim() ?? string.Empty;

        if (colorSpawns && (isNpcSpawn || string.Equals(kind, "NPC Spawn", StringComparison.OrdinalIgnoreCase)))
        {
            return new SelectionCategoryStyle(
                SelectionSemanticCategory.NpcSpawn,
                "NPC",
                new Vector3(0.25f, 0.95f, 0.35f),
                new Vector4(0.48f, 0.98f, 0.54f, 1f),
                "Explicit NPC spawn metadata");
        }

        if (colorSpawns && (isGameObjectSpawn || string.Equals(kind, "GameObject Spawn", StringComparison.OrdinalIgnoreCase)))
        {
            return new SelectionCategoryStyle(
                SelectionSemanticCategory.GameObjectSpawn,
                "GameObject",
                new Vector3(1.00f, 0.65f, 0.15f),
                new Vector4(1.00f, 0.78f, 0.32f, 1f),
                "Explicit GameObject spawn metadata");
        }

        if (string.Equals(kind, "PM4", StringComparison.OrdinalIgnoreCase))
        {
            return new SelectionCategoryStyle(
                SelectionSemanticCategory.Pm4,
                "PM4 Surface",
                new Vector3(0.76f, 0.52f, 1.00f),
                new Vector4(1.00f, 0.84f, 0.36f, 1f),
                "Explicit PM4 collision/navigation surface");
        }

        if (string.Equals(kind, "WL liquid", StringComparison.OrdinalIgnoreCase)
            || string.Equals(kind, "Liquid", StringComparison.OrdinalIgnoreCase))
        {
            return new SelectionCategoryStyle(
                SelectionSemanticCategory.Liquid,
                "Liquid",
                new Vector3(0.30f, 0.82f, 1.00f),
                new Vector4(0.60f, 0.90f, 1.00f, 1f),
                "Explicit liquid body metadata");
        }

        if (string.Equals(kind, "Taxi Node", StringComparison.OrdinalIgnoreCase)
            || string.Equals(kind, "Taxi Route", StringComparison.OrdinalIgnoreCase)
            || string.Equals(kind, "Area POI", StringComparison.OrdinalIgnoreCase))
        {
            return new SelectionCategoryStyle(
                SelectionSemanticCategory.Navigation,
                kind,
                new Vector3(0.42f, 0.78f, 1.00f),
                new Vector4(0.72f, 0.90f, 1.00f, 1f),
                $"Explicit {kind} record");
        }

        if (string.Equals(kind, "WMO", StringComparison.OrdinalIgnoreCase))
        {
            return new SelectionCategoryStyle(
                SelectionSemanticCategory.Wmo,
                "WMO",
                new Vector3(0.40f, 0.78f, 1.00f),
                new Vector4(0.78f, 0.92f, 1.00f, 1f),
                "Explicit WMO placement");
        }

        if (TryMatchKnownTree(assetPath, modelName, out string treeReason))
        {
            return new SelectionCategoryStyle(
                SelectionSemanticCategory.Tree,
                "Tree",
                new Vector3(0.28f, 0.84f, 0.38f),
                new Vector4(0.46f, 0.94f, 0.52f, 1f),
                treeReason);
        }

        if (string.Equals(kind, "WMO Doodad", StringComparison.OrdinalIgnoreCase))
        {
            return new SelectionCategoryStyle(
                SelectionSemanticCategory.WmoDoodad,
                "WMO Doodad",
                new Vector3(0.94f, 0.78f, 0.46f),
                new Vector4(0.96f, 0.84f, 0.58f, 1f),
                "Explicit WMO doodad set entry (no tree semantics proven)");
        }

        string fallbackLabel = string.IsNullOrWhiteSpace(kind) ? "Unknown" : $"{kind} (Unknown)";
        return new SelectionCategoryStyle(
            SelectionSemanticCategory.Unknown,
            fallbackLabel,
            new Vector3(0.84f, 0.80f, 0.72f),
            new Vector4(0.92f, 0.95f, 1.00f, 1f),
            "No explicit semantic category metadata; Unknown fallback");
    }

    /// <summary>
    /// Bounded check against explicit client foliage directory segments and tokenized filenames.
    /// Rejects generic M2/MDX/WMO paths and substring false positives such as "street" or "three".
    /// </summary>
    public static bool TryMatchKnownTree(string? assetPath, string? modelName, out string evidenceReason)
    {
        evidenceReason = string.Empty;

        if (!string.IsNullOrWhiteSpace(assetPath))
        {
            string normalized = assetPath.Replace('\\', '/');
            string[] parts = normalized.Split('/', StringSplitOptions.RemoveEmptyEntries);
            // Check directory segments (exclude the final filename segment).
            for (int i = 0; i < parts.Length - 1; i++)
            {
                string segment = parts[i];
                for (int s = 0; s < TreeDirectorySegments.Length; s++)
                {
                    if (string.Equals(segment, TreeDirectorySegments[s], StringComparison.OrdinalIgnoreCase))
                    {
                        evidenceReason = $"Known foliage directory segment '{segment}'";
                        return true;
                    }
                }
            }

            if (parts.Length > 0 && HasTreeToken(Path.GetFileNameWithoutExtension(parts[^1]), out string pathToken))
            {
                evidenceReason = $"Known tree filename token '{pathToken}'";
                return true;
            }
        }

        if (!string.IsNullOrWhiteSpace(modelName))
        {
            string stem = Path.GetFileNameWithoutExtension(modelName.Replace('\\', '/'));
            if (HasTreeToken(stem, out string nameToken))
            {
                evidenceReason = $"Known tree model token '{nameToken}'";
                return true;
            }
        }

        return false;
    }

    private static bool HasTreeToken(string stem, out string matchedToken)
    {
        matchedToken = string.Empty;
        if (string.IsNullOrWhiteSpace(stem))
            return false;

        // Split on '_', '-', '.', digits, and camelCase transitions so "streetlamp" stays one token ("streetlamp")
        // whereas "ElwynnTreeCanopy01" splits into ["Elwynn", "Tree", "Canopy"].
        List<string> tokens = TokenizeIdentifier(stem);
        for (int i = 0; i < tokens.Count; i++)
        {
            string token = tokens[i];
            for (int t = 0; t < TreeNameTokens.Length; t++)
            {
                if (string.Equals(token, TreeNameTokens[t], StringComparison.OrdinalIgnoreCase))
                {
                    matchedToken = token;
                    return true;
                }
            }
        }

        return false;
    }

    private static List<string> TokenizeIdentifier(string value)
    {
        List<string> tokens = [];
        int start = -1;
        for (int i = 0; i < value.Length; i++)
        {
            char c = value[i];
            if (!char.IsLetter(c))
            {
                if (start >= 0)
                {
                    tokens.Add(value[start..i]);
                    start = -1;
                }
                continue;
            }

            if (start < 0)
            {
                start = i;
                continue;
            }

            bool prevLower = char.IsLower(value[i - 1]);
            bool currUpper = char.IsUpper(c);
            bool nextLower = i + 1 < value.Length && char.IsLower(value[i + 1]);
            bool prevUpper = char.IsUpper(value[i - 1]);

            if ((prevLower && currUpper) || (prevUpper && currUpper && nextLower && i - start > 1))
            {
                tokens.Add(value[start..i]);
                start = i;
            }
        }

        if (start >= 0)
            tokens.Add(value[start..]);

        return tokens;
    }
}
