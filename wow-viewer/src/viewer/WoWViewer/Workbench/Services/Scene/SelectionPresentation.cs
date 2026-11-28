namespace WoWViewer;

/// <summary>
/// Immutable view projection of the active scene selection (Spec 286 U3/U4, FR-016/FR-017/FR-018).
/// Built strictly from existing selection state without repicking, disk I/O, or fabricated HP/progress.
/// </summary>
public readonly record struct SelectionPresentation(
    bool HasSelection,
    string SelectionKey,
    string PrimaryTitle,
    string Subtitle,
    string AssetPath,
    SelectionCategoryStyle CategoryStyle,
    bool IsFallbackIdentifier)
{
    public static SelectionPresentation Empty => new(
        HasSelection: false,
        SelectionKey: string.Empty,
        PrimaryTitle: string.Empty,
        Subtitle: string.Empty,
        AssetPath: string.Empty,
        CategoryStyle: SelectionCategoryPolicy.Resolve(null),
        IsFallbackIdentifier: false);

    public static SelectionPresentation FromWorldObject(
        string selectionKey,
        string? displayName,
        string? subname,
        string? modelName,
        string? modelPath,
        string? assetKind,
        bool isNpcSpawn,
        bool isGameObjectSpawn,
        uint? fileDataId = null,
        int uniqueId = 0)
    {
        SelectionCategoryStyle style = SelectionCategoryPolicy.Resolve(
            assetKind,
            modelPath,
            modelName,
            isNpcSpawn,
            isGameObjectSpawn);

        string cleanDisplay = CleanText(displayName);
        bool isFallback = false;
        string primaryTitle;

        if (!string.IsNullOrEmpty(cleanDisplay))
        {
            primaryTitle = cleanDisplay;
        }
        else
        {
            isFallback = true;
            primaryTitle = ResolveAssetFallbackIdentifier(modelName, modelPath, fileDataId, uniqueId);
        }

        string cleanSubname = CleanSubname(subname);
        string subtitle = !string.IsNullOrEmpty(cleanSubname)
            ? $"<{cleanSubname}>  ·  {style.Label}"
            : uniqueId > 0
                ? $"{style.Label}  ·  UID {uniqueId}"
                : style.Label;

        return new SelectionPresentation(
            HasSelection: true,
            SelectionKey: selectionKey ?? string.Empty,
            PrimaryTitle: primaryTitle,
            Subtitle: subtitle,
            AssetPath: modelPath?.Trim() ?? string.Empty,
            CategoryStyle: style,
            IsFallbackIdentifier: isFallback);
    }

    public static SelectionPresentation FromNamedTarget(
        string selectionKey,
        string assetKind,
        string? title,
        string? detail = null,
        string? assetPath = null)
    {
        SelectionCategoryStyle style = SelectionCategoryPolicy.Resolve(assetKind, assetPath, title);
        string cleanTitle = CleanText(title);
        bool isFallback = string.IsNullOrEmpty(cleanTitle);
        string primary = isFallback
            ? ResolveAssetFallbackIdentifier(null, assetPath, null, 0, assetKind)
            : cleanTitle;

        string cleanDetail = CleanText(detail);
        string subtitle = !string.IsNullOrEmpty(cleanDetail)
            ? $"{style.Label}  ·  {cleanDetail}"
            : style.Label;

        return new SelectionPresentation(
            HasSelection: true,
            SelectionKey: selectionKey ?? string.Empty,
            PrimaryTitle: primary,
            Subtitle: subtitle,
            AssetPath: assetPath?.Trim() ?? string.Empty,
            CategoryStyle: style,
            IsFallbackIdentifier: isFallback);
    }

    public static string ResolveAssetFallbackIdentifier(
        string? modelName,
        string? modelPath,
        uint? fileDataId,
        int uniqueId,
        string? kindFallback = null)
    {
        string cleanModelName = CleanText(modelName);
        if (!string.IsNullOrEmpty(cleanModelName))
            return Path.GetFileName(cleanModelName.Replace('\\', '/'));

        string cleanPath = CleanText(modelPath);
        if (!string.IsNullOrEmpty(cleanPath))
        {
            string fileName = Path.GetFileName(cleanPath.Replace('\\', '/'));
            if (!string.IsNullOrEmpty(fileName))
                return fileName;
        }

        if (fileDataId is > 0)
            return $"FileDataID #{fileDataId.Value}";

        if (uniqueId > 0)
            return $"Placement #{uniqueId}";

        string cleanKind = CleanText(kindFallback);
        return !string.IsNullOrEmpty(cleanKind) ? $"Unnamed {cleanKind}" : "Unnamed Asset";
    }

    private static string CleanText(string? value) =>
        string.IsNullOrWhiteSpace(value) ? string.Empty : value.Trim();

    private static string CleanSubname(string? subname)
    {
        if (string.IsNullOrWhiteSpace(subname))
            return string.Empty;

        string trimmed = subname.Trim();
        if (string.Equals(trimmed, "NULL", StringComparison.OrdinalIgnoreCase)
            || string.Equals(trimmed, "<NULL>", StringComparison.OrdinalIgnoreCase))
        {
            return string.Empty;
        }

        return trimmed;
    }
}
