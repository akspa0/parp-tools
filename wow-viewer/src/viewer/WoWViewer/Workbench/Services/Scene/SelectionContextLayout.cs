using System.Numerics;

namespace WoWViewer;

/// <summary>
/// Pure geometry and text-fitting policy for the top-middle viewport contextual selection bar
/// (Spec 286 U3, FR-016/FR-018).
/// </summary>
public static class SelectionContextLayout
{
    public const float TopInset = 10f;
    public const float HorizontalMargin = 12f;
    public const float PaddingX = 14f;
    public const float PaddingY = 7f;
    public const float LineGap = 2f;
    public const float MinBarWidth = 180f;
    public const float MaxBarWidth = 560f;
    public const int DefaultMaxTitleChars = 56;

    /// <summary>
    /// Computes a viewport-centered top-middle rectangle bounded inside both the active scene
    /// viewport and the overall client display area.
    /// </summary>
    public static UiRect ComputeHeaderRect(
        UiRect sceneViewport,
        Vector2 displaySize,
        float scale,
        Vector2 measuredTitleSize,
        Vector2 measuredSubtitleSize)
    {
        float effectiveScale = float.IsFinite(scale) && scale > 0f ? scale : 1f;
        if (sceneViewport.Width <= 0f || sceneViewport.Height <= 0f || displaySize.X <= 0f || displaySize.Y <= 0f)
            return new UiRect(0f, 0f, 0f, 0f);

        float margin = HorizontalMargin * effectiveScale;
        float padX = PaddingX * effectiveScale;
        float padY = PaddingY * effectiveScale;
        float gap = measuredSubtitleSize.Y > 0f ? LineGap * effectiveScale : 0f;

        float availableViewportWidth = MathF.Max(1f, sceneViewport.Width - margin * 2f);
        float availableDisplayWidth = MathF.Max(1f, displaySize.X - margin * 2f);
        float maxAllowedWidth = MathF.Min(MaxBarWidth * effectiveScale, MathF.Min(availableViewportWidth, availableDisplayWidth));
        float minAllowedWidth = MathF.Min(MinBarWidth * effectiveScale, maxAllowedWidth);

        float contentWidth = MathF.Max(measuredTitleSize.X, measuredSubtitleSize.X) + padX * 2f;
        float width = Math.Clamp(contentWidth, minAllowedWidth, maxAllowedWidth);

        float contentHeight = measuredTitleSize.Y + gap + measuredSubtitleSize.Y + padY * 2f;
        float maxAllowedHeight = MathF.Max(1f, MathF.Min(sceneViewport.Height - margin, displaySize.Y - margin));
        float height = Math.Clamp(contentHeight, 1f, maxAllowedHeight);

        float centerX = sceneViewport.X + sceneViewport.Width * 0.5f;
        float x = centerX - width * 0.5f;
        float minX = MathF.Max(margin * 0.5f, sceneViewport.X + margin * 0.5f);
        float maxX = MathF.Min(displaySize.X - width - margin * 0.5f, sceneViewport.X + sceneViewport.Width - width - margin * 0.5f);
        if (maxX >= minX)
            x = Math.Clamp(x, minX, maxX);
        else
            x = Math.Clamp(x, 0f, MathF.Max(0f, displaySize.X - width));

        float y = sceneViewport.Y + TopInset * effectiveScale;
        float maxY = MathF.Max(0f, MathF.Min(displaySize.Y - height, sceneViewport.Y + sceneViewport.Height - height));
        y = Math.Clamp(y, 0f, maxY);

        return new UiRect(x, y, width, height);
    }

    /// <summary>
    /// Middle-truncates overly long titles or asset paths so both prefix and distinguishing suffix remain readable.
    /// </summary>
    public static string TruncateMiddle(string? text, int maxChars = DefaultMaxTitleChars)
    {
        if (string.IsNullOrEmpty(text))
            return string.Empty;

        int cap = Math.Max(12, maxChars);
        if (text.Length <= cap)
            return text;

        int head = (cap - 3) / 2 + ((cap - 3) % 2);
        int tail = (cap - 3) / 2;
        return string.Concat(text.AsSpan(0, head), "...", text.AsSpan(text.Length - tail, tail));
    }
}
