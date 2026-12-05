namespace WowViewer.Core.IO.PM4Investigation;

/// <summary>
/// Converts between file-order tile labels (<c>33_38</c>) and viewer-order coordinates
/// (<c>(38,33)</c>). The swap is a known defect source and is validated explicitly.
/// </summary>
public static class TileCoordinateMap
{
    public static bool TryParse(string tileLabel, out int fileX, out int fileY, out int viewerX, out int viewerY)
    {
        fileX = fileY = viewerX = viewerY = -1;
        if (string.IsNullOrWhiteSpace(tileLabel))
            return false;

        string[] parts = tileLabel.Trim().Split('_');
        if (parts.Length != 2 || !int.TryParse(parts[0], out fileX) || !int.TryParse(parts[1], out fileY))
        {
            fileX = fileY = -1;
            return false;
        }

        if (fileX < 0 || fileY < 0)
        {
            fileX = fileY = -1;
            return false;
        }

        viewerX = fileY;
        viewerY = fileX;
        return true;
    }

    public static string FileName(string mapName, int fileX, int fileY, string extension)
        => $"{mapName}_{fileX}_{fileY}.{extension.TrimStart('.')}";

    /// <summary>True when the witness coordinates are the exact swap of its label.</summary>
    public static bool IsConsistent(string tileLabel, int viewerX, int viewerY)
        => TryParse(tileLabel, out _, out _, out int expectedX, out int expectedY)
           && expectedX == viewerX && expectedY == viewerY;
}
