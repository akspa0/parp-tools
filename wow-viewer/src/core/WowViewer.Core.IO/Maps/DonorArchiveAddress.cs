using System.Text.RegularExpressions;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// C# mirror of the Spec 316 donor-archive address grammar
/// (<c><build_id>/<map>/<tile_x>_<tile_y>/<chunk>/<kind>[#<cell>]</c>).
/// The Python <c>harvester.v316.contracts</c> registry is authoritative for the
/// kind set; this type validates syntax and resolves the dense array index only.
/// Contract: <c>wow-viewer/specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md</c>
/// (the address grammar; the Python mirror is <c>harvester/v316/contracts.py</c>).
/// </summary>
public sealed record DonorArchiveAddress
{
    private static readonly Regex BuildIdPattern = new(
        "^[0-9a-z]+(?:_[0-9a-z]+){2,3}$",
        RegexOptions.CultureInvariant | RegexOptions.Compiled);

    public required string BuildId { get; init; }

    public required string Map { get; init; }

    public required int TileX { get; init; }

    public required int TileY { get; init; }

    /// <summary>MCNK index 0..255, or <c>null</c> for tile-level kinds.</summary>
    public int? Chunk { get; init; }

    public required string Kind { get; init; }

    /// <summary>Cell index 0..80 for cell-level kinds, otherwise <c>null</c>.</summary>
    public int? Cell { get; init; }

    public string Tile => $"{TileX}_{TileY}";

    public int? ChunkRow => Chunk is null ? null : Chunk.Value / 16;

    public int? ChunkCol => Chunk is null ? null : Chunk.Value % 16;

    /// <summary>
    /// Resolve the dense array index: <c>[tileY, tileX]</c> for tile-level kinds,
    /// <c>[tileY, tileX, chunk]</c> for chunk-level kinds, plus <c>cell</c> when set.
    /// </summary>
    public int[] ResolveIndex()
    {
        if (Chunk is null)
            return [TileY, TileX];
        if (Cell is null)
            return [TileY, TileX, Chunk.Value];
        return [TileY, TileX, Chunk.Value, Cell.Value];
    }

    public static DonorArchiveAddress Parse(string text)
    {
        if (!TryParse(text, out DonorArchiveAddress? address, out string error))
            throw new FormatException(error);
        return address!;
    }

    public static bool TryParse(
        string? text,
        out DonorArchiveAddress? address,
        out string error)
    {
        address = null;
        error = string.Empty;
        if (string.IsNullOrWhiteSpace(text))
        {
            error = "address must be a non-empty string";
            return false;
        }

        string body = text;
        int? cell = null;
        int hash = text.IndexOf('#');
        if (hash >= 0)
        {
            body = text[..hash];
            string cellText = text[(hash + 1)..];
            if (!int.TryParse(cellText, out int cellValue) || cellValue is < 0 or > 80)
            {
                error = $"cell must be an integer in 0..80, got '{cellText}'";
                return false;
            }
            cell = cellValue;
        }

        string[] parts = body.Split('/');
        if (parts.Length != 5)
        {
            error = "address must have 5 '/'-separated parts " +
                    "(<build>/<map>/<tile>/<chunk>/<kind>)";
            return false;
        }

        string buildId = parts[0];
        if (!BuildIdPattern.IsMatch(buildId))
        {
            error = $"build_id must be canonical underscore form, got '{buildId}'";
            return false;
        }

        string map = parts[1];
        if (!IsSafeComponent(map))
        {
            error = $"map must be a safe path component, got '{map}'";
            return false;
        }

        string[] tileParts = parts[2].Split('_');
        if (tileParts.Length != 2 ||
            !int.TryParse(tileParts[0], out int tileX) ||
            !int.TryParse(tileParts[1], out int tileY) ||
            tileX is < 0 or > 63 || tileY is < 0 or > 63)
        {
            error = $"tile must be <x>_<y> with x,y in 0..63, got '{parts[2]}'";
            return false;
        }

        int? chunk = null;
        string chunkText = parts[3];
        if (chunkText != "-")
        {
            if (chunkText.Contains(','))
            {
                string[] rowCol = chunkText.Split(',');
                if (rowCol.Length != 2 ||
                    !int.TryParse(rowCol[0], out int row) ||
                    !int.TryParse(rowCol[1], out int col) ||
                    row is < 0 or > 15 || col is < 0 or > 15)
                {
                    error = $"chunk row,col must be integers in 0..15, got '{chunkText}'";
                    return false;
                }
                chunk = (row * 16) + col;
            }
            else if (int.TryParse(chunkText, out int chunkIndex) && chunkIndex is >= 0 and <= 255)
            {
                chunk = chunkIndex;
            }
            else
            {
                error = $"chunk must be '-', an index 0..255 or row,col, got '{chunkText}'";
                return false;
            }
        }

        string kind = parts[4];
        if (!IsSafeComponent(kind))
        {
            error = $"kind must be a safe path component, got '{kind}'";
            return false;
        }

        address = new DonorArchiveAddress
        {
            BuildId = buildId,
            Map = map,
            TileX = tileX,
            TileY = tileY,
            Chunk = chunk,
            Kind = kind,
            Cell = cell,
        };
        return true;
    }

    public override string ToString()
    {
        string chunk = Chunk is null ? "-" : Chunk.Value.ToString();
        string suffix = Cell is null ? string.Empty : $"#{Cell.Value}";
        return $"{BuildId}/{Map}/{Tile}/{chunk}/{Kind}{suffix}";
    }

    private static bool IsSafeComponent(string value)
    {
        if (string.IsNullOrEmpty(value) || value != value.Trim() || value.EndsWith('.'))
            return false;
        foreach (char c in value)
        {
            if (c is '/' or '\\' or '<' or '>' or ':' or '"' or '|' or '?' or '*' || char.IsControl(c))
                return false;
        }
        return true;
    }
}
