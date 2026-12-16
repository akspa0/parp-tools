using Parquet;
using Parquet.Data;
using Parquet.Schema;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Spec 319 FR-7 provenance manifest for the <c>development-chunk-stitch</c> assembly
/// (data-model.md <c>RemixManifest</c>): one row per placed tile plus one row per chunk,
/// every chunk naming its donor source (rev/map/tile/chunk + score) or its hole marker.
/// Mirrors <c>DevelopmentRebuildManifest</c>'s Parquet writing pattern. No run header and
/// no timestamps: identical plans must produce byte-identical manifests (two-run SHA-256).
/// </summary>
internal static class RemixStitchManifest
{
    private static readonly ParquetSchema Schema = new(
        new DataField<string>("row_kind"),
        new DataField<int>("tile_x"),
        new DataField<int>("tile_y"),
        new DataField<int>("chunk_x"),
        new DataField<int>("chunk_y"),
        new DataField<string>("verdict"),
        new DataField<string?>("donor_rev"),
        new DataField<string?>("donor_map"),
        new DataField<int?>("donor_tile_x"),
        new DataField<int?>("donor_tile_y"),
        new DataField<int?>("donor_chunk_x"),
        new DataField<int?>("donor_chunk_y"),
        new DataField<float?>("score"),
        new DataField<string?>("hole_reason"),
        new DataField<string>("adt_sha256"));

    internal sealed record ManifestRow(
        string RowKind,
        int TileX,
        int TileY,
        int ChunkX,
        int ChunkY,
        string Verdict,
        string? DonorRev,
        string? DonorMap,
        int? DonorTileX,
        int? DonorTileY,
        int? DonorChunkX,
        int? DonorChunkY,
        float? Score,
        string? HoleReason,
        string AdtSha256);

    public static void Write(string path, IReadOnlyList<ManifestRow> rows)
    {
        ArgumentNullException.ThrowIfNull(rows);
        string? directory = Path.GetDirectoryName(path);
        if (!string.IsNullOrWhiteSpace(directory))
            Directory.CreateDirectory(directory);

        using FileStream stream = File.Create(path);
        using ParquetWriter writer = ParquetWriter.CreateAsync(Schema, stream).GetAwaiter().GetResult();
        using ParquetRowGroupWriter group = writer.CreateRowGroup();

        WriteColumn(group, "row_kind", rows.Select(r => r.RowKind).ToArray());
        WriteColumn(group, "tile_x", rows.Select(r => r.TileX).ToArray());
        WriteColumn(group, "tile_y", rows.Select(r => r.TileY).ToArray());
        WriteColumn(group, "chunk_x", rows.Select(r => r.ChunkX).ToArray());
        WriteColumn(group, "chunk_y", rows.Select(r => r.ChunkY).ToArray());
        WriteColumn(group, "verdict", rows.Select(r => r.Verdict).ToArray());
        WriteColumn(group, "donor_rev", rows.Select(r => r.DonorRev).ToArray());
        WriteColumn(group, "donor_map", rows.Select(r => r.DonorMap).ToArray());
        WriteColumn(group, "donor_tile_x", rows.Select(r => r.DonorTileX).ToArray());
        WriteColumn(group, "donor_tile_y", rows.Select(r => r.DonorTileY).ToArray());
        WriteColumn(group, "donor_chunk_x", rows.Select(r => r.DonorChunkX).ToArray());
        WriteColumn(group, "donor_chunk_y", rows.Select(r => r.DonorChunkY).ToArray());
        WriteColumn(group, "score", rows.Select(r => r.Score).ToArray());
        WriteColumn(group, "hole_reason", rows.Select(r => r.HoleReason).ToArray());
        WriteColumn(group, "adt_sha256", rows.Select(r => r.AdtSha256).ToArray());
    }

    private static void WriteColumn(ParquetRowGroupWriter group, string fieldName, Array data)
    {
        DataField field = Schema.GetDataFields().First(f => f.Name == fieldName);
        group.WriteColumnAsync(new DataColumn(field, data)).GetAwaiter().GetResult();
    }
}
