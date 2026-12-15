using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Parquet;
using Parquet.Data;
using Parquet.Schema;

namespace WowViewer.Core.IO.Maps;

/// <summary>Run header for <c>run.json</c> (Spec 317 contracts/rebuild-manifest.md §2).</summary>
public sealed record RebuildRunHeader(
    string RunId,
    string StartedUtc,
    string FinishedUtc,
    string MinimapDirFingerprint,
    string BaseDirFingerprint,
    string ModelRootFingerprint,
    string ModelKey,
    string? SamModelKey,
    string CodeVersion,
    IReadOnlyDictionary<string, string> Arguments,
    IReadOnlyDictionary<string, int> Counts);

/// <summary>One <c>manifest.parquet</c> row (Spec 317 contracts/rebuild-manifest.md §3).</summary>
public sealed record RebuildManifestRow(
    int TileX,
    int TileY,
    string Action,
    string? RegionId,
    string Source,
    string ModelKey,
    float Confidence,
    string CurationVerdict,
    string CurationReason,
    string ObjectMask,
    int ChunksWritten,
    int MissingChunks,
    int DonorChunks,
    int EstimateChunks,
    int PriorChunks,
    float SeamMaxErrorYd,
    bool Mccv,
    bool Textures,
    string AdtSha256,
    string? BaseSha256);

/// <summary>
/// Writes the Spec 317 rebuild manifest: <c>run.json</c> (header) and <c>manifest.parquet</c> (one
/// row per output tile). The Parquet schema is the contract's §3 column set; the writer is the
/// C#-side counterpart of <c>harvester.v317.manifest</c>.
/// </summary>
public static class DevelopmentRebuildManifest
{
    private const string Crockford = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";

    private static readonly ParquetSchema ManifestSchema = new(
        new DataField<int>("tile_x"),
        new DataField<int>("tile_y"),
        new DataField<string>("action"),
        new DataField<string?>("region_id"),
        new DataField<string>("source"),
        new DataField<string>("model_key"),
        new DataField<float>("confidence"),
        new DataField<string>("curation_verdict"),
        new DataField<string>("curation_reason"),
        new DataField<string>("object_mask"),
        new DataField<int>("chunks_written"),
        new DataField<int>("missing_chunks"),
        new DataField<int>("donor_chunks"),
        new DataField<int>("estimate_chunks"),
        new DataField<int>("prior_chunks"),
        new DataField<float>("seam_max_error_yd"),
        new DataField<bool>("mccv"),
        new DataField<bool>("textures"),
        new DataField<string>("adt_sha256"),
        new DataField<string?>("base_sha256"));

    /// <summary>ULID: 10 Crockford chars of millisecond time + 16 chars of randomness.</summary>
    public static string NewRunId()
    {
        ulong timestamp = (ulong)DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        Span<char> result = stackalloc char[26];
        for (int i = 9; i >= 0; i--)
        {
            result[i] = Crockford[(int)(timestamp & 0x1F)];
            timestamp >>= 5;
        }

        Span<byte> random = stackalloc byte[10];
        RandomNumberGenerator.Fill(random);
        for (int i = 0; i < 16; i++)
        {
            int bit = i * 5;
            int value = 0;
            for (int b = 0; b < 5; b++)
            {
                int absolute = bit + b;
                int byteIndex = absolute / 8;
                int bitOffset = 7 - (absolute % 8);
                value = (value << 1) | ((random[byteIndex] >> bitOffset) & 1);
            }
            result[10 + i] = Crockford[value];
        }
        return new string(result);
    }

    /// <summary>Hash of the sorted relative file list + sizes; never an absolute path.</summary>
    public static string DirectoryFingerprint(string path)
    {
        if (!Directory.Exists(path))
            return "missing";
        IEnumerable<string> entries = Directory
            .EnumerateFiles(path, "*", SearchOption.AllDirectories)
            .Select(file =>
                $"{Path.GetRelativePath(path, file).Replace('\\', '/')}:{new FileInfo(file).Length}")
            .OrderBy(entry => entry, StringComparer.Ordinal);
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(string.Join("\n", entries)));
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    public static void WriteRunJson(string path, RebuildRunHeader header)
    {
        ArgumentNullException.ThrowIfNull(header);
        var payload = new
        {
            run_id = header.RunId,
            started_utc = header.StartedUtc,
            finished_utc = header.FinishedUtc,
            minimap_dir_fingerprint = header.MinimapDirFingerprint,
            base_dir_fingerprint = header.BaseDirFingerprint,
            model_root_fingerprint = header.ModelRootFingerprint,
            model_key = header.ModelKey,
            sam_model_key = header.SamModelKey,
            code_version = header.CodeVersion,
            arguments = header.Arguments,
            counts = header.Counts,
        };
        string? directory = Path.GetDirectoryName(path);
        if (!string.IsNullOrWhiteSpace(directory))
            Directory.CreateDirectory(directory);
        File.WriteAllText(
            path,
            JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true }));
    }

    public static void WriteManifestParquet(string path, IReadOnlyList<RebuildManifestRow> rows)
    {
        ArgumentNullException.ThrowIfNull(rows);
        string? directory = Path.GetDirectoryName(path);
        if (!string.IsNullOrWhiteSpace(directory))
            Directory.CreateDirectory(directory);

        using FileStream stream = File.Create(path);
        using ParquetWriter writer = ParquetWriter.CreateAsync(ManifestSchema, stream)
            .GetAwaiter().GetResult();
        using ParquetRowGroupWriter group = writer.CreateRowGroup();

        WriteColumn(group, "tile_x", rows.Select(r => r.TileX).ToArray());
        WriteColumn(group, "tile_y", rows.Select(r => r.TileY).ToArray());
        WriteColumn(group, "action", rows.Select(r => r.Action).ToArray());
        WriteColumn(group, "region_id", rows.Select(r => r.RegionId).ToArray());
        WriteColumn(group, "source", rows.Select(r => r.Source).ToArray());
        WriteColumn(group, "model_key", rows.Select(r => r.ModelKey).ToArray());
        WriteColumn(group, "confidence", rows.Select(r => r.Confidence).ToArray());
        WriteColumn(group, "curation_verdict", rows.Select(r => r.CurationVerdict).ToArray());
        WriteColumn(group, "curation_reason", rows.Select(r => r.CurationReason).ToArray());
        WriteColumn(group, "object_mask", rows.Select(r => r.ObjectMask).ToArray());
        WriteColumn(group, "chunks_written", rows.Select(r => r.ChunksWritten).ToArray());
        WriteColumn(group, "missing_chunks", rows.Select(r => r.MissingChunks).ToArray());
        WriteColumn(group, "donor_chunks", rows.Select(r => r.DonorChunks).ToArray());
        WriteColumn(group, "estimate_chunks", rows.Select(r => r.EstimateChunks).ToArray());
        WriteColumn(group, "prior_chunks", rows.Select(r => r.PriorChunks).ToArray());
        WriteColumn(group, "seam_max_error_yd", rows.Select(r => r.SeamMaxErrorYd).ToArray());
        WriteColumn(group, "mccv", rows.Select(r => r.Mccv).ToArray());
        WriteColumn(group, "textures", rows.Select(r => r.Textures).ToArray());
        WriteColumn(group, "adt_sha256", rows.Select(r => r.AdtSha256).ToArray());
        WriteColumn(group, "base_sha256", rows.Select(r => r.BaseSha256).ToArray());
    }

    private static void WriteColumn(ParquetRowGroupWriter group, string fieldName, Array data)
    {
        DataField field = ManifestSchema.GetDataFields().First(f => f.Name == fieldName);
        group.WriteColumnAsync(new DataColumn(field, data)).GetAwaiter().GetResult();
    }
}
