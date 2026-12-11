using System.Buffers.Binary;
using System.IO;
using System.Security.Cryptography;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Provenance class of the terrain source used for one harvested tile. Ledger-backed rows are either
/// the loose original-development ADT (self-donor) or a real approved-client donor ADT; the two
/// fallback classes read a real on-disk ADT when no ledger row passes the tolerance gate.
/// </summary>
public enum TerrainHarvestSource
{
    OriginalDevelopment,
    Donor,
    GhostLowRes,
    GeneratedWdlMprr,
}

/// <summary>
/// Provenance carried from the chosen cell-ledger row, or synthesized for a fallback ADT source.
/// </summary>
public sealed record TerrainHarvestEvidence(
    double Ssd,
    double WdlDeltaYd,
    string Transform,
    int WindowX,
    int WindowY,
    string VirtualPath,
    string ArchivePath,
    string DonorMap,
    string DonorBuild,
    bool Exact);

/// <summary>
/// One read-only terrain candidate: a development-frame 257x257 absolute-Z lattice, the matching
/// 256-chunk MCNR byte payload, deterministic hashes and provenance. No merged ADT is produced here;
/// US2 owns the merge step.
/// </summary>
public sealed record TerrainHarvestCandidate(
    string Tile,
    TerrainHarvestSource Source,
    TerrainHarvestEvidence Evidence,
    float[,] Height257,
    byte[] McnrBytes,
    string LatticeSha256,
    string McnrSha256,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Epic 311 T015 (US1, MVP): resolves one development tile to a real terrain source and emits
/// candidate data only. Reuses <see cref="ApprovedClientAdtAdapter"/> for ledger resolution and
/// <see cref="MuseumPm4MapMerger.ReadDevelopmentAdtHeight257"/> for fallback ADTs; MCNR bytes come
/// from <see cref="DonorHeight257Sampler.SampleTile"/>. This lane never calls a writer and never
/// touches an output ADT set.
/// </summary>
public static class TerrainHarvestLane
{
    public const int LatticeFloatCount = DonorHeight257Sampler.DenseSize * DonorHeight257Sampler.DenseSize; // 66,049
    public const int McnrTotalByteCount = DonorHeight257Sampler.ChunkCount * DonorHeight257Sampler.McnrByteCount; // 114,688

    private const string SelfDonorMap = "development";
    private const string SelfDonorBuild = "original-development";

    /// <summary>
    /// Resolves one tile in priority order: (1) best cell-ledger row via the approved adapter,
    /// (2) a non-empty <c>{map}_{tile}.adt</c> at the ghost directory root, (3) the same file in the
    /// generated WDL+MPRR directory, (4) throw. Client roots are runtime arguments, never defaults.
    /// </summary>
    public static TerrainHarvestCandidate Harvest(
        string tile,
        string ledgerPath,
        string clientRoot,
        string baseDirectory,
        string? ghostDirectory,
        string? generatedDirectory,
        double toleranceYd = 133.0,
        string map = "development")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(tile);
        ArgumentException.ThrowIfNullOrWhiteSpace(ledgerPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(clientRoot);
        ArgumentException.ThrowIfNullOrWhiteSpace(baseDirectory);

        float[,] height257;
        TerrainHarvestSource source;
        TerrainHarvestEvidence evidence;
        var warnings = new List<string>();

        // Try every ledger row in preference order. The best row is often a self-donor whose anchor
        // ADT is missing or zero-byte in the base corpus (342 of 1,225 root ADTs are empty); fall
        // back to the next real donor row from the same ledger rather than failing the tile.
        DonorLedgerRow? row = null;
        DonorAdtSample? sample = null;
        foreach (DonorLedgerRow candidate in ApprovedClientAdtAdapter.SelectRowsForTile(ledgerPath, tile, toleranceYd))
        {
            try
            {
                sample = ApprovedClientAdtAdapter.ResolveAndSample(
                    candidate, clientRoot, baseDirectory, invertLedgerTransform: true);
                row = candidate;
                break;
            }
            catch (Exception ex) when (ex is FileNotFoundException or InvalidOperationException or IOException)
            {
                warnings.Add($"tile '{tile}': ledger row donorMap='{candidate.DonorMap}' window=({candidate.WindowX},{candidate.WindowY}) "
                             + $"unresolvable ({ex.GetType().Name}); trying next row.");
            }
        }

        if (row is not null && sample is not null)
        {
            height257 = sample.Height257;
            source = IsSelfDonor(row)
                ? TerrainHarvestSource.OriginalDevelopment
                : TerrainHarvestSource.Donor;
            evidence = new TerrainHarvestEvidence(
                row.Ssd,
                row.WdlDeltaYd,
                row.Transform,
                row.WindowX,
                row.WindowY,
                sample.VirtualPath,
                sample.ArchivePath,
                sample.DonorMap,
                sample.DonorBuild,
                row.Exact);
        }
        else
        {
            string adtName = $"{map}_{tile}.adt";
            string? ghostPath = FindNonEmptyAdt(ghostDirectory, adtName);
            if (ghostPath is not null)
            {
                height257 = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(ghostPath);
                source = TerrainHarvestSource.GhostLowRes;
                evidence = FallbackEvidence(map, "ghost-low-res", ghostPath, "<loose-ghost-adt>");
                warnings.Add($"tile '{tile}': no cell-ledger row within {toleranceYd:0.##} yd; "
                             + $"used ghost low-res ADT '{ghostPath}'.");
            }
            else
            {
                string? generatedPath = FindNonEmptyAdt(generatedDirectory, adtName);
                if (generatedPath is not null)
                {
                    height257 = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(generatedPath);
                    source = TerrainHarvestSource.GeneratedWdlMprr;
                    evidence = FallbackEvidence(map, "generated-wdl-mprr", generatedPath, "<generated-adt>");
                    warnings.Add($"tile '{tile}': no cell-ledger row and no ghost ADT; "
                                 + $"used generated WDL+MPRR ADT '{generatedPath}'.");
                }
                else
                {
                    throw new InvalidOperationException(
                        $"No terrain source for tile '{tile}': no cell-ledger row with wdlDeltaYd <= "
                        + $"{toleranceYd:0.##} in '{ledgerPath}', no non-empty '{adtName}' in ghost directory "
                        + $"'{ghostDirectory ?? "<not supplied>"}', and no non-empty '{adtName}' in generated "
                        + $"directory '{generatedDirectory ?? "<not supplied>"}'.");
                }
            }
        }

        byte[] mcnrBytes = BuildMcnrBytes(height257);
        return new TerrainHarvestCandidate(
            tile,
            source,
            evidence,
            height257,
            mcnrBytes,
            ComputeLatticeSha256(height257),
            Hex(SHA256.HashData(mcnrBytes)),
            warnings);
    }

    /// <summary>
    /// Concatenates the 256 chunk MCNR payloads (448 bytes each) in chunk-major (ChunkY, ChunkX)
    /// order into a single 114,688-byte array. Pure computation; no client root or ADT write.
    /// </summary>
    public static byte[] BuildMcnrBytes(float[,] height257)
    {
        DonorSampledTile sampled = DonorHeight257Sampler.SampleTile(height257);
        var bytes = new byte[McnrTotalByteCount];
        int offset = 0;
        foreach (DonorSampledChunk chunk in sampled.Chunks
                     .OrderBy(static c => c.ChunkY)
                     .ThenBy(static c => c.ChunkX))
        {
            if (chunk.Normals.Length != DonorHeight257Sampler.McnrByteCount)
                throw new InvalidOperationException(
                    $"Chunk ({chunk.ChunkX},{chunk.ChunkY}) returned {chunk.Normals.Length} MCNR bytes; "
                    + $"expected {DonorHeight257Sampler.McnrByteCount}.");
            chunk.Normals.CopyTo(bytes, offset);
            offset += DonorHeight257Sampler.McnrByteCount;
        }

        if (offset != McnrTotalByteCount)
            throw new InvalidOperationException(
                $"Expected {McnrTotalByteCount} MCNR bytes, produced {offset}.");
        return bytes;
    }

    /// <summary>
    /// SHA-256 over the 257x257 lattice serialized row-major as little-endian IEEE-754 bit patterns
    /// (<see cref="BitConverter.SingleToInt32Bits"/>). Pure computation; no client root or ADT write.
    /// </summary>
    public static string ComputeLatticeSha256(float[,] height257)
    {
        if (height257.GetLength(0) != DonorHeight257Sampler.DenseSize
            || height257.GetLength(1) != DonorHeight257Sampler.DenseSize)
            throw new ArgumentException(
                $"Expected a {DonorHeight257Sampler.DenseSize}x{DonorHeight257Sampler.DenseSize} lattice.",
                nameof(height257));

        var bytes = new byte[LatticeFloatCount * sizeof(float)];
        int offset = 0;
        for (int y = 0; y < DonorHeight257Sampler.DenseSize; y++)
        {
            for (int x = 0; x < DonorHeight257Sampler.DenseSize; x++)
            {
                BinaryPrimitives.WriteInt32LittleEndian(
                    bytes.AsSpan(offset, sizeof(float)),
                    BitConverter.SingleToInt32Bits(height257[y, x]));
                offset += sizeof(float);
            }
        }
        return Hex(SHA256.HashData(bytes));
    }

    private static bool IsSelfDonor(DonorLedgerRow row)
        => string.Equals(row.DonorMap, SelfDonorMap, StringComparison.OrdinalIgnoreCase)
           && string.Equals(row.DonorBuild, SelfDonorBuild, StringComparison.OrdinalIgnoreCase);

    private static string? FindNonEmptyAdt(string? directory, string fileName)
    {
        if (string.IsNullOrWhiteSpace(directory)) return null;
        string path = Path.Combine(directory, fileName);
        return File.Exists(path) && new FileInfo(path).Length > 0 ? path : null;
    }

    private static TerrainHarvestEvidence FallbackEvidence(string map, string build, string path, string archive)
        => new(0d, 0d, "identity", 0, 0, path, archive, map, build, false);

    private static string Hex(byte[] hash) => Convert.ToHexString(hash).ToLowerInvariant();
}
