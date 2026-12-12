using System.Buffers.Binary;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>
/// Spec 314 S5: applies a T012 donor <c>height_257</c> lattice to a real LK ADT by patching ONLY the
/// 145 MCVT floats and 448 MCNR bytes of each MCNK, behind a propose/apply review gate.
///
/// <para><b>Reuse, not fork.</b> The byte-level write is
/// <see cref="MuseumPm4MapMerger.PatchTileTerrainFromHeight257"/>, which samples the lattice through
/// <see cref="DonorHeight257Sampler.SampleTile"/> and preserves each chunk's own MCNK base height at
/// <c>0x70</c>. This class adds the review artifact, the non-mesh identity assertion and the
/// determinism gate; it never re-implements the writer.</para>
///
/// <para><b>Terrain-only contract.</b> After patching, every top-level chunk other than MCNK and every
/// MCNK byte outside the MCVT/MCNR payloads must be byte-identical to the source ADT. HoleMask, MH2O,
/// MCLQ, MCLY, MCAL, MCSH, MCCV, MDDF, MODF and MTEX are never read or written.</para>
/// </summary>
public static class WdlDonorAdtPatchSupport
{
    public const string Schema = "wdl-donor-adt-patch-v1";
    public const string ReviewFileName = "wdl-donor-patch-review.json";

    public const string DecisionPending = "pending";
    public const string DecisionAccept = "accept";
    public const string DecisionReject = "reject";

    public const string ModePropose = "propose";
    public const string ModeApply = "apply";

    private const int McvtFloatCount = DonorHeight257Sampler.McvtFloatCount; // 145
    private const int McnrByteCount = DonorHeight257Sampler.McnrByteCount;    // 448
    private const int DenseSize = DonorHeight257Sampler.DenseSize;            // 257

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
        ReadCommentHandling = JsonCommentHandling.Disallow,
        AllowTrailingCommas = false,
    };

    private static readonly Regex ShapeRegex = new(
        @"\((?<rows>\d+)\s*,\s*(?<cols>\d+)\s*,?\)", RegexOptions.Compiled);

    // ------------------------------------------------------------------ models

    /// <summary>Source and donor identities recorded in the review file.</summary>
    public sealed record WdlDonorPatchInputs(
        [property: JsonPropertyName("height257Path")] string Height257Path,
        [property: JsonPropertyName("height257Sha256")] string Height257Sha256,
        [property: JsonPropertyName("targetAdtPath")] string TargetAdtPath,
        [property: JsonPropertyName("targetAdtSha256")] string TargetAdtSha256,
        [property: JsonPropertyName("targetAdtBytes")] long TargetAdtBytes,
        [property: JsonPropertyName("donorDescriptor")] string? DonorDescriptor,
        [property: JsonPropertyName("targetDescriptor")] string? TargetDescriptor,
        [property: JsonPropertyName("matchCenteredMaeYd")] double? MatchCenteredMaeYd,
        [property: JsonPropertyName("matchAbsoluteMaeYd")] double? MatchAbsoluteMaeYd,
        [property: JsonPropertyName("matchOffsetYd")] double? MatchOffsetYd,
        [property: JsonPropertyName("matchTransform")] string? MatchTransform,
        [property: JsonPropertyName("matchOffsetCellX")] int? MatchOffsetCellX,
        [property: JsonPropertyName("matchOffsetCellY")] int? MatchOffsetCellY);

    /// <summary>The exact dense → chunk → sample mapping this patch used (relationship map §1.2/§1.4).</summary>
    public sealed record WdlDonorPatchMapping(
        [property: JsonPropertyName("denseSize")] int DenseSize,
        [property: JsonPropertyName("chunksPerAxis")] int ChunksPerAxis,
        [property: JsonPropertyName("mcvtPerChunk")] int McvtPerChunk,
        [property: JsonPropertyName("mcnrBytesPerChunk")] int McnrBytesPerChunk,
        [property: JsonPropertyName("chunkIndexRule")] string ChunkIndexRule,
        [property: JsonPropertyName("outerSampleRule")] string OuterSampleRule,
        [property: JsonPropertyName("innerSampleRule")] string InnerSampleRule,
        [property: JsonPropertyName("mcnrByteRule")] string McnrByteRule,
        [property: JsonPropertyName("baseHeightRule")] string BaseHeightRule,
        [property: JsonPropertyName("kernel")] string Kernel);

    /// <summary>Per-chunk before/after digests and changed counts.</summary>
    public sealed record WdlDonorChunkPatch(
        [property: JsonPropertyName("chunkIndex")] int ChunkIndex,
        [property: JsonPropertyName("chunkX")] int ChunkX,
        [property: JsonPropertyName("chunkY")] int ChunkY,
        [property: JsonPropertyName("beforeSha256")] string BeforeSha256,
        [property: JsonPropertyName("afterSha256")] string AfterSha256,
        [property: JsonPropertyName("mcvtChanged")] int McvtChanged,
        [property: JsonPropertyName("mcnrChanged")] int McnrChanged,
        [property: JsonPropertyName("changed")] bool Changed);

    /// <summary>The review artifact. Deterministic: no timestamps, no dictionary iteration.</summary>
    public sealed record WdlDonorPatchReview(
        [property: JsonPropertyName("schema")] string Schema,
        [property: JsonPropertyName("mode")] string Mode,
        [property: JsonPropertyName("decision")] string Decision,
        [property: JsonPropertyName("map")] string Map,
        [property: JsonPropertyName("tile")] string Tile,
        [property: JsonPropertyName("inputs")] WdlDonorPatchInputs Inputs,
        [property: JsonPropertyName("mapping")] WdlDonorPatchMapping Mapping,
        [property: JsonPropertyName("chunks")] IReadOnlyList<WdlDonorChunkPatch> Chunks,
        [property: JsonPropertyName("chunksChanged")] int ChunksChanged,
        [property: JsonPropertyName("chunksKept")] int ChunksKept,
        [property: JsonPropertyName("mcvtChangedTotal")] int McvtChangedTotal,
        [property: JsonPropertyName("mcnrChangedTotal")] int McnrChangedTotal,
        [property: JsonPropertyName("nonMeshIdentity")] bool NonMeshIdentity,
        [property: JsonPropertyName("nonMeshViolations")] IReadOnlyList<string> NonMeshViolations,
        [property: JsonPropertyName("outputAdtPath")] string? OutputAdtPath,
        [property: JsonPropertyName("outputAdtSha256")] string? OutputAdtSha256,
        [property: JsonPropertyName("warnings")] IReadOnlyList<string> Warnings)
    {
        public static string ToJson(WdlDonorPatchReview review)
            => JsonSerializer.Serialize(review, JsonOptions);

        public static WdlDonorPatchReview? FromJson(string json)
            => JsonSerializer.Deserialize<WdlDonorPatchReview>(json, JsonOptions);
    }

    /// <summary>Inputs for one propose or apply run.</summary>
    public sealed record WdlDonorPatchOptions
    {
        public required string Height257Path { get; init; }
        public required string TargetAdtPath { get; init; }
        public required string OutputDirectory { get; init; }
        public string Map { get; init; } = "development";
        public string Tile { get; init; } = "0_0";
        public string? DonorDescriptor { get; init; }
        public string? TargetDescriptor { get; init; }
        public double? MatchCenteredMaeYd { get; init; }
        public double? MatchAbsoluteMaeYd { get; init; }
        public double? MatchOffsetYd { get; init; }
        public string? MatchTransform { get; init; }
        public int? MatchOffsetCellX { get; init; }
        public int? MatchOffsetCellY { get; init; }
        /// <summary>Review file to read on apply; defaults to <c><out>/wdl-donor-patch-review.json</c>.</summary>
        public string? ReviewPath { get; init; }
        /// <summary>Operator acceptance. Without it an apply of a pending review writes nothing.</summary>
        public bool Accept { get; init; }
    }

    // ------------------------------------------------------------------ public API

    /// <summary>
    /// Reads a T012 <c>height_257.npy</c> (float32 or float64, C order, 2-D) into a
    /// <c>[257,257]</c> lattice. Mirrors <c>WowViewer.Tool.Converter.NpyFloatArrayReader</c>, which is
    /// <c>internal</c> to the Converter tool and therefore not referenceable from this assembly.
    /// </summary>
    public static float[,] ReadHeight257Npy(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        byte[] data = File.ReadAllBytes(path);
        if (data.Length < 10
            || data[0] != 0x93 || data[1] != (byte)'N' || data[2] != (byte)'U'
            || data[3] != (byte)'M' || data[4] != (byte)'P' || data[5] != (byte)'Y')
        {
            throw new InvalidDataException("The supplied file is not a valid NumPy .npy payload.");
        }

        byte major = data[6];
        int headerLength;
        int headerOffset;
        switch (major)
        {
            case 1:
                headerLength = BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(8, 2));
                headerOffset = 10;
                break;
            case 2:
            case 3:
                headerLength = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(8, 4)));
                headerOffset = 12;
                break;
            default:
                throw new InvalidDataException($"Unsupported NumPy header version {major}.{data[7]}.");
        }

        if (headerOffset + headerLength > data.Length)
            throw new InvalidDataException("NumPy header overruns the available payload.");

        string header = Encoding.ASCII.GetString(data, headerOffset, headerLength);
        if (header.Contains("'fortran_order': True", StringComparison.Ordinal)
            || header.Contains("\"fortran_order\": True", StringComparison.Ordinal))
        {
            throw new InvalidDataException("Fortran-order NumPy arrays are not supported.");
        }

        Match shape = ShapeRegex.Match(header);
        if (!shape.Success)
            throw new InvalidDataException("NumPy array shape is missing or unsupported.");

        int rows = int.Parse(shape.Groups["rows"].Value, CultureInfo.InvariantCulture);
        int cols = int.Parse(shape.Groups["cols"].Value, CultureInfo.InvariantCulture);
        if (rows != DenseSize || cols != DenseSize)
            throw new InvalidDataException($"Expected a {DenseSize}x{DenseSize} height lattice, found {rows}x{cols}.");

        string descr = ReadDescr(header);
        int dataOffset = headerOffset + headerLength;
        int elementCount = checked(rows * cols);
        var lattice = new float[rows, cols];

        switch (descr)
        {
            case "<f4":
                if (dataOffset + (elementCount * sizeof(float)) > data.Length)
                    throw new InvalidDataException("NumPy float32 payload is truncated.");
                for (int index = 0; index < elementCount; index++)
                {
                    lattice[index / cols, index % cols] =
                        BinaryPrimitives.ReadSingleLittleEndian(data.AsSpan(dataOffset + (index * sizeof(float)), sizeof(float)));
                }
                break;

            case "<f8":
                if (dataOffset + (elementCount * sizeof(double)) > data.Length)
                    throw new InvalidDataException("NumPy float64 payload is truncated.");
                for (int index = 0; index < elementCount; index++)
                {
                    lattice[index / cols, index % cols] =
                        (float)BinaryPrimitives.ReadDoubleLittleEndian(data.AsSpan(dataOffset + (index * sizeof(double)), sizeof(double)));
                }
                break;

            default:
                throw new InvalidDataException($"Unsupported NumPy dtype '{descr}'. Expected '<f4' or '<f8'.");
        }

        return lattice;
    }

    /// <summary>
    /// Propose: computes the patch, writes the review JSON and <b>zero</b> ADTs. The patched bytes are
    /// produced through the existing writer into a transient <c>.bin</c> under
    /// <c><out>/tmp</c> and deleted before returning.
    /// </summary>
    public static WdlDonorPatchReview Propose(WdlDonorPatchOptions options)
        => Propose(options, ReadHeight257Npy(options.Height257Path));

    /// <summary>Propose with an already-parsed lattice (the CLI reads it via <c>NpyFloatArrayReader</c>).</summary>
    public static WdlDonorPatchReview Propose(WdlDonorPatchOptions options, float[,] height257)
    {
        ArgumentNullException.ThrowIfNull(options);
        ValidateLattice(height257);

        Directory.CreateDirectory(options.OutputDirectory);
        string tmpDir = Path.Combine(options.OutputDirectory, "tmp");
        Directory.CreateDirectory(tmpDir);
        string staging = Path.Combine(tmpDir, $"{options.Map}_{options.Tile}.patch.bin");

        byte[] source = File.ReadAllBytes(options.TargetAdtPath);
        byte[] patched;
        var warnings = new List<string>();
        try
        {
            MuseumPm4MapMerger.PatchTileTerrainFromHeight257(
                options.TargetAdtPath, height257, staging, warnings);
            patched = File.ReadAllBytes(staging);
        }
        finally
        {
            if (File.Exists(staging)) File.Delete(staging);
        }

        WdlDonorPatchReview review = BuildReview(
            options, height257, source, patched, warnings,
            mode: ModePropose,
            decision: DecisionPending,
            outputAdtPath: null,
            outputAdtSha256: null);

        WriteReview(ResolveReviewPath(options), review);
        return review;
    }

    /// <summary>
    /// Apply: reads the review file, refuses unless the decision is <c>accept</c> (or
    /// <see cref="WdlDonorPatchOptions.Accept"/> is set), re-verifies both input identities, re-runs the
    /// deterministic patch, asserts the per-chunk after-digests match the review, and only then writes
    /// the patched ADT.
    /// </summary>
    public static WdlDonorPatchReview Apply(WdlDonorPatchOptions options)
        => Apply(options, ReadHeight257Npy(options.Height257Path));

    /// <summary>Apply with an already-parsed lattice.</summary>
    public static WdlDonorPatchReview Apply(WdlDonorPatchOptions options, float[,] height257)
    {
        ArgumentNullException.ThrowIfNull(options);
        ValidateLattice(height257);

        string reviewPath = ResolveReviewPath(options);
        if (!File.Exists(reviewPath))
            throw new InvalidOperationException($"Review file not found: {reviewPath}");

        WdlDonorPatchReview? existing = WdlDonorPatchReview.FromJson(File.ReadAllText(reviewPath));
        if (existing is null)
            throw new InvalidDataException($"Review file is not parseable: {reviewPath}");
        if (!string.Equals(existing.Schema, Schema, StringComparison.Ordinal))
            throw new InvalidDataException($"Review schema mismatch: expected '{Schema}', got '{existing.Schema}'.");
        if (existing.Inputs is null || existing.Chunks is null)
            throw new InvalidDataException($"Review file is missing inputs or chunks: {reviewPath}");

        string decision = options.Accept ? DecisionAccept : existing.Decision;
        if (!string.Equals(decision, DecisionAccept, StringComparison.Ordinal))
        {
            throw new InvalidOperationException(
                $"Review decision is '{existing.Decision}'; apply writes nothing unless it is '{DecisionAccept}'.");
        }

        // Identity gate: the review must describe exactly the bytes we are about to patch.
        string heightSha = Sha256File(options.Height257Path);
        string targetSha = Sha256File(options.TargetAdtPath);
        if (!string.Equals(heightSha, existing.Inputs.Height257Sha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("height_257 SHA-256 does not match the reviewed input.");
        if (!string.Equals(targetSha, existing.Inputs.TargetAdtSha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("target ADT SHA-256 does not match the reviewed input.");

        Directory.CreateDirectory(options.OutputDirectory);
        string outputAdt = Path.Combine(options.OutputDirectory, $"{options.Map}_{options.Tile}.adt");

        byte[] source = File.ReadAllBytes(options.TargetAdtPath);
        var warnings = new List<string>();
        MuseumPm4MapMerger.PatchTileTerrainFromHeight257(
            options.TargetAdtPath, height257, outputAdt, warnings);

        byte[] patched = File.ReadAllBytes(outputAdt);
        WdlDonorPatchReview recomputed = BuildReview(
            options, height257, source, patched, warnings,
            mode: ModeApply,
            decision: DecisionAccept,
            outputAdtPath: outputAdt,
            outputAdtSha256: Sha256Bytes(patched));

        // The review is the authority for donor/target identities and match metrics; apply must not
        // silently drop them just because the operator did not repeat --match-json on the apply call.
        recomputed = recomputed with
        {
            Inputs = existing.Inputs with
            {
                Height257Path = recomputed.Inputs.Height257Path,
                Height257Sha256 = recomputed.Inputs.Height257Sha256,
                TargetAdtPath = recomputed.Inputs.TargetAdtPath,
                TargetAdtSha256 = recomputed.Inputs.TargetAdtSha256,
                TargetAdtBytes = recomputed.Inputs.TargetAdtBytes,
            },
        };

        // Determinism gate: the applied bytes must reproduce the reviewed per-chunk digests exactly.
        var mismatches = new List<string>();
        if (recomputed.Chunks.Count != existing.Chunks.Count)
        {
            mismatches.Add($"chunk count {recomputed.Chunks.Count} != reviewed {existing.Chunks.Count}");
        }
        else
        {
            for (int i = 0; i < recomputed.Chunks.Count; i++)
            {
                if (!string.Equals(recomputed.Chunks[i].AfterSha256, existing.Chunks[i].AfterSha256, StringComparison.OrdinalIgnoreCase))
                    mismatches.Add($"chunk {recomputed.Chunks[i].ChunkIndex}: after-digest differs from review");
            }
        }

        if (mismatches.Count > 0)
        {
            if (File.Exists(outputAdt)) File.Delete(outputAdt);
            throw new InvalidDataException(
                "Applied patch does not reproduce the reviewed digests: " + string.Join("; ", mismatches));
        }

        if (!recomputed.NonMeshIdentity)
        {
            if (File.Exists(outputAdt)) File.Delete(outputAdt);
            throw new InvalidDataException(
                "Non-mesh identity violated: " + string.Join("; ", recomputed.NonMeshViolations));
        }

        WriteReview(reviewPath, recomputed);
        return recomputed;
    }

    /// <summary>Default review path for an output directory.</summary>
    public static string ResolveReviewPath(WdlDonorPatchOptions options)
        => string.IsNullOrWhiteSpace(options.ReviewPath)
            ? Path.Combine(options.OutputDirectory, ReviewFileName)
            : options.ReviewPath;

    public static string Sha256File(string path) => Sha256Bytes(File.ReadAllBytes(path));

    public static string Sha256Bytes(byte[] data) => Convert.ToHexStringLower(SHA256.HashData(data));

    // ------------------------------------------------------------------ review construction

    private static WdlDonorPatchReview BuildReview(
        WdlDonorPatchOptions options,
        float[,] height257,
        byte[] source,
        byte[] patched,
        List<string> warnings,
        string mode,
        string decision,
        string? outputAdtPath,
        string? outputAdtSha256)
    {
        List<TopLevelChunk> sourceChunks = WalkTopLevelChunks(source, out _);
        List<TopLevelChunk> patchedChunks = WalkTopLevelChunks(patched, out _);

        var chunkPatches = new List<WdlDonorChunkPatch>(sourceChunks.Count);
        int changed = 0, kept = 0, mcvtTotal = 0, mcnrTotal = 0;

        int count = Math.Min(sourceChunks.Count, patchedChunks.Count);
        for (int i = 0; i < count; i++)
        {
            TopLevelChunk before = sourceChunks[i];
            TopLevelChunk after = patchedChunks[i];
            if (!IsMcnk(before.Tag) || !IsMcnk(after.Tag))
                continue;

            (int cx, int cy) = ReadChunkCoordinates(source, before);
            int chunkIndex = (uint)cx < 16u && (uint)cy < 16u ? (cy * 16) + cx : i;

            int mcvtChanged = CountMcvtChanges(source, before, patched, after);
            int mcnrChanged = CountMcnrChanges(source, before, patched, after);
            bool isChanged = mcvtChanged > 0 || mcnrChanged > 0;

            if (isChanged) changed++; else kept++;
            mcvtTotal += mcvtChanged;
            mcnrTotal += mcnrChanged;

            chunkPatches.Add(new WdlDonorChunkPatch(
                chunkIndex, cx, cy,
                Sha256Range(source, before.Position, before.End),
                Sha256Range(patched, after.Position, after.End),
                mcvtChanged, mcnrChanged, isChanged));
        }

        (bool identity, List<string> violations) = VerifyNonMeshIdentity(source, patched);

        return new WdlDonorPatchReview(
            Schema,
            mode,
            decision,
            options.Map,
            options.Tile,
            new WdlDonorPatchInputs(
                options.Height257Path,
                Sha256File(options.Height257Path),
                options.TargetAdtPath,
                Sha256File(options.TargetAdtPath),
                new FileInfo(options.TargetAdtPath).Length,
                options.DonorDescriptor,
                options.TargetDescriptor,
                options.MatchCenteredMaeYd,
                options.MatchAbsoluteMaeYd,
                options.MatchOffsetYd,
                options.MatchTransform,
                options.MatchOffsetCellX,
                options.MatchOffsetCellY),
            BuildMapping(),
            chunkPatches,
            changed,
            kept,
            mcvtTotal,
            mcnrTotal,
            identity,
            violations,
            outputAdtPath,
            outputAdtSha256,
            warnings);
    }

    private static WdlDonorPatchMapping BuildMapping() => new(
        DenseSize,
        DonorHeight257Sampler.ChunksPerAxis,
        McvtFloatCount,
        McnrByteCount,
        "cx=min(floor(gx/16),15); cy=min(floor(gy/16),15); chunk_index=16*cy+cx",
        "ly even: sample=(ly/2)*17+lx/2 (outer 9x9 at even/even dense nodes)",
        "ly odd: sample=((ly-1)/2)*17+9+(lx-1)/2 (inner 8x8 at odd/odd dense nodes)",
        "normal_byte_offset(v)=mcnr_payload_start+3*v for v=0..144; bytes 435..447 are padding",
        "MCVT stores donorAbsolute - sourceChunkBaseHeight; MCNK 0x70 base height is never rewritten",
        "AdtTriangles (piecewise-linear over the 4 triangles of each 2x2 outer cell)");

    // ------------------------------------------------------------------ non-mesh identity

    /// <summary>
    /// Asserts that every top-level chunk other than MCNK is byte-identical and that every MCNK byte
    /// outside the MCVT/MCNR payloads is byte-identical. Returns the violations, not a boolean only.
    /// </summary>
    public static (bool Ok, List<string> Violations) VerifyNonMeshIdentity(byte[] source, byte[] patched)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(patched);

        var violations = new List<string>();
        List<TopLevelChunk> sourceChunks = WalkTopLevelChunks(source, out int sourceEnd);
        List<TopLevelChunk> patchedChunks = WalkTopLevelChunks(patched, out int patchedEnd);

        if (sourceChunks.Count != patchedChunks.Count)
        {
            violations.Add($"top-level chunk count {patchedChunks.Count} != source {sourceChunks.Count}");
            return (false, violations);
        }

        if (sourceEnd != patchedEnd)
            violations.Add($"top-level walk end {patchedEnd} != source {sourceEnd}");

        for (int i = 0; i < sourceChunks.Count; i++)
        {
            TopLevelChunk before = sourceChunks[i];
            TopLevelChunk after = patchedChunks[i];
            if (!string.Equals(before.Tag, after.Tag, StringComparison.Ordinal))
            {
                violations.Add($"chunk[{i}] tag '{after.Tag}' != source '{before.Tag}'");
                continue;
            }
            if (before.Size != after.Size)
            {
                violations.Add($"chunk[{i}] '{before.Tag}' size {after.Size} != source {before.Size}");
                continue;
            }

            if (!IsMcnk(before.Tag))
            {
                if (!RangesEqual(source, before.DataStart, patched, after.DataStart, before.Size))
                    violations.Add($"chunk[{i}] '{before.Tag}' payload differs");
                continue;
            }

            // MCNK subchunk offsets are relative to the MCNK chunk start, and the subchunk's own
            // 8-byte FourCC/size header sits at pos+ofs, so the payload starts at pos+ofs+8,
            // i.e. DataStart+ofs.
            int ofsHeight = ReadI32(source, before.DataStart + 0x14);
            int ofsNormal = ReadI32(source, before.DataStart + 0x18);
            int mcvtStart = before.DataStart + ofsHeight;
            int mcnrStart = before.DataStart + ofsNormal;

            for (int offset = 0; offset < before.Size; offset++)
            {
                int at = before.DataStart + offset;
                bool mesh = (ofsHeight > 0 && at >= mcvtStart && at < mcvtStart + (McvtFloatCount * 4))
                            || (ofsNormal > 0 && at >= mcnrStart && at < mcnrStart + McnrByteCount);
                if (mesh) continue;
                if (source[at] != patched[after.DataStart + offset])
                {
                    violations.Add($"chunk[{i}] MCNK byte 0x{offset:X} differs outside MCVT/MCNR");
                    break;
                }
            }
        }

        return (violations.Count == 0, violations);
    }

    // ------------------------------------------------------------------ chunk helpers

    private readonly record struct TopLevelChunk(int Position, int Size, string Tag)
    {
        public int DataStart => Position + 8;
        public int End => Position + 8 + Size;
    }

    private static List<TopLevelChunk> WalkTopLevelChunks(byte[] data, out int end)
    {
        var chunks = new List<TopLevelChunk>();
        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            if (data[pos] == 0 && data[pos + 1] == 0 && data[pos + 2] == 0 && data[pos + 3] == 0)
                break;
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > data.Length)
                break;
            chunks.Add(new TopLevelChunk(pos, size, Encoding.ASCII.GetString(data, pos, 4)));
            pos += 8 + size;
        }
        end = pos;
        return chunks;
    }

    private static bool IsMcnk(string tag) => tag is "MCNK" or "KNCM";

    private static (int Cx, int Cy) ReadChunkCoordinates(byte[] data, TopLevelChunk chunk)
        => (ReadI32(data, chunk.DataStart + 0x04), ReadI32(data, chunk.DataStart + 0x08));

    private static int CountMcvtChanges(byte[] source, TopLevelChunk before, byte[] patched, TopLevelChunk after)
    {
        int ofsHeight = ReadI32(source, before.DataStart + 0x14);
        if (ofsHeight <= 0) return 0;
        int srcStart = before.DataStart + ofsHeight;
        int dstStart = after.DataStart + ofsHeight;
        if (srcStart + (McvtFloatCount * 4) > source.Length || dstStart + (McvtFloatCount * 4) > patched.Length)
            return 0;

        int changed = 0;
        for (int v = 0; v < McvtFloatCount; v++)
        {
            int a = BinaryPrimitives.ReadInt32LittleEndian(source.AsSpan(srcStart + (v * 4), 4));
            int b = BinaryPrimitives.ReadInt32LittleEndian(patched.AsSpan(dstStart + (v * 4), 4));
            if (a != b) changed++;
        }
        return changed;
    }

    private static int CountMcnrChanges(byte[] source, TopLevelChunk before, byte[] patched, TopLevelChunk after)
    {
        int ofsNormal = ReadI32(source, before.DataStart + 0x18);
        if (ofsNormal <= 0) return 0;
        int srcStart = before.DataStart + ofsNormal;
        int dstStart = after.DataStart + ofsNormal;
        if (srcStart + McnrByteCount > source.Length || dstStart + McnrByteCount > patched.Length)
            return 0;

        int changed = 0;
        for (int i = 0; i < McnrByteCount; i++)
        {
            if (source[srcStart + i] != patched[dstStart + i]) changed++;
        }
        return changed;
    }

    private static bool RangesEqual(byte[] a, int aStart, byte[] b, int bStart, int length)
    {
        if (aStart + length > a.Length || bStart + length > b.Length) return false;
        return a.AsSpan(aStart, length).SequenceEqual(b.AsSpan(bStart, length));
    }

    private static string Sha256Range(byte[] data, int start, int end)
        => Sha256Bytes(data.AsSpan(start, end - start).ToArray());

    private static int ReadI32(byte[] data, int offset)
        => offset >= 0 && offset + 4 <= data.Length
            ? BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(offset))
            : 0;

    // ------------------------------------------------------------------ misc

    private static void ValidateLattice(float[,] lattice)
    {
        ArgumentNullException.ThrowIfNull(lattice);
        if (lattice.GetLength(0) != DenseSize || lattice.GetLength(1) != DenseSize)
            throw new ArgumentException($"Expected a {DenseSize}x{DenseSize} height lattice.", nameof(lattice));
    }

    private static void WriteReview(string path, WdlDonorPatchReview review)
    {
        string? directory = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(directory)) Directory.CreateDirectory(directory);
        File.WriteAllText(
            path,
            WdlDonorPatchReview.ToJson(review),
            new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
    }

    private static string ReadDescr(string header)
    {
        const string singleQuoteToken = "'descr': '";
        int start = header.IndexOf(singleQuoteToken, StringComparison.Ordinal);
        if (start >= 0)
        {
            start += singleQuoteToken.Length;
            int end = header.IndexOf('\'', start);
            if (end > start) return header[start..end];
        }

        const string doubleQuoteToken = "\"descr\": \"";
        start = header.IndexOf(doubleQuoteToken, StringComparison.Ordinal);
        if (start >= 0)
        {
            start += doubleQuoteToken.Length;
            int end = header.IndexOf('"', start);
            if (end > start) return header[start..end];
        }

        throw new InvalidDataException("NumPy dtype descriptor is missing from the header.");
    }
}
