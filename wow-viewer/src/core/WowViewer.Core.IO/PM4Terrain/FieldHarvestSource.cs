using System.Security.Cryptography;
using System.Text;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>Provenance class of the winning source for one harvested field.</summary>
public enum FieldHarvestSource
{
    OriginalDevelopment,
    Donor,
    MinimapBake,
    MuseumGuide,
    None,
}

/// <summary>
/// Per-field provenance. Every field row records the exact byte source, the ledger evidence that
/// selected it and the precedence decision. This is the candidate-level input to the later T029
/// lineage JSON; no field is silently attributed to "base".
/// </summary>
public sealed record FieldHarvestEvidence(
    string SourcePath,
    string VirtualPath,
    string ArchivePath,
    string DonorMap,
    string DonorBuild,
    string Transform,
    int WindowX,
    int WindowY,
    double Ssd,
    double WdlDeltaYd,
    bool Exact,
    string Reason);

/// <summary>
/// One resolved tile shared by all four US1 field lanes. The original-development ADT and the
/// staged real donor ADT are resolved once, then each lane applies its own completeness rule.
/// </summary>
public sealed record FieldHarvestResolution(
    string Tile,
    string? OriginalAdtPath,
    string? OriginalTex0Path,
    string? OriginalObj0Path,
    string? DonorAdtPath,
    DonorLedgerRow? LedgerRow,
    DonorAdtSample? DonorSample,
    FieldHarvestEvidence OriginalEvidence,
    FieldHarvestEvidence DonorEvidence);

/// <summary>
/// Epic 311 T016–T019 shared source resolution. Reuses <see cref="ApprovedClientAdtAdapter"/> for
/// ledger selection and real donor ADT staging; never writes an ADT and never calls a merge or
/// patch writer. Client roots are runtime arguments, never source defaults.
/// </summary>
public static class FieldHarvestSourceResolver
{
    private const string SelfDonorMap = "development";
    private const string SelfDonorBuild = "original-development";

    /// <summary>
    /// Resolves one tile to (a) the loose original-development ADT when present and (b) the real
    /// approved-client donor ADT staged by the existing adapter when a ledger row passes the gate.
    /// A missing anchor ADT still throws from the adapter — no stand-in donors are permitted.
    /// </summary>
    public static FieldHarvestResolution Resolve(
        string tile,
        string ledgerPath,
        string clientRoot,
        string baseDirectory,
        string map = "development",
        double toleranceYd = 133.0,
        string? cacheDirectory = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(tile);
        ArgumentException.ThrowIfNullOrWhiteSpace(ledgerPath);
        ArgumentException.ThrowIfNullOrWhiteSpace(clientRoot);
        ArgumentException.ThrowIfNullOrWhiteSpace(baseDirectory);

        string originalPath = Path.Combine(baseDirectory, "World", "Maps", map, $"{map}_{tile}.adt");
        string? original = File.Exists(originalPath) && new FileInfo(originalPath).Length > 0
            ? originalPath
            : null;

        // Original development stores real texturing/objects in split companion files. They are
        // read-only inputs here; the harvest output never emits split files (US2 writes root ADTs).
        string? tex0 = FindCompanion(baseDirectory, map, tile, "tex0");
        string? obj0 = FindCompanion(baseDirectory, map, tile, "obj0");

        // Epic 311: convert a split original family to a monolithic LK ADT BEFORE harvest. The lanes
        // then read correct LK alpha/MCCV/objects instead of raw split files whose MCLY alpha offsets
        // are stale. ResolveLkPath is a no-op for an already-monolithic root. When a conversion
        // happened, null the raw split companions so the lanes cannot pick them over the LK output.
        string? originalLk = CataclysmSplitToLkConverter.ResolveLkPath(original, namePrefix: "orig-");
        if (originalLk is not null && !string.Equals(originalLk, original, StringComparison.Ordinal))
        {
            tex0 = null;
            obj0 = null;
        }

        FieldHarvestEvidence originalEvidence = new(
            original ?? originalPath,
            $"<loose-{SelfDonorBuild}>",
            ApprovedClientAdtAdapter.LooseOriginalDevelopmentArchive,
            SelfDonorMap,
            SelfDonorBuild,
            "identity",
            0,
            0,
            0d,
            0d,
            false,
            original is not null
                ? "original-development ADT present; wins unless a donor is strictly more complete"
                : "original-development ADT missing or empty; donor fills the field");

        DonorLedgerRow? row = ApprovedClientAdtAdapter.SelectRow(ledgerPath, tile, toleranceYd);
        if (row is null)
        {
            FieldHarvestEvidence noDonor = new(
                string.Empty,
                string.Empty,
                string.Empty,
                string.Empty,
                string.Empty,
                "identity",
                0,
                0,
                0d,
                0d,
                false,
                $"no cell-ledger row for tile '{tile}' with wdlDeltaYd <= {toleranceYd:0.##}");
            return new FieldHarvestResolution(tile, originalLk, tex0, obj0, null, null, null, originalEvidence, noDonor);
        }

        DonorAdtSample? sample;
        FieldHarvestEvidence donorEvidence;
        try
        {
            sample = ApprovedClientAdtAdapter.ResolveAndSample(
                row, clientRoot, baseDirectory, invertLedgerTransform: true, cacheDirectory: cacheDirectory);
            donorEvidence = new FieldHarvestEvidence(
                sample.StagedAdtPath,
                sample.VirtualPath,
                sample.ArchivePath,
                sample.DonorMap,
                sample.DonorBuild,
                sample.Transform,
                sample.WindowX,
                sample.WindowY,
                row.Ssd,
                row.WdlDeltaYd,
                row.Exact,
                "cell-ledger donor row within tolerance; fills missing fields and wins if strictly more complete");
        }
        catch (Exception ex) when (ex is IOException or InvalidOperationException or FileNotFoundException)
        {
            // A field lane only needs the donor when the original lacks the signal. A missing
            // self-donor anchor is recorded, never substituted with a stand-in ADT.
            sample = null;
            donorEvidence = new FieldHarvestEvidence(
                string.Empty,
                row.DonorMap == "development" ? "<missing-self-donor-anchor>" : string.Empty,
                string.Empty,
                row.DonorMap,
                row.DonorBuild,
                row.Transform,
                row.WindowX,
                row.WindowY,
                row.Ssd,
                row.WdlDeltaYd,
                row.Exact,
                $"donor anchor unavailable ({ex.GetType().Name}: {ex.Message}); original-only, no stand-in donor");
        }

        // Epic 311: convert a split donor family to a monolithic LK ADT before harvest. The staged
        // donor root alone lacks MCLY/MCAL (in _tex0) and objects (in _obj0); ResolveLkPath finds the
        // siblings in the staged/loose directory and returns the converted LK path. The "donor-"
        // prefix keeps it distinct from the original conversion when both share tile coordinates.
        string? donorLk = CataclysmSplitToLkConverter.ResolveLkPath(sample?.StagedAdtPath, namePrefix: "donor-");
        return new FieldHarvestResolution(
            tile, originalLk, tex0, obj0, donorLk, row, sample, originalEvidence, donorEvidence);
    }

    private static string? FindCompanion(string baseDirectory, string map, string tile, string suffix)
    {
        string path = Path.Combine(baseDirectory, "World", "Maps", map, $"{map}_{tile}_{suffix}.adt");
        return File.Exists(path) && new FileInfo(path).Length > 0 ? path : null;
    }
}

/// <summary>
/// Deterministic framing for candidate payloads. Every lane writes a four-byte magic followed by
/// length-prefixed blobs so the payload can be hashed and later consumed by US2 without a writer
/// fork. No ADT bytes are emitted from this helper.
/// </summary>
public static class FieldHarvestPayload
{
    public static byte[] Build(string magic, Action<BinaryWriter> writeBody)
    {
        if (magic.Length != 4)
            throw new ArgumentException("Payload magic must be exactly four ASCII characters.", nameof(magic));

        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.ASCII, leaveOpen: true))
        {
            writer.Write(Encoding.ASCII.GetBytes(magic));
            writeBody(writer);
        }
        return stream.ToArray();
    }

    public static void WriteBlob(BinaryWriter writer, byte[]? bytes)
    {
        if (bytes is null)
        {
            writer.Write(0);
            return;
        }
        writer.Write(bytes.Length);
        writer.Write(bytes);
    }

    public static string Sha256(byte[] bytes)
        => Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
}
