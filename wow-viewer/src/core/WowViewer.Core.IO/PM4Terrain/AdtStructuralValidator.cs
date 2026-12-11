using System.Buffers.Binary;
using System.Text;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>Outcome of one G3s structural validity check on a merged ADT against its base.</summary>
/// <param name="Valid">True when no violation was found.</param>
/// <param name="ChunksChecked">Number of MCNK headers compared.</param>
/// <param name="FieldsChecked">Number of individual structural header fields compared.</param>
/// <param name="SubchunksChecked">Number of preserved MCNK subchunk payloads compared.</param>
/// <param name="SkyboxRowsChecked">Number of skybox-bearing placement rows confirmed intact.</param>
/// <param name="Violations">Named violations; empty when <paramref name="Valid"/> is true.</param>
public sealed record StructuralValidationResult(
    bool Valid,
    int ChunksChecked,
    int FieldsChecked,
    int SubchunksChecked,
    int SkyboxRowsChecked,
    IReadOnlyList<string> Violations);

/// <summary>
/// Epic 311 T025 / gate G3s. Byte-level structural validity check for the unified merge: every MCNK
/// must keep its flags (apart from the MCCV bit), indices, layer count, AreaId, HoleMask and world
/// positions; every preserved subchunk and MFBO must survive byte-identically; and skybox-bearing
/// placements (WMO ShowSkybox rows and backdrop M2 rows) must remain intact.
/// <para>
/// This is deliberately a comparison against the base ADT, not a set of "looks plausible" defaults:
/// a field that is absent in the base must stay absent, and a field that is present must keep its
/// exact bytes. That is what makes a silently defaulted or Frankenstein ADT fail closed.
/// </para>
/// No reader/writer round-trip, no writer fork and no new members on the large merger classes.
/// </summary>
public static class AdtStructuralValidator
{
    public const int ExpectedMcnkCount = 256;

    private const int McnkHeaderSize = 0x80;
    private const uint MccvFlag = 0x40;
    private const uint ShowSkyboxFlag = 0x40000;
    private const int ModfEntrySize = 64;
    private const int ModfFlagsOffset = 56;
    private const int MddfEntrySize = 36;

    // LK MCNK header offsets, verified against LkAdtReader/LkAdtWriter and the real development ADTs.
    private static readonly (string Name, int Offset, int Size)[] HeaderFields =
    [
        ("Flags", 0x00, 4),
        ("IndexX", 0x04, 4),
        ("IndexY", 0x08, 4),
        ("NLayers", 0x0C, 4),
        ("AreaId", 0x34, 4),
        ("HoleMask", 0x3C, 4),
        ("PosX", 0x68, 4),
        ("PosY", 0x6C, 4),
        ("BaseHeight", 0x70, 4)
    ];

    // Subchunks the merge never writes. MCLQ is excluded: it is a liquid field owned by T026 and may
    // legitimately be converted to MH2O. MCLY/MCAL/MCSH are included because this byte-level stage
    // preserves them from base; a future texture-lane rewrite must update this contract explicitly.
    private static readonly string[] PreservedSubchunks =
        ["MCSE", "MCMS", "MCRW", "MCBB", "MCMT", "MCLV", "MCLY", "MCAL", "MCSH"];

    private static readonly string[] WritableSubchunks = ["MCVT", "MCNR", "MCCV"];

    private static readonly string[] PreservedTopChunks = ["MVER", "MCRF", "MFBO"];
    private static readonly string[] OffsetTopChunks = ["MHDR", "MCIN"];
    private static readonly string[] WritableTopChunks =
        ["MTEX", "MMDX", "MMID", "MWMO", "MWID", "MDDF", "MODF", "MH2O"];

    /// <summary>
    /// Compares a merged ADT to its base. Never throws on malformed input: malformed chunks become
    /// named violations so the caller fails closed. <paramref name="rebuildApplied"/> selects the
    /// rebuild contract: when the final stage re-serialized the ADT via <see cref="LkAdtWriter"/>, the
    /// per-MCNK texture/object additions (MCLY/MCAL/MCSH/MCRF), the writer's MTXF top-level chunk and a
    /// matching NLayers change are expected, so they are not violations — but every structural field
    /// (flags apart from the MCCV bit, AreaId, HoleMask, positions), preserved subchunks (MCSE/MCMS/
    /// MCRW/MCBB/MCMT/MCLV), MFBO and skybox-bearing placements must still survive byte-identically.
    /// </summary>
    public static StructuralValidationResult Validate(
        byte[] baseAdt, byte[] outputAdt, string tile, bool rebuildApplied = false)
    {
        ArgumentNullException.ThrowIfNull(baseAdt);
        ArgumentNullException.ThrowIfNull(outputAdt);
        string label = string.IsNullOrWhiteSpace(tile) ? "tile" : tile;

        var violations = new List<string>();
        int fieldsChecked = 0, subchunksChecked = 0, skyboxRowsChecked = 0;

        List<AdtChunk> baseTop = WalkChunks(baseAdt);
        List<AdtChunk> outputTop = WalkChunks(outputAdt);
        if (baseTop.Count == 0 || outputTop.Count == 0)
        {
            violations.Add($"{label}: chunk walk produced no chunks (base={baseTop.Count} output={outputTop.Count})");
            return new StructuralValidationResult(false, 0, 0, 0, 0, violations);
        }

        CheckTopLevel(baseTop, outputTop, label, violations, rebuildApplied);

        List<byte[]> baseMcnk = baseTop.Where(static c => c.Tag == "MCNK").Select(static c => c.Payload).ToList();
        List<byte[]> outputMcnk = outputTop.Where(static c => c.Tag == "MCNK").Select(static c => c.Payload).ToList();
        if (baseMcnk.Count != ExpectedMcnkCount)
            violations.Add($"{label}: base MCNK count {baseMcnk.Count}, expected {ExpectedMcnkCount}");
        if (outputMcnk.Count != ExpectedMcnkCount)
            violations.Add($"{label}: output MCNK count {outputMcnk.Count}, expected {ExpectedMcnkCount}");

        int chunksChecked = Math.Min(baseMcnk.Count, outputMcnk.Count);
        for (int i = 0; i < chunksChecked; i++)
        {
            byte[] a = baseMcnk[i];
            byte[] b = outputMcnk[i];
            if (a.Length < McnkHeaderSize || b.Length < McnkHeaderSize)
            {
                violations.Add($"{label} MCNK[{i}]: header too short (base={a.Length} output={b.Length}, need 0x80)");
                continue;
            }

            foreach ((string name, int offset, int size) in HeaderFields)
            {
                fieldsChecked++;
                uint baseValue = ReadField(a, offset, size);
                uint outputValue = ReadField(b, offset, size);
                if (name == "Flags")
                {
                    baseValue &= ~MccvFlag;
                    outputValue &= ~MccvFlag;
                }
                // Rebuild legitimately updates NLayers to match the overlaid MCLY layer count; the
                // byte-level contract keeps it verbatim. Reconcile this single field only.
                if (name == "NLayers" && rebuildApplied)
                    continue;
                if (baseValue != outputValue)
                    violations.Add($"{label} MCNK[{i}]: {name} changed 0x{baseValue:X8} -> 0x{outputValue:X8}");
            }

            CheckSubchunks(a, b, i, label, ref subchunksChecked, violations, rebuildApplied);
        }

        CheckSkybox(baseTop, outputTop, label, ref skyboxRowsChecked, violations);

        return new StructuralValidationResult(
            violations.Count == 0, chunksChecked, fieldsChecked, subchunksChecked,
            skyboxRowsChecked, violations);
    }

    private static void CheckTopLevel(
        List<AdtChunk> baseTop, List<AdtChunk> outputTop, string label,
        List<string> violations, bool rebuildApplied)
    {
        Dictionary<string, List<byte[]>> a = Group(baseTop);
        Dictionary<string, List<byte[]>> b = Group(outputTop);

        foreach (string tag in PreservedTopChunks.Concat(OffsetTopChunks))
        {
            if (!a.TryGetValue(tag, out List<byte[]>? baseChunks) || baseChunks.Count == 0)
                continue; // absent in base: never fabricate one
            if (!b.TryGetValue(tag, out List<byte[]>? outputChunks) || outputChunks.Count != baseChunks.Count)
            {
                violations.Add($"{label}: top-level {tag} count {baseChunks.Count} -> " +
                               $"{(outputChunks is null ? 0 : outputChunks.Count)}");
                continue;
            }
            if (Array.IndexOf(OffsetTopChunks, tag) >= 0)
                continue; // MHDR/MCIN hold offsets that legitimately move when a chunk is inserted
            for (int i = 0; i < baseChunks.Count; i++)
                if (!baseChunks[i].AsSpan().SequenceEqual(outputChunks[i]))
                    violations.Add($"{label}: top-level {tag}[{i}] payload changed");
        }

        foreach ((string tag, List<byte[]> chunks) in b)
        {
            if (Array.IndexOf(PreservedTopChunks, tag) >= 0 || Array.IndexOf(OffsetTopChunks, tag) >= 0
                || Array.IndexOf(WritableTopChunks, tag) >= 0 || tag == "MCNK")
                continue;
            // MTXF is the writer's texture-flag table, emitted only when texturing is present.
            if (rebuildApplied && tag == "MTXF")
                continue;
            if (!a.ContainsKey(tag))
                violations.Add($"{label}: unexpected new top-level chunk {tag} (not a writable field)");
        }
    }

    private static void CheckSubchunks(
        byte[] baseMcnk, byte[] outputMcnk, int index, string label,
        ref int subchunksChecked, List<string> violations, bool rebuildApplied)
    {
        Dictionary<string, List<byte[]>> a = Group(WalkChunks(baseMcnk, McnkHeaderSize));
        Dictionary<string, List<byte[]>> b = Group(WalkChunks(outputMcnk, McnkHeaderSize));

        // Rebuild-writable subchunks: the rebuild overlays these per-MCNK texture/object pieces, so
        // they may appear (and MCLY/MCAL/MCSH may change) when they were absent/partial in base.
        bool isRebuildWritable(string tag) => rebuildApplied
            && (tag is "MCLY" or "MCAL" or "MCSH" or "MCRF");

        foreach (string tag in PreservedSubchunks)
        {
            if (isRebuildWritable(tag))
                continue;
            if (!a.TryGetValue(tag, out List<byte[]>? baseChunks) || baseChunks.Count == 0)
            {
                if (b.ContainsKey(tag))
                    violations.Add($"{label} MCNK[{index}]: {tag} appeared although absent in base (silently defaulted)");
                continue;
            }
            if (!b.TryGetValue(tag, out List<byte[]>? outputChunks)
                || outputChunks.Count != baseChunks.Count)
            {
                violations.Add($"{label} MCNK[{index}]: {tag} count {baseChunks.Count} -> " +
                               $"{(outputChunks is null ? 0 : outputChunks.Count)}");
                continue;
            }
            for (int i = 0; i < baseChunks.Count; i++)
            {
                subchunksChecked++;
                if (!baseChunks[i].AsSpan().SequenceEqual(outputChunks[i]))
                    violations.Add($"{label} MCNK[{index}]: {tag}[{i}] payload changed");
            }
        }

        foreach ((string tag, _) in b)
        {
            if (Array.IndexOf(PreservedSubchunks, tag) >= 0 || Array.IndexOf(WritableSubchunks, tag) >= 0)
                continue;
            if (isRebuildWritable(tag))
                continue;
            if (!a.ContainsKey(tag))
                violations.Add($"{label} MCNK[{index}]: unexpected new subchunk {tag} (Frankenstein field)");
        }
    }

    private static void CheckSkybox(
        List<AdtChunk> baseTop, List<AdtChunk> outputTop, string label,
        ref int skyboxRowsChecked, List<string> violations)
    {
        Dictionary<string, List<byte[]>> a = Group(baseTop);
        Dictionary<string, List<byte[]>> b = Group(outputTop);

        byte[] baseModf = a.TryGetValue("MODF", out List<byte[]>? bm) && bm.Count > 0 ? bm[0] : [];
        byte[] outputModf = b.TryGetValue("MODF", out List<byte[]>? om) && om.Count > 0 ? om[0] : [];
        for (int offset = 0; offset + ModfEntrySize <= baseModf.Length; offset += ModfEntrySize)
        {
            uint flags = BinaryPrimitives.ReadUInt32LittleEndian(baseModf.AsSpan(offset + ModfFlagsOffset, 4));
            if ((flags & ShowSkyboxFlag) == 0)
                continue;
            skyboxRowsChecked++;
            byte[] row = baseModf.AsSpan(offset, ModfEntrySize).ToArray();
            if (!ContainsRow(outputModf, row, ModfEntrySize))
                violations.Add($"{label}: WMO ShowSkybox placement row {offset / ModfEntrySize} not preserved in MODF");
        }

        byte[] baseMddf = a.TryGetValue("MDDF", out List<byte[]>? bd) && bd.Count > 0 ? bd[0] : [];
        byte[] outputMddf = b.TryGetValue("MDDF", out List<byte[]>? od) && od.Count > 0 ? od[0] : [];
        if (baseMddf.Length == 0)
            return;
        List<string> baseNames = ReadNames(a.TryGetValue("MMDX", out List<byte[]>? bx) && bx.Count > 0 ? bx[0] : []);
        for (int offset = 0; offset + MddfEntrySize <= baseMddf.Length; offset += MddfEntrySize)
        {
            uint nameId = BinaryPrimitives.ReadUInt32LittleEndian(baseMddf.AsSpan(offset, 4));
            if (nameId >= (uint)baseNames.Count || !IsBackdropModelPath(baseNames[(int)nameId]))
                continue;
            skyboxRowsChecked++;
            byte[] row = baseMddf.AsSpan(offset, MddfEntrySize).ToArray();
            if (!ContainsRow(outputMddf, row, MddfEntrySize))
                violations.Add($"{label}: skybox backdrop M2 placement row {offset / MddfEntrySize} not preserved in MDDF");
        }
    }

    /// <summary>
    /// Mirrors WowViewer.Core.Runtime.World.WorldSkyboxBackdropClassifier.IsBackdropModelPath.
    /// Duplicated locally because Core.IO must not take a dependency on Core.Runtime; the classifier
    /// remains the naming authority and any change there must be mirrored here.
    /// </summary>
    private static bool IsBackdropModelPath(string? modelPath)
    {
        if (string.IsNullOrWhiteSpace(modelPath))
            return false;
        string normalized = modelPath.Replace('\\', '/').ToLowerInvariant();
        if (!normalized.EndsWith(".m2", StringComparison.Ordinal)
            && !normalized.EndsWith(".mdx", StringComparison.Ordinal)
            && !normalized.EndsWith(".mdl", StringComparison.Ordinal))
            return false;
        if (normalized.Contains("skylight"))
            return false;
        return normalized.Contains("environments/stars/")
               || normalized.Contains("/skybox/")
               || normalized.Contains("skybox")
               || normalized.Contains("skybowl");
    }

    private static List<string> ReadNames(byte[] payload)
    {
        var names = new List<string>();
        int start = 0;
        for (int i = 0; i < payload.Length; i++)
        {
            if (payload[i] != 0)
                continue;
            if (i > start)
                names.Add(Encoding.ASCII.GetString(payload, start, i - start));
            start = i + 1;
        }
        if (start < payload.Length)
            names.Add(Encoding.ASCII.GetString(payload, start, payload.Length - start));
        return names;
    }

    private static bool ContainsRow(byte[] payload, byte[] row, int stride)
    {
        if (payload.Length < row.Length)
            return false;
        for (int offset = 0; offset + row.Length <= payload.Length; offset += stride)
            if (payload.AsSpan(offset, row.Length).SequenceEqual(row))
                return true;
        return false;
    }

    private static uint ReadField(byte[] header, int offset, int size) => size switch
    {
        1 => header[offset],
        2 => BinaryPrimitives.ReadUInt16LittleEndian(header.AsSpan(offset, 2)),
        4 => BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(offset, 4)),
        _ => throw new ArgumentOutOfRangeException(nameof(size))
    };

    private static Dictionary<string, List<byte[]>> Group(IEnumerable<AdtChunk> chunks)
    {
        var result = new Dictionary<string, List<byte[]>>(StringComparer.Ordinal);
        foreach (AdtChunk chunk in chunks)
        {
            if (!result.TryGetValue(chunk.Tag, out List<byte[]>? list))
                result[chunk.Tag] = list = [];
            list.Add(chunk.Payload);
        }
        return result;
    }

    /// <summary>Strict offset + 8 + size walk, matching the client contract used by adt validate.</summary>
    private static List<AdtChunk> WalkChunks(byte[] data, int start = 0)
    {
        var result = new List<AdtChunk>();
        int position = start;
        while (position + 8 <= data.Length)
        {
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > data.Length)
                break;
            string tag = CanonicalTag(Encoding.ASCII.GetString(data, position, 4));
            result.Add(new AdtChunk(tag, data.AsSpan(position + 8, size).ToArray()));
            position += 8 + size;
        }
        return result;
    }

    private static string CanonicalTag(string tag)
    {
        string reversed = new(tag.ToCharArray().Reverse().ToArray());
        foreach (string known in KnownTags)
            if (string.Equals(tag, known, StringComparison.Ordinal)
                || string.Equals(reversed, known, StringComparison.Ordinal))
                return known;
        return tag;
    }

    private static readonly string[] KnownTags =
    [
        "MVER", "MHDR", "MCIN", "MTEX", "MMDX", "MMID", "MWMO", "MWID", "MDDF", "MODF",
        "MFBO", "MH2O", "MCNK", "MCRF", "MCSE", "MCVT", "MCNR", "MCCV", "MCLY", "MCAL",
        "MCSH", "MCLV", "MCMS", "MCRW", "MCBB", "MCMT", "MCLQ", "MTXF"
    ];

    private sealed record AdtChunk(string Tag, byte[] Payload);
}
