using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Epic 311 T020 — G2 verification gate for the five US1 harvest lanes (T015–T019).
/// Read-only on every harvest output root: it never writes a candidate, a manifest or an ADT.
/// For each root it checks:
///   A. zero merged ADTs outside the staged-source cache;
///   B. every manifest payload hash matches the on-disk candidate file;
///   C. staged source ADTs are byte-identical to their originals (loose corpus or approved client MPQ);
///   D. candidate shapes (257x257 lattice, 256x448 MCNR, framed field payloads).
/// The existing manifest formats are read with JsonDocument; no new manifest format is introduced.
/// </summary>
public static class HarvestVerificationSupport
{
    private const int LatticeBytes = 264_196;   // 257 * 257 * 4 float32
    private const int McnrBytes = 114_688;      // 256 * 448
    private const int MccvPresenceBytes = 32;   // 256 chunks / 8 bits

    private static readonly string[] PlacementChunks = ["MMDX", "MMID", "MWMO", "MWID", "MDDF", "MODF"];

    public static void Run(string[] args)
    {
        var roots = new List<string>();
        string sourceRoot = "wow-viewer/test_data/original_development";
        string? clientRoot = null;

        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--root":
                    string? root = Next(args, ref i);
                    if (!string.IsNullOrWhiteSpace(root)) roots.Add(root);
                    break;
                case "--source-root": sourceRoot = Next(args, ref i) ?? sourceRoot; break;
                case "--client-root": clientRoot = Next(args, ref i); break;
                default:
                    Console.Error.WriteLine($"verify-harvest: unknown option {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (roots.Count == 0)
        {
            Console.Error.WriteLine("verify-harvest: at least one --root is required.");
            Environment.ExitCode = 1;
            return;
        }

        bool allPass = true;
        foreach (string root in roots)
            allPass &= VerifyRoot(root, sourceRoot, clientRoot);

        Console.WriteLine($"G2 VERDICT: {(allPass ? "PASS" : "FAIL")} roots={roots.Count}");
        Environment.ExitCode = allPass ? 0 : 1;
    }

    private static bool VerifyRoot(string root, string sourceRoot, string? clientRoot)
    {
        Console.WriteLine($"=== root: {root} ===");
        if (!Directory.Exists(root))
        {
            Console.WriteLine($"[!] root missing: {root}");
            Console.WriteLine("--- root verdict: FAIL (root missing) ---");
            return false;
        }

        string terrainManifest = Path.Combine(root, "terrain-harvest-manifest.json");
        string fieldManifest = Path.Combine(root, "field-harvest-manifest.json");
        bool hasTerrain = File.Exists(terrainManifest);
        bool hasField = File.Exists(fieldManifest);
        if (hasTerrain == hasField)
        {
            Console.WriteLine($"[!] expected exactly one harvest manifest; terrain={hasTerrain} field={hasField}");
            Console.WriteLine("--- root verdict: FAIL (manifest discovery) ---");
            return false;
        }

        bool a = CheckContainment(root);
        bool b = hasTerrain
            ? CheckTerrainHashes(root, terrainManifest)
            : CheckFieldHashes(root, fieldManifest);
        bool c = CheckStagedSources(root, sourceRoot, clientRoot);
        bool d = hasTerrain
            ? CheckTerrainShapes(root)
            : CheckFieldShapes(root, fieldManifest);

        bool pass = a && b && c && d;
        Console.WriteLine($"--- root verdict: {(pass ? "PASS" : "FAIL")} "
                          + $"(A_containment={a} B_hashes={b} C_sourceIdentity={c} D_shapes={d}) ---");
        return pass;
    }

    /// <summary>A. No merged ADT may exist outside the staged-source cache.</summary>
    private static bool CheckContainment(string root)
    {
        var all = Directory.EnumerateFiles(root, "*.adt", SearchOption.AllDirectories).ToList();
        var outside = all.Where(p => !IsUnderCache(root, p)).ToList();
        int inCache = all.Count - outside.Count;
        Console.WriteLine($"[A] merged-adt containment: allAdt={all.Count} "
                          + $"stagedSourceInCache={inCache} mergedAdtOutsideCache={outside.Count}");
        foreach (string path in outside)
            Console.WriteLine($"[A] FAIL merged ADT outside cache: {Rel(root, path)}");
        if (outside.Count > 0) return false;
        Console.WriteLine("[A] PASS");
        return true;
    }

    /// <summary>B (terrain). Manifest lattice/MCNR hashes must match the on-disk candidate bytes.</summary>
    private static bool CheckTerrainHashes(string root, string manifestPath)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
        JsonElement candidates = doc.RootElement.GetProperty("candidates");
        int checks = 0, mismatches = 0, missing = 0;
        foreach (JsonElement candidate in candidates.EnumerateArray())
        {
            string tile = candidate.GetProperty("tile").GetString() ?? string.Empty;
            CompareFileHash(root, $"candidates/{tile}.lattice.bin",
                candidate.GetProperty("latticeSha256").GetString() ?? string.Empty,
                ref checks, ref mismatches, ref missing);
            CompareFileHash(root, $"candidates/{tile}.mcnr.bin",
                candidate.GetProperty("mcnrSha256").GetString() ?? string.Empty,
                ref checks, ref mismatches, ref missing);
        }
        Console.WriteLine($"[B] terrain candidate hashes: checks={checks} mismatches={mismatches} missing={missing}");
        bool pass = checks > 0 && mismatches == 0 && missing == 0;
        Console.WriteLine($"[B] {(pass ? "PASS" : "FAIL")}");
        return pass;
    }

    /// <summary>B (field). Manifest payload hashes and declared byte counts must match disk.</summary>
    private static bool CheckFieldHashes(string root, string manifestPath)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
        JsonElement candidates = doc.RootElement.GetProperty("candidates");
        int checks = 0, mismatches = 0, missing = 0, sizeMismatches = 0;
        foreach (JsonElement candidate in candidates.EnumerateArray())
        {
            string tile = candidate.GetProperty("tile").GetString() ?? string.Empty;
            foreach (JsonElement field in candidate.GetProperty("fields").EnumerateArray())
            {
                string name = field.GetProperty("field").GetString() ?? string.Empty;
                string expected = field.GetProperty("payloadSha256").GetString() ?? string.Empty;
                int declared = field.GetProperty("payloadBytes").GetInt32();
                string rel = $"candidates/{tile}.{name}.bin";
                string path = Path.Combine(root, rel.Replace('/', Path.DirectorySeparatorChar));
                if (!File.Exists(path))
                {
                    missing++;
                    Console.WriteLine($"[B] FAIL missing candidate: {rel}");
                    continue;
                }
                byte[] bytes = File.ReadAllBytes(path);
                checks++;
                string actual = FieldHarvestPayload.Sha256(bytes);
                if (!string.Equals(actual, expected, StringComparison.OrdinalIgnoreCase))
                {
                    mismatches++;
                    Console.WriteLine($"[B] FAIL hash {rel}: manifest={expected} disk={actual}");
                }
                if (bytes.Length != declared)
                {
                    sizeMismatches++;
                    Console.WriteLine($"[B] FAIL size {rel}: manifest={declared} disk={bytes.Length}");
                }
            }
        }
        Console.WriteLine($"[B] field candidate hashes: checks={checks} mismatches={mismatches} "
                          + $"missing={missing} sizeMismatches={sizeMismatches}");
        bool pass = checks > 0 && mismatches == 0 && missing == 0 && sizeMismatches == 0;
        Console.WriteLine($"[B] {(pass ? "PASS" : "FAIL")}");
        return pass;
    }

    /// <summary>
    /// C. Every staged source ADT must be byte-identical to its original. original-development
    /// staged copies are compared to the loose corpus; donor copies are re-read from the approved
    /// client MPQ through the existing MpqArchiveCatalog when --client-root is supplied.
    /// </summary>
    private static bool CheckStagedSources(string root, string sourceRoot, string? clientRoot)
    {
        string cacheDir = Path.Combine(root, "cache");
        if (!Directory.Exists(cacheDir))
        {
            Console.WriteLine("[C] staged-source identity: no cache directory; stagedAdt=0 (vacuous for this root)");
            Console.WriteLine("[C] PASS");
            return true;
        }

        var staged = Directory.EnumerateFiles(cacheDir, "*.adt", SearchOption.AllDirectories).ToList();
        MpqArchiveCatalog? catalog = null;
        if (!string.IsNullOrWhiteSpace(clientRoot))
        {
            catalog = new MpqArchiveCatalog();
            catalog.LoadArchives([clientRoot]);
        }

        int checks = 0, mismatches = 0, unverified = 0, parseFailures = 0;
        try
        {
            foreach (string path in staged)
            {
                string name = Path.GetFileNameWithoutExtension(path);
                if (!TryParseStagedName(name, out string build, out string map, out int x, out int y))
                {
                    parseFailures++;
                    Console.WriteLine($"[C] FAIL staged name not parseable: {name}");
                    continue;
                }

                byte[]? original = null;
                string origin;
                if (string.Equals(build, "original-development", StringComparison.OrdinalIgnoreCase))
                {
                    string originalPath = Path.Combine(sourceRoot, "World", "Maps", map, $"{map}_{x}_{y}.adt");
                    origin = originalPath;
                    if (File.Exists(originalPath)) original = File.ReadAllBytes(originalPath);
                }
                else if (catalog is not null)
                {
                    string virtualPath = $"World\\Maps\\{map}\\{map}_{x}_{y}.adt";
                    origin = $"{clientRoot}::{virtualPath}";
                    original = catalog.ReadFile(virtualPath);
                }
                else
                {
                    unverified++;
                    Console.WriteLine($"[C] FAIL donor staged ADT unverified (no --client-root): {name}");
                    continue;
                }

                if (original is null || original.Length == 0)
                {
                    unverified++;
                    Console.WriteLine($"[C] FAIL original not found: {name} <- {origin}");
                    continue;
                }

                checks++;
                string stagedHash = FieldHarvestPayload.Sha256(File.ReadAllBytes(path));
                string originalHash = FieldHarvestPayload.Sha256(original);
                if (!string.Equals(stagedHash, originalHash, StringComparison.OrdinalIgnoreCase))
                {
                    mismatches++;
                    Console.WriteLine($"[C] FAIL byte identity {name}: staged={stagedHash} original={originalHash}");
                }
            }
        }
        finally
        {
            catalog?.Dispose();
        }

        Console.WriteLine($"[C] staged-source identity: stagedAdt={staged.Count} checks={checks} "
                          + $"mismatches={mismatches} unverified={unverified} parseFailures={parseFailures}");
        bool pass = staged.Count > 0 && checks == staged.Count
                    && mismatches == 0 && unverified == 0 && parseFailures == 0;
        Console.WriteLine($"[C] {(pass ? "PASS" : "FAIL")}");
        return pass;
    }

    /// <summary>D (terrain). Lattice and MCNR files must have the exact expected byte lengths.</summary>
    private static bool CheckTerrainShapes(string root)
    {
        string candidatesDir = Path.Combine(root, "candidates");
        var lattice = Directory.EnumerateFiles(candidatesDir, "*.lattice.bin", SearchOption.TopDirectoryOnly).ToList();
        var mcnr = Directory.EnumerateFiles(candidatesDir, "*.mcnr.bin", SearchOption.TopDirectoryOnly).ToList();
        int bad = 0;
        foreach (string path in lattice)
            if (new FileInfo(path).Length != LatticeBytes)
            {
                bad++;
                Console.WriteLine($"[D] FAIL lattice size {Rel(root, path)}={new FileInfo(path).Length} expected={LatticeBytes}");
            }
        foreach (string path in mcnr)
            if (new FileInfo(path).Length != McnrBytes)
            {
                bad++;
                Console.WriteLine($"[D] FAIL MCNR size {Rel(root, path)}={new FileInfo(path).Length} expected={McnrBytes}");
            }
        Console.WriteLine($"[D] terrain shapes: lattice={lattice.Count} expect={LatticeBytes}B "
                          + $"mcnr={mcnr.Count} expect={McnrBytes}B shapeFailures={bad}");
        bool pass = lattice.Count > 0 && mcnr.Count > 0 && bad == 0;
        Console.WriteLine($"[D] {(pass ? "PASS" : "FAIL")}");
        return pass;
    }

    /// <summary>D (field). Each framed payload must start with its lane magic and parse to EOF.</summary>
    private static bool CheckFieldShapes(string root, string manifestPath)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
        JsonElement candidates = doc.RootElement.GetProperty("candidates");
        int checks = 0, failures = 0;
        foreach (JsonElement candidate in candidates.EnumerateArray())
        {
            string tile = candidate.GetProperty("tile").GetString() ?? string.Empty;
            foreach (JsonElement field in candidate.GetProperty("fields").EnumerateArray())
            {
                string name = field.GetProperty("field").GetString() ?? string.Empty;
                string rel = $"candidates/{tile}.{name}.bin";
                string path = Path.Combine(root, rel.Replace('/', Path.DirectorySeparatorChar));
                if (!File.Exists(path))
                {
                    failures++;
                    Console.WriteLine($"[D] FAIL missing candidate: {rel}");
                    continue;
                }
                checks++;
                if (!ValidateFraming(name, File.ReadAllBytes(path), field, out string reason))
                {
                    failures++;
                    Console.WriteLine($"[D] FAIL framing {rel}: {reason}");
                }
            }
        }
        Console.WriteLine($"[D] field framing: checks={checks} failures={failures} "
                          + "magics=TX16/MC17/OB18/LQ19");
        bool pass = checks > 0 && failures == 0;
        Console.WriteLine($"[D] {(pass ? "PASS" : "FAIL")}");
        return pass;
    }

    private static bool ValidateFraming(string field, byte[] bytes, JsonElement entry, out string reason)
    {
        var reader = new PayloadReader(bytes);
        switch (field)
        {
            case "texture":
                if (!reader.TryMagic("TX16")) { reason = "magic != TX16"; return false; }
                if (reader.AtEnd) { reason = string.Empty; return true; } // no-signal payload: magic only
                if (!reader.TryInt(out int textureCount) || textureCount < 0) { reason = "bad textureCount"; return false; }
                for (int i = 0; i < textureCount; i++)
                    if (!reader.TryBlob()) { reason = $"texture name {i} out of bounds"; return false; }
                if (!reader.TryInt(out int chunkCount) || chunkCount < 0) { reason = "bad chunkCount"; return false; }
                for (int i = 0; i < chunkCount; i++)
                {
                    if (!reader.TryInt(out _) || !reader.TryInt(out int layerCount) || layerCount < 0)
                    { reason = $"chunk {i} header out of bounds"; return false; }
                    for (int j = 0; j < layerCount; j++)
                    {
                        if (!reader.TryInt(out _) || !reader.TryInt(out _) || !reader.TryInt(out _)
                            || !reader.TryInt(out _) || !reader.TryBlob())
                        { reason = $"chunk {i} layer {j} out of bounds"; return false; }
                    }
                    if (!reader.TryInt(out _) || !reader.TryBlob())
                    { reason = $"chunk {i} alpha/shadow out of bounds"; return false; }
                }
                break;

            case "mccv":
                if (!reader.TryMagic("MC17")) { reason = "magic != MC17"; return false; }
                if (!reader.TryBytes(MccvPresenceBytes, out byte[] presence))
                { reason = "presence bitmap out of bounds"; return false; }
                int present = 0;
                foreach (byte b in presence)
                    for (int bit = 0; bit < 8; bit++)
                        if ((b & (1 << bit)) != 0) present++;
                for (int i = 0; i < present; i++)
                {
                    if (!reader.TryInt(out int index) || index < 0 || index >= 256
                        || !reader.TryInt(out int length) || !reader.TryBytes(length, out _))
                    { reason = $"MCCV chunk {i} out of bounds"; return false; }
                }
                if (entry.TryGetProperty("counts", out JsonElement counts)
                    && counts.TryGetProperty("chunks", out JsonElement declaredChunks)
                    && declaredChunks.GetInt32() != present)
                { reason = $"chunk count {present} != manifest {declaredChunks.GetInt32()}"; return false; }
                break;

            case "objects":
                if (!reader.TryMagic("OB18")) { reason = "magic != OB18"; return false; }
                if (reader.AtEnd) { reason = string.Empty; return true; } // no-signal payload: magic only
                for (int i = 0; i < PlacementChunks.Length; i++)
                {
                    // FourCC.ToFileBytes() writes little-endian integer bytes, so "MMDX" is stored
                    // on disk as "XDMM". Compare against the reversed ASCII form.
                    string expectedFourCC = new string(PlacementChunks[i].ToCharArray().Reverse().ToArray());
                    if (!reader.TryBytes(4, out byte[] fourCC)
                        || Encoding.ASCII.GetString(fourCC) != expectedFourCC)
                    { reason = $"placement chunk {i} FourCC != {expectedFourCC}"; return false; }
                    if (!reader.TryInt(out int length) || !reader.TryBytes(length, out _))
                    { reason = $"placement chunk {i} payload out of bounds"; return false; }
                }
                break;

            case "liquid":
                if (!reader.TryMagic("LQ19")) { reason = "magic != LQ19"; return false; }
                if (!reader.TryInt(out int era) || era is < 0 or > 2) { reason = "bad era code"; return false; }
                if (era == 1)
                {
                    if (!reader.TryBlob() || !reader.TryInt(out _))
                    { reason = "MH2O body out of bounds"; return false; }
                }
                else if (era == 2)
                {
                    if (!reader.TryInt(out int count) || count < 0)
                    { reason = "bad MCLQ blob count"; return false; }
                    for (int i = 0; i < count; i++)
                        if (!reader.TryInt(out _) || !reader.TryBlob())
                        { reason = $"MCLQ blob {i} out of bounds"; return false; }
                }
                break;

            default:
                reason = $"unknown field '{field}'";
                return false;
        }

        if (!reader.AtEnd)
        {
            reason = $"trailing bytes at offset {reader.Position} of {bytes.Length}";
            return false;
        }
        reason = string.Empty;
        return true;
    }

    private static void CompareFileHash(string root, string rel, string expected,
        ref int checks, ref int mismatches, ref int missing)
    {
        string path = Path.Combine(root, rel.Replace('/', Path.DirectorySeparatorChar));
        if (!File.Exists(path))
        {
            missing++;
            Console.WriteLine($"[B] FAIL missing candidate: {rel}");
            return;
        }
        checks++;
        string actual = FieldHarvestPayload.Sha256(File.ReadAllBytes(path));
        if (!string.Equals(actual, expected, StringComparison.OrdinalIgnoreCase))
        {
            mismatches++;
            Console.WriteLine($"[B] FAIL hash {rel}: manifest={expected} disk={actual}");
        }
    }

    private static bool TryParseStagedName(string name, out string build, out string map, out int x, out int y)
    {
        build = map = string.Empty;
        x = y = -1;
        string[] parts = name.Split('_');
        if (parts.Length < 4) return false;
        if (!int.TryParse(parts[^2], out x) || !int.TryParse(parts[^1], out y)) return false;
        build = parts[0];
        map = string.Join('_', parts, 1, parts.Length - 3);
        return !string.IsNullOrWhiteSpace(build) && !string.IsNullOrWhiteSpace(map);
    }

    private static bool IsUnderCache(string root, string path)
    {
        string rel = Path.GetRelativePath(root, path);
        return rel.Equals("cache", StringComparison.OrdinalIgnoreCase)
               || rel.StartsWith("cache" + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)
               || rel.StartsWith("cache/", StringComparison.OrdinalIgnoreCase);
    }

    private static string Rel(string root, string path) => Path.GetRelativePath(root, path).Replace('\\', '/');

    private static string? Next(string[] args, ref int index) => ++index < args.Length ? args[index] : null;

    /// <summary>Bounds-checked little-endian reader for the existing framed payload format.</summary>
    private sealed class PayloadReader
    {
        private readonly byte[] _bytes;
        private int _position;

        public PayloadReader(byte[] bytes) => _bytes = bytes;

        public int Position => _position;
        public bool AtEnd => _position == _bytes.Length;

        public bool TryMagic(string expected)
        {
            if (_bytes.Length < 4 || Encoding.ASCII.GetString(_bytes, 0, 4) != expected) return false;
            _position = 4;
            return true;
        }

        public bool TryInt(out int value)
        {
            value = 0;
            if (_position + 4 > _bytes.Length) return false;
            value = BinaryPrimitives.ReadInt32LittleEndian(_bytes.AsSpan(_position, 4));
            _position += 4;
            return true;
        }

        public bool TryBytes(int count, out byte[] value)
        {
            value = [];
            if (count < 0 || _position + count > _bytes.Length) return false;
            value = _bytes.AsSpan(_position, count).ToArray();
            _position += count;
            return true;
        }

        public bool TryBlob()
        {
            if (!TryInt(out int length)) return false;
            return TryBytes(length, out _);
        }
    }
}
