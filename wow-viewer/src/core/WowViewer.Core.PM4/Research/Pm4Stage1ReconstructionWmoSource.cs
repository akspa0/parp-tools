using System.Buffers.Binary;
using System.Numerics;
using System.Text;

namespace WowViewer.Core.PM4.Research;

/// <summary>
/// WMO source resolution and the minimal MOPY/MOVI/MOVT group reader for the Spec 279 stage-1
/// probe. Extracted from <c>Pm4Stage1ReconstructionProbe.cs</c> to keep that file under the
/// ~2,000-line cap; the members are part of the same partial class.
/// </summary>
public static partial class Pm4Stage1ReconstructionProbe
{
    // ── WMO source resolution (loose files first, then MPQ virtual paths) ────────────────────

    /// <summary>
    /// Resolves a normalized model path against a set of known MPQ virtual paths. Tries, in order:
    /// the exact normalized path, the <c>.vNN</c>-stripped full path, then the version-stripped
    /// basename. Returns the original (un-normalized) virtual path from <paramref name="knownVirtualPaths"/>.
    /// </summary>
    public static string? ResolveMpqVirtualPath(
        string modelPath, IReadOnlyCollection<string> knownVirtualPaths)
    {
        string normalized = NormalizeModel(modelPath);
        if (normalized.Length == 0 || knownVirtualPaths.Count == 0)
            return null;

        foreach (string known in knownVirtualPaths)
            if (string.Equals(NormalizeModel(known), normalized, StringComparison.Ordinal))
                return known;

        string stripped = StripVersionFromPath(normalized);
        foreach (string known in knownVirtualPaths)
            if (string.Equals(StripVersionFromPath(NormalizeModel(known)), stripped, StringComparison.Ordinal))
                return known;

        string wantedBase = StripVersion(Path.GetFileNameWithoutExtension(stripped));
        foreach (string known in knownVirtualPaths)
        {
            string knownBase = StripVersion(Path.GetFileNameWithoutExtension(NormalizeModel(known)));
            if (string.Equals(knownBase, wantedBase, StringComparison.Ordinal))
                return known;
        }
        return null;
    }

    /// <summary>Removes a trailing <c>.vNN</c> immediately before the <c>.wmo</c> extension.</summary>
    public static string StripVersionFromPath(string normalizedPath)
    {
        int extension = normalizedPath.LastIndexOf(".wmo", StringComparison.Ordinal);
        if (extension < 0)
            return normalizedPath;
        int version = normalizedPath.LastIndexOf(".v", extension, StringComparison.Ordinal);
        return version >= 0 ? normalizedPath[..version] + normalizedPath[extension..] : normalizedPath;
    }

    // ── Minimal WMO source index and MOPY/MOVI/MOVT reader ──────────────────────────────────

    private sealed class WmoSourceIndex
    {
        private readonly Dictionary<string, string> _byRelativePath = new(StringComparer.Ordinal);
        private readonly Dictionary<string, string> _byBaseName = new(StringComparer.Ordinal);

        public int RootCount { get; private set; }
        public int GroupCount { get; private set; }

        public static WmoSourceIndex Build(string directory)
        {
            var index = new WmoSourceIndex();
            if (string.IsNullOrWhiteSpace(directory) || !Directory.Exists(directory))
                return index;
            foreach (string path in Directory.GetFiles(directory, "*.wmo", SearchOption.AllDirectories))
            {
                string relative = Path.GetRelativePath(directory, path).Replace('\\', '/').ToLowerInvariant();
                string baseName = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
                bool isGroup = System.Text.RegularExpressions.Regex.IsMatch(baseName, @"_\d{3}$");
                if (isGroup)
                    index.GroupCount++;
                else
                {
                    index.RootCount++;
                    index._byRelativePath.TryAdd(relative, path);
                    index._byBaseName.TryAdd(StripVersion(baseName), path);
                }
            }
            return index;
        }

        public bool TryResolve(string modelPath, out string? sourcePath)
        {
            string normalized = NormalizeModel(modelPath);
            if (_byRelativePath.TryGetValue(normalized, out string? exact))
            {
                sourcePath = exact;
                return true;
            }
            string baseName = StripVersion(Path.GetFileNameWithoutExtension(normalized));
            if (_byBaseName.TryGetValue(baseName, out string? byName))
            {
                sourcePath = byName;
                return true;
            }
            sourcePath = null;
            return false;
        }

        private static string StripVersion(string name)
        {
            int dot = name.LastIndexOf(".v", StringComparison.Ordinal);
            return dot >= 0 ? name[..dot] : name;
        }
    }

    /// <summary>
    /// Resolves each model to loose WMO files first, then to MPQ virtual paths, and reads the group
    /// bytes for either source. Nested so it can reuse the probe's private readers without exposing
    /// them or adding a WowViewer.Core.IO reference (IO already references PM4).
    /// </summary>
    public sealed class WmoSourceResolver
    {
        private readonly WmoSourceIndex _loose;
        private readonly Pm4WmoArchiveSource? _archive;
        private readonly IReadOnlyList<string> _archiveWmoPaths;
        private readonly Pm4Stage1FaceRule _faceRule;

        public WmoSourceResolver(
            string wmoDirectory, Pm4WmoArchiveSource? archive,
            Pm4Stage1FaceRule faceRule = Pm4Stage1FaceRule.Current)
        {
            _loose = WmoSourceIndex.Build(wmoDirectory);
            _archive = archive;
            _faceRule = faceRule;
            _archiveWmoPaths = archive is null
                ? []
                : archive.GetAllKnownFiles()
                    .Where(static p => p.EndsWith(".wmo", StringComparison.OrdinalIgnoreCase))
                    .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase)
                    .ToArray();
        }

        public int LooseRootCount => _loose.RootCount;
        public int LooseGroupCount => _loose.GroupCount;
        public int ArchiveWmoCount => _archiveWmoPaths.Count;

        public Pm4Stage1SourceResolution Resolve(string modelPath)
        {
            if (_loose.TryResolve(modelPath, out string? loosePath) && !string.IsNullOrEmpty(loosePath))
                return new(Pm4Stage1SourceMethod.Loose, loosePath!);
            if (_archive is not null)
            {
                string? virtualPath = ResolveMpqVirtualPath(modelPath, _archiveWmoPaths);
                if (!string.IsNullOrEmpty(virtualPath) && _archive.FileExists(virtualPath!))
                    return new(Pm4Stage1SourceMethod.Mpq, virtualPath!);
            }
            return new(Pm4Stage1SourceMethod.Missing, string.Empty);
        }

        public bool TryReadGroups(
            Pm4Stage1SourceResolution resolution, out List<Pm4Stage1GroupTriangles>? groups)
        {
            groups = null;
            if (resolution.Method == Pm4Stage1SourceMethod.Loose)
                return TryReadWmoGroups(resolution.SourcePath, _faceRule, out groups);
            if (resolution.Method == Pm4Stage1SourceMethod.Mpq && _archive is not null)
                return TryReadArchiveGroups(resolution.SourcePath, _faceRule, out groups);
            return false;
        }

        private bool TryReadArchiveGroups(
            string rootVirtualPath, Pm4Stage1FaceRule faceRule,
            out List<Pm4Stage1GroupTriangles>? groups)
        {
            groups = null;
            string normalizedRoot = NormalizeModel(rootVirtualPath);
            int slash = normalizedRoot.LastIndexOf('/');
            if (slash < 0)
                return false;
            string directory = normalizedRoot[..(slash + 1)];
            string stem = StripVersion(Path.GetFileNameWithoutExtension(normalizedRoot));
            string[] groupPaths = _archiveWmoPaths.Where(p =>
            {
                string normalized = NormalizeModel(p);
                if (!normalized.StartsWith(directory, StringComparison.Ordinal))
                    return false;
                string baseName = StripVersion(Path.GetFileNameWithoutExtension(normalized));
                return System.Text.RegularExpressions.Regex.IsMatch(baseName, @"_\d{3}$")
                       && baseName[..^4] == stem;
            }).ToArray();

            var result = new List<Pm4Stage1GroupTriangles>();
            for (int i = 0; i < groupPaths.Length; i++)
            {
                byte[]? bytes = _archive!.ReadFile(groupPaths[i]);
                if (bytes is null || !TryReadGroupTriangles(
                        bytes, i, faceRule, out List<Pm4Stage1Triangle>? triangles,
                        out int currentRuleFaces, out int authorityRuleFaces,
                        out int exactRuleFaces))
                    continue;
                result.Add(new Pm4Stage1GroupTriangles(
                    i, triangles!, currentRuleFaces, authorityRuleFaces, exactRuleFaces));
            }
            groups = result;
            return true;
        }
    }

    private static bool TryReadWmoGroups(
        string rootPath, Pm4Stage1FaceRule faceRule,
        out List<Pm4Stage1GroupTriangles>? groups)
    {
        groups = null;
        try
        {
            string directory = Path.GetDirectoryName(rootPath) ?? string.Empty;
            string stem = Path.GetFileNameWithoutExtension(rootPath);
            string pattern = stem + ".*.wmo";
            var groupPaths = Directory.GetFiles(directory, pattern, SearchOption.TopDirectoryOnly)
                .Where(p => System.Text.RegularExpressions.Regex.IsMatch(
                    Path.GetFileNameWithoutExtension(p), @"_\d{3}$"))
                .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase).ToArray();

            var result = new List<Pm4Stage1GroupTriangles>();
            for (int i = 0; i < groupPaths.Length; i++)
            {
                byte[] bytes = File.ReadAllBytes(groupPaths[i]);
                if (!TryReadGroupTriangles(
                        bytes, i, faceRule, out List<Pm4Stage1Triangle>? triangles,
                        out int currentRuleFaces, out int authorityRuleFaces,
                        out int exactRuleFaces))
                    continue;
                result.Add(new Pm4Stage1GroupTriangles(
                    i, triangles!, currentRuleFaces, authorityRuleFaces, exactRuleFaces));
            }
            groups = result;
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException)
        {
            return false;
        }
    }

    private static bool TryReadGroupTriangles(
        byte[] bytes, int groupIndex, Pm4Stage1FaceRule faceRule,
        out List<Pm4Stage1Triangle>? triangles,
        out int currentRuleFaces, out int authorityRuleFaces, out int exactRuleFaces)
    {
        triangles = null;
        currentRuleFaces = 0;
        authorityRuleFaces = 0;
        exactRuleFaces = 0;
        Dictionary<string, (int Offset, int Size)> top = ScanTopLevelChunks(bytes);
        if (!top.TryGetValue("MOGP", out (int Offset, int Size) mogp))
            return false;
        // ScanChunks already stores the chunk DATA offset (tag+size skipped); adding 8 again
        // walks past the buffer and throws once a source file actually resolves.
        int headerSize = FindGroupHeaderSize(bytes, mogp.Offset, mogp.Size);
        if (headerSize <= 0)
            return false;

        byte[]? mopy = FindSubchunk(bytes, mogp.Offset + headerSize, mogp.Offset + mogp.Size, "MOPY");
        byte[]? movi = FindSubchunk(bytes, mogp.Offset + headerSize, mogp.Offset + mogp.Size, "MOVI")
                       ?? FindSubchunk(bytes, mogp.Offset + headerSize, mogp.Offset + mogp.Size, "MOIN");
        byte[]? movt = FindSubchunk(bytes, mogp.Offset + headerSize, mogp.Offset + mogp.Size, "MOVT");
        if (mopy is null || movi is null || movt is null)
            return false;

        int mopyStride;
        if (top.TryGetValue("MVER", out (int MverOffset, int MverSize) mver) && mver.MverSize >= 4)
        {
            uint version = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(mver.MverOffset, 4));
            mopyStride = version >= 17 ? 2 : 4;
        }
        else
        {
            mopyStride = mopy.Length % 4 == 0 ? 4 : 2;
        }
        int faceCount = mopy.Length / mopyStride;
        int vertexCount = movt.Length / 12;
        var vertices = new Vector3[vertexCount];
        for (int i = 0; i < vertexCount; i++)
            vertices[i] = new Vector3(ReadSingle(movt, i * 12), ReadSingle(movt, i * 12 + 4), ReadSingle(movt, i * 12 + 8));

        var result = new List<Pm4Stage1Triangle>();
        for (int f = 0; f < faceCount; f++)
        {
            byte flags = mopy[f * mopyStride];
            int baseIndex = f * 6;
            if (baseIndex + 5 >= movi.Length)
                break;
            int i0 = BinaryPrimitives.ReadUInt16LittleEndian(movi.AsSpan(baseIndex, 2));
            int i1 = BinaryPrimitives.ReadUInt16LittleEndian(movi.AsSpan(baseIndex + 2, 2));
            int i2 = BinaryPrimitives.ReadUInt16LittleEndian(movi.AsSpan(baseIndex + 4, 2));
            if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount)
                continue;
            bool current = IsCollidableFace(flags);
            bool authority = IsWalkableFace(
                flags, vertices[i0], vertices[i1], vertices[i2], Pm4Stage1FaceRule.Authority);
            bool exact = IsWalkableFace(
                flags, vertices[i0], vertices[i1], vertices[i2], Pm4Stage1FaceRule.Exact);
            if (current)
                currentRuleFaces++;
            if (authority)
                authorityRuleFaces++;
            if (exact)
                exactRuleFaces++;
            bool selected = faceRule switch
            {
                Pm4Stage1FaceRule.Authority => authority,
                Pm4Stage1FaceRule.Exact => exact,
                _ => current,
            };
            if (!selected)
                continue;
            result.Add(new Pm4Stage1Triangle(groupIndex, vertices[i0], vertices[i1], vertices[i2], flags));
        }
        triangles = result;
        return true;
    }

    private static int FindGroupHeaderSize(byte[] bytes, int start, int size)
    {
        int end = start + size;
        foreach (int candidate in new[] { 0x44, 0x80, 0x38 })
        {
            if (start + candidate + 8 <= end && IsKnownSubchunk(bytes, start + candidate, end))
                return candidate;
        }
        for (int offset = 0x38; start + offset + 8 <= end; offset += 4)
            if (IsKnownSubchunk(bytes, start + offset, end))
                return offset;
        return -1;
    }

    // This client's WMO files store chunk tags byte-reversed (REVM/PGOM/YPOM/IVOM/TVOM), both
    // loose and inside MPQs. ScanChunks already indexes both orientations at top level; the
    // subchunk reader must do the same or every real group is skipped as "unknown".
    private static bool IsTag(byte[] bytes, int position, string tag)
    {
        if (position + 4 > bytes.Length)
            return false;
        string forward = Encoding.ASCII.GetString(bytes, position, 4);
        if (string.Equals(forward, tag, StringComparison.Ordinal))
            return true;
        return string.Equals(new string(forward.Reverse().ToArray()), tag, StringComparison.Ordinal);
    }

    private static bool IsKnownSubchunk(byte[] bytes, int position, int end)
    {
        if (position + 8 > end)
            return false;
        if (!(IsTag(bytes, position, "MOPY") || IsTag(bytes, position, "MOVI")
              || IsTag(bytes, position, "MOIN") || IsTag(bytes, position, "MOVT")
              || IsTag(bytes, position, "MONR") || IsTag(bytes, position, "MOTV")
              || IsTag(bytes, position, "MOBA") || IsTag(bytes, position, "MOBN")
              || IsTag(bytes, position, "MOBR")))
            return false;
        int chunkSize = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(position + 4, 4));
        return chunkSize >= 0 && position + 8 + chunkSize <= end;
    }

    private static byte[]? FindSubchunk(byte[] bytes, int start, int end, string tag)
    {
        int position = start;
        while (position + 8 <= end)
        {
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > end)
                return null;
            if (IsTag(bytes, position, tag))
                return bytes.AsSpan(position + 8, size).ToArray();
            position += 8 + size;
        }
        return null;
    }
}
