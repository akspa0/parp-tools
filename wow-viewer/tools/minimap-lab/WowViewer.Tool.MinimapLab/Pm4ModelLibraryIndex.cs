using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using WowViewer.Core.IO.Wmo;
using WowViewer.Core.Wmo;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Compact 3D geometric signature of a real WoW WMO (or PM4 collision hull) used for
/// two-stage 3D shape retrieval: coarse normal-pitch + Z-slice histogram filtering followed by
/// yaw-invariant bidirectional 3D Chamfer distance alignment.
/// </summary>
public sealed record WmoGeometrySignature(
    string ClientRoot,
    string ClientTag,
    string ModelPath,
    string AssetKind,
    float BoundsMinX,
    float BoundsMinY,
    float BoundsMinZ,
    float BoundsMaxX,
    float BoundsMaxY,
    float BoundsMaxZ,
    float SpanX,
    float SpanY,
    float SpanZ,
    float TotalArea,
    float[] NormalPitchHist8,
    float[] ZSliceHist8,
    float[] SampledPoints3D,
    bool HasOriginRelativeZ = false);

/// <summary>
/// Serializable JSON library of 3D WMO collision-geometry signatures indexed from one or more
/// WoW client roots (Alpha 0.5.3 / Beta 3.0.1 / Retail 3.3.5 MPQ archives and loose directories).
/// </summary>
public sealed record Pm4ModelLibraryFile(
    int Version,
    string BuiltUtc,
    IReadOnlyList<string> ClientRoots,
    IReadOnlyList<WmoGeometrySignature> Assets);

/// <summary>
/// Multi-client WoW WMO 3D collision-geometry indexer and deterministic surface fingerprint extractor.
/// Reads root and group <c>.wmo</c> files directly from client MPQs via <see cref="ViewerClientSession"/>.
/// </summary>
public static partial class Pm4ModelLibraryIndex
{
    public const int CurrentVersion = 2;
    public const int HistogramBins = 8;
    public const int SamplePointCount = 128;
    public const int SampleFloatCount = SamplePointCount * 3;

    /// <summary>
    /// Minimum unit-normal Z for walkable PM4 <c>MSUR</c> surfaces (<c>cos(53°) = 0.601815</c>),
    /// verified in Titi's PM4 specification (<c>PM4.md</c>).
    /// </summary>
    public const float WalkableMinNormalZ = 0.601815f;
    private const float WalkableNormalZRange = 1f - WalkableMinNormalZ;

    // Standard WoW WMO MOPY face flags (see Pm4Generator).
    private const byte WmoMopyNoCollide = 0x04;
    private const byte WmoMopyCollisionFace = 0x08;
    private const byte WmoMopyRenderFace = 0x20;

    private const float MinTriangleDoubleArea = 1e-5f;
    private const float MinTotalArea = 0.05f;
    private const int ProgressLogInterval = 200;

    private static readonly JsonSerializerOptions IndexJsonOptions = new()
    {
        WriteIndented = false,
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
    };

    /// <summary>
    /// Loads a cached WMO geometry index from <paramref name="loadIndexPath"/> when present,
    /// otherwise indexes all root WMOs across <paramref name="clientRoots"/> directly from client MPQs
    /// and optionally saves the resulting index atomically to <paramref name="saveIndexPath"/>.
    /// </summary>
    public static Pm4ModelLibraryFile BuildOrLoadIndex(
        IReadOnlyList<string> clientRoots,
        string? loadIndexPath,
        string? saveIndexPath,
        TextWriter? output = null,
        TextWriter? error = null,
        bool includeM2 = false,
        bool usePd4 = false,
        string? savePd4Dir = null,
        string? loadPd4Dir = null)
    {
        ArgumentNullException.ThrowIfNull(clientRoots);

        TextWriter logOut = output ?? TextWriter.Null;
        TextWriter logErr = error ?? TextWriter.Null;

        if (!string.IsNullOrWhiteSpace(loadIndexPath))
        {
            string fullLoadPath = Path.GetFullPath(loadIndexPath.Trim());
            if (File.Exists(fullLoadPath))
            {
                Pm4ModelLibraryFile loaded = LoadIndex(fullLoadPath);
                logOut.WriteLine(
                    $"[wmo-index] Loaded {loaded.Assets.Count} WMO signatures (v{loaded.Version}, built {loaded.BuiltUtc}) from '{fullLoadPath}'.");
                if (loaded.Version < CurrentVersion)
                {
                    logErr.WriteLine(
                        $"Warning: loaded WMO index '{fullLoadPath}' is v{loaded.Version} (current is v{CurrentVersion}: walkable-only + origin-relative Z). Rebuild for best PM4 matching accuracy.");
                }
                return loaded;
            }

            logErr.WriteLine($"Warning: requested WMO index not found at '{fullLoadPath}'; rebuilding from client roots.");
        }

        Pm4ModelLibraryFile built;
        if (!string.IsNullOrWhiteSpace(loadPd4Dir))
        {
            List<WmoGeometrySignature> pd4Wmos = Pm4Pd4LibraryBuilder.LoadFromPd4Directory(loadPd4Dir, logOut, logErr);
            List<WmoGeometrySignature> allAssets = [.. pd4Wmos];
            List<string> normalizedRoots = [Path.GetFullPath(loadPd4Dir.Trim())];

            if (includeM2 && clientRoots.Count > 0)
            {
                HashSet<string> seenM2Keys = new(StringComparer.OrdinalIgnoreCase);
                foreach (string rawRoot in clientRoots)
                {
                    if (string.IsNullOrWhiteSpace(rawRoot))
                        continue;
                    string fullRoot = Path.GetFullPath(rawRoot.Trim());
                    if (!Directory.Exists(fullRoot))
                        continue;
                    normalizedRoots.Add(fullRoot);
                    using ViewerClientSession session = new(fullRoot);
                    string clientTag = DeriveClientTag(fullRoot);
                    allAssets.AddRange(Pm4M2LibraryMatcher.IndexM2Assets(session, fullRoot, clientTag, seenM2Keys, logOut, logErr));
                }
            }

            built = new Pm4ModelLibraryFile(
                Version: 3,
                BuiltUtc: DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                ClientRoots: normalizedRoots,
                Assets: allAssets.OrderBy(static a => a.ModelPath, StringComparer.OrdinalIgnoreCase).ToArray());
        }
        else
        {
            built = BuildFromClients(
                clientRoots,
                logOut,
                logErr,
                includeM2,
                usePd4: usePd4 || !string.IsNullOrWhiteSpace(savePd4Dir),
                savePd4Dir: savePd4Dir);
        }

        if (!string.IsNullOrWhiteSpace(saveIndexPath))
        {
            string fullSavePath = Path.GetFullPath(saveIndexPath.Trim());
            SaveIndex(fullSavePath, built);
            logOut.WriteLine($"[wmo-index] Saved {built.Assets.Count} WMO signatures to '{fullSavePath}'.");
        }

        return built;
    }

    /// <summary>
    /// Indexes all deduplicated root <c>.wmo</c> assets across the given WoW client roots.
    /// </summary>
    public static Pm4ModelLibraryFile BuildFromClients(
        IReadOnlyList<string> clientRoots,
        TextWriter? output = null,
        TextWriter? error = null,
        bool includeM2 = false,
        bool usePd4 = false,
        string? savePd4Dir = null)
    {
        ArgumentNullException.ThrowIfNull(clientRoots);

        TextWriter logOut = output ?? TextWriter.Null;
        TextWriter logErr = error ?? TextWriter.Null;

        List<string> normalizedRoots = [];
        HashSet<string> seenModelKeys = new(StringComparer.OrdinalIgnoreCase);
        ConcurrentBag<WmoGeometrySignature> collected = [];

        foreach (string rawRoot in clientRoots)
        {
            if (string.IsNullOrWhiteSpace(rawRoot))
                continue;

            string fullRoot = Path.GetFullPath(rawRoot.Trim());
            if (!Directory.Exists(fullRoot))
            {
                logErr.WriteLine($"Warning: WMO client root not found, skipping: '{fullRoot}'.");
                continue;
            }

            normalizedRoots.Add(fullRoot);
            string clientTag = DeriveClientTag(fullRoot);

            ViewerClientSession session;
            try
            {
                session = new ViewerClientSession(fullRoot);
            }
            catch (Exception ex)
            {
                logErr.WriteLine($"Warning: failed to open client root '{fullRoot}': {ex.Message}");
                continue;
            }

            using (session)
            {
                bool buildPd4 = usePd4 || !string.IsNullOrWhiteSpace(savePd4Dir);
                if (buildPd4)
                {
                    List<WmoGeometrySignature> pd4Wmos = Pm4Pd4LibraryBuilder.BuildPd4WmoSignatures(
                        session, fullRoot, clientTag, seenModelKeys, savePd4Dir, logOut, logErr);
                    foreach (WmoGeometrySignature wmo in pd4Wmos)
                        collected.Add(wmo);
                }
                else
                {
                    List<(string NormalizedKey, string VirtualPath)> rootWmos = DiscoverRootWmos(session, fullRoot, seenModelKeys);
                    if (rootWmos.Count == 0)
                    {
                        logOut.WriteLine($"[wmo-index] {clientTag}: 0 new root WMOs discovered.");
                    }
                    else
                    {
                        logOut.WriteLine($"[wmo-index] {clientTag}: indexing {rootWmos.Count} root WMOs from '{fullRoot}'...");

                        object readLock = new();
                        Stopwatch sw = Stopwatch.StartNew();
                        int processed = 0;
                        int indexed = 0;
                        int skipped = 0;

                        Parallel.ForEach(
                            rootWmos,
                            new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount },
                            item =>
                            {
                                WmoGeometrySignature? signature = TryIndexSingleWmo(
                                    session,
                                    readLock,
                                    fullRoot,
                                    clientTag,
                                    item.VirtualPath);

                                if (signature is not null)
                                {
                                    collected.Add(signature);
                                    Interlocked.Increment(ref indexed);
                                }
                                else
                                {
                                    Interlocked.Increment(ref skipped);
                                }

                                int done = Interlocked.Increment(ref processed);
                                if (done % ProgressLogInterval == 0 || done == rootWmos.Count)
                                {
                                    double elapsedSec = Math.Max(0.001, sw.Elapsed.TotalSeconds);
                                    double rate = done / elapsedSec;
                                    lock (logOut)
                                    {
                                        logOut.WriteLine(
                                            $"[wmo-index {done}/{rootWmos.Count} | {rate:F0}/s | elapsed {elapsedSec:F1}s]");
                                    }
                                }
                            });

                        logOut.WriteLine(
                            $"[wmo-index] {clientTag}: indexed {indexed} WMOs (skipped {skipped}) in {sw.Elapsed.TotalSeconds:F1}s.");
                    }
                }

                if (includeM2)
                {
                    List<WmoGeometrySignature> m2Assets = Pm4M2LibraryMatcher.IndexM2Assets(
                        session, fullRoot, clientTag, seenModelKeys, logOut, logErr);
                    foreach (WmoGeometrySignature m2 in m2Assets)
                        collected.Add(m2);
                }
            }
        }

        WmoGeometrySignature[] orderedAssets = collected
            .OrderBy(static a => a.ModelPath, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        int indexVersion = usePd4 || !string.IsNullOrWhiteSpace(savePd4Dir) ? 3 : CurrentVersion;
        return new Pm4ModelLibraryFile(
            indexVersion,
            DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture),
            normalizedRoots,
            orderedAssets);
    }

    /// <summary>
    /// Loads a previously saved <see cref="Pm4ModelLibraryFile"/> from disk.
    /// </summary>
    public static Pm4ModelLibraryFile LoadIndex(string indexPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(indexPath);
        string fullPath = Path.GetFullPath(indexPath);
        if (!File.Exists(fullPath))
            throw new FileNotFoundException($"WMO geometry index file not found: '{fullPath}'.", fullPath);

        using FileStream stream = File.OpenRead(fullPath);
        Pm4ModelLibraryFile? loaded = JsonSerializer.Deserialize<Pm4ModelLibraryFile>(stream, IndexJsonOptions);
        if (loaded is null)
            throw new InvalidDataException($"Failed to deserialize WMO geometry index '{fullPath}'.");

        return loaded;
    }

    /// <summary>
    /// Atomically writes <paramref name="library"/> to <paramref name="indexPath"/> as JSON.
    /// </summary>
    public static void SaveIndex(string indexPath, Pm4ModelLibraryFile library)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(indexPath);
        ArgumentNullException.ThrowIfNull(library);

        string fullPath = Path.GetFullPath(indexPath);
        string? dir = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrWhiteSpace(dir))
            Directory.CreateDirectory(dir);

        string tempPath = $"{fullPath}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp";
        try
        {
            using (FileStream stream = File.Create(tempPath))
            {
                JsonSerializer.Serialize(stream, library, IndexJsonOptions);
            }

            File.Move(tempPath, fullPath, overwrite: true);
        }
        finally
        {
            if (File.Exists(tempPath))
            {
                try { File.Delete(tempPath); }
                catch { }
            }
        }
    }

    /// <summary>
    /// Pure 3D geometry fingerprint extractor shared by both MPQ WMO indexing, PM4 hull extraction,
    /// and synthetic unit tests. Filters to walkable surfaces (<c>normal.Z &gt;= cos(53°) = 0.601815</c>,
    /// falling back to <c>|normal.Z| &gt;= 0.601815</c> and then all collidable triangles if none exist),
    /// computes bounding box, area-weighted 8-bin walkable normal-pitch histogram over <c>[0.601815, 1.0]</c>,
    /// area-weighted 8-bin Z-slice histogram over <c>[minZ, maxZ]</c>, and deterministic stratified
    /// area-weighted 128-point 3D surface sample centered in XY at <c>(0.5*(minX+maxX), 0.5*(minY+maxY))</c>.
    /// When <paramref name="useOriginRelativeZ"/> is <c>true</c>, sample Z values are stored in true
    /// local-origin coordinates (<c>pz - zOrigin</c>); otherwise they are shifted by <c>minZ</c>.
    /// </summary>
    public static WmoGeometrySignature? ExtractWmoGeometrySignatureFromTriangles(
        string clientRoot,
        string clientTag,
        string modelPath,
        IReadOnlyList<Vector3> vertices,
        IReadOnlyList<(int A, int B, int C)> triangles,
        IReadOnlyList<byte>? mopyFlags = null,
        string assetKind = "WMO",
        bool useOriginRelativeZ = true,
        float zOrigin = 0f,
        bool filterWalkable = true)
    {
        ArgumentNullException.ThrowIfNull(vertices);
        ArgumentNullException.ThrowIfNull(triangles);

        if (vertices.Count == 0 || triangles.Count == 0)
            return null;

        List<TriangleSampleData> selected = CollectSelectedTriangles(vertices, triangles, mopyFlags, filterWalkable);
        if (selected.Count == 0)
            return null;

        float minX = float.PositiveInfinity;
        float minY = float.PositiveInfinity;
        float minZ = float.PositiveInfinity;
        float maxX = float.NegativeInfinity;
        float maxY = float.NegativeInfinity;
        float maxZ = float.NegativeInfinity;
        float totalArea = 0f;

        for (int i = 0; i < selected.Count; i++)
        {
            TriangleSampleData tri = selected[i];
            totalArea += tri.Area;
            ExpandBounds(tri.A, ref minX, ref minY, ref minZ, ref maxX, ref maxY, ref maxZ);
            ExpandBounds(tri.B, ref minX, ref minY, ref minZ, ref maxX, ref maxY, ref maxZ);
            ExpandBounds(tri.C, ref minX, ref minY, ref minZ, ref maxX, ref maxY, ref maxZ);
        }

        if (!float.IsFinite(totalArea) || totalArea < MinTotalArea || !float.IsFinite(minX))
            return null;

        float spanX = maxX - minX;
        float spanY = maxY - minY;
        float spanZ = maxZ - minZ;
        float invSpanZ = 1f / MathF.Max(spanZ, 0.1f);

        float[] normalPitchHist = new float[HistogramBins];
        float[] zSliceHist = new float[HistogramBins];
        float[] cdf = new float[selected.Count];

        float cumulative = 0f;
        for (int i = 0; i < selected.Count; i++)
        {
            TriangleSampleData tri = selected[i];
            float area = tri.Area;
            cumulative += area;
            cdf[i] = cumulative;

            float pitchNorm = Math.Clamp((tri.AbsNormalZ - WalkableMinNormalZ) / WalkableNormalZRange, 0f, 1f);
            int pitchBin = Math.Clamp((int)(pitchNorm * HistogramBins), 0, HistogramBins - 1);
            normalPitchHist[pitchBin] += area;

            float centroidZ = (tri.A.Z + tri.B.Z + tri.C.Z) * (1f / 3f);
            float relZ = Math.Clamp((centroidZ - minZ) * invSpanZ, 0f, 1f);
            int zBin = Math.Clamp((int)(relZ * HistogramBins), 0, HistogramBins - 1);
            zSliceHist[zBin] += area;
        }

        NormalizeL2InPlace(normalPitchHist);
        NormalizeL2InPlace(zSliceHist);

        float midX = 0.5f * (minX + maxX);
        float midY = 0.5f * (minY + maxY);
        float sampleZShift = useOriginRelativeZ ? zOrigin : minZ;
        float[] sampledPoints = new float[SampleFloatCount];

        for (int s = 0; s < SamplePointCount; s++)
        {
            float target = ((s + 0.5f) / SamplePointCount) * cumulative;
            int triIdx = BinarySearchCdf(cdf, target);
            TriangleSampleData tri = selected[triIdx];

            // Deterministic Halton (base 2, base 3) uniform triangle barycentric sampling.
            float r1 = Halton(s + 1, 2);
            float r2 = Halton(s + 1, 3);
            float sqrtR1 = MathF.Sqrt(r1);
            float w0 = 1f - sqrtR1;
            float w1 = sqrtR1 * (1f - r2);
            float w2 = sqrtR1 * r2;

            float px = (w0 * tri.A.X) + (w1 * tri.B.X) + (w2 * tri.C.X);
            float py = (w0 * tri.A.Y) + (w1 * tri.B.Y) + (w2 * tri.C.Y);
            float pz = (w0 * tri.A.Z) + (w1 * tri.B.Z) + (w2 * tri.C.Z);

            int baseOffset = s * 3;
            sampledPoints[baseOffset] = px - midX;
            sampledPoints[baseOffset + 1] = py - midY;
            sampledPoints[baseOffset + 2] = pz - sampleZShift;
        }

        return new WmoGeometrySignature(
            ClientRoot: clientRoot ?? string.Empty,
            ClientTag: clientTag ?? string.Empty,
            ModelPath: modelPath ?? string.Empty,
            AssetKind: string.IsNullOrWhiteSpace(assetKind) ? "WMO" : assetKind,
            BoundsMinX: minX,
            BoundsMinY: minY,
            BoundsMinZ: minZ,
            BoundsMaxX: maxX,
            BoundsMaxY: maxY,
            BoundsMaxZ: maxZ,
            SpanX: spanX,
            SpanY: spanY,
            SpanZ: spanZ,
            TotalArea: cumulative,
            NormalPitchHist8: normalPitchHist,
            ZSliceHist8: zSliceHist,
            SampledPoints3D: sampledPoints,
            HasOriginRelativeZ: useOriginRelativeZ);
    }

    internal static bool IsWmoCollidableFace(byte flags)
    {
        bool isCollisionFace = (flags & WmoMopyCollisionFace) != 0;
        bool isRenderCollidable = (flags & (WmoMopyRenderFace | WmoMopyNoCollide)) == WmoMopyRenderFace;
        return isCollisionFace || isRenderCollidable;
    }

    internal static string NormalizeModelKey(string modelPath)
    {
        return modelPath
            .Trim()
            .Replace('/', '\\')
            .TrimStart('\\')
            .ToLowerInvariant();
    }

    internal static bool IsRootWmoPath(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
            return false;
        if (!path.EndsWith(".wmo", StringComparison.OrdinalIgnoreCase))
            return false;
        return !WmoGroupFilePattern().IsMatch(path);
    }

    internal static List<(string NormalizedKey, string VirtualPath)> DiscoverRootWmos(
        ViewerClientSession session,
        string fullRoot,
        HashSet<string> seenModelKeys)
    {
        List<(string NormalizedKey, string VirtualPath)> discovered = [];

        foreach (string file in session.BootstrapResult.AllFiles)
        {
            if (!IsRootWmoPath(file))
                continue;

            string normalized = NormalizeModelKey(file);
            if (seenModelKeys.Add(normalized))
                discovered.Add((normalized, file.Replace('/', '\\').TrimStart('\\')));
        }

        // Also discover loose .wmo files under clientRoot and clientRoot/Data.
        string[] looseRoots = Directory.Exists(Path.Combine(fullRoot, "Data"))
            ? [fullRoot, Path.Combine(fullRoot, "Data")]
            : [fullRoot];

        foreach (string looseRoot in looseRoots)
        {
            string worldDir = Path.Combine(looseRoot, "World");
            if (!Directory.Exists(worldDir))
                continue;

            IEnumerable<string> looseWmos;
            try
            {
                looseWmos = Directory.EnumerateFiles(worldDir, "*.wmo", SearchOption.AllDirectories);
            }
            catch
            {
                continue;
            }

            foreach (string fullFile in looseWmos)
            {
                string rel = Path.GetRelativePath(looseRoot, fullFile).Replace('/', '\\');
                if (!IsRootWmoPath(rel))
                    continue;

                string normalized = NormalizeModelKey(rel);
                if (seenModelKeys.Add(normalized))
                    discovered.Add((normalized, rel));
            }
        }

        discovered.Sort(static (a, b) => StringComparer.OrdinalIgnoreCase.Compare(a.NormalizedKey, b.NormalizedKey));
        return discovered;
    }

    private static WmoGeometrySignature? TryIndexSingleWmo(
        ViewerClientSession session,
        object readLock,
        string clientRoot,
        string clientTag,
        string rootVirtualPath)
    {
        byte[]? rootBytes;
        lock (readLock)
        {
            rootBytes = session.ReadFile(rootVirtualPath);
        }

        if (rootBytes is not { Length: > 0 })
            return null;

        WmoSummary summary;
        try
        {
            using MemoryStream ms = new(rootBytes, writable: false);
            summary = WmoSummaryReader.Read(ms, rootVirtualPath);
        }
        catch
        {
            return null;
        }

        List<Vector3> allVertices = [];
        List<(int A, int B, int C)> allTriangles = [];
        List<byte> allMopyFlags = [];
        bool anyMopyFlags = false;

        // 1. Check for embedded MOGP groups (Alpha v14 WMOs).
        IReadOnlyList<WmoEmbeddedGroupMeshDetail> embeddedGroups = [];
        try
        {
            using MemoryStream ms = new(rootBytes, writable: false);
            embeddedGroups = WmoEmbeddedGroupMeshDetailReader.Read(ms, rootVirtualPath);
        }
        catch
        {
        }

        if (embeddedGroups.Count > 0)
        {
            foreach (WmoEmbeddedGroupMeshDetail group in embeddedGroups)
                AppendGroupMesh(group.Mesh, allVertices, allTriangles, allMopyFlags, ref anyMopyFlags);
        }
        else if (summary.ReportedGroupCount > 0)
        {
            // 2. Read external group files: baseName_000.wmo .. baseName_{N-1}.wmo
            string baseWithoutExt = rootVirtualPath[..^4];
            int groupCount = Math.Min(summary.ReportedGroupCount, 512);

            for (int g = 0; g < groupCount; g++)
            {
                string groupVirtualPath = $"{baseWithoutExt}_{g:D3}.wmo";
                byte[]? groupBytes;
                lock (readLock)
                {
                    groupBytes = session.ReadFile(groupVirtualPath);
                }

                if (groupBytes is not { Length: > 0 })
                    continue;

                try
                {
                    using MemoryStream groupStream = new(groupBytes, writable: false);
                    WmoGroupMeshDetail mesh = WmoGroupMeshDetailReader.Read(groupStream, groupVirtualPath);
                    AppendGroupMesh(mesh, allVertices, allTriangles, allMopyFlags, ref anyMopyFlags);
                }
                catch
                {
                    // Skip corrupt or unsupported group cleanly.
                }
            }
        }

        if (allVertices.Count == 0 || allTriangles.Count == 0)
            return null;

        return ExtractWmoGeometrySignatureFromTriangles(
            clientRoot,
            clientTag,
            rootVirtualPath,
            allVertices,
            allTriangles,
            anyMopyFlags ? allMopyFlags : null,
            assetKind: "WMO");
    }

    private static void AppendGroupMesh(
        WmoGroupMeshDetail mesh,
        List<Vector3> allVertices,
        List<(int A, int B, int C)> allTriangles,
        List<byte> allMopyFlags,
        ref bool anyMopyFlags)
    {
        if (mesh.Vertices.Count == 0 || mesh.Indices.Count < 3)
            return;

        int vertexBase = allVertices.Count;
        int localVertCount = mesh.Vertices.Count;
        for (int i = 0; i < localVertCount; i++)
            allVertices.Add(mesh.Vertices[i]);

        int faceCount = mesh.Indices.Count / 3;
        bool hasFaceMaterials = mesh.FaceMaterials.Count >= faceCount && faceCount > 0;
        if (hasFaceMaterials)
            anyMopyFlags = true;

        for (int f = 0; f < faceCount; f++)
        {
            int i0 = mesh.Indices[f * 3];
            int i1 = mesh.Indices[(f * 3) + 1];
            int i2 = mesh.Indices[(f * 3) + 2];
            if (i0 >= localVertCount || i1 >= localVertCount || i2 >= localVertCount)
                continue;

            allTriangles.Add((vertexBase + i0, vertexBase + i1, vertexBase + i2));
            allMopyFlags.Add(hasFaceMaterials ? mesh.FaceMaterials[f].Flags : WmoMopyRenderFace);
        }
    }

    private static List<TriangleSampleData> CollectSelectedTriangles(
        IReadOnlyList<Vector3> vertices,
        IReadOnlyList<(int A, int B, int C)> triangles,
        IReadOnlyList<byte>? mopyFlags,
        bool filterWalkable)
    {
        List<TriangleSampleData> collidable = CollectCollidableTriangles(vertices, triangles, mopyFlags);
        if (!filterWalkable || collidable.Count == 0)
            return collidable;

        // PM4 MSUR contains only walkable surfaces (normal.Z >= cos(53°) = 0.601815).
        // Prefer upward-facing walkable triangles (normal.Z >= 0.601815), fall back to
        // |normal.Z| >= 0.601815 if winding is inverted, and fall back to all collidable
        // triangles only if zero walkable triangles exist.
        List<TriangleSampleData> upwardWalkable = new(collidable.Count);
        float upwardArea = 0f;
        for (int i = 0; i < collidable.Count; i++)
        {
            TriangleSampleData tri = collidable[i];
            if (tri.NormalZ >= WalkableMinNormalZ)
            {
                upwardWalkable.Add(tri);
                upwardArea += tri.Area;
            }
        }

        if (upwardWalkable.Count > 0 && upwardArea >= MinTotalArea)
            return upwardWalkable;

        List<TriangleSampleData> eitherWindingWalkable = new(collidable.Count);
        float eitherArea = 0f;
        for (int i = 0; i < collidable.Count; i++)
        {
            TriangleSampleData tri = collidable[i];
            if (tri.AbsNormalZ >= WalkableMinNormalZ)
            {
                eitherWindingWalkable.Add(tri);
                eitherArea += tri.Area;
            }
        }

        if (eitherWindingWalkable.Count > 0 && eitherArea >= MinTotalArea)
            return eitherWindingWalkable;

        return collidable;
    }

    private static List<TriangleSampleData> CollectCollidableTriangles(
        IReadOnlyList<Vector3> vertices,
        IReadOnlyList<(int A, int B, int C)> triangles,
        IReadOnlyList<byte>? mopyFlags)
    {
        bool hasFlags = mopyFlags is not null && mopyFlags.Count >= triangles.Count;

        if (hasFlags)
        {
            List<TriangleSampleData> collidable = BuildTriangleList(vertices, triangles, mopyFlags!, strictCollidable: true);
            if (collidable.Count > 0)
                return collidable;

            // Fallback 1: exclude only explicit NoCollide faces (handles Alpha v14 MOPY flags).
            List<TriangleSampleData> nonNoCollide = BuildTriangleList(vertices, triangles, mopyFlags!, strictCollidable: false);
            if (nonNoCollide.Count > 0)
                return nonNoCollide;
        }

        // Fallback 2: all valid non-degenerate faces.
        return BuildTriangleList(vertices, triangles, null, strictCollidable: false);
    }

    private static List<TriangleSampleData> BuildTriangleList(
        IReadOnlyList<Vector3> vertices,
        IReadOnlyList<(int A, int B, int C)> triangles,
        IReadOnlyList<byte>? mopyFlags,
        bool strictCollidable)
    {
        int vertCount = vertices.Count;
        List<TriangleSampleData> list = new(triangles.Count);

        for (int i = 0; i < triangles.Count; i++)
        {
            if (mopyFlags is not null)
            {
                byte flags = mopyFlags[i];
                if (strictCollidable)
                {
                    if (!IsWmoCollidableFace(flags))
                        continue;
                }
                else
                {
                    if ((flags & WmoMopyNoCollide) != 0)
                        continue;
                }
            }

            (int aIdx, int bIdx, int cIdx) = triangles[i];
            if ((uint)aIdx >= (uint)vertCount || (uint)bIdx >= (uint)vertCount || (uint)cIdx >= (uint)vertCount)
                continue;

            Vector3 a = vertices[aIdx];
            Vector3 b = vertices[bIdx];
            Vector3 c = vertices[cIdx];
            if (!IsFinite(a) || !IsFinite(b) || !IsFinite(c))
                continue;

            Vector3 cross = Vector3.Cross(b - a, c - a);
            float doubleArea = cross.Length();
            if (!float.IsFinite(doubleArea) || doubleArea <= MinTriangleDoubleArea)
                continue;

            float normalZ = Math.Clamp(cross.Z / doubleArea, -1f, 1f);
            float absNormalZ = MathF.Abs(normalZ);
            list.Add(new TriangleSampleData(a, b, c, 0.5f * doubleArea, normalZ, absNormalZ));
        }

        return list;
    }

    private static void ExpandBounds(
        Vector3 v,
        ref float minX,
        ref float minY,
        ref float minZ,
        ref float maxX,
        ref float maxY,
        ref float maxZ)
    {
        if (v.X < minX) minX = v.X;
        if (v.Y < minY) minY = v.Y;
        if (v.Z < minZ) minZ = v.Z;
        if (v.X > maxX) maxX = v.X;
        if (v.Y > maxY) maxY = v.Y;
        if (v.Z > maxZ) maxZ = v.Z;
    }

    private static bool IsFinite(Vector3 v)
        => float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z);

    private static void NormalizeL2InPlace(float[] vec)
    {
        double sumSq = 0.0;
        for (int i = 0; i < vec.Length; i++)
            sumSq += (double)vec[i] * vec[i];

        if (sumSq <= 1e-18)
            return;

        float invNorm = (float)(1.0 / Math.Sqrt(sumSq));
        for (int i = 0; i < vec.Length; i++)
            vec[i] *= invNorm;
    }

    private static int BinarySearchCdf(float[] cdf, float target)
    {
        int lo = 0;
        int hi = cdf.Length - 1;
        while (lo < hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            if (cdf[mid] < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

    private static float Halton(int index, int radix)
    {
        float f = 1f;
        float r = 0f;
        int i = index;
        while (i > 0)
        {
            f /= radix;
            r += f * (i % radix);
            i /= radix;
        }
        return r;
    }

    private static string DeriveClientTag(string fullRoot)
    {
        string trimmed = fullRoot.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        string leaf = Path.GetFileName(trimmed);
        return string.IsNullOrWhiteSpace(leaf) ? trimmed : leaf;
    }

    [GeneratedRegex(@"_\d{3}\.wmo$", RegexOptions.IgnoreCase)]
    private static partial Regex WmoGroupFilePattern();

    private readonly record struct TriangleSampleData(
        Vector3 A,
        Vector3 B,
        Vector3 C,
        float Area,
        float NormalZ,
        float AbsNormalZ);
}
