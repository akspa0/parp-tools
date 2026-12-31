using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Text.Json;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.IO.Wmo;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;
using WowViewer.Core.Wmo;

namespace WowViewer.Tool.MinimapLab;

/// <summary>Single saved Stage-1 <c>.pd4</c> entry recorded in <c>pd4-manifest.json</c>.</summary>
public sealed record Pd4ManifestEntry(
    string ModelPath,
    string Pd4RelativePath,
    string ClientTag,
    string ClientRoot,
    int SurfaceCount,
    int VertexCount);

/// <summary>Directory manifest for a saved Stage-1 PD4 WMO object library.</summary>
public sealed record Pd4LibraryManifest(
    int Version,
    string BuiltUtc,
    IReadOnlyList<Pd4ManifestEntry> Entries);

/// <summary>
/// Builds, saves, and loads Stage-1 <c>.pd4</c> WMO object-library signatures using
/// <see cref="Pm4NavmeshMasterBuilder.BuildStage1Wmo(Pm4WmoPlacementInput, Pm4MasteringOptions)"/>
/// so WMO matching runs against Titi-mastered walkable/merged/clearance-cut surfaces rather than
/// raw unmastered WMO collision geometry.
/// </summary>
public static class Pm4Pd4LibraryBuilder
{
    public const int ManifestVersion = 1;
    public const string ManifestFileName = "pd4-manifest.json";
    private const byte UnderLiquidFlagBit = 0x04;
    private const int ProgressLogInterval = 200;

    private static readonly JsonSerializerOptions ManifestJsonOptions = new()
    {
        WriteIndented = true,
    };

    /// <summary>
    /// Discovers deduplicated root <c>.wmo</c> files in <paramref name="session"/>, runs Stage-1
    /// PD4 mastering on each WMO, optionally writes <c>.pd4</c> binaries + <c>pd4-manifest.json</c>
    /// under <paramref name="savePd4Dir"/>, and returns exact Stage-1 floor signatures.
    /// </summary>
    public static List<WmoGeometrySignature> BuildPd4WmoSignatures(
        ViewerClientSession session,
        string fullRoot,
        string clientTag,
        HashSet<string> seenModelKeys,
        string? savePd4Dir,
        TextWriter logOut,
        TextWriter logErr)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentNullException.ThrowIfNull(seenModelKeys);
        ArgumentNullException.ThrowIfNull(logOut);
        ArgumentNullException.ThrowIfNull(logErr);

        List<(string NormalizedKey, string VirtualPath)> rootWmos =
            Pm4ModelLibraryIndex.DiscoverRootWmos(session, fullRoot, seenModelKeys);
        if (rootWmos.Count == 0)
        {
            logOut.WriteLine($"[pd4-index] {clientTag}: 0 new root WMOs discovered.");
            return [];
        }

        string? fullSaveDir = !string.IsNullOrWhiteSpace(savePd4Dir)
            ? Path.GetFullPath(savePd4Dir.Trim())
            : null;
        if (fullSaveDir is not null)
            Directory.CreateDirectory(fullSaveDir);

        logOut.WriteLine($"[pd4-index] {clientTag}: mastering Stage-1 PD4 for {rootWmos.Count} root WMOs from '{fullRoot}'...");

        Pm4MasteringOptions stage1Options = new(
            MprrOnly: false,
            GeneratePd4: fullSaveDir is not null,
            IncludeM2Hulls: false);

        ConcurrentBag<WmoGeometrySignature> collected = [];
        ConcurrentBag<Pd4ManifestEntry> manifestEntries = [];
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
                WmoGeometrySignature? sig = TryMasterSingleWmo(
                    session,
                    readLock,
                    fullRoot,
                    clientTag,
                    item.VirtualPath,
                    stage1Options,
                    fullSaveDir,
                    manifestEntries,
                    logErr);

                if (sig is not null)
                {
                    collected.Add(sig);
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
                            $"[pd4-index {done}/{rootWmos.Count} | indexed={indexed} | {rate:F0}/s | elapsed {elapsedSec:F1}s]");
                    }
                }
            });

        if (fullSaveDir is not null && !manifestEntries.IsEmpty)
            MergeAndWriteManifest(fullSaveDir, manifestEntries);

        logOut.WriteLine(
            $"[pd4-index] {clientTag}: indexed {indexed} Stage-1 PD4 WMOs (skipped {skipped}) in {sw.Elapsed.TotalSeconds:F1}s.");

        return collected
            .OrderBy(static a => a.ModelPath, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    /// <summary>
    /// Extracts a WMO <see cref="WmoGeometrySignature"/> from an in-memory Stage-1 mastering result,
    /// keeping ordinary non-liquid WMO floor surfaces (<c>(MSUR.GroupKey &amp; 0x04) == 0</c>).
    /// </summary>
    public static WmoGeometrySignature? ExtractSignatureFromStage1(
        string clientRoot,
        string clientTag,
        string modelPath,
        Pm4Stage1WmoResult stage1)
    {
        ArgumentNullException.ThrowIfNull(stage1);
        if (stage1.LocalMsvt.Count == 0 || stage1.Msvi.Count < 3 || stage1.Msur.Count == 0)
            return null;

        List<(int A, int B, int C)> tris = [];
        int vertCount = stage1.LocalMsvt.Count;
        for (int s = 0; s < stage1.Msur.Count; s++)
        {
            Pm4GenerationMsur surf = stage1.Msur[s];
            if ((surf.GroupKey & UnderLiquidFlagBit) != 0)
                continue;

            int first = checked((int)surf.MsviFirstIndex);
            int count = surf.IndexCount;
            if (count < 3 || first + count > stage1.Msvi.Count)
                continue;

            int v0 = checked((int)stage1.Msvi[first]);
            if ((uint)v0 >= (uint)vertCount)
                continue;

            for (int k = 1; k + 1 < count; k++)
            {
                int v1 = checked((int)stage1.Msvi[first + k]);
                int v2 = checked((int)stage1.Msvi[first + k + 1]);
                if ((uint)v1 >= (uint)vertCount || (uint)v2 >= (uint)vertCount)
                    continue;

                tris.Add((v0, v1, v2));
            }
        }

        if (tris.Count == 0)
            return null;

        return Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            clientRoot: clientRoot,
            clientTag: clientTag,
            modelPath: modelPath,
            vertices: stage1.LocalMsvt,
            triangles: tris,
            mopyFlags: null,
            assetKind: "WMO",
            useOriginRelativeZ: true,
            zOrigin: 0f,
            filterWalkable: false);
    }

    /// <summary>
    /// Reads a saved <c>.pd4</c> file back into a <see cref="WmoGeometrySignature"/>.
    /// Restores model-local axes because <c>Pm4BinaryWriter.WritePd4Msvt</c> writes <c>(v.Y, v.X, v.Z)</c>.
    /// </summary>
    public static WmoGeometrySignature? ExtractSignatureFromPd4File(
        string pd4Path,
        string modelPath,
        string clientTag = "pd4",
        string clientRoot = "")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pd4Path);
        if (!File.Exists(pd4Path))
            return null;

        Pm4ResearchDocument doc = Pm4ResearchReader.ReadFile(pd4Path);
        IReadOnlyList<Vector3> rawMsvt = doc.KnownChunks.Msvt;
        IReadOnlyList<uint> msvi = doc.KnownChunks.Msvi;
        IReadOnlyList<Pm4MsurEntry> msur = doc.KnownChunks.Msur;
        if (rawMsvt.Count == 0 || msvi.Count < 3 || msur.Count == 0)
            return null;

        // WritePd4Msvt serializes (v.Y, v.X, v.Z), so swap X and Y back to model-local space.
        Vector3[] localVerts = new Vector3[rawMsvt.Count];
        for (int i = 0; i < rawMsvt.Count; i++)
        {
            Vector3 raw = rawMsvt[i];
            localVerts[i] = new Vector3(raw.Y, raw.X, raw.Z);
        }

        List<(int A, int B, int C)> tris = [];
        for (int s = 0; s < msur.Count; s++)
        {
            Pm4MsurEntry surf = msur[s];
            if ((surf.GroupKey & UnderLiquidFlagBit) != 0)
                continue;

            int first = checked((int)surf.MsviFirstIndex);
            int count = surf.IndexCount;
            if (count < 3 || first + count > msvi.Count)
                continue;

            int v0 = checked((int)msvi[first]);
            if ((uint)v0 >= (uint)localVerts.Length)
                continue;

            for (int k = 1; k + 1 < count; k++)
            {
                int v1 = checked((int)msvi[first + k]);
                int v2 = checked((int)msvi[first + k + 1]);
                if ((uint)v1 >= (uint)localVerts.Length || (uint)v2 >= (uint)localVerts.Length)
                    continue;

                tris.Add((v0, v1, v2));
            }
        }

        if (tris.Count == 0)
            return null;

        return Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            clientRoot: clientRoot,
            clientTag: clientTag,
            modelPath: modelPath,
            vertices: localVerts,
            triangles: tris,
            mopyFlags: null,
            assetKind: "WMO",
            useOriginRelativeZ: true,
            zOrigin: 0f,
            filterWalkable: false);
    }

    /// <summary>
    /// Loads a previously saved Stage-1 PD4 directory (reading <c>pd4-manifest.json</c> when
    /// present or enumerating <c>*.pd4</c> recursively).
    /// </summary>
    public static List<WmoGeometrySignature> LoadFromPd4Directory(
        string pd4Dir,
        TextWriter logOut,
        TextWriter logErr)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pd4Dir);
        ArgumentNullException.ThrowIfNull(logOut);
        ArgumentNullException.ThrowIfNull(logErr);

        string fullDir = Path.GetFullPath(pd4Dir.Trim());
        if (!Directory.Exists(fullDir))
            throw new DirectoryNotFoundException($"PD4 library directory not found: '{fullDir}'.");

        List<(string FullPath, string ModelPath, string ClientTag, string ClientRoot)> items = [];
        string manifestPath = Path.Combine(fullDir, ManifestFileName);
        if (File.Exists(manifestPath))
        {
            Pd4LibraryManifest? manifest = JsonSerializer.Deserialize<Pd4LibraryManifest>(File.ReadAllText(manifestPath));
            if (manifest?.Entries is { Count: > 0 })
            {
                foreach (Pd4ManifestEntry entry in manifest.Entries)
                {
                    string rel = entry.Pd4RelativePath.Replace('/', Path.DirectorySeparatorChar).Replace('\\', Path.DirectorySeparatorChar);
                    items.Add((Path.Combine(fullDir, rel), entry.ModelPath, entry.ClientTag, entry.ClientRoot));
                }
            }
        }

        if (items.Count == 0)
        {
            foreach (string fullPath in Directory.EnumerateFiles(fullDir, "*.pd4", SearchOption.AllDirectories))
            {
                string rel = Path.GetRelativePath(fullDir, fullPath).Replace('/', '\\');
                string modelPath = Path.ChangeExtension(rel, ".wmo");
                items.Add((fullPath, modelPath, "pd4", fullDir));
            }
        }

        if (items.Count == 0)
        {
            logOut.WriteLine($"[pd4-load] No .pd4 entries found in '{fullDir}'.");
            return [];
        }

        ConcurrentBag<WmoGeometrySignature> loaded = [];
        Stopwatch sw = Stopwatch.StartNew();
        Parallel.ForEach(
            items,
            new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount },
            item =>
            {
                try
                {
                    WmoGeometrySignature? sig = ExtractSignatureFromPd4File(
                        item.FullPath, item.ModelPath, item.ClientTag, item.ClientRoot);
                    if (sig is not null)
                        loaded.Add(sig);
                }
                catch (Exception ex)
                {
                    lock (logErr)
                    {
                        logErr.WriteLine($"Warning: failed to load PD4 '{item.FullPath}': {ex.Message}");
                    }
                }
            });

        List<WmoGeometrySignature> ordered = loaded
            .OrderBy(static a => a.ModelPath, StringComparer.OrdinalIgnoreCase)
            .ToList();
        logOut.WriteLine($"[pd4-load] Loaded {ordered.Count}/{items.Count} PD4 WMO signatures from '{fullDir}' in {sw.Elapsed.TotalSeconds:F1}s.");
        return ordered;
    }

    private static WmoGeometrySignature? TryMasterSingleWmo(
        ViewerClientSession session,
        object readLock,
        string fullRoot,
        string clientTag,
        string rootVirtualPath,
        Pm4MasteringOptions stage1Options,
        string? fullSaveDir,
        ConcurrentBag<Pd4ManifestEntry> manifestEntries,
        TextWriter logErr)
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

        List<Pm4WmoGroupInput> groups = [];
        Vector3 unionMin = new(float.PositiveInfinity);
        Vector3 unionMax = new(float.NegativeInfinity);

        int groupCount = summary.GroupInfoCount > 0
            ? summary.GroupInfoCount
            : summary.ReportedGroupCount;
        string ext = Path.GetExtension(rootVirtualPath);
        string rootStem = ext.Length > 0 ? rootVirtualPath[..^ext.Length] : rootVirtualPath;

        for (int g = 0; g < Math.Min(groupCount, 512); g++)
        {
            string groupPath = $"{rootStem}_{g:D3}.wmo";
            byte[]? groupBytes;
            lock (readLock)
            {
                groupBytes = session.ReadFile(groupPath);
            }

            if (groupBytes is not { Length: > 0 })
                continue;

            try
            {
                Pm4RawWmoGroupGeometry? rawGroup = Pm4AssetGeometryReaders.ReadWmoGroupGeometry(groupBytes, g);
                if (rawGroup is null || rawGroup.Vertices.Length == 0 || rawGroup.Indices.Length < 3)
                    continue;

                Pm4WmoGroupLiquidInput? liquid = rawGroup.Liquid is { XVerts: >= 2, YVerts: >= 2 } liq
                    ? new Pm4WmoGroupLiquidInput(liq.Origin, liq.XVerts, liq.YVerts, liq.Heights, liq.TileFlags)
                    : null;

                groups.Add(new Pm4WmoGroupInput(
                    GroupIndex: rawGroup.GroupIndex,
                    Flags: rawGroup.MogpFlags,
                    BoundsMin: rawGroup.BoundsMin,
                    BoundsMax: rawGroup.BoundsMax,
                    Vertices: rawGroup.Vertices,
                    Indices: rawGroup.Indices,
                    FaceFlags: rawGroup.FaceFlags,
                    FaceMaterials: rawGroup.FaceMaterials,
                    Liquid: liquid));

                unionMin = Vector3.Min(unionMin, rawGroup.BoundsMin);
                unionMax = Vector3.Max(unionMax, rawGroup.BoundsMax);
            }
            catch
            {
                // Skip unreadable group cleanly.
            }
        }

        // Alpha v14 embedded MOGP fallback when no external group files exist.
        if (groups.Count == 0)
        {
            try
            {
                using MemoryStream ms = new(rootBytes, writable: false);
                IReadOnlyList<WmoEmbeddedGroupMeshDetail> embeddedGroups =
                    WmoEmbeddedGroupMeshDetailReader.Read(ms, rootVirtualPath);
                for (int g = 0; g < embeddedGroups.Count; g++)
                {
                    WmoGroupMeshDetail mesh = embeddedGroups[g].Mesh;
                    if (mesh.Vertices.Count == 0 || mesh.Indices.Count < 3)
                        continue;

                    ushort[] indices = new ushort[mesh.Indices.Count];
                    for (int i = 0; i < mesh.Indices.Count; i++)
                    {
                        if (mesh.Indices[i] > ushort.MaxValue)
                            goto SkipEmbedded;
                        indices[i] = (ushort)mesh.Indices[i];
                    }

                    int faceCount = indices.Length / 3;
                    byte[] faceFlags = new byte[faceCount];
                    byte[] faceMats = new byte[faceCount];
                    bool hasMats = mesh.FaceMaterials.Count >= faceCount;
                    for (int f = 0; f < faceCount; f++)
                    {
                        faceFlags[f] = hasMats ? mesh.FaceMaterials[f].Flags : (byte)0x20;
                        faceMats[f] = hasMats ? mesh.FaceMaterials[f].MaterialId : (byte)0;
                    }

                    Vector3 gMin = new(float.PositiveInfinity);
                    Vector3 gMax = new(float.NegativeInfinity);
                    for (int i = 0; i < mesh.Vertices.Count; i++)
                    {
                        gMin = Vector3.Min(gMin, mesh.Vertices[i]);
                        gMax = Vector3.Max(gMax, mesh.Vertices[i]);
                    }

                    groups.Add(new Pm4WmoGroupInput(
                        GroupIndex: g,
                        Flags: 0u,
                        BoundsMin: gMin,
                        BoundsMax: gMax,
                        Vertices: mesh.Vertices.ToArray(),
                        Indices: indices,
                        FaceFlags: faceFlags,
                        FaceMaterials: faceMats,
                        Liquid: null));

                    unionMin = Vector3.Min(unionMin, gMin);
                    unionMax = Vector3.Max(unionMax, gMax);
                SkipEmbedded:;
                }
            }
            catch
            {
            }
        }

        if (groups.Count == 0)
            return null;

        Pm4WmoPlacementInput wmoInput = new(
            ModelPath: rootVirtualPath,
            UniqueId: 0u,
            Position: Vector3.Zero,
            RotationDegrees: Vector3.Zero,
            Scale: 1f,
            BoundsMin: float.IsFinite(unionMin.X) ? unionMin : Vector3.Zero,
            BoundsMax: float.IsFinite(unionMax.X) ? unionMax : Vector3.Zero,
            Groups: groups);

        Pm4Stage1WmoResult stage1;
        try
        {
            stage1 = Pm4NavmeshMasterBuilder.BuildStage1Wmo(wmoInput, stage1Options);
        }
        catch (Exception ex)
        {
            lock (logErr)
            {
                logErr.WriteLine($"Warning: Stage-1 PD4 mastering failed for '{rootVirtualPath}': {ex.Message}");
            }
            return null;
        }

        string normalizedModelPath = rootVirtualPath.Replace('/', '\\').TrimStart('\\');
        WmoGeometrySignature? signature = ExtractSignatureFromStage1(fullRoot, clientTag, normalizedModelPath, stage1);

        if (fullSaveDir is not null && stage1.Pd4Model is not null && stage1.Msur.Count > 0)
        {
            string relPd4 = Path.ChangeExtension(normalizedModelPath, ".pd4").Replace('/', '\\');
            string outPath = Path.Combine(fullSaveDir, relPd4.Replace('\\', Path.DirectorySeparatorChar));
            string? outParent = Path.GetDirectoryName(outPath);
            if (!string.IsNullOrWhiteSpace(outParent))
                Directory.CreateDirectory(outParent);

            byte[] pd4Bytes = Pm4BinaryWriter.WritePd4(stage1.Pd4Model);
            File.WriteAllBytes(outPath, pd4Bytes);

            manifestEntries.Add(new Pd4ManifestEntry(
                ModelPath: normalizedModelPath,
                Pd4RelativePath: relPd4,
                ClientTag: clientTag,
                ClientRoot: fullRoot,
                SurfaceCount: stage1.Msur.Count,
                VertexCount: stage1.LocalMsvt.Count));
        }

        return signature;
    }

    private static void MergeAndWriteManifest(string fullSaveDir, ConcurrentBag<Pd4ManifestEntry> newEntries)
    {
        string manifestPath = Path.Combine(fullSaveDir, ManifestFileName);
        Dictionary<string, Pd4ManifestEntry> merged = new(StringComparer.OrdinalIgnoreCase);

        if (File.Exists(manifestPath))
        {
            try
            {
                Pd4LibraryManifest? existing = JsonSerializer.Deserialize<Pd4LibraryManifest>(File.ReadAllText(manifestPath));
                if (existing?.Entries is not null)
                {
                    foreach (Pd4ManifestEntry e in existing.Entries)
                        merged[e.ModelPath] = e;
                }
            }
            catch
            {
            }
        }

        foreach (Pd4ManifestEntry e in newEntries)
            merged[e.ModelPath] = e;

        Pd4LibraryManifest manifest = new(
            Version: ManifestVersion,
            BuiltUtc: DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture),
            Entries: merged.Values.OrderBy(static e => e.ModelPath, StringComparer.OrdinalIgnoreCase).ToArray());

        string tempPath = $"{manifestPath}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp";
        try
        {
            File.WriteAllText(tempPath, JsonSerializer.Serialize(manifest, ManifestJsonOptions));
            File.Move(tempPath, manifestPath, overwrite: true);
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
}
