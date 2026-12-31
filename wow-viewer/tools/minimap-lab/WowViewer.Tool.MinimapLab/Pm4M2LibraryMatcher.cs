using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Matching;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Whole-client M2 collision-geometry indexer and scale-invariant PM4 <c>MSUR</c> class-<c>0x03</c>
/// hull matcher. Composes <see cref="Pm4AssetGeometryReaders.ReadM2Collision"/>,
/// <see cref="Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles"/>, and
/// <see cref="Pm4ExactPlacementSolver.RefineIcp"/> so <c>match-pm4-objects --include-m2</c>
/// recovers both WMOs and scaled/rotated M2 doodads directly from original PM4 geometry without
/// needing donor PM4 re-mastering.
/// </summary>
public static class Pm4M2LibraryMatcher
{
    private const int Stage1TopN = 16;
    private const int CoarseYawSteps = 16;
    private const float CoarseYawStepDeg = 360f / CoarseYawSteps;
    private const float FineYawHalfSpanDeg = 7.5f;
    private const float FineYawStepDeg = 2.5f;
    private const float MinScale = 0.45f;
    private const float MaxScale = 2.50f;
    private const float AspectToleranceMin = 0.55f;
    private const float AspectToleranceMax = 1.80f;
    private const int ProgressLogInterval = 500;
    private const byte MsurClassM2 = 0x03;

    /// <summary>
    /// Indexes all unique <c>.m2</c> assets inside <paramref name="session"/> whose collision mesh
    /// passes <see cref="Pm4TitiPlacementMath.M2MinHeaderBoxWidthYards"/> and produces a valid
    /// origin-relative <see cref="WmoGeometrySignature"/> (<c>AssetKind = "M2"</c>).
    /// </summary>
    public static List<WmoGeometrySignature> IndexM2Assets(
        ViewerClientSession session,
        string fullRoot,
        string clientTag,
        HashSet<string> seenModelKeys,
        TextWriter logOut,
        TextWriter logErr)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentNullException.ThrowIfNull(seenModelKeys);
        ArgumentNullException.ThrowIfNull(logOut);
        ArgumentNullException.ThrowIfNull(logErr);

        List<(string NormalizedKey, string VirtualPath)> m2Files = DiscoverM2Files(session, fullRoot, seenModelKeys);
        if (m2Files.Count == 0)
        {
            logOut.WriteLine($"[m2-index] {clientTag}: 0 new M2 files discovered.");
            return [];
        }

        logOut.WriteLine($"[m2-index] {clientTag}: indexing {m2Files.Count} M2 assets from '{fullRoot}'...");

        ConcurrentBag<WmoGeometrySignature> collected = [];
        object readLock = new();
        Stopwatch sw = Stopwatch.StartNew();
        int processed = 0;
        int indexed = 0;
        int skipped = 0;

        Parallel.ForEach(
            m2Files,
            new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount },
            item =>
            {
                WmoGeometrySignature? sig = TryIndexSingleM2(session, readLock, fullRoot, clientTag, item.VirtualPath, logErr);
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
                if (done % ProgressLogInterval == 0 || done == m2Files.Count)
                {
                    double elapsedSec = Math.Max(0.001, sw.Elapsed.TotalSeconds);
                    double rate = done / elapsedSec;
                    lock (logOut)
                    {
                        logOut.WriteLine(
                            $"[m2-index {done}/{m2Files.Count} | indexed={indexed} | {rate:F0}/s | elapsed {elapsedSec:F1}s]");
                    }
                }
            });

        logOut.WriteLine(
            $"[m2-index] {clientTag}: indexed {indexed} M2 assets (skipped {skipped}) in {sw.Elapsed.TotalSeconds:F1}s.");

        return collected
            .OrderBy(static a => a.ModelPath, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    /// <summary>
    /// Matches extracted PM4 M2 hulls (<see cref="Pm4HullCandidate.SurfaceClass"/> == <c>0x03</c>)
    /// against an M2 geometry library using three deterministic stages:
    /// (1) scale-invariant aspect + histogram prefilter,
    /// (2) yaw sweep + scaled bidirectional 3D Chamfer distance, and
    /// (3) 7-DOF Kabsch/Umeyama + trimmed ICP refinement with integer <c>1/1024</c> M2 scale snap.
    /// </summary>
    public static List<Pm4MatchManifestRecord> MatchM2Hulls(
        IReadOnlyList<Pm4HullCandidate> m2Hulls,
        IReadOnlyList<WmoGeometrySignature> m2Library,
        float minScore = 0.58f,
        int topK = 5)
    {
        ArgumentNullException.ThrowIfNull(m2Hulls);
        ArgumentNullException.ThrowIfNull(m2Library);

        if (m2Hulls.Count == 0 || m2Library.Count == 0)
            return [];

        _ = topK; // Reserved for API parity; manifest emits the best accepted match per hull.
        PreparedM2Asset[] preparedAssets = PrepareAssets(m2Library);
        if (preparedAssets.Length == 0)
            return [];

        List<Pm4MatchManifestRecord> results = [];
        for (int h = 0; h < m2Hulls.Count; h++)
        {
            Pm4HullCandidate hull = m2Hulls[h];
            if (hull.SurfaceClass != MsurClassM2)
                continue;

            PreparedM2Hull? preparedHull = TryPrepareHull(hull);
            if (preparedHull is null)
                continue;

            // Stage 1: Scale-invariant aspect + normal-pitch + Z-slice filter.
            List<Stage1Candidate> stage1 = RunStage1Filter(preparedHull, preparedAssets);
            if (stage1.Count == 0)
                continue;

            // Stage 2: Coarse 16-yaw sweep (+ fine +-7.5 deg refinement) with scaled Chamfer.
            Stage2Best? best = null;
            for (int c = 0; c < stage1.Count; c++)
            {
                Stage1Candidate cand = stage1[c];
                Stage2Best eval = EvaluateStage2(preparedHull, cand);
                if (best is null || eval.RoughScore > best.RoughScore)
                    best = eval;
            }

            if (best is null)
                continue;

            // Stage 3: 7-DOF Kabsch/Umeyama + trimmed ICP with integer scale1024 snap.
            float worldYawRad = best.WorldYawDeg * (MathF.PI / 180f);
            float storedYawDeg = Pm4ModelMatcherCommand.NormalizeAngle360(best.WorldYawDeg + 180f);
            Vector3 rotatedAssetCentroid = Pm4ModelMatcherCommand.RotateZ(
                best.Asset.LocalCentroid * best.ScaleEst,
                worldYawRad);
            Vector3 initPos = preparedHull.WorldCentroid - rotatedAssetCentroid;
            Vector3 initRotDeg = new(0f, storedYawDeg, 0f);

            float minScale = MathF.Max(MinScale, best.ScaleEst * 0.5f);
            float maxScale = MathF.Min(MaxScale, best.ScaleEst * 2.0f);
            if (best.ScaleEst < minScale) minScale = best.ScaleEst;
            if (best.ScaleEst > maxScale) maxScale = best.ScaleEst;

            Pm4ExactPlacementOptions icpOptions = new(
                MaxIterations: 12,
                InitialInlierRadiusYards: MathF.Max(4.0f, preparedHull.Diag * 0.35f),
                FinalInlierRadiusYards: MathF.Max(0.75f, preparedHull.Diag * 0.08f),
                MinScale: minScale,
                MaxScale: maxScale,
                MaxShiftYards: MathF.Max(12.0f, preparedHull.Diag * 0.75f),
                AllowWmoScaleFit: false);

            Pm4ExactPlacementResult refined = Pm4ExactPlacementSolver.RefineIcp(
                best.Asset.LocalPoints,
                preparedHull.StoredPoints,
                initPos,
                initRotDeg,
                best.ScaleEst,
                isWmo: false,
                lockedWmoPlacementZ: null,
                options: icpOptions);

            // Recompute final bidirectional Chamfer at the refined pose using Titi's forward rule.
            float finalChamfer = ComputeRefinedBidirectionalChamfer(
                best.Asset.LocalPoints,
                preparedHull.StoredPoints,
                refined.AdtPosition,
                refined.RotationDegrees,
                refined.Scale);

            float chamferScore = 1f / (1f + (finalChamfer / 1.5f));
            float finalScore = (0.70f * chamferScore) + (0.15f * best.PitchSim) + (0.15f * best.ZSliceSim);
            if (finalScore < minScore)
                continue;

            (Vector3 worldMin, Vector3 worldMax) = ComputeTransformedBounds(
                best.Asset.Signature,
                refined.AdtPosition,
                refined.RotationDegrees,
                refined.Scale);

            results.Add(new Pm4MatchManifestRecord(
                TileX: hull.TileX,
                TileY: hull.TileY,
                ModelPath: best.Asset.Signature.ModelPath,
                AssetKind: "M2",
                PositionX: refined.AdtPosition.X,
                PositionY: refined.AdtPosition.Y,
                PositionZ: refined.AdtPosition.Z,
                RotationX: refined.RotationDegrees.X,
                RotationY: refined.RotationDegrees.Y,
                RotationZ: refined.RotationDegrees.Z,
                Scale: refined.Scale,
                BoundsMinX: worldMin.X,
                BoundsMinY: worldMin.Y,
                BoundsMinZ: worldMin.Z,
                BoundsMaxX: worldMax.X,
                BoundsMaxY: worldMax.Y,
                BoundsMaxZ: worldMax.Z,
                Score: finalScore,
                DoodadSet: 0,
                NameSet: 0,
                Pm4Ck24: 0u));
        }

        return results;
    }

    private static List<(string NormalizedKey, string VirtualPath)> DiscoverM2Files(
        ViewerClientSession session,
        string fullRoot,
        HashSet<string> seenModelKeys)
    {
        List<(string NormalizedKey, string VirtualPath)> discovered = [];

        foreach (string file in session.BootstrapResult.AllFiles)
        {
            if (!file.EndsWith(".m2", StringComparison.OrdinalIgnoreCase))
                continue;

            string normalized = Pm4ModelLibraryIndex.NormalizeModelKey(file);
            if (seenModelKeys.Add(normalized))
                discovered.Add((normalized, file.Replace('/', '\\').TrimStart('\\')));
        }

        string[] looseRoots = Directory.Exists(Path.Combine(fullRoot, "Data"))
            ? [fullRoot, Path.Combine(fullRoot, "Data")]
            : [fullRoot];

        foreach (string looseRoot in looseRoots)
        {
            string worldDir = Path.Combine(looseRoot, "World");
            if (!Directory.Exists(worldDir))
                continue;

            IEnumerable<string> looseM2s;
            try
            {
                looseM2s = Directory.EnumerateFiles(worldDir, "*.m2", SearchOption.AllDirectories);
            }
            catch
            {
                continue;
            }

            foreach (string fullFile in looseM2s)
            {
                string rel = Path.GetRelativePath(looseRoot, fullFile).Replace('/', '\\');
                string normalized = Pm4ModelLibraryIndex.NormalizeModelKey(rel);
                if (seenModelKeys.Add(normalized))
                    discovered.Add((normalized, rel));
            }
        }

        discovered.Sort(static (a, b) => StringComparer.OrdinalIgnoreCase.Compare(a.NormalizedKey, b.NormalizedKey));
        return discovered;
    }

    private static WmoGeometrySignature? TryIndexSingleM2(
        ViewerClientSession session,
        object readLock,
        string fullRoot,
        string clientTag,
        string virtualPath,
        TextWriter logErr)
    {
        byte[]? bytes;
        lock (readLock)
        {
            bytes = session.ReadFile(virtualPath);
        }

        if (bytes is not { Length: > 0 })
            return null;

        Pm4RawM2Collision? m2;
        try
        {
            m2 = Pm4AssetGeometryReaders.ReadM2Collision(bytes, virtualPath);
        }
        catch (Exception ex)
        {
            lock (logErr)
            {
                logErr.WriteLine($"Warning: failed to read M2 collision '{virtualPath}': {ex.Message}");
            }
            return null;
        }

        if (m2 is null || m2.Vertices.Length < 3 || m2.Indices.Length < 3)
            return null;

        float widthX = m2.BoundsMax.X - m2.BoundsMin.X;
        float widthY = m2.BoundsMax.Y - m2.BoundsMin.Y;
        if (widthX < Pm4TitiPlacementMath.M2MinHeaderBoxWidthYards ||
            widthY < Pm4TitiPlacementMath.M2MinHeaderBoxWidthYards)
        {
            return null;
        }

        int triCount = m2.Indices.Length / 3;
        List<(int A, int B, int C)> tris = new(triCount);
        int vertCount = m2.Vertices.Length;
        for (int i = 0; i + 2 < m2.Indices.Length; i += 3)
        {
            int a = m2.Indices[i];
            int b = m2.Indices[i + 1];
            int c = m2.Indices[i + 2];
            if ((uint)a < (uint)vertCount && (uint)b < (uint)vertCount && (uint)c < (uint)vertCount)
                tris.Add((a, b, c));
        }

        if (tris.Count == 0)
            return null;

        string normalizedPath = virtualPath.Replace('/', '\\').TrimStart('\\');
        return Pm4ModelLibraryIndex.ExtractWmoGeometrySignatureFromTriangles(
            clientRoot: fullRoot,
            clientTag: clientTag,
            modelPath: normalizedPath,
            vertices: m2.Vertices,
            triangles: tris,
            mopyFlags: null,
            assetKind: "M2",
            useOriginRelativeZ: true,
            zOrigin: 0f,
            filterWalkable: true);
    }

    private static PreparedM2Asset[] PrepareAssets(IReadOnlyList<WmoGeometrySignature> library)
    {
        List<PreparedM2Asset> prepared = new(library.Count);
        for (int i = 0; i < library.Count; i++)
        {
            WmoGeometrySignature sig = library[i];
            if (!string.Equals(sig.AssetKind, "M2", StringComparison.OrdinalIgnoreCase))
                continue;
            if (sig.SampledPoints3D is null ||
                sig.SampledPoints3D.Length != Pm4ModelLibraryIndex.SampleFloatCount ||
                sig.NormalPitchHist8 is null ||
                sig.NormalPitchHist8.Length != Pm4ModelLibraryIndex.HistogramBins ||
                sig.ZSliceHist8 is null ||
                sig.ZSliceHist8.Length != Pm4ModelLibraryIndex.HistogramBins)
            {
                continue;
            }

            float diag = MathF.Sqrt((sig.SpanX * sig.SpanX) + (sig.SpanY * sig.SpanY) + (sig.SpanZ * sig.SpanZ));
            if (!float.IsFinite(diag) || diag < 0.1f)
                continue;

            int count = Pm4ModelLibraryIndex.SamplePointCount;
            float midX = 0.5f * (sig.BoundsMinX + sig.BoundsMaxX);
            float midY = 0.5f * (sig.BoundsMinY + sig.BoundsMaxY);
            float zShift = sig.HasOriginRelativeZ ? 0f : sig.BoundsMinZ;

            Vector3[] localPts = new Vector3[count];
            double sx = 0.0, sy = 0.0, sz = 0.0;
            for (int p = 0; p < count; p++)
            {
                int o = p * 3;
                float lx = sig.SampledPoints3D[o] + midX;
                float ly = sig.SampledPoints3D[o + 1] + midY;
                float lz = sig.SampledPoints3D[o + 2] + zShift;
                localPts[p] = new Vector3(lx, ly, lz);
                sx += lx;
                sy += ly;
                sz += lz;
            }

            Vector3 centroid = new((float)(sx / count), (float)(sy / count), (float)(sz / count));
            float[] centered = new float[Pm4ModelLibraryIndex.SampleFloatCount];
            for (int p = 0; p < count; p++)
            {
                int o = p * 3;
                centered[o] = localPts[p].X - centroid.X;
                centered[o + 1] = localPts[p].Y - centroid.Y;
                centered[o + 2] = localPts[p].Z - centroid.Z;
            }

            float majorSpan = MathF.Max(sig.SpanX, sig.SpanY) / diag;
            float minorSpan = MathF.Min(sig.SpanX, sig.SpanY) / diag;
            float aspectZ = sig.SpanZ / diag;

            prepared.Add(new PreparedM2Asset(sig, localPts, centered, centroid, diag, majorSpan, minorSpan, aspectZ));
        }

        return prepared.ToArray();
    }

    private static PreparedM2Hull? TryPrepareHull(Pm4HullCandidate hull)
    {
        WmoGeometrySignature sig = hull.Signature;
        if (sig.SampledPoints3D is null ||
            sig.SampledPoints3D.Length != Pm4ModelLibraryIndex.SampleFloatCount ||
            sig.NormalPitchHist8 is null ||
            sig.NormalPitchHist8.Length != Pm4ModelLibraryIndex.HistogramBins ||
            sig.ZSliceHist8 is null ||
            sig.ZSliceHist8.Length != Pm4ModelLibraryIndex.HistogramBins)
        {
            return null;
        }

        float diag = MathF.Sqrt((sig.SpanX * sig.SpanX) + (sig.SpanY * sig.SpanY) + (sig.SpanZ * sig.SpanZ));
        if (!float.IsFinite(diag) || diag < 0.1f)
            return null;

        int count = Pm4ModelLibraryIndex.SamplePointCount;
        float midX = 0.5f * (sig.BoundsMinX + sig.BoundsMaxX);
        float midY = 0.5f * (sig.BoundsMinY + sig.BoundsMaxY);
        float zShift = sig.HasOriginRelativeZ ? (hull.HasExactModfZ ? hull.ExactModfZ : 0f) : sig.BoundsMinZ;

        Vector3[] storedPts = new Vector3[count];
        Vector3[] worldPts = new Vector3[count];
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (int p = 0; p < count; p++)
        {
            int o = p * 3;
            Vector3 w = new(
                sig.SampledPoints3D[o] + midX,
                sig.SampledPoints3D[o + 1] + midY,
                sig.SampledPoints3D[o + 2] + zShift);
            worldPts[p] = w;
            storedPts[p] = Pm4ExactPlacementSolver.WorldToStored(w);
            sx += w.X;
            sy += w.Y;
            sz += w.Z;
        }

        Vector3 centroid = new((float)(sx / count), (float)(sy / count), (float)(sz / count));
        float[] centered = new float[Pm4ModelLibraryIndex.SampleFloatCount];
        for (int p = 0; p < count; p++)
        {
            int o = p * 3;
            centered[o] = worldPts[p].X - centroid.X;
            centered[o + 1] = worldPts[p].Y - centroid.Y;
            centered[o + 2] = worldPts[p].Z - centroid.Z;
        }

        float majorSpan = MathF.Max(sig.SpanX, sig.SpanY) / diag;
        float minorSpan = MathF.Min(sig.SpanX, sig.SpanY) / diag;
        float aspectZ = sig.SpanZ / diag;

        return new PreparedM2Hull(sig, storedPts, centered, centroid, diag, majorSpan, minorSpan, aspectZ);
    }

    private static List<Stage1Candidate> RunStage1Filter(PreparedM2Hull hull, PreparedM2Asset[] assets)
    {
        List<Stage1Candidate> candidates = new(Stage1TopN + 1);
        for (int i = 0; i < assets.Length; i++)
        {
            PreparedM2Asset asset = assets[i];
            float scaleEst = hull.Diag / asset.Diag;
            if (scaleEst < MinScale || scaleEst > MaxScale)
                continue;

            float majorRatio = hull.AspectMajor / MathF.Max(asset.AspectMajor, 1e-4f);
            float minorRatio = MathF.Max(hull.AspectMinor, 0.02f) / MathF.Max(asset.AspectMinor, 0.02f);
            float zRatio = MathF.Max(hull.AspectZ, 0.02f) / MathF.Max(asset.AspectZ, 0.02f);
            if (majorRatio < AspectToleranceMin || majorRatio > AspectToleranceMax ||
                zRatio < AspectToleranceMin || zRatio > AspectToleranceMax)
            {
                continue;
            }

            float aspectSim = (
                MinMaxRatio(hull.AspectMajor, asset.AspectMajor) +
                MinMaxRatio(MathF.Max(hull.AspectMinor, 0.02f), MathF.Max(asset.AspectMinor, 0.02f)) +
                MinMaxRatio(MathF.Max(hull.AspectZ, 0.02f), MathF.Max(asset.AspectZ, 0.02f))) * (1f / 3f);

            float pitchSim = Dot8(hull.Signature.NormalPitchHist8, asset.Signature.NormalPitchHist8);
            float zSliceSim = Dot8(hull.Signature.ZSliceHist8, asset.Signature.ZSliceHist8);
            float coarse = (0.40f * aspectSim) + (0.35f * pitchSim) + (0.25f * zSliceSim);

            if (candidates.Count < Stage1TopN)
            {
                candidates.Add(new Stage1Candidate(asset, scaleEst, coarse, pitchSim, zSliceSim));
                if (candidates.Count == Stage1TopN)
                    candidates.Sort(static (a, b) => b.CoarseScore.CompareTo(a.CoarseScore));
            }
            else if (coarse > candidates[Stage1TopN - 1].CoarseScore)
            {
                candidates[Stage1TopN - 1] = new Stage1Candidate(asset, scaleEst, coarse, pitchSim, zSliceSim);
                int pos = Stage1TopN - 1;
                while (pos > 0 && candidates[pos].CoarseScore > candidates[pos - 1].CoarseScore)
                {
                    (candidates[pos - 1], candidates[pos]) = (candidates[pos], candidates[pos - 1]);
                    pos--;
                }
            }
        }

        if (candidates.Count < Stage1TopN)
            candidates.Sort(static (a, b) => b.CoarseScore.CompareTo(a.CoarseScore));

        return candidates;
    }

    private static Stage2Best EvaluateStage2(PreparedM2Hull hull, Stage1Candidate cand)
    {
        float bestYawDeg = 0f;
        float bestChamfer = float.MaxValue;
        float secondYawDeg = 0f;
        float secondChamfer = float.MaxValue;
        int count = Pm4ModelLibraryIndex.SamplePointCount;

        for (int step = 0; step < CoarseYawSteps; step++)
        {
            float yawDeg = step * CoarseYawStepDeg;
            float yawRad = yawDeg * (MathF.PI / 180f);
            float chamfer = ComputeScaledBidirectionalChamfer(
                hull.CenteredPoints,
                cand.Asset.CenteredPoints,
                count,
                MathF.Cos(yawRad),
                MathF.Sin(yawRad),
                cand.ScaleEst);

            if (chamfer < bestChamfer)
            {
                secondChamfer = bestChamfer;
                secondYawDeg = bestYawDeg;
                bestChamfer = chamfer;
                bestYawDeg = yawDeg;
            }
            else if (chamfer < secondChamfer)
            {
                secondChamfer = chamfer;
                secondYawDeg = yawDeg;
            }
        }

        RefineYaw(hull.CenteredPoints, cand.Asset.CenteredPoints, count, cand.ScaleEst, bestYawDeg, ref bestYawDeg, ref bestChamfer);
        if (secondChamfer < bestChamfer * 1.15f)
            RefineYaw(hull.CenteredPoints, cand.Asset.CenteredPoints, count, cand.ScaleEst, secondYawDeg, ref bestYawDeg, ref bestChamfer);

        float chamferScore = 1f / (1f + (bestChamfer / 1.5f));
        float roughScore = (0.70f * chamferScore) + (0.15f * cand.PitchSim) + (0.15f * cand.ZSliceSim);
        return new Stage2Best(cand.Asset, cand.ScaleEst, bestYawDeg, bestChamfer, roughScore, cand.PitchSim, cand.ZSliceSim);
    }

    private static void RefineYaw(
        ReadOnlySpan<float> pPts,
        ReadOnlySpan<float> qPts,
        int count,
        float scale,
        float centerYawDeg,
        ref float bestYawDeg,
        ref float bestChamfer)
    {
        for (float delta = -FineYawHalfSpanDeg; delta <= FineYawHalfSpanDeg + 1e-4f; delta += FineYawStepDeg)
        {
            if (MathF.Abs(delta) < 1e-4f)
                continue;

            float yawDeg = Pm4ModelMatcherCommand.NormalizeAngle360(centerYawDeg + delta);
            float yawRad = yawDeg * (MathF.PI / 180f);
            float chamfer = ComputeScaledBidirectionalChamfer(pPts, qPts, count, MathF.Cos(yawRad), MathF.Sin(yawRad), scale);
            if (chamfer < bestChamfer)
            {
                bestChamfer = chamfer;
                bestYawDeg = yawDeg;
            }
        }
    }

    private static float ComputeScaledBidirectionalChamfer(
        ReadOnlySpan<float> pPts,
        ReadOnlySpan<float> qPts,
        int count,
        float cosYaw,
        float sinYaw,
        float scale)
    {
        Span<float> rotQ = stackalloc float[Pm4ModelLibraryIndex.SampleFloatCount];
        Span<float> minDistSqQ = stackalloc float[Pm4ModelLibraryIndex.SamplePointCount];

        for (int j = 0; j < count; j++)
        {
            int o = j * 3;
            float qx = qPts[o] * scale;
            float qy = qPts[o + 1] * scale;
            rotQ[o] = (qx * cosYaw) - (qy * sinYaw);
            rotQ[o + 1] = (qx * sinYaw) + (qy * cosYaw);
            rotQ[o + 2] = qPts[o + 2] * scale;
            minDistSqQ[j] = float.MaxValue;
        }

        double sumP = 0.0;
        for (int i = 0; i < count; i++)
        {
            int io = i * 3;
            float px = pPts[io];
            float py = pPts[io + 1];
            float pz = pPts[io + 2];

            float minP = float.MaxValue;
            for (int j = 0; j < count; j++)
            {
                int jo = j * 3;
                float dx = px - rotQ[jo];
                float dy = py - rotQ[jo + 1];
                float dz = pz - rotQ[jo + 2];
                float d2 = (dx * dx) + (dy * dy) + (dz * dz);
                if (d2 < minP) minP = d2;
                if (d2 < minDistSqQ[j]) minDistSqQ[j] = d2;
            }

            sumP += Math.Sqrt(minP);
        }

        double sumQ = 0.0;
        for (int j = 0; j < count; j++)
            sumQ += Math.Sqrt(minDistSqQ[j]);

        return (float)(0.5 * ((sumP + sumQ) / count));
    }

    private static float ComputeRefinedBidirectionalChamfer(
        IReadOnlyList<Vector3> localPts,
        IReadOnlyList<Vector3> storedTargetPts,
        Vector3 adtPosition,
        Vector3 rotDeg,
        float scale)
    {
        float[] mat = Pm4TitiPlacementMath.BuildPlacementMatrix([rotDeg.X, rotDeg.Y, rotDeg.Z], scale);
        Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(adtPosition);
        int localCount = localPts.Count;
        int targetCount = storedTargetPts.Count;

        Vector3[] projected = new Vector3[localCount];
        for (int i = 0; i < localCount; i++)
            projected[i] = Pm4TitiPlacementMath.PlaceVertex(mat, localPts[i], storedPos, Pm4PlacementVertexOrder.M2Corner12);

        float[] minDistSqTarget = new float[targetCount];
        Array.Fill(minDistSqTarget, float.MaxValue);

        double sumProj = 0.0;
        for (int i = 0; i < localCount; i++)
        {
            Vector3 p = projected[i];
            float best = float.MaxValue;
            for (int j = 0; j < targetCount; j++)
            {
                float d2 = Vector3.DistanceSquared(p, storedTargetPts[j]);
                if (d2 < best) best = d2;
                if (d2 < minDistSqTarget[j]) minDistSqTarget[j] = d2;
            }
            sumProj += Math.Sqrt(best);
        }

        double sumTarget = 0.0;
        for (int j = 0; j < targetCount; j++)
            sumTarget += Math.Sqrt(minDistSqTarget[j]);

        return (float)(0.5 * ((sumProj / Math.Max(1, localCount)) + (sumTarget / Math.Max(1, targetCount))));
    }

    private static (Vector3 WorldMin, Vector3 WorldMax) ComputeTransformedBounds(
        WmoGeometrySignature asset,
        Vector3 adtPosition,
        Vector3 rotDeg,
        float scale)
    {
        float[] mat = Pm4TitiPlacementMath.BuildPlacementMatrix([rotDeg.X, rotDeg.Y, rotDeg.Z], scale);
        Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(adtPosition);

        ReadOnlySpan<float> xs = [asset.BoundsMinX, asset.BoundsMaxX];
        ReadOnlySpan<float> ys = [asset.BoundsMinY, asset.BoundsMaxY];
        ReadOnlySpan<float> zs = [asset.BoundsMinZ, asset.BoundsMaxZ];

        Vector3 min = new(float.PositiveInfinity);
        Vector3 max = new(float.NegativeInfinity);
        for (int ix = 0; ix < 2; ix++)
        {
            for (int iy = 0; iy < 2; iy++)
            {
                for (int iz = 0; iz < 2; iz++)
                {
                    Vector3 stored = Pm4TitiPlacementMath.PlaceVertex(
                        mat, new Vector3(xs[ix], ys[iy], zs[iz]), storedPos, Pm4PlacementVertexOrder.M2Corner12);
                    Vector3 world = Pm4ExactPlacementSolver.StoredToWorld(stored);
                    min = Vector3.Min(min, world);
                    max = Vector3.Max(max, world);
                }
            }
        }

        return (min, max);
    }

    private static float Dot8(float[] a, float[] b)
    {
        float sum =
            (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]) + (a[3] * b[3]) +
            (a[4] * b[4]) + (a[5] * b[5]) + (a[6] * b[6]) + (a[7] * b[7]);
        return Math.Clamp(sum, 0f, 1f);
    }

    private static float MinMaxRatio(float a, float b)
    {
        float max = MathF.Max(a, b);
        return max > 1e-6f ? MathF.Min(a, b) / max : 0f;
    }

    private sealed record PreparedM2Asset(
        WmoGeometrySignature Signature,
        Vector3[] LocalPoints,
        float[] CenteredPoints,
        Vector3 LocalCentroid,
        float Diag,
        float AspectMajor,
        float AspectMinor,
        float AspectZ);

    private sealed record PreparedM2Hull(
        WmoGeometrySignature Signature,
        Vector3[] StoredPoints,
        float[] CenteredPoints,
        Vector3 WorldCentroid,
        float Diag,
        float AspectMajor,
        float AspectMinor,
        float AspectZ);

    private readonly record struct Stage1Candidate(
        PreparedM2Asset Asset,
        float ScaleEst,
        float CoarseScore,
        float PitchSim,
        float ZSliceSim);

    private sealed record Stage2Best(
        PreparedM2Asset Asset,
        float ScaleEst,
        float WorldYawDeg,
        float RoughChamfer,
        float RoughScore,
        float PitchSim,
        float ZSliceSim);
}
