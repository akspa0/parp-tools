using System.Numerics;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Matching;

/// <summary>Provenance-tagged donor object template (WMO or M2) extracted from a mastered PM4 tile.</summary>
public sealed record Pm4ProvenanceTemplate(
    string AssetKind, string ModelPath, uint UniqueId, int SourceTileX, int SourceTileY,
    Vector3 SourcePosition, Vector3 SourceRotationDegrees, float Scale,
    Vector3 WorldBoundsMin, Vector3 WorldBoundsMax, float PlacementZ,
    Vector3[] SurfacePoints, byte[] SurfaceClasses, float[]? MprrCoverMask = null);

/// <summary>Tuning options for provenance-tagged PM4 object identification and rigid placement matching.</summary>
public sealed record Pm4ProvenanceMatchOptions(
    float MaxChamferDistanceYards = 12.0f, float MinScore = 0.25f, float DedupRadiusYards = 4.0f,
    float PlacementZToleranceYards = 1.5f, float PlacementZBonus = 0.15f, float MprrIoUWeight = 0.20f,
    int YawSweepSteps = 24, bool IncludeWmos = true, bool IncludeM2s = true, float SearchPaddingYards = 16.0f,
    bool EnableExact7DofRefinement = false, bool AllowM2ScaleRefinement = true, bool AllowWmoScaleRefinement = false,
    int RefinementMaxIterations = 15, float MaxRefinementShiftYards = 12.0f);

/// <summary>Rigidly placed WMO or M2 object match identified on a target PM4 tile.</summary>
public sealed record Pm4ProvenancePlacementMatch(
    int TargetTileX, int TargetTileY, string AssetKind, string ModelPath,
    Vector3 MatchedPosition, Vector3 MatchedRotationDegrees, float Scale,
    Vector3 MatchedBoundsMin, Vector3 MatchedBoundsMax, float Score,
    float ChamferDistanceYards, float PlacementZBonusApplied, float MprrIoU,
    bool UsedYawSweepFallback, string SourceTag,
    bool Refined7Dof = false, int RefinedScale1024 = 1024, float RefinedRmsErrorYards = 0f,
    int ExactVertexMatchCount = 0);

/// <summary>
/// Extracts provenance-tagged WMO and M2 templates from mastered donor PM4 tiles and matches
/// them rigidly against target PM4 surface geometry. Never mirrors placed objects: rigid D4
/// alignments rebase directly; reflected alignments run a rigid yaw sweep around world Z
/// with strictly positive scale.
/// </summary>
public static class Pm4ProvenanceObjectMatcher
{
    private const int MaxTemplateSurfacePoints = 256;
    private const int MaxTargetSamplePoints = 1024;
    private const float VertexDedupQuantumYards = 0.01f;
    private const float TightBoxPaddingFloorYards = 2.0f;
    private const float ZeroEpsilon = 1e-4f;
    private const byte WmoClassBit = 0x10;
    private const byte M2ClassValue = 0x03;

    /// <summary>Groups provenance by <c>(AssetKind, ModelPath, UniqueId)</c> and extracts sampled world-space templates.</summary>
    public static IReadOnlyList<Pm4ProvenanceTemplate> ExtractTemplates(
        Pm4MasteredTile donorTile,
        Pm4MprrTileFeatures? donorMprrFeatures = null)
    {
        ArgumentNullException.ThrowIfNull(donorTile);
        if (donorTile.Provenance.Count == 0 || donorTile.Msur.Count == 0 || donorTile.Msvt.Count == 0 || donorTile.Msvi.Count == 0)
            return [];

        Dictionary<TemplateKey, List<Pm4SurfaceProvenance>> groups = new(TemplateKeyComparer.Instance);
        for (int i = 0; i < donorTile.Provenance.Count; i++)
        {
            Pm4SurfaceProvenance prov = donorTile.Provenance[i];
            if (string.IsNullOrWhiteSpace(prov.ModelPath)) continue;
            string? kind = NormalizeAssetKind(prov.AssetKind, prov.SurfaceClass);
            if (kind is null) continue;

            TemplateKey key = new(kind, prov.ModelPath, prov.UniqueId);
            if (!groups.TryGetValue(key, out List<Pm4SurfaceProvenance>? list))
                groups[key] = list = [];
            list.Add(prov);
        }

        if (groups.Count == 0) return [];
        List<TemplateKey> orderedKeys = [.. groups.Keys];
        orderedKeys.Sort(TemplateKeyComparer.Instance);

        List<Pm4ProvenanceTemplate> templates = new(orderedKeys.Count);
        foreach (TemplateKey key in orderedKeys)
        {
            List<Pm4SurfaceProvenance> entries = groups[key];
            Pm4SurfaceProvenance first = entries[0];
            List<Vector3> uniquePoints = [];
            List<byte> uniqueClasses = [];
            HashSet<(int X, int Y, int Z)> seen = [];

            Vector3 boundsMin = first.WorldBoundsMin, boundsMax = first.WorldBoundsMax;
            bool hasProvBounds = IsFiniteVector(boundsMin) && IsFiniteVector(boundsMax)
                && boundsMin.X <= boundsMax.X && boundsMin.Y <= boundsMax.Y && boundsMin.Z <= boundsMax.Z;
            Vector3 sampledMin = new(float.PositiveInfinity), sampledMax = new(float.NegativeInfinity);
            float placementZ = 0f;
            bool foundPlacementZ = false;

            for (int e = 0; e < entries.Count; e++)
            {
                Pm4SurfaceProvenance prov = entries[e];
                if (key.AssetKind == "WMO" && !foundPlacementZ && MathF.Abs(prov.PlacementZ) > ZeroEpsilon && float.IsFinite(prov.PlacementZ))
                {
                    placementZ = prov.PlacementZ;
                    foundPlacementZ = true;
                }
                if ((uint)prov.MsurIndex >= (uint)donorTile.Msur.Count) continue;

                Pm4GenerationMsur sur = donorTile.Msur[prov.MsurIndex];
                byte surfaceClass = prov.SurfaceClass != 0 ? prov.SurfaceClass : sur.GroupKey;
                for (int k = 0; k < sur.IndexCount; k++)
                {
                    long msviIndex = (long)sur.MsviFirstIndex + k;
                    if (msviIndex < 0 || msviIndex >= donorTile.Msvi.Count) break;
                    uint msvtIndex = donorTile.Msvi[(int)msviIndex];
                    if (msvtIndex >= (uint)donorTile.Msvt.Count) continue;

                    Vector3 worldPt = Pm4CoordinateService.Pm4LocalToAdtPlacement(donorTile.Msvt[(int)msvtIndex]);
                    if (!IsFiniteVector(worldPt)) continue;

                    sampledMin = Vector3.Min(sampledMin, worldPt);
                    sampledMax = Vector3.Max(sampledMax, worldPt);
                    if (seen.Add(QuantizePoint(worldPt)))
                    {
                        uniquePoints.Add(worldPt);
                        uniqueClasses.Add(surfaceClass);
                    }
                }
            }

            if (uniquePoints.Count == 0) continue;
            (Vector3[] points, byte[] classes) = SampleDeterministically(uniquePoints, uniqueClasses, MaxTemplateSurfacePoints);
            if (!hasProvBounds) { boundsMin = sampledMin; boundsMax = sampledMax; }
            else if (IsFiniteVector(sampledMin) && IsFiniteVector(sampledMax))
            {
                boundsMin = Vector3.Min(boundsMin, sampledMin);
                boundsMax = Vector3.Max(boundsMax, sampledMax);
            }

            float safeScale = first.Scale > 0f && float.IsFinite(first.Scale) ? first.Scale : 1f;
            float[]? coverMask = donorMprrFeatures is not null
                ? ExtractTemplateCoverMask(donorMprrFeatures, donorTile.TileFileX, donorTile.TileFileY, boundsMin, boundsMax)
                : null;

            templates.Add(new Pm4ProvenanceTemplate(
                key.AssetKind, key.ModelPath, key.UniqueId, donorTile.TileFileX, donorTile.TileFileY,
                first.Position, first.RotationDegrees, safeScale, boundsMin, boundsMax,
                key.AssetKind == "WMO" ? placementZ : 0f, points, classes, coverMask));
        }

        return templates;
    }

    /// <summary>
    /// Extracts donor WMO and M2 surface templates directly from placed collision inputs without
    /// running PM4 navmesh mastering or quadtree generation.
    /// </summary>
    public static IReadOnlyList<Pm4ProvenanceTemplate> ExtractTemplatesDirect(
        int tileFileX,
        int tileFileY,
        IReadOnlyList<Pm4WmoPlacementInput> wmos,
        IReadOnlyList<Pm4M2PlacementInput> m2s,
        Pm4MprrTileFeatures? donorMprrFeatures = null,
        float walkableNormalZ = Pm4TitiPlacementMath.WalkableNormalZ)
    {
        ArgumentNullException.ThrowIfNull(wmos);
        ArgumentNullException.ThrowIfNull(m2s);

        List<Pm4ProvenanceTemplate> templates = new(wmos.Count + m2s.Count);
        List<Vector3> uniquePoints = [];
        List<byte> uniqueClasses = [];
        HashSet<(int X, int Y, int Z)> seen = [];

        for (int i = 0; i < wmos.Count; i++)
        {
            Pm4WmoPlacementInput w = wmos[i];
            if (string.IsNullOrWhiteSpace(w.ModelPath) || w.Groups.Count == 0)
                continue;

            uniquePoints.Clear();
            uniqueClasses.Clear();
            seen.Clear();

            float safeScale = w.Scale > 0f && float.IsFinite(w.Scale) ? w.Scale : 1f;
            float[] matrix = Pm4TitiPlacementMath.BuildPlacementMatrix(
                [w.RotationDegrees.X, w.RotationDegrees.Y, w.RotationDegrees.Z], safeScale);
            Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(w.Position);

            Vector3 sampledMin = new(float.PositiveInfinity);
            Vector3 sampledMax = new(float.NegativeInfinity);

            for (int g = 0; g < w.Groups.Count; g++)
            {
                Pm4WmoGroupInput grp = w.Groups[g];
                int triCount = grp.Indices.Count / 3;
                if (triCount == 0 || grp.Vertices.Count == 0)
                    continue;

                byte cls = (byte)(WmoClassBit
                    | ((grp.Flags & 0x08u) != 0 ? 0x02 : 0)
                    | ((grp.Flags & 0x8000u) != 0 ? 0x01 : 0));

                for (int t = 0; t < triCount; t++)
                {
                    if (t >= grp.FaceFlags.Count)
                        continue;

                    byte flag = grp.FaceFlags[t];
                    if ((flag & 0x08) == 0 && ((flag & 0x20) == 0 || (flag & 0x04) != 0))
                        continue;

                    int i0 = grp.Indices[(t * 3) + 0];
                    int i1 = grp.Indices[(t * 3) + 1];
                    int i2 = grp.Indices[(t * 3) + 2];
                    if ((uint)i0 >= (uint)grp.Vertices.Count || (uint)i1 >= (uint)grp.Vertices.Count || (uint)i2 >= (uint)grp.Vertices.Count)
                        continue;

                    Vector3 v0 = Pm4TitiPlacementMath.PlaceVertex(matrix, grp.Vertices[i0], storedPos, Pm4PlacementVertexOrder.Wmo);
                    Vector3 v1 = Pm4TitiPlacementMath.PlaceVertex(matrix, grp.Vertices[i1], storedPos, Pm4PlacementVertexOrder.Wmo);
                    Vector3 v2 = Pm4TitiPlacementMath.PlaceVertex(matrix, grp.Vertices[i2], storedPos, Pm4PlacementVertexOrder.Wmo);

                    Vector3 cross = Vector3.Cross(v1 - v0, v2 - v0);
                    float len = cross.Length();
                    if (len <= 1e-6f || (cross.Z / len) < walkableNormalZ)
                        continue;

                    AddDirectWorldPoint(Pm4CoordinateService.Pm4LocalToAdtPlacement(v0), cls, uniquePoints, uniqueClasses, seen, ref sampledMin, ref sampledMax);
                    AddDirectWorldPoint(Pm4CoordinateService.Pm4LocalToAdtPlacement(v1), cls, uniquePoints, uniqueClasses, seen, ref sampledMin, ref sampledMax);
                    AddDirectWorldPoint(Pm4CoordinateService.Pm4LocalToAdtPlacement(v2), cls, uniquePoints, uniqueClasses, seen, ref sampledMin, ref sampledMax);
                }
            }

            if (uniquePoints.Count == 0)
                continue;

            (Vector3[] points, byte[] classes) = SampleDeterministically(uniquePoints, uniqueClasses, MaxTemplateSurfacePoints);
            Vector3 boundsMin = sampledMin;
            Vector3 boundsMax = sampledMax;
            if (IsFiniteVector(w.BoundsMin) && IsFiniteVector(w.BoundsMax)
                && w.BoundsMin.X <= w.BoundsMax.X && w.BoundsMin.Y <= w.BoundsMax.Y && w.BoundsMin.Z <= w.BoundsMax.Z
                && (w.BoundsMax.X > w.BoundsMin.X || w.BoundsMax.Y > w.BoundsMin.Y || w.BoundsMax.Z > w.BoundsMin.Z))
            {
                boundsMin = Vector3.Min(boundsMin, w.BoundsMin);
                boundsMax = Vector3.Max(boundsMax, w.BoundsMax);
            }

            float[]? coverMask = donorMprrFeatures is not null
                ? ExtractTemplateCoverMask(donorMprrFeatures, tileFileX, tileFileY, boundsMin, boundsMax)
                : null;

            templates.Add(new Pm4ProvenanceTemplate(
                "WMO", w.ModelPath.Replace('\\', '/'), w.UniqueId, tileFileX, tileFileY,
                w.Position, w.RotationDegrees, safeScale, boundsMin, boundsMax,
                w.Position.Z, points, classes, coverMask));
        }

        for (int i = 0; i < m2s.Count; i++)
        {
            Pm4M2PlacementInput m = m2s[i];
            if (string.IsNullOrWhiteSpace(m.ModelPath) || m.CollisionVertices.Count == 0 || m.CollisionIndices.Count < 3)
                continue;

            float widthX = MathF.Abs(m.HeaderBoundsMax.X - m.HeaderBoundsMin.X);
            float widthY = MathF.Abs(m.HeaderBoundsMax.Y - m.HeaderBoundsMin.Y);
            if (widthX < Pm4TitiPlacementMath.M2MinHeaderBoxWidthYards || widthY < Pm4TitiPlacementMath.M2MinHeaderBoxWidthYards)
                continue;

            uniquePoints.Clear();
            uniqueClasses.Clear();
            seen.Clear();

            float scale = Pm4TitiPlacementMath.ScaleOf(m.RawScale1024);
            float[] matrix = Pm4TitiPlacementMath.BuildPlacementMatrix(
                [m.RotationDegrees.X, m.RotationDegrees.Y, m.RotationDegrees.Z], scale);
            Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(m.Position);

            Vector3 sampledMin = new(float.PositiveInfinity);
            Vector3 sampledMax = new(float.NegativeInfinity);

            int triCount = m.CollisionIndices.Count / 3;
            for (int t = 0; t < triCount; t++)
            {
                int i0 = m.CollisionIndices[(t * 3) + 0];
                int i1 = m.CollisionIndices[(t * 3) + 1];
                int i2 = m.CollisionIndices[(t * 3) + 2];
                if ((uint)i0 >= (uint)m.CollisionVertices.Count || (uint)i1 >= (uint)m.CollisionVertices.Count || (uint)i2 >= (uint)m.CollisionVertices.Count)
                    continue;

                Vector3 p0 = Pm4TitiPlacementMath.PlaceVertex(matrix, m.CollisionVertices[i0], storedPos, Pm4PlacementVertexOrder.M2Corner0);
                Vector3 p1 = Pm4TitiPlacementMath.PlaceVertex(matrix, m.CollisionVertices[i1], storedPos, Pm4PlacementVertexOrder.M2Corner12);
                Vector3 p2 = Pm4TitiPlacementMath.PlaceVertex(matrix, m.CollisionVertices[i2], storedPos, Pm4PlacementVertexOrder.M2Corner12);

                Vector3 cross = Vector3.Cross(p1 - p0, p2 - p0);
                float len = cross.Length();
                if (len <= 1e-6f || (cross.Z / len) < walkableNormalZ)
                    continue;

                AddDirectWorldPoint(Pm4CoordinateService.Pm4LocalToAdtPlacement(p0), M2ClassValue, uniquePoints, uniqueClasses, seen, ref sampledMin, ref sampledMax);
                AddDirectWorldPoint(Pm4CoordinateService.Pm4LocalToAdtPlacement(p1), M2ClassValue, uniquePoints, uniqueClasses, seen, ref sampledMin, ref sampledMax);
                AddDirectWorldPoint(Pm4CoordinateService.Pm4LocalToAdtPlacement(p2), M2ClassValue, uniquePoints, uniqueClasses, seen, ref sampledMin, ref sampledMax);
            }

            if (uniquePoints.Count == 0)
                continue;

            (Vector3[] points, byte[] classes) = SampleDeterministically(uniquePoints, uniqueClasses, MaxTemplateSurfacePoints);
            float[]? coverMask = donorMprrFeatures is not null
                ? ExtractTemplateCoverMask(donorMprrFeatures, tileFileX, tileFileY, sampledMin, sampledMax)
                : null;

            templates.Add(new Pm4ProvenanceTemplate(
                "M2", m.ModelPath.Replace('\\', '/'), m.UniqueId, tileFileX, tileFileY,
                m.Position, m.RotationDegrees, scale, sampledMin, sampledMax,
                0f, points, classes, coverMask));
        }

        return templates;
    }

    private static void AddDirectWorldPoint(
        Vector3 worldPt,
        byte surfaceClass,
        List<Vector3> uniquePoints,
        List<byte> uniqueClasses,
        HashSet<(int X, int Y, int Z)> seen,
        ref Vector3 min,
        ref Vector3 max)
    {
        if (!IsFiniteVector(worldPt))
            return;

        min = Vector3.Min(min, worldPt);
        max = Vector3.Max(max, worldPt);
        if (seen.Add(QuantizePoint(worldPt)))
        {
            uniquePoints.Add(worldPt);
            uniqueClasses.Add(surfaceClass);
        }
    }

    /// <summary>Matches donor provenance templates against a parsed target <see cref="Pm4ResearchDocument"/>.</summary>
    public static IReadOnlyList<Pm4ProvenancePlacementMatch> MatchAgainstTargetTile(
        IReadOnlyList<Pm4ProvenanceTemplate> donorTemplates, Pm4ResearchDocument targetPm4,
        int targetTileX, int targetTileY, Pm4D4Transform alignment,
        Pm4MprrTileFeatures? targetMprrFeatures = null, Pm4ProvenanceMatchOptions? options = null,
        string sourceTag = "mprr-provenance")
    {
        ArgumentNullException.ThrowIfNull(donorTemplates);
        ArgumentNullException.ThrowIfNull(targetPm4);

        IReadOnlyList<Pm4MsurEntry> msur = targetPm4.KnownChunks.Msur;
        IReadOnlyList<uint> msvi = targetPm4.KnownChunks.Msvi;
        IReadOnlyList<Vector3> msvt = targetPm4.KnownChunks.Msvt;
        if (donorTemplates.Count == 0 || msur.Count == 0 || msvi.Count == 0 || msvt.Count == 0)
            return [];

        List<Vector3> worldPoints = [];
        List<byte> surfaceClasses = [];
        List<float> placementZs = [];
        for (int i = 0; i < msur.Count; i++)
        {
            Pm4MsurEntry sur = msur[i];
            if (sur.IndexCount == 0) continue;
            byte cls = sur.SurfaceClass;
            float pZ = sur.PlacementZ;
            for (int k = 0; k < sur.IndexCount; k++)
            {
                long msviIndex = (long)sur.MsviFirstIndex + k;
                if (msviIndex < 0 || msviIndex >= msvi.Count) break;
                uint msvtIndex = msvi[(int)msviIndex];
                if (msvtIndex >= (uint)msvt.Count) continue;

                Vector3 worldPt = Pm4CoordinateService.Pm4LocalToAdtPlacement(msvt[(int)msvtIndex]);
                if (!IsFiniteVector(worldPt)) continue;
                worldPoints.Add(worldPt);
                surfaceClasses.Add(cls);
                placementZs.Add(pZ);
            }
        }

        return MatchAgainstTargetTile(donorTemplates, worldPoints, surfaceClasses, placementZs,
            targetTileX, targetTileY, alignment, targetMprrFeatures, options, sourceTag);
    }

    /// <summary>Matches donor provenance templates directly against target world-space MSVT points, classes, and placement Zs.</summary>
    public static IReadOnlyList<Pm4ProvenancePlacementMatch> MatchAgainstTargetTile(
        IReadOnlyList<Pm4ProvenanceTemplate> donorTemplates,
        IReadOnlyList<Vector3> targetWorldPoints, IReadOnlyList<byte> targetSurfaceClasses, IReadOnlyList<float> targetPlacementZs,
        int targetTileX, int targetTileY, Pm4D4Transform alignment,
        Pm4MprrTileFeatures? targetMprrFeatures = null, Pm4ProvenanceMatchOptions? options = null,
        string sourceTag = "mprr-provenance")
    {
        ArgumentNullException.ThrowIfNull(donorTemplates);
        ArgumentNullException.ThrowIfNull(targetWorldPoints);
        ArgumentNullException.ThrowIfNull(targetSurfaceClasses);
        ArgumentNullException.ThrowIfNull(targetPlacementZs);
        ArgumentNullException.ThrowIfNull(sourceTag);
        if (targetSurfaceClasses.Count != targetWorldPoints.Count)
            throw new ArgumentException("Target surface classes count must match target world points count.", nameof(targetSurfaceClasses));
        if (targetPlacementZs.Count != targetWorldPoints.Count)
            throw new ArgumentException("Target placement Z count must match target world points count.", nameof(targetPlacementZs));

        options ??= new Pm4ProvenanceMatchOptions();
        if (donorTemplates.Count == 0 || targetWorldPoints.Count == 0) return [];

        bool isReflection = alignment.IsReflection();
        int yawSteps = Math.Max(1, options.YawSweepSteps);
        float maxChamfer = MathF.Max(0f, options.MaxChamferDistanceYards);
        float searchPad = MathF.Max(0f, options.SearchPaddingYards);
        float tightPad = MathF.Min(searchPad, MathF.Max(TightBoxPaddingFloorYards, maxChamfer * 0.25f));
        float mprrWeight = Math.Clamp(options.MprrIoUWeight, 0f, 1f);
        float chamferScale = MathF.Max(0.5f, maxChamfer * 0.25f);

        List<Vector3> wmoPts = [], m2Pts = [];
        List<float> wmoZs = [], m2Zs = [];
        for (int i = 0; i < targetWorldPoints.Count; i++)
        {
            Vector3 p = targetWorldPoints[i];
            if (!IsFiniteVector(p)) continue;
            byte cls = targetSurfaceClasses[i];
            float pZ = targetPlacementZs[i];
            if ((cls & WmoClassBit) != 0) { wmoPts.Add(p); wmoZs.Add(pZ); }
            if (cls == M2ClassValue) { m2Pts.Add(p); m2Zs.Add(pZ); }
        }

        List<Pm4ProvenancePlacementMatch> candidates = [];
        List<Vector3> neighborhoodPts = [], tightPts = [];
        List<float> neighborhoodZs = [];

        for (int t = 0; t < donorTemplates.Count; t++)
        {
            Pm4ProvenanceTemplate template = donorTemplates[t];
            if (template.SurfacePoints.Length == 0 || string.IsNullOrWhiteSpace(template.ModelPath)) continue;
            string? kind = NormalizeAssetKind(template.AssetKind, template.SurfaceClasses.Length > 0 ? template.SurfaceClasses[0] : (byte)0);
            if (kind is null) continue;

            bool isWmo = kind == "WMO";
            if ((isWmo && !options.IncludeWmos) || (!isWmo && !options.IncludeM2s)) continue;
            List<Vector3> poolPts = isWmo ? wmoPts : m2Pts;
            List<float> poolZs = isWmo ? wmoZs : m2Zs;
            if (poolPts.Count == 0) continue;

            float safeScale = template.Scale > 0f && float.IsFinite(template.Scale) ? template.Scale : 1f;
            float[]? alignedMask = template.MprrCoverMask is { Length: > 0 } && targetMprrFeatures is { Size: > 0 }
                ? ResampleSquareMask(template.MprrCoverMask, targetMprrFeatures.Size)
                : null;

            Pm4ProvenancePlacementMatch? best = null;
            if (!isReflection)
            {
                float deltaYawDeg = GetRigidDeltaYawDegrees(alignment);
                float deltaYawRad = deltaYawDeg * Pm4TitiPlacementMath.DegreesToRadians;
                Vector3 matchedPos = TransformWorldPointByD4(alignment, template.SourcePosition, template.SourceTileX, template.SourceTileY, targetTileX, targetTileY);
                Vector3 matchedRot = new(template.SourceRotationDegrees.X, NormalizeYawDegrees(template.SourceRotationDegrees.Y + deltaYawDeg), template.SourceRotationDegrees.Z);
                Vector3[] transformed = TransformPointsRigid(template.SurfacePoints, template.SourcePosition, matchedPos, deltaYawRad, out Vector3 ptMin, out Vector3 ptMax);
                ComputeRotatedBounds(template.WorldBoundsMin, template.WorldBoundsMax, template.SourcePosition, matchedPos, deltaYawRad, out Vector3 bMin, out Vector3 bMax);

                best = EvaluateCandidate(template, kind, isWmo, targetTileX, targetTileY, matchedPos, matchedRot, safeScale,
                    bMin, bMax, transformed, ptMin, ptMax, poolPts, poolZs, options, maxChamfer, searchPad, tightPad,
                    chamferScale, mprrWeight, alignedMask, targetMprrFeatures, alignment, false, deltaYawRad, Vector3.Zero,
                    sourceTag, neighborhoodPts, neighborhoodZs, tightPts);
            }
            else
            {
                // Mirrored region: never emit a reflected object or negative scale. Map the centroid
                // across the reflection and run a rigid yaw sweep around world Z.
                Vector3 sourceCentroid = ComputeCentroid(template.SurfacePoints);
                Vector3 targetCentroid = TransformWorldPointByD4(alignment, sourceCentroid, template.SourceTileX, template.SourceTileY, targetTileX, targetTileY);
                Vector3 centroidToPivot = template.SourcePosition - sourceCentroid;

                for (int step = 0; step < yawSteps; step++)
                {
                    float yawDeg = step * (360f / yawSteps);
                    float yawRad = yawDeg * Pm4TitiPlacementMath.DegreesToRadians;
                    Vector3 matchedPos = targetCentroid + RotateAroundZ(centroidToPivot, yawRad);
                    Vector3 matchedRot = new(template.SourceRotationDegrees.X, NormalizeYawDegrees(template.SourceRotationDegrees.Y + yawDeg), template.SourceRotationDegrees.Z);
                    Vector3[] transformed = TransformPointsRigid(template.SurfacePoints, sourceCentroid, targetCentroid, yawRad, out Vector3 ptMin, out Vector3 ptMax);
                    ComputeRotatedBounds(template.WorldBoundsMin, template.WorldBoundsMax, sourceCentroid, targetCentroid, yawRad, out Vector3 bMin, out Vector3 bMax);

                    Pm4ProvenancePlacementMatch? eval = EvaluateCandidate(template, kind, isWmo, targetTileX, targetTileY, matchedPos, matchedRot, safeScale,
                        bMin, bMax, transformed, ptMin, ptMax, poolPts, poolZs, options, maxChamfer, searchPad, tightPad,
                        chamferScale, mprrWeight, alignedMask, targetMprrFeatures, alignment, true, yawRad, sourceCentroid,
                        sourceTag, neighborhoodPts, neighborhoodZs, tightPts);

                    if (eval is not null && (best is null || CompareMatches(eval, best) < 0))
                        best = eval;
                }
            }

            if (best is not null && options.EnableExact7DofRefinement)
            {
                best = TryRefineMatch7Dof(
                    template, isWmo, best, poolPts, poolZs, options, maxChamfer, searchPad, tightPad,
                    chamferScale, mprrWeight, alignedMask, targetMprrFeatures, alignment, neighborhoodPts, neighborhoodZs, tightPts);
            }

            if (best is not null) candidates.Add(best);
        }

        if (candidates.Count == 0) return [];
        candidates.Sort(CompareMatches);
        return Deduplicate(candidates, MathF.Max(0f, options.DedupRadiusYards));
    }

    private static Pm4ProvenancePlacementMatch? EvaluateCandidate(
        Pm4ProvenanceTemplate template, string assetKind, bool isWmo, int targetTileX, int targetTileY,
        Vector3 matchedPos, Vector3 matchedRot, float scale, Vector3 matchedBoundsMin, Vector3 matchedBoundsMax,
        Vector3[] transformedPoints, Vector3 ptMin, Vector3 ptMax, List<Vector3> poolPts, List<float> poolZs,
        Pm4ProvenanceMatchOptions options, float maxChamfer, float searchPad, float tightPad, float chamferScale,
        float mprrWeight, float[]? templateMask, Pm4MprrTileFeatures? targetMprrFeatures, Pm4D4Transform alignment,
        bool isYawSweep, float yawRad, Vector3 sourceCentroid, string sourceTag,
        List<Vector3> neighborhoodPts, List<float> neighborhoodZs, List<Vector3> tightPts)
    {
        neighborhoodPts.Clear();
        neighborhoodZs.Clear();
        tightPts.Clear();

        float sMinX = ptMin.X - searchPad, sMaxX = ptMax.X + searchPad;
        float sMinY = ptMin.Y - searchPad, sMaxY = ptMax.Y + searchPad;
        float sMinZ = ptMin.Z - searchPad, sMaxZ = ptMax.Z + searchPad;
        float tMinX = ptMin.X - tightPad, tMaxX = ptMax.X + tightPad;
        float tMinY = ptMin.Y - tightPad, tMaxY = ptMax.Y + tightPad;
        float tMinZ = ptMin.Z - tightPad, tMaxZ = ptMax.Z + tightPad;

        for (int i = 0; i < poolPts.Count; i++)
        {
            Vector3 p = poolPts[i];
            if (p.X < sMinX || p.X > sMaxX || p.Y < sMinY || p.Y > sMaxY || p.Z < sMinZ || p.Z > sMaxZ) continue;
            neighborhoodPts.Add(p);
            neighborhoodZs.Add(poolZs[i]);
            if (p.X >= tMinX && p.X <= tMaxX && p.Y >= tMinY && p.Y <= tMaxY && p.Z >= tMinZ && p.Z <= tMaxZ)
                tightPts.Add(p);
        }

        if (neighborhoodPts.Count == 0) return null;

        float chamfer = ComputeSymmetricChamfer(transformedPoints, neighborhoodPts, neighborhoodZs, tightPts,
            isWmo ? template.PlacementZ : 0f, options.PlacementZToleranceYards, out float zMatchFraction);
        if (!float.IsFinite(chamfer) || chamfer > maxChamfer) return null;

        float chamferScore = 1f / (1f + (chamfer / chamferScale));
        float zBonus = isWmo && MathF.Abs(template.PlacementZ) > ZeroEpsilon ? options.PlacementZBonus * zMatchFraction : 0f;

        float mprrIoU = 0f;
        float score;
        if (templateMask is not null && targetMprrFeatures is not null)
        {
            mprrIoU = isYawSweep
                ? ComputeMprrIoUReflectedYaw(templateMask, targetMprrFeatures.ObjectCover, targetMprrFeatures.Size,
                    alignment, template.SourceTileX, template.SourceTileY, sourceCentroid, yawRad)
                : ComputeMprrIoURigid(templateMask, targetMprrFeatures.ObjectCover, targetMprrFeatures.Size, alignment);
            score = Math.Clamp(((1f - mprrWeight) * chamferScore) + (mprrWeight * mprrIoU) + zBonus, 0f, 1f);
        }
        else
        {
            score = Math.Clamp(chamferScore + zBonus, 0f, 1f);
        }

        if (score < options.MinScore) return null;

        return new Pm4ProvenancePlacementMatch(targetTileX, targetTileY, assetKind, template.ModelPath,
            matchedPos, matchedRot, scale, matchedBoundsMin, matchedBoundsMax,
            score, chamfer, zBonus, mprrIoU, isYawSweep, sourceTag,
            Refined7Dof: false,
            RefinedScale1024: Math.Clamp((int)MathF.Round(scale * 1024f), 1, ushort.MaxValue));
    }

    private static Pm4ProvenancePlacementMatch TryRefineMatch7Dof(
        Pm4ProvenanceTemplate template, bool isWmo, Pm4ProvenancePlacementMatch initial,
        List<Vector3> poolPts, List<float> poolZs, Pm4ProvenanceMatchOptions options,
        float maxChamfer, float searchPad, float tightPad, float chamferScale, float mprrWeight,
        float[]? templateMask, Pm4MprrTileFeatures? targetMprrFeatures, Pm4D4Transform alignment,
        List<Vector3> neighborhoodPts, List<float> neighborhoodZs, List<Vector3> tightPts)
    {
        float initScale = initial.Scale > 0f && float.IsFinite(initial.Scale) ? initial.Scale : 1f;
        Vector3[] localPts = Pm4ExactPlacementSolver.InvertPlacementToLocal(
            template.SurfacePoints, template.SourcePosition, template.SourceRotationDegrees, initScale);
        if (localPts.Length < 3) return initial;

        float pad = MathF.Max(searchPad, options.MaxRefinementShiftYards);
        float sMinX = initial.MatchedBoundsMin.X - pad, sMaxX = initial.MatchedBoundsMax.X + pad;
        float sMinY = initial.MatchedBoundsMin.Y - pad, sMaxY = initial.MatchedBoundsMax.Y + pad;
        float sMinZ = initial.MatchedBoundsMin.Z - pad, sMaxZ = initial.MatchedBoundsMax.Z + pad;

        List<Vector3> targetStored = [];
        List<float> nonZeroZs = [];
        for (int i = 0; i < poolPts.Count; i++)
        {
            Vector3 p = poolPts[i];
            if (p.X < sMinX || p.X > sMaxX || p.Y < sMinY || p.Y > sMaxY || p.Z < sMinZ || p.Z > sMaxZ) continue;
            targetStored.Add(Pm4ExactPlacementSolver.WorldToStored(p));
            if (isWmo && MathF.Abs(poolZs[i]) > ZeroEpsilon && float.IsFinite(poolZs[i]))
                nonZeroZs.Add(poolZs[i]);
        }

        if (targetStored.Count < 3) return initial;
        float? lockedZ = isWmo ? ComputeConsensusWmoZ(nonZeroZs, initial.MatchedPosition.Z, options.PlacementZToleranceYards) : null;
        float minScale = MathF.Min(initScale, MathF.Max(0.45f, initScale * 0.5f));
        float maxScale = MathF.Max(initScale, MathF.Min(2.5f, initScale * 2.0f));
        Pm4ExactPlacementOptions solverOpts = new(
            MaxIterations: Math.Max(1, options.RefinementMaxIterations),
            InitialInlierRadiusYards: MathF.Max(1.5f, maxChamfer),
            MinScale: minScale,
            MaxScale: maxScale,
            MaxShiftYards: MathF.Max(0.5f, options.MaxRefinementShiftYards),
            AllowWmoScaleFit: isWmo ? options.AllowWmoScaleRefinement : options.AllowM2ScaleRefinement);

        // Reuse AllowM2ScaleRefinement for M2 via isWmo=false; if M2 scale refinement is disabled, hold fixed by passing isWmo=true with AllowWmoScaleFit=false.
        bool solverTreatFixedScale = isWmo ? !options.AllowWmoScaleRefinement : !options.AllowM2ScaleRefinement;
        Pm4ExactPlacementResult fit = Pm4ExactPlacementSolver.RefineIcp(
            localPts, targetStored, initial.MatchedPosition, initial.MatchedRotationDegrees, initScale,
            isWmo: solverTreatFixedScale,
            lockedWmoPlacementZ: isWmo ? lockedZ : null,
            options: solverOpts);

        if (!fit.ImprovedOverInitial || fit.InlierCount < 3) return initial;

        Pm4PlacementVertexOrder order = isWmo ? Pm4PlacementVertexOrder.Wmo : Pm4PlacementVertexOrder.M2Corner12;
        float[] mat = Pm4TitiPlacementMath.BuildPlacementMatrix([fit.RotationDegrees.X, fit.RotationDegrees.Y, fit.RotationDegrees.Z], fit.Scale);
        Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(fit.AdtPosition);
        Vector3[] refinedWorld = new Vector3[localPts.Length];
        Vector3 ptMin = new(float.PositiveInfinity), ptMax = new(float.NegativeInfinity);
        for (int i = 0; i < localPts.Length; i++)
        {
            Vector3 w = Pm4TitiPlacementMath.PlaceVertex(mat, localPts[i], storedPos, order);
            refinedWorld[i] = Pm4CoordinateService.Pm4LocalToAdtPlacement(w);
            ptMin = Vector3.Min(ptMin, refinedWorld[i]);
            ptMax = Vector3.Max(ptMax, refinedWorld[i]);
        }

        Vector3[] donorCorners = new Vector3[8];
        for (int c = 0; c < 8; c++)
        {
            donorCorners[c] = new Vector3(
                (c & 1) == 0 ? template.WorldBoundsMin.X : template.WorldBoundsMax.X,
                (c & 2) == 0 ? template.WorldBoundsMin.Y : template.WorldBoundsMax.Y,
                (c & 4) == 0 ? template.WorldBoundsMin.Z : template.WorldBoundsMax.Z);
        }
        Vector3[] localCorners = Pm4ExactPlacementSolver.InvertPlacementToLocal(donorCorners, template.SourcePosition, template.SourceRotationDegrees, initScale);
        Vector3 lMin = localCorners[0], lMax = localCorners[0];
        for (int c = 1; c < 8; c++) { lMin = Vector3.Min(lMin, localCorners[c]); lMax = Vector3.Max(lMax, localCorners[c]); }
        Pm4TitiPlacementMath.TransformLocalBoundsToWorld(lMin, lMax, fit.AdtPosition, fit.RotationDegrees, fit.Scale, out Vector3 bMin, out Vector3 bMax, out _, order);

        neighborhoodPts.Clear(); neighborhoodZs.Clear(); tightPts.Clear();
        float s2MinX = ptMin.X - searchPad, s2MaxX = ptMax.X + searchPad;
        float s2MinY = ptMin.Y - searchPad, s2MaxY = ptMax.Y + searchPad;
        float s2MinZ = ptMin.Z - searchPad, s2MaxZ = ptMax.Z + searchPad;
        float tMinX = ptMin.X - tightPad, tMaxX = ptMax.X + tightPad;
        float tMinY = ptMin.Y - tightPad, tMaxY = ptMax.Y + tightPad;
        float tMinZ = ptMin.Z - tightPad, tMaxZ = ptMax.Z + tightPad;
        for (int i = 0; i < poolPts.Count; i++)
        {
            Vector3 p = poolPts[i];
            if (p.X < s2MinX || p.X > s2MaxX || p.Y < s2MinY || p.Y > s2MaxY || p.Z < s2MinZ || p.Z > s2MaxZ) continue;
            neighborhoodPts.Add(p); neighborhoodZs.Add(poolZs[i]);
            if (p.X >= tMinX && p.X <= tMaxX && p.Y >= tMinY && p.Y <= tMaxY && p.Z >= tMinZ && p.Z <= tMaxZ)
                tightPts.Add(p);
        }
        if (neighborhoodPts.Count == 0) return initial;

        float chamfer = ComputeSymmetricChamfer(refinedWorld, neighborhoodPts, neighborhoodZs, tightPts,
            isWmo ? template.PlacementZ : 0f, options.PlacementZToleranceYards, out float zMatchFraction);
        if (!float.IsFinite(chamfer) || chamfer > initial.ChamferDistanceYards + ZeroEpsilon) return initial;

        float chamferScore = 1f / (1f + (chamfer / chamferScale));
        float zBonus = isWmo && MathF.Abs(template.PlacementZ) > ZeroEpsilon ? options.PlacementZBonus * zMatchFraction : 0f;
        float score = templateMask is not null && targetMprrFeatures is not null
            ? Math.Clamp(((1f - mprrWeight) * chamferScore) + (mprrWeight * initial.MprrIoU) + zBonus, 0f, 1f)
            : Math.Clamp(chamferScore + zBonus, 0f, 1f);
        if (score < options.MinScore) return initial;

        return new Pm4ProvenancePlacementMatch(initial.TargetTileX, initial.TargetTileY, initial.AssetKind, initial.ModelPath,
            fit.AdtPosition, fit.RotationDegrees, fit.Scale, bMin, bMax, score, chamfer, zBonus, initial.MprrIoU,
            initial.UsedYawSweepFallback, initial.SourceTag,
            Refined7Dof: true, RefinedScale1024: fit.Scale1024, RefinedRmsErrorYards: fit.RmsErrorYards,
            ExactVertexMatchCount: fit.ExactVertexMatchCount);
    }

    private static float? ComputeConsensusWmoZ(List<float> zs, float referenceZ, float tolerance)
    {
        if (zs.Count == 0) return null;
        int bestCount = 0;
        float bestZ = 0f;
        for (int i = 0; i < zs.Count; i++)
        {
            float z = zs[i];
            if (MathF.Abs(z - referenceZ) > tolerance * 4f) continue;
            int count = 0;
            for (int j = 0; j < zs.Count; j++)
                if (MathF.Abs(zs[j] - z) <= 0.01f) count++;
            if (count > bestCount) { bestCount = count; bestZ = z; }
        }
        return bestCount > 0 ? bestZ : null;
    }

    private static float ComputeSymmetricChamfer(
        Vector3[] templatePts, List<Vector3> neighborhoodPts, List<float> neighborhoodZs, List<Vector3> tightPts,
        float templatePlacementZ, float placementZTolerance, out float placementZMatchFraction)
    {
        bool checkZ = MathF.Abs(templatePlacementZ) > ZeroEpsilon;
        int zHits = 0;
        int nStride = neighborhoodPts.Count > MaxTargetSamplePoints ? (int)MathF.Ceiling(neighborhoodPts.Count / (float)MaxTargetSamplePoints) : 1;

        double fwdSum = 0d;
        for (int i = 0; i < templatePts.Length; i++)
        {
            Vector3 q = templatePts[i];
            float bestDistSq = float.PositiveInfinity;
            int bestIdx = -1;
            for (int j = 0; j < neighborhoodPts.Count; j += nStride)
            {
                float dSq = Vector3.DistanceSquared(q, neighborhoodPts[j]);
                if (dSq < bestDistSq) { bestDistSq = dSq; bestIdx = j; }
            }

            if (bestIdx < 0) { placementZMatchFraction = 0f; return float.PositiveInfinity; }
            fwdSum += MathF.Sqrt(bestDistSq);
            if (checkZ && MathF.Abs(neighborhoodZs[bestIdx]) > ZeroEpsilon && MathF.Abs(neighborhoodZs[bestIdx] - templatePlacementZ) <= placementZTolerance)
                zHits++;
        }

        List<Vector3> bwdSource = tightPts.Count > 0 ? tightPts : neighborhoodPts;
        int bStride = bwdSource.Count > MaxTargetSamplePoints ? (int)MathF.Ceiling(bwdSource.Count / (float)MaxTargetSamplePoints) : 1;
        double bwdSum = 0d;
        int bwdCount = 0;
        for (int j = 0; j < bwdSource.Count; j += bStride)
        {
            Vector3 p = bwdSource[j];
            float bestDistSq = float.PositiveInfinity;
            for (int i = 0; i < templatePts.Length; i++)
            {
                float dSq = Vector3.DistanceSquared(p, templatePts[i]);
                if (dSq < bestDistSq) bestDistSq = dSq;
            }
            bwdSum += MathF.Sqrt(bestDistSq);
            bwdCount++;
        }

        placementZMatchFraction = checkZ ? zHits / (float)templatePts.Length : 0f;
        float fwdMean = (float)(fwdSum / templatePts.Length);
        return 0.5f * (fwdMean + (bwdCount > 0 ? (float)(bwdSum / bwdCount) : fwdMean));
    }

    // u = (MapOrigin - worldY)/TileSize - tileX (MPRR x / s1); v = (MapOrigin - worldX)/TileSize - tileY (MPRR y / s0).
    // Adding deltaYaw to RotationDegrees.Y maps (du, dv) -> (cos*du + sin*dv, -sin*du + cos*dv).
    private static float GetRigidDeltaYawDegrees(Pm4D4Transform transform) => transform switch
    {
        Pm4D4Transform.Rot0 => 0f,
        Pm4D4Transform.Rot90 => 270f,
        Pm4D4Transform.Rot180 => 180f,
        Pm4D4Transform.Rot270 => 90f,
        _ => throw new ArgumentOutOfRangeException(nameof(transform), transform, "Expected a non-reflected D4 rotation."),
    };

    private static (float U, float V) TransformUnitCoords(Pm4D4Transform transform, float u, float v) => transform switch
    {
        Pm4D4Transform.Rot0 => (u, v),
        Pm4D4Transform.Rot90 => (1f - v, u),
        Pm4D4Transform.Rot180 => (1f - u, 1f - v),
        Pm4D4Transform.Rot270 => (v, 1f - u),
        Pm4D4Transform.FlipRot0 => (1f - u, v),
        Pm4D4Transform.FlipRot90 => (1f - v, 1f - u),
        Pm4D4Transform.FlipRot180 => (u, 1f - v),
        Pm4D4Transform.FlipRot270 => (v, u),
        _ => throw new ArgumentOutOfRangeException(nameof(transform), transform, "Unknown D4 transform."),
    };

    private static Vector3 TransformWorldPointByD4(
        Pm4D4Transform transform, Vector3 worldPoint, int sourceTileX, int sourceTileY, int targetTileX, int targetTileY)
    {
        float invTile = 1f / Pm4CoordinateService.TileSize;
        float u = ((Pm4CoordinateService.MapOrigin - worldPoint.Y) * invTile) - sourceTileX;
        float v = ((Pm4CoordinateService.MapOrigin - worldPoint.X) * invTile) - sourceTileY;
        (float uT, float vT) = TransformUnitCoords(transform, u, v);
        return new Vector3(
            Pm4CoordinateService.MapOrigin - ((targetTileY + vT) * Pm4CoordinateService.TileSize),
            Pm4CoordinateService.MapOrigin - ((targetTileX + uT) * Pm4CoordinateService.TileSize),
            worldPoint.Z);
    }

    private static Vector3[] TransformPointsRigid(
        Vector3[] sourcePoints, Vector3 sourcePivot, Vector3 targetPivot, float yawRadians, out Vector3 min, out Vector3 max)
    {
        float cos = MathF.Cos(yawRadians), sin = MathF.Sin(yawRadians);
        Vector3[] dst = new Vector3[sourcePoints.Length];
        min = new Vector3(float.PositiveInfinity);
        max = new Vector3(float.NegativeInfinity);
        for (int i = 0; i < sourcePoints.Length; i++)
        {
            Vector3 d = sourcePoints[i] - sourcePivot;
            Vector3 p = new(targetPivot.X + ((cos * d.X) - (sin * d.Y)), targetPivot.Y + ((sin * d.X) + (cos * d.Y)), targetPivot.Z + d.Z);
            dst[i] = p;
            min = Vector3.Min(min, p);
            max = Vector3.Max(max, p);
        }
        return dst;
    }

    private static void ComputeRotatedBounds(
        Vector3 worldMin, Vector3 worldMax, Vector3 sourcePivot, Vector3 targetPivot, float yawRadians,
        out Vector3 rotatedMin, out Vector3 rotatedMax)
    {
        float cos = MathF.Cos(yawRadians), sin = MathF.Sin(yawRadians);
        rotatedMin = new Vector3(float.PositiveInfinity);
        rotatedMax = new Vector3(float.NegativeInfinity);
        for (int c = 0; c < 8; c++)
        {
            Vector3 d = new Vector3((c & 1) == 0 ? worldMin.X : worldMax.X, (c & 2) == 0 ? worldMin.Y : worldMax.Y, (c & 4) == 0 ? worldMin.Z : worldMax.Z) - sourcePivot;
            Vector3 r = new(targetPivot.X + ((cos * d.X) - (sin * d.Y)), targetPivot.Y + ((sin * d.X) + (cos * d.Y)), targetPivot.Z + d.Z);
            rotatedMin = Vector3.Min(rotatedMin, r);
            rotatedMax = Vector3.Max(rotatedMax, r);
        }
    }

    private static Vector3 RotateAroundZ(Vector3 v, float yawRadians)
    { float cos = MathF.Cos(yawRadians), sin = MathF.Sin(yawRadians); return new((cos * v.X) - (sin * v.Y), (sin * v.X) + (cos * v.Y), v.Z); }

    private static float ComputeMprrIoURigid(float[] donorMask, float[] targetCover, int size, Pm4D4Transform transform)
    {
        double minSum = 0d, maxSum = 0d;
        for (int dy = 0; dy < size; dy++)
        {
            int dRow = dy * size;
            for (int dx = 0; dx < size; dx++)
            {
                float a = donorMask[dRow + dx];
                if (a <= 0f) continue;
                (int tx, int ty) = transform.TransformCoords(dx, dy, size);
                float b = targetCover[(ty * size) + tx];
                minSum += a < b ? a : b;
                maxSum += a > b ? a : b;
            }
        }
        return maxSum > 1e-6 ? Math.Clamp((float)(minSum / maxSum), 0f, 1f) : 0f;
    }

    private static float ComputeMprrIoUReflectedYaw(
        float[] donorMask, float[] targetCover, int size, Pm4D4Transform alignment,
        int sourceTileX, int sourceTileY, Vector3 sourceCentroid, float yawRadians)
    {
        float invTile = 1f / Pm4CoordinateService.TileSize, invSize = 1f / size;
        float cu = ((Pm4CoordinateService.MapOrigin - sourceCentroid.Y) * invTile) - sourceTileX;
        float cv = ((Pm4CoordinateService.MapOrigin - sourceCentroid.X) * invTile) - sourceTileY;
        (float tcu, float tcv) = TransformUnitCoords(alignment, cu, cv);
        float cos = MathF.Cos(yawRadians), sin = MathF.Sin(yawRadians);

        double minSum = 0d, maxSum = 0d;
        for (int dy = 0; dy < size; dy++)
        {
            float dv = ((dy + 0.5f) * invSize) - cv;
            int dRow = dy * size;
            for (int dx = 0; dx < size; dx++)
            {
                float a = donorMask[dRow + dx];
                if (a <= 0f) continue;
                float du = ((dx + 0.5f) * invSize) - cu;
                int tx = (int)MathF.Floor((tcu + ((cos * du) + (sin * dv))) * size);
                int ty = (int)MathF.Floor((tcv + ((-sin * du) + (cos * dv))) * size);
                float b = (uint)tx < (uint)size && (uint)ty < (uint)size ? targetCover[(ty * size) + tx] : 0f;
                minSum += a < b ? a : b;
                maxSum += a > b ? a : b;
            }
        }
        return maxSum > 1e-6 ? Math.Clamp((float)(minSum / maxSum), 0f, 1f) : 0f;
    }

    private static float[] ExtractTemplateCoverMask(Pm4MprrTileFeatures donorFeatures, int tileX, int tileY, Vector3 boundsMin, Vector3 boundsMax)
    {
        int size = donorFeatures.Size;
        float[] mask = new float[size * size];
        float invTile = 1f / Pm4CoordinateService.TileSize;
        int x0 = Math.Clamp((int)MathF.Floor((((Pm4CoordinateService.MapOrigin - boundsMax.Y) * invTile) - tileX) * size) - 1, 0, size - 1);
        int x1 = Math.Clamp((int)MathF.Ceiling((((Pm4CoordinateService.MapOrigin - boundsMin.Y) * invTile) - tileX) * size), 0, size - 1);
        int y0 = Math.Clamp((int)MathF.Floor((((Pm4CoordinateService.MapOrigin - boundsMax.X) * invTile) - tileY) * size) - 1, 0, size - 1);
        int y1 = Math.Clamp((int)MathF.Ceiling((((Pm4CoordinateService.MapOrigin - boundsMin.X) * invTile) - tileY) * size), 0, size - 1);
        for (int y = y0; y <= y1; y++)
            Array.Copy(donorFeatures.ObjectCover, y * size + x0, mask, y * size + x0, x1 - x0 + 1);
        return mask;
    }

    private static float[] ResampleSquareMask(float[] source, int targetSize)
    {
        int srcSize = (int)MathF.Round(MathF.Sqrt(source.Length));
        if (srcSize <= 0 || srcSize * srcSize != source.Length)
            throw new ArgumentException($"MPRR cover mask length {source.Length} is not a square grid.", nameof(source));
        if (srcSize == targetSize) return source;

        float[] result = new float[targetSize * targetSize];
        for (int dy = 0; dy < targetSize; dy++)
        {
            int sRow = ((dy * srcSize) / targetSize) * srcSize, dRow = dy * targetSize;
            for (int dx = 0; dx < targetSize; dx++)
                result[dRow + dx] = source[sRow + ((dx * srcSize) / targetSize)];
        }
        return result;
    }

    private static List<Pm4ProvenancePlacementMatch> Deduplicate(List<Pm4ProvenancePlacementMatch> sortedMatches, float dedupRadiusYards)
    {
        float radiusSq = dedupRadiusYards * dedupRadiusYards;
        List<Pm4ProvenancePlacementMatch> kept = new(sortedMatches.Count);
        foreach (Pm4ProvenancePlacementMatch c in sortedMatches)
        {
            bool dup = false;
            for (int k = 0; k < kept.Count; k++)
            {
                Pm4ProvenancePlacementMatch e = kept[k];
                if (string.Equals(c.AssetKind, e.AssetKind, StringComparison.OrdinalIgnoreCase)
                    && string.Equals(c.ModelPath, e.ModelPath, StringComparison.OrdinalIgnoreCase)
                    && Vector3.DistanceSquared(c.MatchedPosition, e.MatchedPosition) <= radiusSq) { dup = true; break; }
            }
            if (!dup) kept.Add(c);
        }
        return kept;
    }

    private static (Vector3[] Points, byte[] Classes) SampleDeterministically(List<Vector3> points, List<byte> classes, int maxCount)
    {
        if (points.Count <= maxCount) return ([.. points], [.. classes]);
        Vector3[] pts = new Vector3[maxCount]; byte[] cls = new byte[maxCount];
        for (int i = 0; i < maxCount; i++) { int s = (int)((long)i * points.Count / maxCount); pts[i] = points[s]; cls[i] = classes[s]; }
        return (pts, cls);
    }

    private static Vector3 ComputeCentroid(Vector3[] points)
    {
        double sx = 0d, sy = 0d, sz = 0d;
        for (int i = 0; i < points.Length; i++) { sx += points[i].X; sy += points[i].Y; sz += points[i].Z; }
        double inv = 1d / points.Length;
        return new Vector3((float)(sx * inv), (float)(sy * inv), (float)(sz * inv));
    }

    private static string? NormalizeAssetKind(string? assetKind, byte surfaceClass)
    {
        if (string.Equals(assetKind, "WMO", StringComparison.OrdinalIgnoreCase)) return "WMO";
        if (string.Equals(assetKind, "M2", StringComparison.OrdinalIgnoreCase)) return "M2";
        if ((surfaceClass & WmoClassBit) != 0) return "WMO";
        return surfaceClass == M2ClassValue ? "M2" : null;
    }

    private static (int X, int Y, int Z) QuantizePoint(Vector3 p)
        => ((int)MathF.Round(p.X / VertexDedupQuantumYards), (int)MathF.Round(p.Y / VertexDedupQuantumYards), (int)MathF.Round(p.Z / VertexDedupQuantumYards));

    private static float NormalizeYawDegrees(float yaw) => ((yaw % 360f) + 360f) % 360f;
    private static bool IsFiniteVector(Vector3 v) => float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z);

    private static int CompareMatches(Pm4ProvenancePlacementMatch a, Pm4ProvenancePlacementMatch b)
    {
        int c;
        if ((c = b.Score.CompareTo(a.Score)) != 0) return c;
        if ((c = a.ChamferDistanceYards.CompareTo(b.ChamferDistanceYards)) != 0) return c;
        if ((c = StringComparer.OrdinalIgnoreCase.Compare(a.AssetKind, b.AssetKind)) != 0) return c;
        if ((c = StringComparer.OrdinalIgnoreCase.Compare(a.ModelPath, b.ModelPath)) != 0) return c;
        if ((c = a.MatchedPosition.X.CompareTo(b.MatchedPosition.X)) != 0) return c;
        if ((c = a.MatchedPosition.Y.CompareTo(b.MatchedPosition.Y)) != 0) return c;
        return a.MatchedPosition.Z.CompareTo(b.MatchedPosition.Z);
    }

    private readonly record struct TemplateKey(string AssetKind, string ModelPath, uint UniqueId);

    private sealed class TemplateKeyComparer : IEqualityComparer<TemplateKey>, IComparer<TemplateKey>
    {
        public static TemplateKeyComparer Instance { get; } = new();
        public bool Equals(TemplateKey x, TemplateKey y)
            => x.UniqueId == y.UniqueId && string.Equals(x.AssetKind, y.AssetKind, StringComparison.OrdinalIgnoreCase) && string.Equals(x.ModelPath, y.ModelPath, StringComparison.OrdinalIgnoreCase);
        public int GetHashCode(TemplateKey obj)
            => HashCode.Combine(StringComparer.OrdinalIgnoreCase.GetHashCode(obj.AssetKind), StringComparer.OrdinalIgnoreCase.GetHashCode(obj.ModelPath), obj.UniqueId);
        public int Compare(TemplateKey x, TemplateKey y)
        {
            int c;
            return (c = StringComparer.OrdinalIgnoreCase.Compare(x.AssetKind, y.AssetKind)) != 0 ? c
                : (c = StringComparer.OrdinalIgnoreCase.Compare(x.ModelPath, y.ModelPath)) != 0 ? c
                : x.UniqueId.CompareTo(y.UniqueId);
        }
    }
}
