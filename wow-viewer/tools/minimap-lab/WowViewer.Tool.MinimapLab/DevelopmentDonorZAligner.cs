using System.Numerics;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.MinimapLab;

/// <summary>Single weighted elevation correspondence mapping donor terrain Z to a deterministic target anchor Z.</summary>
public readonly record struct DonorZAnchorSample(float DonorZ, float TargetZ, float Weight);

/// <summary>Result of deterministically Z-aligning (and optionally relief-scaling) a Tier 2 donor ADT.</summary>
public sealed record DonorZAlignmentResult(
    float ZScale,
    float DeltaZ,
    string AnchorSource,
    int AnchorSampleCount,
    float[,] AlignedHeight257,
    LkAdtData AlignedAdt);

/// <summary>
/// Deterministic Z-anchoring and vertical relief scaling for Tier 2 donor tiles in
/// <see cref="DevelopmentDeterministicRestoreCommand"/>. Uses only authentic anchors
/// (WDL, leftover <c>WL*</c> <c>.wlw</c>/<c>.wlm</c>/<c>.wlq</c> water planes, PM4 <c>MPRL</c>/<c>MPRR</c>
/// liquid heights, and shared borders of already-anchored neighbors) so WDL-less donor tiles never
/// form towering pedestals floating at their source continent's elevation.
/// </summary>
public static class DevelopmentDonorZAligner
{
    public const float DefaultMaxReliefNoWdlYards = 75.0f;
    public const float MinZScale = 0.25f;
    public const float MaxZScale = 1.50f;

    private const int DenseSize = 257;
    private const int ChunksPerAxis = 16;
    private const int McvtCount = 145;
    private const int McnrByteCount = 448;
    private const float MapOrigin = 17066.6666667f;
    private const float TileSize = 533.3333333f;
    private const float CellSpacing = TileSize / 256f;
    private const float WdlLessBankCollarMaxCoverage = 0.70f;

    /// <summary>
    /// Collects weighted <c>(DonorZ, TargetZ)</c> anchor correspondences from WDL, <c>WL*</c>,
    /// PM4 <c>MPRL</c>, PM4 <c>MPRR</c> wet liquid leaves, and already-anchored cardinal neighbors.
    /// </summary>
    internal static List<DonorZAnchorSample> CollectAnchorSamples(
        int tileX,
        int tileY,
        float[,] donor257,
        LkAdtData donorAdt,
        WdlTileSummary? wdlTile,
        GuidedTerrainFusionService.WlGuideData? wlGuide,
        IReadOnlyList<Vector3>? mprlWorld,
        MprrTerrainGrid? mprrGrid,
        IReadOnlyDictionary<(int X, int Y), float[,]> anchoredNeighbors,
        out string sourceLabel)
    {
        ArgumentNullException.ThrowIfNull(donor257);
        ArgumentNullException.ThrowIfNull(donorAdt);
        ArgumentNullException.ThrowIfNull(anchoredNeighbors);

        List<DonorZAnchorSample> samples = [];
        List<string> tags = [];

        // 1. WDL 17x17 outer vertices (highest-trust macro terrain shape anchor).
        if (wdlTile is not null)
        {
            int added = 0;
            for (int gy = 0; gy < 17; gy++)
            {
                int sy = gy * 16;
                for (int gx = 0; gx < 17; gx++)
                {
                    int sx = gx * 16;
                    float targetZ = wdlTile.OuterHeights[(gy * 17) + gx];
                    float donorZ = donor257[sy, sx];
                    if (float.IsFinite(targetZ) && float.IsFinite(donorZ))
                    {
                        samples.Add(new DonorZAnchorSample(donorZ, targetZ, Weight: 4.0f));
                        added++;
                    }
                }
            }
            if (added > 0) tags.Add("WDL");
        }

        // 2. WL* (.wlw / .wlm / .wlq) water-plane bed/bank and water-to-water locks.
        if (wlGuide is not null)
        {
            int added = 0;
            bool applyBankCollar = wlGuide.CoveredFraction < WdlLessBankCollarMaxCoverage;
            for (int r = 0; r <= 128; r += 4)
            {
                int sy = r * 2;
                for (int c = 0; c <= 128; c += 4)
                {
                    int sx = c * 2;
                    float donorZ = donor257[sy, sx];
                    if (!float.IsFinite(donorZ))
                        continue;

                    float signedDist = wlGuide.SignedShoreDist129[r, c];
                    if (wlGuide.Covered129[r, c])
                    {
                        float targetBed = GuidedWaterwayPriorService.ComputeTargetBedZ(
                            wlGuide.SurfaceZ129[r, c], signedDist);
                        if (float.IsFinite(targetBed))
                        {
                            samples.Add(new DonorZAnchorSample(donorZ, targetBed, Weight: 3.0f));
                            added++;
                        }
                    }
                    else if (applyBankCollar && signedDist < 0f && signedDist >= -2.0f)
                    {
                        float targetBank = GuidedWaterwayPriorService.ComputeTargetBankZ(
                            wlGuide.NearestSurfaceZ129[r, c], -signedDist);
                        if (float.IsFinite(targetBank))
                        {
                            samples.Add(new DonorZAnchorSample(donorZ, targetBank, Weight: 1.0f));
                            added++;
                        }
                    }
                }
            }

            // Direct water-to-water lock when donor chunk has MH2O overlapping a covered WL* cell.
            foreach (LkMcnkData chunk in donorAdt.Chunks)
            {
                if (chunk.LiquidData is not { Layers.Count: > 0 } liq)
                    continue;

                int r = Math.Clamp((chunk.IndexY * 8) + 4, 0, 128);
                int c = Math.Clamp((chunk.IndexX * 8) + 4, 0, 128);
                if (!wlGuide.Covered129[r, c])
                    continue;

                float wlSurface = wlGuide.SurfaceZ129[r, c];
                if (!float.IsFinite(wlSurface))
                    continue;

                AdtLiquidLayer layer = liq.Layers[0];
                float donorLiquid = 0.5f * (layer.MinHeight + layer.MaxHeight);
                if (float.IsFinite(donorLiquid))
                {
                    samples.Add(new DonorZAnchorSample(donorLiquid, wlSurface, Weight: 6.0f));
                    added++;
                }
            }

            if (added > 0) tags.Add("WL");
        }

        // 3. PM4 MPRL ground-contact heights.
        if (mprlWorld is { Count: > 0 })
        {
            int added = 0;
            float tileOriginX = MapOrigin - (tileY * TileSize);
            float tileOriginY = MapOrigin - (tileX * TileSize);
            const float densePerYard = 256f / TileSize;

            foreach (Vector3 p in mprlWorld)
            {
                if (!float.IsFinite(p.X) || !float.IsFinite(p.Y) || !float.IsFinite(p.Z))
                    continue;

                float denseY = (tileOriginX - p.X) * densePerYard;
                float denseX = (tileOriginY - p.Y) * densePerYard;
                if (denseX < 0f || denseX > 256f || denseY < 0f || denseY > 256f)
                    continue;

                float donorZ = SampleBilinear257(donor257, denseX, denseY);
                if (float.IsFinite(donorZ))
                {
                    samples.Add(new DonorZAnchorSample(donorZ, p.Z, Weight: 2.0f));
                    added++;
                }
            }
            if (added > 0) tags.Add("MPRL");
        }

        // 4. PM4 MPRR wet liquid leaves (quarter-yard water surface Z).
        if (mprrGrid is not null && mprrGrid.LiquidCellCount > 0)
        {
            int added = 0;
            for (int gy = 0; gy < 16; gy++)
            {
                int sy = (gy * 16) + 8;
                int cellY = sy * 2;
                for (int gx = 0; gx < 16; gx++)
                {
                    int sx = (gx * 16) + 8;
                    int cellX = sx * 2;
                    MprrTerrainCell cell = mprrGrid[cellX, cellY];
                    if (!cell.HasLiquid || !float.IsFinite(cell.LiquidHeightYards))
                        continue;

                    float donorZ = donor257[sy, sx];
                    if (float.IsFinite(donorZ))
                    {
                        samples.Add(new DonorZAnchorSample(donorZ, cell.LiquidHeightYards - 2.0f, Weight: 1.5f));
                        added++;
                    }
                }
            }
            if (added > 0) tags.Add("MPRR");
        }

        // 5. Shared border edges with already-anchored cardinal neighbors.
        int neighborAdded = 0;
        if (anchoredNeighbors.TryGetValue((tileX - 1, tileY), out float[,]? west))
        {
            for (int y = 0; y < DenseSize; y += 4)
            {
                float d = donor257[y, 0], t = west[y, 256];
                if (float.IsFinite(d) && float.IsFinite(t))
                {
                    samples.Add(new DonorZAnchorSample(d, t, Weight: 3.5f));
                    neighborAdded++;
                }
            }
        }
        if (anchoredNeighbors.TryGetValue((tileX + 1, tileY), out float[,]? east))
        {
            for (int y = 0; y < DenseSize; y += 4)
            {
                float d = donor257[y, 256], t = east[y, 0];
                if (float.IsFinite(d) && float.IsFinite(t))
                {
                    samples.Add(new DonorZAnchorSample(d, t, Weight: 3.5f));
                    neighborAdded++;
                }
            }
        }
        if (anchoredNeighbors.TryGetValue((tileX, tileY - 1), out float[,]? north))
        {
            for (int x = 0; x < DenseSize; x += 4)
            {
                float d = donor257[0, x], t = north[256, x];
                if (float.IsFinite(d) && float.IsFinite(t))
                {
                    samples.Add(new DonorZAnchorSample(d, t, Weight: 3.5f));
                    neighborAdded++;
                }
            }
        }
        if (anchoredNeighbors.TryGetValue((tileX, tileY + 1), out float[,]? south))
        {
            for (int x = 0; x < DenseSize; x += 4)
            {
                float d = donor257[256, x], t = south[0, x];
                if (float.IsFinite(d) && float.IsFinite(t))
                {
                    samples.Add(new DonorZAnchorSample(d, t, Weight: 3.5f));
                    neighborAdded++;
                }
            }
        }
        if (neighborAdded > 0) tags.Add("Neighbor");

        sourceLabel = tags.Count > 0 ? string.Join("+", tags) : "None";
        return samples;
    }

    /// <summary>
    /// Solves the deterministic affine elevation fit <c>z' = zScale * z + deltaZ</c>.
    /// Uses weighted linear regression when anchors exhibit meaningful correlated relief;
    /// otherwise falls back to a robust weighted median shift with optional WDL-less relief clamping.
    /// </summary>
    public static (float ZScale, float DeltaZ, string Source) SolveAffineZ(
        IReadOnlyList<DonorZAnchorSample> samples,
        float[,] donor257,
        bool hasTargetWdl,
        float maxReliefNoWdl,
        string primarySource)
    {
        ArgumentNullException.ThrowIfNull(samples);
        ArgumentNullException.ThrowIfNull(donor257);

        (float donorP05, float donorP10, float donorP95) = ComputeDonorPercentiles(donor257);
        float donorRange = MathF.Max(0f, donorP95 - donorP05);

        if (samples.Count == 0)
        {
            float isoScale = ComputeNoWdlReliefScale(donorRange, hasTargetWdl, maxReliefNoWdl);
            float isoDelta = -(isoScale * donorP10);
            return (isoScale, isoDelta, "IsolatedBase");
        }

        double wSum = 0.0, sumD = 0.0, sumT = 0.0;
        for (int i = 0; i < samples.Count; i++)
        {
            DonorZAnchorSample s = samples[i];
            if (s.Weight <= 0f || !float.IsFinite(s.DonorZ) || !float.IsFinite(s.TargetZ))
                continue;
            wSum += s.Weight;
            sumD += s.Weight * s.DonorZ;
            sumT += s.Weight * s.TargetZ;
        }

        if (wSum <= 1e-6)
        {
            float isoScale = ComputeNoWdlReliefScale(donorRange, hasTargetWdl, maxReliefNoWdl);
            float isoDelta = -(isoScale * donorP10);
            return (isoScale, isoDelta, "IsolatedBase");
        }

        double meanD = sumD / wSum;
        double meanT = sumT / wSum;
        double varD = 0.0, varT = 0.0, covDT = 0.0;
        for (int i = 0; i < samples.Count; i++)
        {
            DonorZAnchorSample s = samples[i];
            if (s.Weight <= 0f || !float.IsFinite(s.DonorZ) || !float.IsFinite(s.TargetZ))
                continue;
            double dd = s.DonorZ - meanD;
            double dt = s.TargetZ - meanT;
            varD += s.Weight * dd * dd;
            varT += s.Weight * dt * dt;
            covDT += s.Weight * dd * dt;
        }

        varD /= wSum;
        varT /= wSum;
        covDT /= wSum;

        double stdD = Math.Sqrt(Math.Max(0.0, varD));
        double stdT = Math.Sqrt(Math.Max(0.0, varT));
        double r = (stdD > 1e-4 && stdT > 1e-4) ? (covDT / (stdD * stdT)) : 0.0;

        string source = string.IsNullOrWhiteSpace(primarySource) || primarySource == "None" ? "Anchor" : primarySource;

        if (samples.Count >= 4 && stdD >= 4.0 && stdT >= 2.0 && r >= 0.20)
        {
            float zScale = Math.Clamp((float)(covDT / varD), MinZScale, MaxZScale);
            if (!hasTargetWdl && maxReliefNoWdl > 0f && donorRange * zScale > maxReliefNoWdl * 1.25f)
                zScale = MathF.Min(zScale, Math.Clamp(maxReliefNoWdl / donorRange, MinZScale, 1.0f));

            float deltaZ = (float)(meanT - (zScale * meanD));
            return (zScale, deltaZ, source);
        }

        // Flat or weakly correlated anchor (e.g. WLW water plane or flat neighbor border):
        // apply optional WDL-less relief clamping + robust weighted median Z shift.
        float flatScale = ComputeNoWdlReliefScale(donorRange, hasTargetWdl, maxReliefNoWdl);
        float medianDelta = ComputeWeightedMedianDelta(samples, flatScale);
        return (flatScale, medianDelta, source);
    }

    /// <summary>
    /// Applies <c>z' = zScale * z + deltaZ</c> to a donor ADT's heights, liquid layers, normals
    /// (when relief is scaled), and MDDF/MODF placements (preserving building vertical bounding heights).
    /// </summary>
    public static DonorZAlignmentResult ApplyZAlignment(
        LkAdtData donorAdt,
        float[,] donor257,
        int targetTileX,
        int targetTileY,
        float zScale,
        float deltaZ,
        string sourceLabel,
        int sampleCount)
    {
        ArgumentNullException.ThrowIfNull(donorAdt);
        ArgumentNullException.ThrowIfNull(donor257);

        float[,] aligned257 = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
            for (int x = 0; x < DenseSize; x++)
                aligned257[y, x] = (zScale * donor257[y, x]) + deltaZ;

        bool recomputeNormals = MathF.Abs(zScale - 1.0f) > 0.01f;
        List<LkMcnkData> outChunks = new(donorAdt.Chunks.Count);
        foreach (LkMcnkData chunk in donorAdt.Chunks)
        {
            float[] absHeights = new float[McvtCount];
            byte[] normals = recomputeNormals ? new byte[McnrByteCount] : chunk.Normals;
            for (int i = 0; i < McvtCount; i++)
            {
                TerrainVertexLattice.ResolveDenseCoordinates(chunk.IndexX, chunk.IndexY, i, out int sx, out int sy);
                absHeights[i] = float.IsFinite(aligned257[sy, sx]) ? aligned257[sy, sx] : 0f;
                if (recomputeNormals)
                    EncodeNormalFromField(aligned257, sx, sy, normals, i * 3);
            }

            float baseHeight = absHeights[0];
            float[] relHeights = new float[McvtCount];
            for (int i = 0; i < McvtCount; i++)
                relHeights[i] = absHeights[i] - baseHeight;

            AdtLiquidChunk? alignedLiquid = TransformLiquidChunk(chunk.LiquidData, zScale, deltaZ);

            outChunks.Add(new LkMcnkData
            {
                IndexX = chunk.IndexX,
                IndexY = chunk.IndexY,
                Flags = chunk.Flags,
                AreaId = chunk.AreaId,
                NLayers = chunk.NLayers,
                HoleMask = chunk.HoleMask,
                BaseHeight = baseHeight,
                Heights = relHeights,
                Normals = normals,
                ShadowMap = chunk.ShadowMap,
                AlphaMapData = chunk.AlphaMapData,
                AlphaMapSize = chunk.AlphaMapSize,
                Layers = chunk.Layers,
                DoodadRefs = chunk.DoodadRefs,
                WorldModelRefs = chunk.WorldModelRefs,
                LiquidData = alignedLiquid,
                MccvColors = chunk.MccvColors,
                MclvLighting = chunk.MclvLighting,
                McseData = chunk.McseData,
                PosX = chunk.PosX,
                PosY = chunk.PosY,
                PosZ = baseHeight,
            });
        }

        // Shift placed MDDF/MODF objects rigidly onto their aligned terrain height (preserving building height).
        float tileOriginX = MapOrigin - (targetTileY * TileSize);
        float tileOriginY = MapOrigin - (targetTileX * TileSize);
        const float densePerYard = 256f / TileSize;

        List<LkMddfEntry> outMddf = new(donorAdt.ModelPlacements.Count);
        foreach (LkMddfEntry m in donorAdt.ModelPlacements)
        {
            float objDz = ComputeObjectDeltaZ(m.Position, donor257, aligned257, tileOriginX, tileOriginY, densePerYard, zScale, deltaZ);
            outMddf.Add(m with { Position = m.Position with { Z = m.Position.Z + objDz } });
        }

        List<LkModfEntry> outModf = new(donorAdt.WorldModelPlacements.Count);
        foreach (LkModfEntry w in donorAdt.WorldModelPlacements)
        {
            float objDz = ComputeObjectDeltaZ(w.Position, donor257, aligned257, tileOriginX, tileOriginY, densePerYard, zScale, deltaZ);
            bool hasBounds = w.BoundsMin != Vector3.Zero || w.BoundsMax != Vector3.Zero;
            outModf.Add(w with
            {
                Position = w.Position with { Z = w.Position.Z + objDz },
                BoundsMin = hasBounds ? w.BoundsMin with { Z = w.BoundsMin.Z + objDz } : Vector3.Zero,
                BoundsMax = hasBounds ? w.BoundsMax with { Z = w.BoundsMax.Z + objDz } : Vector3.Zero,
            });
        }

        LkAdtData alignedAdt = new()
        {
            MapName = donorAdt.MapName,
            TileX = donorAdt.TileX,
            TileY = donorAdt.TileY,
            TextureNames = donorAdt.TextureNames,
            ModelNames = donorAdt.ModelNames,
            WorldModelNames = donorAdt.WorldModelNames,
            ModelPlacements = outMddf,
            WorldModelPlacements = outModf,
            Chunks = outChunks,
            MhdrFlags = donorAdt.MhdrFlags,
            MfboFlightBounds = donorAdt.MfboFlightBounds,
        };

        return new DonorZAlignmentResult(zScale, deltaZ, sourceLabel, sampleCount, aligned257, alignedAdt);
    }

    /// <summary>
    /// Builds a deterministic 257×257 terrain field purely from a <c>WL*</c> guide for WDL-less
    /// Tier 3 PM4 tiles with no <c>MPRL</c> anchors.
    /// </summary>
    internal static float[,] BuildWlOnlyField257(GuidedTerrainFusionService.WlGuideData wl)
    {
        ArgumentNullException.ThrowIfNull(wl);
        float[,] field = new float[DenseSize, DenseSize];
        float fillZ = wl.MeanSurfaceZ + GuidedWaterwayPriorService.CanonicalWaterHalfBandYards;

        for (int y = 0; y < DenseSize; y++)
        {
            int r = Math.Clamp((y + 1) / 2, 0, 128);
            for (int x = 0; x < DenseSize; x++)
            {
                int c = Math.Clamp((x + 1) / 2, 0, 128);
                float signedDist = wl.SignedShoreDist129[r, c];
                if (wl.Covered129[r, c])
                    field[y, x] = GuidedWaterwayPriorService.ComputeTargetBedZ(wl.SurfaceZ129[r, c], signedDist);
                else if (signedDist < 0f && signedDist >= -2.0f)
                    field[y, x] = GuidedWaterwayPriorService.ComputeTargetBankZ(wl.NearestSurfaceZ129[r, c], -signedDist);
                else
                    field[y, x] = fillZ;
            }
        }

        return field;
    }

    /// <summary>Builds a 257×257 bilinear heightfield from a 17×17 <see cref="WdlTileSummary"/>.</summary>
    public static float[,] BuildWdlDense257(WdlTileSummary wdlTile)
    {
        ArgumentNullException.ThrowIfNull(wdlTile);
        float[,] field = new float[DenseSize, DenseSize];
        for (int y = 0; y < DenseSize; y++)
        {
            float fy = y / 16f;
            int y0 = Math.Clamp((int)MathF.Floor(fy), 0, 16);
            int y1 = Math.Min(y0 + 1, 16);
            float ty = fy - y0;
            for (int x = 0; x < DenseSize; x++)
            {
                float fx = x / 16f;
                int x0 = Math.Clamp((int)MathF.Floor(fx), 0, 16);
                int x1 = Math.Min(x0 + 1, 16);
                float tx = fx - x0;

                float h00 = wdlTile.OuterHeights[(y0 * 17) + x0];
                float h10 = wdlTile.OuterHeights[(y0 * 17) + x1];
                float h01 = wdlTile.OuterHeights[(y1 * 17) + x0];
                float h11 = wdlTile.OuterHeights[(y1 * 17) + x1];
                float top = h00 + ((h10 - h00) * tx);
                float bot = h01 + ((h11 - h01) * tx);
                field[y, x] = top + ((bot - top) * ty);
            }
        }

        return field;
    }

    private static float ComputeNoWdlReliefScale(float donorRange, bool hasTargetWdl, float maxReliefNoWdl)
    {
        if (!hasTargetWdl && maxReliefNoWdl > 0f && donorRange > maxReliefNoWdl)
            return Math.Clamp(maxReliefNoWdl / donorRange, MinZScale, 1.0f);
        return 1.0f;
    }

    private static float ComputeObjectDeltaZ(
        Vector3 position,
        float[,] donor257,
        float[,] aligned257,
        float tileOriginX,
        float tileOriginY,
        float densePerYard,
        float zScale,
        float deltaZ)
    {
        float denseY = (tileOriginX - position.X) * densePerYard;
        float denseX = (tileOriginY - position.Y) * densePerYard;
        if (denseX >= 0f && denseX <= 256f && denseY >= 0f && denseY <= 256f)
        {
            float oldGround = SampleBilinear257(donor257, denseX, denseY);
            float newGround = SampleBilinear257(aligned257, denseX, denseY);
            if (float.IsFinite(oldGround) && float.IsFinite(newGround))
                return newGround - oldGround;
        }

        return ((zScale - 1.0f) * position.Z) + deltaZ;
    }

    private static AdtLiquidChunk? TransformLiquidChunk(AdtLiquidChunk? src, float zScale, float deltaZ)
    {
        if (src is null || src.Layers.Count == 0)
            return src;

        List<AdtLiquidLayer> layers = new(src.Layers.Count);
        foreach (AdtLiquidLayer layer in src.Layers)
        {
            float[]? newHeights = null;
            if (layer.Heights is not null)
            {
                newHeights = new float[layer.Heights.Length];
                for (int i = 0; i < layer.Heights.Length; i++)
                    newHeights[i] = float.IsFinite(layer.Heights[i]) ? (zScale * layer.Heights[i]) + deltaZ : layer.Heights[i];
            }

            layers.Add(new AdtLiquidLayer(
                layer.LiquidTypeId,
                layer.BasicType,
                layer.VertexFormat,
                (zScale * layer.MinHeight) + deltaZ,
                (zScale * layer.MaxHeight) + deltaZ,
                layer.XOffset,
                layer.YOffset,
                layer.Width,
                layer.Height,
                layer.ExistsBitmap,
                newHeights,
                layer.Depths,
                layer.Uvs));
        }

        return new AdtLiquidChunk(src.ChunkIndex, src.FishableMask, src.DeepMask, layers);
    }

    private static (float P05, float P10, float P95) ComputeDonorPercentiles(float[,] donor257)
    {
        List<float> vals = new(33 * 33);
        for (int y = 0; y < DenseSize; y += 8)
            for (int x = 0; x < DenseSize; x += 8)
                if (float.IsFinite(donor257[y, x]))
                    vals.Add(donor257[y, x]);

        if (vals.Count == 0)
            return (0f, 0f, 0f);

        vals.Sort();
        int n = vals.Count;
        return (
            vals[Math.Clamp((int)(n * 0.05f), 0, n - 1)],
            vals[Math.Clamp((int)(n * 0.10f), 0, n - 1)],
            vals[Math.Clamp((int)(n * 0.95f), 0, n - 1)]);
    }

    private static float ComputeWeightedMedianDelta(IReadOnlyList<DonorZAnchorSample> samples, float zScale)
    {
        List<(float Delta, float Weight)> items = new(samples.Count);
        float totalW = 0f;
        for (int i = 0; i < samples.Count; i++)
        {
            DonorZAnchorSample s = samples[i];
            if (s.Weight <= 0f || !float.IsFinite(s.DonorZ) || !float.IsFinite(s.TargetZ))
                continue;
            items.Add((s.TargetZ - (zScale * s.DonorZ), s.Weight));
            totalW += s.Weight;
        }

        if (items.Count == 0 || totalW <= 0f)
            return 0f;

        items.Sort(static (a, b) => a.Delta.CompareTo(b.Delta));
        float half = 0.5f * totalW;
        float acc = 0f;
        for (int i = 0; i < items.Count; i++)
        {
            acc += items[i].Weight;
            if (acc >= half)
                return items[i].Delta;
        }

        return items[^1].Delta;
    }

    private static float SampleBilinear257(float[,] field, float x, float y)
    {
        int x0 = Math.Clamp((int)MathF.Floor(x), 0, 256);
        int y0 = Math.Clamp((int)MathF.Floor(y), 0, 256);
        int x1 = Math.Min(x0 + 1, 256);
        int y1 = Math.Min(y0 + 1, 256);
        float fx = Math.Clamp(x - x0, 0f, 1f);
        float fy = Math.Clamp(y - y0, 0f, 1f);
        float top = field[y0, x0] + ((field[y0, x1] - field[y0, x0]) * fx);
        float bot = field[y1, x0] + ((field[y1, x1] - field[y1, x0]) * fx);
        return top + ((bot - top) * fy);
    }

    private static void EncodeNormalFromField(float[,] field, int sx, int sy, byte[] dest, int offset)
    {
        int xL = Math.Max(0, sx - 1);
        int xR = Math.Min(DenseSize - 1, sx + 1);
        int yU = Math.Max(0, sy - 1);
        int yD = Math.Min(DenseSize - 1, sy + 1);
        float dxSpan = Math.Max(1, xR - xL) * CellSpacing;
        float dySpan = Math.Max(1, yD - yU) * CellSpacing;
        float dzDx = (field[sy, xR] - field[sy, xL]) / dxSpan;
        float dzDy = (field[yD, sx] - field[yU, sx]) / dySpan;
        Vector3 n = Vector3.Normalize(new Vector3(dzDy, dzDx, 1f));
        dest[offset + 0] = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(n.X * 127f), -127, 127));
        dest[offset + 1] = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(n.Y * 127f), -127, 127));
        dest[offset + 2] = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(n.Z * 127f), -127, 127));
    }
}
