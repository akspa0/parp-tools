using System.Globalization;
using System.Numerics;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Recovery;

namespace WowViewer.Tool.MinimapLab;

/// <summary>Recovered constraints for one ghost tile, plus the PM4 rows needed to place them.</summary>
internal sealed record GhostTileConstraints(
    int TileX,
    int TileY,
    IReadOnlyList<Pm4RecoveredConstraint> Constraints,
    IReadOnlyDictionary<int, IReadOnlyList<Pm4GhostPortalVertex>> PortalVerticesByLink,
    IReadOnlyList<(float U, float V, float Z)> MprlContacts);

/// <summary>Parsed ghost-inference manifest: ghost constraints and the set of real (ADT-backed) tiles.</summary>
internal sealed record GhostInferenceData(
    Dictionary<(int X, int Y), GhostTileConstraints> GhostTiles,
    HashSet<(int X, int Y)> RealTileCoords);

/// <summary>Per-tile counts of applied ghost constraints and the concrete edits they produced.</summary>
internal sealed class GhostTileAppliedCounts
{
    public int BorderSurfaceZ { get; set; }
    public int CrossTilePortal { get; set; }
    public int MprlAnchor { get; set; }
    public int LiquidWaterTable { get; set; }
    public int SharedModelGeometry { get; set; }
    public int BorderVerticesPinned { get; set; }
    public int MprlAnchorsApplied { get; set; }
    public int LiquidChunksSet { get; set; }
    public int SharedModelsAdded { get; set; }

    public void AddFrom(GhostTileAppliedCounts other)
    {
        BorderSurfaceZ += other.BorderSurfaceZ;
        CrossTilePortal += other.CrossTilePortal;
        MprlAnchor += other.MprlAnchor;
        LiquidWaterTable += other.LiquidWaterTable;
        SharedModelGeometry += other.SharedModelGeometry;
        BorderVerticesPinned += other.BorderVerticesPinned;
        MprlAnchorsApplied += other.MprlAnchorsApplied;
        LiquidChunksSet += other.LiquidChunksSet;
        SharedModelsAdded += other.SharedModelsAdded;
    }

    public Dictionary<string, int> ToReport() => new(StringComparer.Ordinal)
    {
        ["border_surface_z"] = BorderSurfaceZ,
        ["cross_tile_portal"] = CrossTilePortal,
        ["mprl_anchor"] = MprlAnchor,
        ["liquid_water_table"] = LiquidWaterTable,
        ["shared_model_geometry"] = SharedModelGeometry,
        ["border_vertices_pinned"] = BorderVerticesPinned,
        ["mprl_anchors_applied"] = MprlAnchorsApplied,
        ["liquid_chunks_set"] = LiquidChunksSet,
        ["shared_models_added"] = SharedModelsAdded,
    };
}

/// <summary>
/// Reads a <c>pm4-ghost-inference-v1</c> manifest. Only ghost-tile constraint slices are
/// materialized; the large per-tile inventories of real tiles are skipped.
/// </summary>
internal static class DevelopmentGhostConstraintLoader
{
    public static GhostInferenceData Load(string path, HashSet<(int X, int Y)>? tileFilter)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"Ghost-inference manifest not found: '{path}'.", path);

        using JsonDocument doc = JsonDocument.Parse(File.OpenRead(path), new JsonDocumentOptions { MaxDepth = 64 });
        JsonElement root = doc.RootElement;
        if (!root.TryGetProperty("Tiles", out JsonElement tiles) || tiles.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException("Ghost-inference manifest has no 'Tiles' array.");

        Dictionary<(int X, int Y), GhostTileConstraints> ghosts = [];
        HashSet<(int X, int Y)> realTiles = [];

        foreach (JsonElement tileEl in tiles.EnumerateArray())
        {
            int tx = tileEl.GetProperty("TileX").GetInt32();
            int ty = tileEl.GetProperty("TileY").GetInt32();
            bool isGhost = tileEl.GetProperty("IsGhost").GetBoolean();
            if (!isGhost)
            {
                realTiles.Add((tx, ty));
                continue;
            }
            if (tileFilter is not null && !tileFilter.Contains((tx, ty)))
                continue;

            List<Pm4RecoveredConstraint> constraints = [];
            if (tileEl.TryGetProperty("RecoveredConstraints", out JsonElement rcEl) && rcEl.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement cEl in rcEl.EnumerateArray())
                {
                    Pm4RecoveredConstraint? c = cEl.Deserialize<Pm4RecoveredConstraint>();
                    if (c is not null)
                        constraints.Add(c);
                }
            }

            Dictionary<int, IReadOnlyList<Pm4GhostPortalVertex>> portals = [];
            if (tileEl.TryGetProperty("MslkCrossTile", out JsonElement linksEl) && linksEl.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement linkEl in linksEl.EnumerateArray())
                {
                    if (!linkEl.TryGetProperty("Status", out JsonElement statusEl)
                        || !string.Equals(statusEl.GetString(), "resolved", StringComparison.OrdinalIgnoreCase))
                        continue;
                    Pm4GhostMslkCrossTileRow? row = linkEl.Deserialize<Pm4GhostMslkCrossTileRow>();
                    if (row is { PortalVertices.Count: > 0 })
                        portals[row.LinkIndex] = row.PortalVertices;
                }
            }

            List<(float U, float V, float Z)> contacts = [];
            if (constraints.Any(static c => c.Kind == ConstraintKinds.MprlAnchor)
                && tileEl.TryGetProperty("Mprl", out JsonElement mprlEl)
                && mprlEl.TryGetProperty("Contacts", out JsonElement contactsEl)
                && contactsEl.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement contactEl in contactsEl.EnumerateArray())
                {
                    Pm4GhostMprlRow? row = contactEl.Deserialize<Pm4GhostMprlRow>();
                    if (row is not null)
                        contacts.Add((row.S0, row.S1, row.Z));
                }
            }

            ghosts[(tx, ty)] = new GhostTileConstraints(tx, ty, constraints, portals, contacts);
        }

        return new GhostInferenceData(ghosts, realTiles);
    }
}

/// <summary>
/// Applies recovered ghost constraints to a generated (non-authentic) tile ADT. Border and portal
/// constraints are hard Z anchors on the 129x129 outer MCVT border lattice; MPRL contacts are
/// confidence-weighted interior blends with a bounded delta; liquid leaves set MH2O where no
/// stronger WL* guide exists; shared models copy the real tile's placement with a fresh unique id.
/// </summary>
internal static class DevelopmentGhostConstraintApplier
{
    private const float TileWidth = 1600f / 3f;
    private const int DenseSize = 257;
    private const int LiquidFlag = 0x04;
    private const int MprlRadiusCells = 6;
    private const float MaxMprlDeltaYards = 5f;
    private const float PortalMatchToleranceYards = 1.0f;

    public static (LkAdtData Adt, GhostTileAppliedCounts Counts) Apply(
        LkAdtData adt,
        GhostTileConstraints tile,
        GhostInferenceData inference,
        Dictionary<(int X, int Y), string> writtenAdtsByCoord,
        Dictionary<(int X, int Y), GuidedTerrainFusionService.WlGuideData> wlGuides,
        Dictionary<(int X, int Y), List<(Vector3 Min, Vector3 Max)>> protectedWmoBounds,
        Dictionary<(int X, int Y), TileObjectPlacements> allPlacementsForIds)
    {
        int tx = adt.TileX, ty = adt.TileY;
        GhostTileAppliedCounts counts = new();
        float[,] field = GuidedTerrainFusionService.AssembleDenseAdtHeight257(adt);
        bool terrainChanged = false;

        // ── 1 & 2: border_surface_z + cross_tile_portal -> hard outer border lattice anchors ──
        Dictionary<(int Side, int Along), (float Z, float Weight)> borderAnchors = [];
        foreach (Pm4RecoveredConstraint c in tile.Constraints)
        {
            if (c.Kind == ConstraintKinds.BorderSurfaceZ && c.Z is float borderZ)
            {
                if (!TryParseBorderDetail(c.Detail, out string side, out float along))
                    continue;
                if (!IsRealNeighbour(side, tx, ty, inference, writtenAdtsByCoord))
                    continue;
                if (!TryBorderLatticeIndex(side, along, tx, ty, out int alongIdx))
                    continue;

                OfferBorderAnchor(borderAnchors, side, alongIdx, borderZ, ConfidenceWeight(c.Confidence));
                counts.BorderSurfaceZ++;
            }
            else if (c.Kind == ConstraintKinds.CrossTilePortal && c.Z is float portalZ)
            {
                if (string.IsNullOrWhiteSpace(c.TargetTile)
                    || !TryParseCoord(c.TargetTile, out int ntx, out int nty))
                    continue;
                if (!inference.RealTileCoords.Contains((ntx, nty))
                    || !writtenAdtsByCoord.ContainsKey((ntx, nty)))
                    continue;
                string? side = SideTowards(tx, ty, ntx, nty);
                if (side is null)
                    continue;

                float targetZ = c.ReferenceZ ?? portalZ;
                float weight = ConfidenceWeight(c.Confidence);
                if (c.LinkIndex is int link && tile.PortalVerticesByLink.TryGetValue(link, out var verts))
                {
                    foreach (Pm4GhostPortalVertex v in verts)
                    {
                        if (!TryRawToDense(v.X, v.Y, tx, ty, out int dx, out int dy))
                            continue;
                        int alongIdx = side is "u_low" or "u_high" ? SnapEven(dy) : SnapEven(dx);
                        OfferBorderAnchor(borderAnchors, side, alongIdx, targetZ, weight);
                    }
                }
                else
                {
                    // Without portal vertices, pin only border lattice points already near the portal Z.
                    for (int i = 0; i < DenseSize; i += 2)
                    {
                        int dx = side switch { "u_low" => 0, "u_high" => 256, _ => i };
                        int dy = side switch { "v_low" => 0, "v_high" => 256, _ => i };
                        if (MathF.Abs(field[dy, dx] - portalZ) <= PortalMatchToleranceYards)
                            OfferBorderAnchor(borderAnchors, side, i, targetZ, weight);
                    }
                }
                counts.CrossTilePortal++;
            }
        }

        foreach (((int side, int alongIdx), (float z, _)) in borderAnchors)
        {
            int dx = side switch { 0 => 0, 1 => 256, _ => alongIdx };
            int dy = side switch { 2 => 0, 3 => 256, _ => alongIdx };
            field[dy, dx] = z;
            counts.BorderVerticesPinned++;
            terrainChanged = true;
        }
        if (borderAnchors.Count > 0)
            FillOddBorderSamples(field);

        // ── 3: mprl_anchor -> confidence-weighted interior blends, never spikes ──
        foreach (Pm4RecoveredConstraint c in tile.Constraints)
        {
            if (c.Kind != ConstraintKinds.MprlAnchor || c.Z is not float contactZ)
                continue;

            float weight = ConfidenceWeight(c.Confidence);
            bool matched = false;
            foreach ((float u, float v, float z) in tile.MprlContacts)
            {
                if (MathF.Abs(z - contactZ) > 0.02f)
                    continue;
                if (!ContactMatchesDetail(u, v, c.Detail))
                    continue;
                if (!TryRawToDense(u, v, tx, ty, out int cx, out int cy))
                    continue;

                ApplyMprlAnchor(field, cx, cy, contactZ, weight);
                counts.MprlAnchorsApplied++;
                terrainChanged = true;
                matched = true;
            }

            if (matched)
                counts.MprlAnchor++;
        }

        if (terrainChanged)
            adt = WriteDense257ToAdt(adt, field);

        // ── 4: liquid_water_table -> MH2O where no stronger WL* source exists ──
        bool hasWl = wlGuides.TryGetValue((tx, ty), out GuidedTerrainFusionService.WlGuideData? wl)
                     && wl.CoveredCount > 0;
        foreach (Pm4RecoveredConstraint c in tile.Constraints)
        {
            if (c.Kind != ConstraintKinds.LiquidWaterTable || c.Z is not float waterZ)
                continue;
            if (!TryParseCellBounds(c.Detail, out int minX, out int minY, out int maxX, out int maxY))
                continue;

            int cx0 = Math.Clamp(minX / 32, 0, 15);
            int cx1 = Math.Clamp(maxX / 32, 0, 15);
            int cy0 = Math.Clamp(minY / 32, 0, 15);
            int cy1 = Math.Clamp(maxY / 32, 0, 15);
            bool anyChunk = false;
            for (int cy = cy0; cy <= cy1; cy++)
            {
                for (int cx = cx0; cx <= cx1; cx++)
                {
                    if (hasWl && wl!.Covered129[(cy * 8) + 4, (cx * 8) + 4])
                        continue;

                    adt = SetChunkLiquid(adt, cy, cx, waterZ);
                    counts.LiquidChunksSet++;
                    anyChunk = true;
                }
            }
            if (anyChunk)
                counts.LiquidWaterTable++;
        }

        // ── 5: shared_model_geometry -> copy real placement with a fresh unique id ──
        List<LkMddfEntry> addedMddf = [];
        List<LkModfEntry> addedModf = [];
        List<string> addedModelNames = [];
        List<string> addedWmoNames = [];
        Dictionary<(int X, int Y), LkAdtData> realAdtCache = [];
        int nextUniqueId = MaxUniqueId(allPlacementsForIds) + 1;
        protectedWmoBounds.TryGetValue((tx, ty), out List<(Vector3 Min, Vector3 Max)>? tileProtected);

        foreach (Pm4RecoveredConstraint c in tile.Constraints)
        {
            if (c.Kind != ConstraintKinds.SharedModelGeometry || string.IsNullOrWhiteSpace(c.ModelPath))
                continue;
            if (string.IsNullOrWhiteSpace(c.TargetTile)
                || !TryParseCoord(c.TargetTile, out int rtx, out int rty))
                continue;
            if (!inference.RealTileCoords.Contains((rtx, rty))
                || !writtenAdtsByCoord.TryGetValue((rtx, rty), out string? realPath))
                continue;

            if (!realAdtCache.TryGetValue((rtx, rty), out LkAdtData? realAdt))
            {
                realAdt = LkAdtReader.Read(File.ReadAllBytes(realPath), null, null, rtx, rty);
                realAdtCache[(rtx, rty)] = realAdt;
            }

            bool isWmo = c.Detail.Contains("asset_kind=WMO", StringComparison.OrdinalIgnoreCase)
                         || c.ModelPath.EndsWith(".wmo", StringComparison.OrdinalIgnoreCase);
            float targetZ = c.Z ?? c.ReferenceZ ?? 0f;
            bool added = isWmo
                ? TryCopyWmoPlacement(realAdt, c, targetZ, nextUniqueId, tileProtected, addedWmoNames, addedModf)
                : TryCopyM2Placement(realAdt, c, targetZ, nextUniqueId, addedModelNames, addedMddf);
            if (!added)
                continue;

            nextUniqueId++;
            counts.SharedModelGeometry++;
            counts.SharedModelsAdded++;
        }

        if (addedMddf.Count > 0 || addedModf.Count > 0)
        {
            allPlacementsForIds.TryGetValue((tx, ty), out TileObjectPlacements? existing);
            TileObjectPlacements merged = new(
                [.. (existing?.ModelNames ?? []), .. addedModelNames],
                [.. (existing?.WorldModelNames ?? []), .. addedWmoNames],
                [.. (existing?.ModelPlacements ?? []), .. addedMddf],
                [.. (existing?.WorldModelPlacements ?? []), .. addedModf],
                "GhostInference_SharedModelGeometry");
            allPlacementsForIds[(tx, ty)] = merged;
            adt = MapObjectTransferService.AttachPlacementsToAdt(adt, merged);
        }

        return (adt, counts);
    }

    // ================================================================ border anchors

    private static void OfferBorderAnchor(
        Dictionary<(int Side, int Along), (float Z, float Weight)> anchors,
        string side,
        int alongIdx,
        float z,
        float weight)
    {
        if (!float.IsFinite(z))
            return;
        var key = (SideIndex(side), alongIdx);
        if (!anchors.TryGetValue(key, out var prev) || weight >= prev.Weight)
            anchors[key] = (z, weight);
    }

    private static bool IsRealNeighbour(
        string side,
        int tx,
        int ty,
        GhostInferenceData inference,
        Dictionary<(int X, int Y), string> writtenAdtsByCoord)
    {
        (int dx, int dy) = side switch
        {
            "u_low" => (0, -1),
            "u_high" => (0, 1),
            "v_low" => (-1, 0),
            _ => (1, 0),
        };
        var coord = (tx + dx, ty + dy);
        return inference.RealTileCoords.Contains(coord) && writtenAdtsByCoord.ContainsKey(coord);
    }

    private static string? SideTowards(int tx, int ty, int ntx, int nty)
    {
        if (ntx == tx && nty == ty - 1) return "u_low";
        if (ntx == tx && nty == ty + 1) return "u_high";
        if (ntx == tx - 1 && nty == ty) return "v_low";
        if (ntx == tx + 1 && nty == ty) return "v_high";
        return null;
    }

    private static int SideIndex(string side) => side switch
    {
        "u_low" => 0,
        "u_high" => 1,
        "v_low" => 2,
        "v_high" => 3,
        _ => -1,
    };

    private static bool TryParseBorderDetail(string detail, out string side, out float along)
    {
        side = "";
        along = float.NaN;
        if (!TryParseDetailValue(detail, "side=", out string? sideVal)
            || !TryParseDetailValue(detail, "along=", out string? alongVal))
            return false;
        if (SideIndex(sideVal!) < 0)
            return false;
        if (!float.TryParse(alongVal, NumberStyles.Float, CultureInfo.InvariantCulture, out along)
            || !float.IsFinite(along))
            return false;
        side = sideVal!;
        return true;
    }

    private static bool TryBorderLatticeIndex(string side, float along, int tx, int ty, out int index)
    {
        // For u_* sides the border is a constant raw u and 'along' is raw v (banded by tileX);
        // for v_* sides the border is a constant raw v and 'along' is raw u (banded by tileY).
        float origin = side[0] == 'u' ? tx * TileWidth : ty * TileWidth;
        float t = ((along - origin) / TileWidth) * 256f;
        index = SnapEven((int)MathF.Round(t));
        return float.IsFinite(t);
    }

    private static bool TryRawToDense(float u, float v, int tx, int ty, out int dx, out int dy)
    {
        if (!float.IsFinite(u) || !float.IsFinite(v))
        {
            dx = dy = 0;
            return false;
        }
        float uLo = ty * TileWidth;
        float vLo = tx * TileWidth;
        dx = Math.Clamp((int)MathF.Round(((u - uLo) / TileWidth) * 256f), 0, 256);
        dy = Math.Clamp((int)MathF.Round(((v - vLo) / TileWidth) * 256f), 0, 256);
        return true;
    }

    private static int SnapEven(int value) => Math.Clamp(value, 0, 256) & ~1;

    private static void FillOddBorderSamples(float[,] field)
    {
        for (int i = 1; i < 256; i += 2)
        {
            field[0, i] = 0.5f * (field[0, i - 1] + field[0, i + 1]);
            field[256, i] = 0.5f * (field[256, i - 1] + field[256, i + 1]);
            field[i, 0] = 0.5f * (field[i - 1, 0] + field[i + 1, 0]);
            field[i, 256] = 0.5f * (field[i - 1, 256] + field[i + 1, 256]);
        }
    }

    // ================================================================ MPRL anchors

    private static bool ContactMatchesDetail(float u, float v, string detail)
    {
        if (!TryParseDetailValue(detail, "side=", out string? side)
            || !TryParseDetailValue(detail, "border_distance=", out string? distText)
            || !float.TryParse(distText, NumberStyles.Float, CultureInfo.InvariantCulture, out float expectedDist))
            return false;

        // Only the side and distance are needed; fold raw coordinates into the [0, TileWidth) band
        // so the comparison is translation invariant across tile indices.
        float uBand = u - MathF.Floor(u / TileWidth) * TileWidth;
        float vBand = v - MathF.Floor(v / TileWidth) * TileWidth;
        string nearest = "u_low";
        float distance = MathF.Abs(uBand);
        float candidate = MathF.Abs(uBand - TileWidth);
        if (candidate < distance) { nearest = "u_high"; distance = candidate; }
        candidate = MathF.Abs(vBand);
        if (candidate < distance) { nearest = "v_low"; distance = candidate; }
        candidate = MathF.Abs(vBand - TileWidth);
        if (candidate < distance) { nearest = "v_high"; distance = candidate; }

        return string.Equals(nearest, side, StringComparison.Ordinal)
               && MathF.Abs(distance - expectedDist) <= 0.05f;
    }

    private static void ApplyMprlAnchor(float[,] field, int cx, int cy, float targetZ, float confidenceWeight)
    {
        for (int y = Math.Max(0, cy - MprlRadiusCells); y <= Math.Min(256, cy + MprlRadiusCells); y++)
        {
            for (int x = Math.Max(0, cx - MprlRadiusCells); x <= Math.Min(256, cx + MprlRadiusCells); x++)
            {
                float dist = MathF.Sqrt(((x - cx) * (x - cx)) + ((y - cy) * (y - cy)));
                if (dist > MprlRadiusCells)
                    continue;
                float falloff = 1f - (dist / MprlRadiusCells);
                float weight = confidenceWeight * falloff * falloff;
                float delta = Math.Clamp((targetZ - field[y, x]) * weight, -MaxMprlDeltaYards, MaxMprlDeltaYards);
                field[y, x] += delta;
            }
        }
    }

    private static float ConfidenceWeight(string confidence) => confidence switch
    {
        "high" => 1.0f,
        "medium" => 0.75f,
        _ => 0.5f,
    };

    // ================================================================ terrain write-back

    private static LkAdtData WriteDense257ToAdt(LkAdtData adt, float[,] field)
    {
        const float cellSpacing = TileWidth / 256f;
        LkMcnkData[] chunks = new LkMcnkData[adt.Chunks.Count];
        for (int i = 0; i < adt.Chunks.Count; i++)
        {
            LkMcnkData chunk = adt.Chunks[i];
            if ((uint)chunk.IndexX >= 16 || (uint)chunk.IndexY >= 16 || chunk.Heights.Length == 0)
            {
                chunks[i] = chunk;
                continue;
            }

            float[] absHeights = new float[chunk.Heights.Length];
            byte[] normals = new byte[448];
            for (int s = 0; s < absHeights.Length; s++)
            {
                TerrainVertexLattice.ResolveDenseCoordinates(chunk.IndexX, chunk.IndexY, s, out int sx, out int sy);
                absHeights[s] = field[sy, sx];
                EncodeNormal(field, sx, sy, cellSpacing, normals, s * 3);
            }

            float baseHeight = absHeights[0];
            float[] relHeights = new float[absHeights.Length];
            for (int s = 0; s < absHeights.Length; s++)
                relHeights[s] = absHeights[s] - baseHeight;

            chunks[i] = new LkMcnkData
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
                LiquidData = chunk.LiquidData,
                MccvColors = chunk.MccvColors,
                MclvLighting = chunk.MclvLighting,
                McseData = chunk.McseData,
                PosX = chunk.PosX,
                PosY = chunk.PosY,
                PosZ = baseHeight,
            };
        }

        return new LkAdtData
        {
            MapName = adt.MapName,
            TileX = adt.TileX,
            TileY = adt.TileY,
            TextureNames = adt.TextureNames,
            ModelNames = adt.ModelNames,
            WorldModelNames = adt.WorldModelNames,
            ModelPlacements = adt.ModelPlacements,
            WorldModelPlacements = adt.WorldModelPlacements,
            Chunks = chunks,
            MhdrFlags = adt.MhdrFlags,
            MfboFlightBounds = adt.MfboFlightBounds,
        };
    }

    private static void EncodeNormal(float[,] field, int sx, int sy, float cellSpacing, byte[] dest, int offset)
    {
        int xL = Math.Max(0, sx - 1), xR = Math.Min(256, sx + 1);
        int yU = Math.Max(0, sy - 1), yD = Math.Min(256, sy + 1);
        float dxSpan = Math.Max(1, xR - xL) * cellSpacing;
        float dySpan = Math.Max(1, yD - yU) * cellSpacing;
        float dzDx = (field[sy, xR] - field[sy, xL]) / dxSpan;
        float dzDy = (field[yD, sx] - field[yU, sx]) / dySpan;
        Vector3 n = Vector3.Normalize(new Vector3(dzDy, dzDx, 1f));
        dest[offset + 0] = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(n.X * 127f), -127, 127));
        dest[offset + 1] = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(n.Y * 127f), -127, 127));
        dest[offset + 2] = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(n.Z * 127f), -127, 127));
    }

    // ================================================================ liquid

    private static LkAdtData SetChunkLiquid(LkAdtData adt, int cy, int cx, float waterZ)
    {
        int index = (cy * 16) + cx;
        if (index < 0 || index >= adt.Chunks.Count)
            return adt;
        LkMcnkData chunk = adt.Chunks[index];
        float[] heights = new float[81];
        Array.Fill(heights, waterZ);
        AdtLiquidLayer layer = new(
            liquidTypeId: 1,
            basicType: AdtLiquidBasicType.Water,
            vertexFormat: AdtLiquidVertexFormat.HeightDepth,
            minHeight: waterZ,
            maxHeight: waterZ,
            xOffset: 0,
            yOffset: 0,
            width: 8,
            height: 8,
            existsBitmap: null,
            heights: heights,
            depths: new byte[81],
            uvs: null);
        AdtLiquidChunk liquid = new(index, null, null, [layer]);

        LkMcnkData updated = new()
        {
            IndexX = chunk.IndexX,
            IndexY = chunk.IndexY,
            Flags = chunk.Flags | LiquidFlag,
            AreaId = chunk.AreaId,
            NLayers = chunk.NLayers,
            HoleMask = chunk.HoleMask,
            BaseHeight = chunk.BaseHeight,
            Heights = chunk.Heights,
            Normals = chunk.Normals,
            ShadowMap = chunk.ShadowMap,
            AlphaMapData = chunk.AlphaMapData,
            AlphaMapSize = chunk.AlphaMapSize,
            Layers = chunk.Layers,
            DoodadRefs = chunk.DoodadRefs,
            WorldModelRefs = chunk.WorldModelRefs,
            LiquidData = liquid,
            MccvColors = chunk.MccvColors,
            MclvLighting = chunk.MclvLighting,
            McseData = chunk.McseData,
            PosX = chunk.PosX,
            PosY = chunk.PosY,
            PosZ = chunk.PosZ,
        };
        LkMcnkData[] chunks = [.. adt.Chunks];
        chunks[index] = updated;
        return new LkAdtData
        {
            MapName = adt.MapName,
            TileX = adt.TileX,
            TileY = adt.TileY,
            TextureNames = adt.TextureNames,
            ModelNames = adt.ModelNames,
            WorldModelNames = adt.WorldModelNames,
            ModelPlacements = adt.ModelPlacements,
            WorldModelPlacements = adt.WorldModelPlacements,
            Chunks = chunks,
            MhdrFlags = adt.MhdrFlags,
            MfboFlightBounds = adt.MfboFlightBounds,
        };
    }

    // ================================================================ shared models

    private static bool TryCopyWmoPlacement(
        LkAdtData realAdt,
        Pm4RecoveredConstraint c,
        float targetZ,
        int freshUniqueId,
        List<(Vector3 Min, Vector3 Max)>? protectedBounds,
        List<string> addedNames,
        List<LkModfEntry> added)
    {
        for (int i = 0; i < realAdt.WorldModelPlacements.Count; i++)
        {
            LkModfEntry w = realAdt.WorldModelPlacements[i];
            if ((uint)w.NameId >= (uint)realAdt.WorldModelNames.Count)
                continue;
            if (!SameModelPath(realAdt.WorldModelNames[w.NameId], c.ModelPath!))
                continue;
            if (c.UniqueId is uint uid && w.UniqueId != (int)uid)
                continue;

            float deltaZ = targetZ - w.Position.Z;
            Vector3 pos = new(w.Position.X, w.Position.Y, targetZ);
            bool hasBounds = w.BoundsMin != Vector3.Zero || w.BoundsMax != Vector3.Zero;
            Vector3 bMin = hasBounds ? w.BoundsMin + new Vector3(0f, 0f, deltaZ) : Vector3.Zero;
            Vector3 bMax = hasBounds ? w.BoundsMax + new Vector3(0f, 0f, deltaZ) : Vector3.Zero;
            if (MapObjectTransferService.ConflictsWithProtectedWmo(pos, bMin, bMax, protectedBounds))
                return false;

            int nameIdx = addedNames.Count;
            addedNames.Add(realAdt.WorldModelNames[w.NameId]);
            added.Add(w with { NameId = nameIdx, UniqueId = freshUniqueId, Position = pos, BoundsMin = bMin, BoundsMax = bMax });
            return true;
        }
        return false;
    }

    private static bool TryCopyM2Placement(
        LkAdtData realAdt,
        Pm4RecoveredConstraint c,
        float targetZ,
        int freshUniqueId,
        List<string> addedNames,
        List<LkMddfEntry> added)
    {
        for (int i = 0; i < realAdt.ModelPlacements.Count; i++)
        {
            LkMddfEntry m = realAdt.ModelPlacements[i];
            if ((uint)m.NameId >= (uint)realAdt.ModelNames.Count)
                continue;
            if (!SameModelPath(realAdt.ModelNames[m.NameId], c.ModelPath!))
                continue;
            if (c.UniqueId is uint uid && m.UniqueId != (int)uid)
                continue;

            Vector3 pos = new(m.Position.X, m.Position.Y, targetZ);
            int nameIdx = addedNames.Count;
            addedNames.Add(realAdt.ModelNames[m.NameId]);
            added.Add(m with { NameId = nameIdx, UniqueId = freshUniqueId, Position = pos });
            return true;
        }
        return false;
    }

    private static bool SameModelPath(string a, string b) =>
        string.Equals(a.Replace('/', '\\').Trim(), b.Replace('/', '\\').Trim(), StringComparison.OrdinalIgnoreCase);

    private static int MaxUniqueId(Dictionary<(int X, int Y), TileObjectPlacements> placementsByTile)
    {
        int max = 0;
        foreach (TileObjectPlacements p in placementsByTile.Values)
        {
            foreach (LkMddfEntry m in p.ModelPlacements)
                max = Math.Max(max, m.UniqueId);
            foreach (LkModfEntry w in p.WorldModelPlacements)
                max = Math.Max(max, w.UniqueId);
        }
        return max;
    }

    // ================================================================ detail parsing

    private static bool TryParseCoord(string text, out int x, out int y)
    {
        x = y = -1;
        string[] parts = text.Split('_');
        return parts.Length == 2
               && int.TryParse(parts[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out x)
               && int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out y);
    }

    private static bool TryParseDetailValue(string detail, string key, out string? value)
    {
        value = null;
        int at = detail.IndexOf(key, StringComparison.Ordinal);
        if (at < 0)
            return false;
        int start = at + key.Length;
        int end = detail.IndexOf(';', start);
        value = end < 0 ? detail[start..] : detail[start..end];
        return value.Length > 0;
    }

    private static bool TryParseCellBounds(string detail, out int minX, out int minY, out int maxX, out int maxY)
    {
        minX = minY = maxX = maxY = -1;
        if (!TryParseDetailValue(detail, "cell_bounds=(", out string? bounds))
            return false;
        string cleaned = bounds!.TrimEnd(')').Replace(")-(", "-", StringComparison.Ordinal);
        string[] halves = cleaned.Split('-');
        if (halves.Length != 2)
            return false;
        string[] lo = halves[0].Split(',');
        string[] hi = halves[1].Split(',');
        return lo.Length == 2 && hi.Length == 2
               && int.TryParse(lo[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out minX)
               && int.TryParse(lo[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out minY)
               && int.TryParse(hi[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out maxX)
               && int.TryParse(hi[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out maxY);
    }
}
