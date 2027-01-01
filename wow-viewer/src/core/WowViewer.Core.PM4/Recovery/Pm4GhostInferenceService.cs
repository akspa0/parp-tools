using System.Numerics;
using System.Text.Json;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Recovery;

/// <summary>
/// Read-only PM4 ghost-tile inference. A tile that has a PM4 file but no companion root
/// <c>.adt</c> is a <em>ghost</em>: geometry was shipped for it, the terrain tile was not. This
/// service inventories every loose PM4 tile and extracts the cross-tile and object-reuse
/// constraints a ghost still carries, as a deterministic manifest.
/// </summary>
/// <remarks>
/// <para>PM4 stores no terrain heights (Titi's <c>PM4.md</c>): <c>MPRR</c> is a classification
/// quadtree, <c>MPRL</c> is ground contacts, <c>MSUR</c>/<c>MSVT</c>/<c>MSVI</c> are floor surfaces,
/// <c>MSLK</c>/<c>MSPI</c>/<c>MSPV</c> are links and portals, <c>MSCN</c> is connection points and
/// <c>MSHD</c> is the drawn box. Nothing here re-derives terrain; it reports the anchors a ghost
/// surface, portal, contact, model or liquid leaf still pins down, beside the matching value from
/// a <em>real</em> neighbour.</para>
///
/// <para><b>Axis mapping.</b> Everything is evaluated in PM4-local (raw stored) coordinates, the
/// space <see cref="Pm4TitiPlacementMath.ComputeSingleTriangleFrame"/> and
/// <see cref="Pm4TitiPlacementMath.MprrCellFromPlacementPoint"/> work in. Raw component
/// <c>u</c> (<c>MSVT.X</c>, <c>MSPV.X</c>, <c>MSCN.X</c>, <c>MPRL.Z</c>) is the placement-X analogue
/// and its tile band is indexed by the filename's <em>second</em> number; raw component <c>v</c>
/// (<c>MSVT.Y</c>, <c>MSCN.Y</c>, <c>MPRL.X</c>) is the placement-Y analogue and its band is indexed
/// by the filename's <em>first</em> number. That is the pairing
/// <see cref="Pm4CoordinateService.Pm4LocalToAdtPlacement(Vector3)"/>,
/// <see cref="Pm4CoordinateService.IsWithinPlacementTileBounds(Vector3, int, int, float)"/> and
/// <see cref="Pm4TitiPlacementMath.MprrCellFromPlacementPoint(Vector3, int, int)"/> already use.
/// Border lines therefore sit at <c>index * 1600/3</c> exactly, as
/// <see cref="Pm4TitiPlacementMath.ComputeTileBorderPlanes"/> computes them, and Z is compared
/// unswept between neighbours.</para>
///
/// <para><b>Read-only.</b> The service never writes; the CLI writes only the <c>--out</c> manifest.
/// It reads loose PM4 files and optional <c>.provenance.json</c> sidecars, never a client MPQ, and
/// it invents nothing: every constraint carries the row indices it came from and a confidence, and
/// a link whose target cannot be resolved is reported as unresolved rather than guessed.</para>
/// </remarks>
public static class Pm4GhostInferenceService
{
    /// <summary>Schema version of the emitted manifest; bump on any breaking shape change.</summary>
    public const string SchemaVersion = "pm4-ghost-inference-v1";

    /// <summary>A surface, portal point or contact "reaches the border" within this many yards.</summary>
    public const float BorderToleranceYards = 1f;

    /// <summary>A corner within this distance of the border line counts as collinear with it.</summary>
    public const float CollinearToleranceYards = 0.1f;

    /// <summary>Below this <c>|n.z|</c> a surface plane cannot yield a Z anchor (it is a wall).</summary>
    public const float MinPlaneNormalZ = 0.05f;

    /// <summary>Titi's 53-degree walkable threshold as <c>normal.z</c> in float32.</summary>
    public const float SteepNormalZ = 0.601815f;

    /// <summary>Maximum <c>|delta|</c> in yards for a cross-tile Z anchor to count as agreeing.</summary>
    public const float AgreeingDeltaYards = 0.5f;

    /// <summary>Maximum <c>|delta|</c> in yards for two liquid heights to count as one table.</summary>
    public const float AgreeingLiquidDeltaYards = 0.25f;

    /// <summary>Builds the ghost-tile inference manifest for a loose PM4 directory.</summary>
    /// <param name="pm4Directory">Directory of loose <c>*.pm4</c> files (never an MPQ).</param>
    /// <param name="provenanceDirectory">
    /// Optional directory holding <c><tile>.pm4.provenance.json</c> sidecars. Model identity
    /// (WMO/M2 path and unique id) exists only in provenance, so <c>provenance_models</c> and
    /// <c>shared_model_geometry</c> stay empty without it.
    /// </param>
    public static Pm4GhostInferenceManifest Infer(string pm4Directory, string? provenanceDirectory = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pm4Directory);

        string directory = Path.GetFullPath(pm4Directory);
        if (!Directory.Exists(directory))
            throw new DirectoryNotFoundException($"PM4 directory not found: '{directory}'.");

        if (!string.IsNullOrWhiteSpace(provenanceDirectory))
            provenanceDirectory = Path.GetFullPath(provenanceDirectory);

        var notes = new List<string>
        {
            "Read-only: no terrain is inferred and no height is invented. Each recovered constraint carries the rows it came from.",
            "is_ghost = no companion root .adt in the same directory (unpadded name first, then zero-padded).",
            "Coordinates are PM4-local raw values: raw u (MSVT.X/MSPV.X/MSCN.X/MPRL.Z) is banded by the filename's second number, raw v (MSVT.Y/MSCN.Y/MPRL.X) by its first number.",
            "Tile id is 0xFFFF0000 | (tile_y << 8) | tile_x, the packing Pm4NavmeshMasterBuilder and Pm4ModelMatcherCommand use.",
            "MPRR leaf buckets are not exclusive: a liquid leaf can also be covered.",
        };

        var tiles = new List<TileState>();
        foreach (string path in Directory.EnumerateFiles(directory, "*.pm4", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => Path.GetFileName(p), StringComparer.Ordinal))
        {
            string fileName = Path.GetFileName(path);
            if (!Pm4CoordinateService.TryParseTileCoordinates(fileName, out int tileX, out int tileY))
            {
                notes.Add($"Skipped '{fileName}': the name carries no tile coordinates.");
                continue;
            }

            Pm4ResearchDocument document;
            try
            {
                document = Pm4ResearchReader.ReadFile(path);
            }
            catch (Exception exception) when (exception is IOException or InvalidDataException or UnauthorizedAccessException)
            {
                notes.Add($"Skipped '{fileName}': {exception.Message}");
                continue;
            }

            string? rootAdt = ResolveRootAdtPath(directory, tileX, tileY, fileName);
            tiles.Add(BuildTileState(
                fileName,
                tileX,
                tileY,
                rootAdt,
                document,
                LoadProvenance(provenanceDirectory, fileName, notes)));
        }

        var byTileId = new Dictionary<uint, TileState>();
        var byCoordinates = new Dictionary<(int X, int Y), TileState>();
        foreach (TileState state in tiles)
        {
            byTileId[state.TileId] = state;
            byCoordinates[(state.TileX, state.TileY)] = state;
        }

        if (provenanceDirectory is null)
            notes.Add("No --provenance-dir was supplied: provenance_models and shared_model_geometry are empty by construction.");

        RealModelIndex realModels = new(tiles);
        var manifestTiles = new List<Pm4GhostInferenceTile>(tiles.Count);
        int crossTileLinks = 0, resolvedLinks = 0, danglingLinks = 0;
        int borderSurfaceConstraints = 0, portalConstraints = 0, mprlAnchors = 0;
        int sharedModelHits = 0, liquidConstraints = 0;
        int mscnBorderPoints = 0, mspvBorderVertices = 0;

        foreach (TileState state in tiles)
        {
            IReadOnlyList<CrossTileRow> crossTile = ReadCrossTileLinks(state, byTileId);
            IReadOnlyList<Pm4GhostMscnBorderRow> mscnBorder = ReadMscnBorder(state);
            IReadOnlyList<Pm4GhostMspvBorderRow> mspvBorder = ReadMspvBorder(state);
            IReadOnlyList<Pm4GhostProvenanceModel> provenanceModels = ReadProvenanceModels(state, realModels);

            crossTileLinks += crossTile.Count;
            resolvedLinks += crossTile.Count(static r => r.Row.Status == "resolved");
            danglingLinks += crossTile.Count(static r => r.Row.Status != "resolved");
            mscnBorderPoints += mscnBorder.Count;
            mspvBorderVertices += mspvBorder.Count;

            IReadOnlyList<Pm4RecoveredConstraint> constraints = EmptyConstraints;
            if (state.IsGhost)
            {
                constraints = RecoverConstraints(state, byCoordinates, crossTile, provenanceModels);
                borderSurfaceConstraints += constraints.Count(static c => c.Kind == ConstraintKinds.BorderSurfaceZ);
                portalConstraints += constraints.Count(static c => c.Kind == ConstraintKinds.CrossTilePortal);
                mprlAnchors += constraints.Count(static c => c.Kind == ConstraintKinds.MprlAnchor);
                sharedModelHits += constraints.Count(static c => c.Kind == ConstraintKinds.SharedModelGeometry);
                liquidConstraints += constraints.Count(static c => c.Kind == ConstraintKinds.LiquidWaterTable);
            }

            manifestTiles.Add(new Pm4GhostInferenceTile(
                FileName: state.FileName,
                TileX: state.TileX,
                TileY: state.TileY,
                TileId: state.TileId,
                IsGhost: state.IsGhost,
                RootAdtPath: state.RootAdtPath is null ? null : Path.GetFileName(state.RootAdtPath),
                Mprr: state.Mprr,
                Mprl: new Pm4GhostMprlSection(state.MprlRows.Count, state.MprlRows),
                Msur: state.MsurRows,
                MslkCrossTile: crossTile.Select(static r => r.Row).ToArray(),
                MscnBorder: mscnBorder,
                MspvBorder: mspvBorder,
                ProvenanceModels: provenanceModels,
                RecoveredConstraints: constraints,
                Diagnostics: state.Document.Diagnostics));
        }

        var summary = new Pm4GhostInferenceSummary(
            TileCount: manifestTiles.Count,
            GhostTileCount: manifestTiles.Count(static t => t.IsGhost),
            RealTileCount: manifestTiles.Count(static t => !t.IsGhost),
            CrossTileLinkCount: crossTileLinks,
            CrossTileLinksResolved: resolvedLinks,
            CrossTileLinksDangling: danglingLinks,
            BorderSurfaceZConstraints: borderSurfaceConstraints,
            CrossTilePortalConstraints: portalConstraints,
            MprlAnchorConstraints: mprlAnchors,
            SharedModelGeometryConstraints: sharedModelHits,
            LiquidWaterTableConstraints: liquidConstraints,
            MscnBorderPoints: mscnBorderPoints,
            MspvBorderVertices: mspvBorderVertices);

        return new Pm4GhostInferenceManifest(
            SchemaVersion: SchemaVersion,
            Pm4Directory: directory,
            ProvenanceDirectory: provenanceDirectory,
            Parameters: new Pm4GhostInferenceParameters(
                BorderToleranceYards: BorderToleranceYards,
                CollinearToleranceYards: CollinearToleranceYards,
                MinPlaneNormalZ: MinPlaneNormalZ,
                SteepNormalZ: SteepNormalZ,
                AgreeingDeltaYards: AgreeingDeltaYards,
                AgreeingLiquidDeltaYards: AgreeingLiquidDeltaYards),
            Summary: summary,
            Tiles: manifestTiles,
            Notes: notes);
    }

    /// <summary>Packs a tile id the way the PM4 producers and consumers in this repo do.</summary>
    public static uint BuildTileId(int tileX, int tileY)
        => 0xFFFF_0000u | ((uint)(tileY & 0xFF) << 8) | (uint)(tileX & 0xFF);

    /// <summary>
    /// Resolves the companion root <c>.adt</c> for a PM4 tile: unpadded name first, then the
    /// zero-padded form. It never appends a suffix to the raw PM4 stem.
    /// </summary>
    /// <remarks>
    /// Core.PM4 does not reference Core.IO, so <c>AdtTileFamilyResolver</c> is not available here;
    /// this mirrors <c>Pm4AuditProbeCommon.ResolveRootAdtPath</c> exactly.
    /// </remarks>
    internal static string? ResolveRootAdtPath(string adtDirectory, int tileX, int tileY, string pm4FileName)
    {
        string stem = pm4FileName;
        int first = stem.IndexOf('_', StringComparison.Ordinal);
        if (first >= 0)
            stem = stem[..first];

        string unpadded = Path.Combine(adtDirectory, $"{stem}_{tileX}_{tileY}.adt");
        if (File.Exists(unpadded))
            return unpadded;

        string padded = Path.Combine(adtDirectory, $"{stem}_{tileX:D2}_{tileY:D2}.adt");
        return File.Exists(padded) ? padded : null;
    }

    private static readonly Pm4RecoveredConstraint[] EmptyConstraints = [];

    // ================================================================ tile state

    private sealed record TileState(
        string FileName,
        int TileX,
        int TileY,
        uint TileId,
        bool IsGhost,
        string? RootAdtPath,
        Pm4ResearchDocument Document,
        Pm4KnownChunkSet Chunks,
        Pm4GhostMprrSection Mprr,
        IReadOnlyList<float> LiquidHeights,
        IReadOnlyList<Pm4GhostMprlRow> MprlRows,
        IReadOnlyList<Pm4GhostMsurRow> MsurRows,
        IReadOnlyList<BorderSurface> BorderSurfaces,
        IReadOnlyList<Pm4SurfaceProvenance> Provenance);

    private static TileState BuildTileState(
        string fileName,
        int tileX,
        int tileY,
        string? rootAdt,
        Pm4ResearchDocument document,
        IReadOnlyList<Pm4SurfaceProvenance> provenance)
    {
        Pm4KnownChunkSet chunks = document.KnownChunks;
        IReadOnlyList<MprrBlock16> blocks = ParseMprrBlocks(document);
        (Pm4GhostMprrSection section, List<float> liquidHeights) = ReadMprr(blocks);

        return new TileState(
            FileName: fileName,
            TileX: tileX,
            TileY: tileY,
            TileId: BuildTileId(tileX, tileY),
            IsGhost: rootAdt is null,
            RootAdtPath: rootAdt,
            Document: document,
            Chunks: chunks,
            Mprr: section,
            LiquidHeights: liquidHeights,
            MprlRows: ReadMprl(chunks),
            MsurRows: ReadMsur(chunks),
            BorderSurfaces: ComputeBorderSurfaces(tileX, tileY, chunks),
            Provenance: provenance);
    }

    // ================================================================ inventory readers

    private static (Pm4GhostMprrSection Section, List<float> LiquidHeights) ReadMprr(IReadOnlyList<MprrBlock16> blocks)
    {
        int leaves = 0, internalNodes = 0, unclassified = 0;
        int walkable = 0, steep = 0, liquid = 0, covered = 0;
        int minX = int.MaxValue, minY = int.MaxValue, maxX = int.MinValue, maxY = int.MinValue;
        var typeHistogram = new SortedDictionary<byte, int>();
        var liquidLeaves = new List<Pm4GhostMprrLiquidLeaf>();
        var liquidHeights = new List<float>();

        foreach (MprrBlock16 block in blocks)
        {
            if (block.IsInternalQuadtree)
            {
                internalNodes++;
                continue;
            }

            if (!block.IsLeaf)
            {
                unclassified++;
                continue;
            }

            leaves++;
            byte type = block.HighFlags;
            typeHistogram[type] = typeHistogram.TryGetValue(type, out int seen) ? seen + 1 : 1;

            bool isLiquid = block.IsLiquid;
            bool isSteep = type == 0x05;
            bool isCovered = (type & 0x30) != 0;
            if (isLiquid)
                liquid++;
            if (isSteep)
                steep++;
            if (isCovered)
                covered++;
            if (!isLiquid && !isSteep && !isCovered)
                walkable++;

            minX = Math.Min(minX, block.MinX);
            minY = Math.Min(minY, block.MinY);
            maxX = Math.Max(maxX, block.MaxX);
            maxY = Math.Max(maxY, block.MaxY);

            if (!isLiquid)
                continue;

            float heightYards = block.LiquidHeightQuarterYards * 0.25f;
            liquidHeights.Add(heightYards);
            liquidLeaves.Add(new Pm4GhostMprrLiquidLeaf(
                BlockIndex: block.BlockIndex,
                QuarterYards: block.LiquidHeightQuarterYards,
                HeightYards: heightYards,
                MinX: block.MinX,
                MinY: block.MinY,
                MaxX: block.MaxX,
                MaxY: block.MaxY));
        }

        Pm4GhostMprrCoverage? coverage = leaves == 0
            ? null
            : new Pm4GhostMprrCoverage(minX, minY, maxX, maxY);

        var section = new Pm4GhostMprrSection(
            BlockCount: blocks.Count,
            LeafCount: leaves,
            InternalNodeCount: internalNodes,
            UnclassifiedCount: unclassified,
            WalkableLeaves: walkable,
            SteepLeaves: steep,
            LiquidLeaves: liquid,
            CoveredLeaves: covered,
            LeafTypes: typeHistogram.Select(static kv => new Pm4GhostMprrLeafTypeCount(kv.Key, kv.Value)).ToArray(),
            LiquidHeights: liquidLeaves,
            Coverage: coverage);

        return (section, liquidHeights);
    }

    private static IReadOnlyList<Pm4GhostMprlRow> ReadMprl(Pm4KnownChunkSet chunks)
    {
        IReadOnlyList<Pm4MprlEntry> contacts = chunks.Mprl;
        var rows = new Pm4GhostMprlRow[contacts.Count];
        for (int i = 0; i < contacts.Count; i++)
        {
            Pm4MprlEntry entry = contacts[i];
            rows[i] = new Pm4GhostMprlRow(
                Index: i,
                TileId: entry.TileId,
                S0: entry.Position.Z,
                S1: entry.Position.X,
                Z: entry.Position.Y,
                PolygonEdgeIndex: entry.PolygonEdgeIndex,
                TouchedMsurIndex: entry.TouchedMsurIndex,
                InteriorMarker: entry.InteriorMarker);
        }

        return rows;
    }

    private static IReadOnlyList<Pm4GhostMsurRow> ReadMsur(Pm4KnownChunkSet chunks)
    {
        IReadOnlyList<Pm4MsurEntry> surfaces = chunks.Msur;
        var rows = new Pm4GhostMsurRow[surfaces.Count];
        for (int i = 0; i < surfaces.Count; i++)
        {
            Pm4MsurEntry surface = surfaces[i];
            rows[i] = new Pm4GhostMsurRow(
                Index: i,
                GroupKey: surface.GroupKey,
                IndexCount: surface.IndexCount,
                NormalX: surface.Normal.X,
                NormalY: surface.Normal.Y,
                NormalZ: surface.Normal.Z,
                PlaneD: surface.PlaneDistance,
                PlacementZ: surface.PlacementZ,
                MsviFirstIndex: surface.MsviFirstIndex,
                MslkFirstIndex: surface.MslkFirstIndex,
                MslkIndexCount: surface.MslkIndexCount);
        }

        return rows;
    }

    // ================================================================ cross-tile links

    /// <summary>One cross-tile <c>MSLK</c> link plus the target row it resolved against, if any.</summary>
    private sealed record CrossTileRow(Pm4GhostMslkCrossTileRow Row, Pm4MsurEntry? TargetSurface, bool TargetIsReal);

    private static IReadOnlyList<CrossTileRow> ReadCrossTileLinks(
        TileState state, IReadOnlyDictionary<uint, TileState> byTileId)
    {
        Pm4KnownChunkSet chunks = state.Chunks;
        var rows = new List<CrossTileRow>();

        for (int surfaceIndex = 0; surfaceIndex < chunks.Msur.Count; surfaceIndex++)
        {
            Pm4MsurEntry surface = chunks.Msur[surfaceIndex];
            long start = surface.MslkFirstIndex;
            long end = start + surface.MslkIndexCount;
            if (start < 0 || end > chunks.Mslk.Count)
                continue;

            for (long k = start; k < end; k++)
            {
                Pm4MslkEntry link = chunks.Mslk[(int)k];
                if (link.LinkId == 0u || link.LinkId == state.TileId)
                    continue;

                int targetTileX = (int)(link.LinkId & 0xFF);
                int targetTileY = (int)((link.LinkId >> 8) & 0xFF);
                List<PortalVertex> portalVertices = ReadPortalVertices(chunks, link);

                float? portalZMin = null, portalZMax = null, portalZMean = null;
                if (portalVertices.Count > 0)
                {
                    float sum = 0f, min = float.MaxValue, max = float.MinValue;
                    foreach (PortalVertex vertex in portalVertices)
                    {
                        float z = vertex.Position.Z;
                        sum += z;
                        min = MathF.Min(min, z);
                        max = MathF.Max(max, z);
                    }

                    portalZMin = min;
                    portalZMax = max;
                    portalZMean = sum / portalVertices.Count;
                }

                Pm4MsurEntry? targetSurface = null;
                bool targetIsReal = false;
                string status;
                string? reason;
                if (!byTileId.TryGetValue(link.LinkId, out TileState? target))
                {
                    status = "unresolved";
                    reason = "target_tile_missing";
                }
                else if (link.RefIndex >= target.Chunks.Msur.Count)
                {
                    status = "unresolved";
                    reason = "target_msur_index_out_of_range";
                }
                else
                {
                    status = "resolved";
                    reason = null;
                    targetSurface = target.Chunks.Msur[link.RefIndex];
                    targetIsReal = !target.IsGhost;
                }

                rows.Add(new CrossTileRow(
                    new Pm4GhostMslkCrossTileRow(
                        LinkIndex: (int)k,
                        SourceSurfaceIndex: surfaceIndex,
                        SourceTileId: state.TileId,
                        TargetTileId: link.LinkId,
                        TargetTileX: targetTileX,
                        TargetTileY: targetTileY,
                        TargetRefIndex: link.RefIndex,
                        TargetTileIsReal: targetIsReal,
                        GroupObjectId: link.GroupObjectId,
                        TypeFlags: link.TypeFlags,
                        Subtype: link.Subtype,
                        MspiFirstIndex: link.MspiFirstIndex,
                        MspiIndexCount: link.MspiIndexCount,
                        PortalVertexCount: portalVertices.Count,
                        PortalZMin: portalZMin,
                        PortalZMax: portalZMax,
                        PortalZMean: portalZMean,
                        PortalVertices: portalVertices
                            .Select(static v => new Pm4GhostPortalVertex(v.Index, v.Position.X, v.Position.Y, v.Position.Z))
                            .ToArray(),
                        TargetPlaneD: targetSurface?.PlaneDistance,
                        TargetNormalZ: targetSurface?.Normal.Z,
                        TargetPlacementZ: targetSurface?.PlacementZ,
                        Status: status,
                        UnresolvedReason: reason),
                    targetSurface,
                    targetIsReal));
            }
        }

        return rows;
    }

    private readonly record struct PortalVertex(int Index, Vector3 Position);

    private static List<PortalVertex> ReadPortalVertices(Pm4KnownChunkSet chunks, Pm4MslkEntry link)
    {
        if (link.MspiFirstIndex < 0 || link.MspiIndexCount == 0)
            return [];

        long first = link.MspiFirstIndex;
        long end = first + link.MspiIndexCount;
        if (end > chunks.Mspi.Count)
            return [];

        var vertices = new List<PortalVertex>(link.MspiIndexCount);
        for (long i = first; i < end; i++)
        {
            uint vertexIndex = chunks.Mspi[(int)i];
            if (vertexIndex >= chunks.Mspv.Count)
                continue;

            Vector3 position = chunks.Mspv[(int)vertexIndex];
            if (!IsFinite(position))
                continue;

            vertices.Add(new PortalVertex((int)vertexIndex, position));
        }

        return vertices;
    }

    // ================================================================ border points

    private static IReadOnlyList<Pm4GhostMscnBorderRow> ReadMscnBorder(TileState state)
    {
        Pm4KnownChunkSet chunks = state.Chunks;
        if (chunks.Mscn.Count == 0)
            return [];

        (float lo, float hi) uBand = Pm4TitiPlacementMath.ComputeTileBorderPlanes(state.TileY);
        (float lo, float hi) vBand = Pm4TitiPlacementMath.ComputeTileBorderPlanes(state.TileX);
        var rows = new List<Pm4GhostMscnBorderRow>();

        for (int i = 0; i < chunks.Mscn.Count; i++)
        {
            Vector3 point = chunks.Mscn[i];
            if (!IsFinite(point))
                continue;

            if (!TryNearestBorder(point.X, point.Y, uBand, vBand, out string side, out float distance))
                continue;

            string pairedKind;
            int? pairedSurface = null;
            uint? pairedConnection = null;
            IReadOnlyList<uint> groupObjectIds;

            if (i < chunks.Msur.Count)
            {
                pairedKind = "surface";
                pairedSurface = i;
                groupObjectIds = ReadWindowGroupObjectIds(chunks, chunks.Msur[i]);
            }
            else
            {
                pairedKind = "connection";
                pairedConnection = (uint)(i - chunks.Msur.Count);
                uint connectionId = pairedConnection.Value;
                groupObjectIds = chunks.Mslk
                    .Where(link => link.ConnectionId == connectionId)
                    .Select(static link => link.GroupObjectId)
                    .Distinct()
                    .Order()
                    .ToArray();
            }

            rows.Add(new Pm4GhostMscnBorderRow(
                Index: i,
                X: point.X,
                Y: point.Y,
                Z: point.Z,
                BorderSide: side,
                BorderDistanceYards: distance,
                PairedKind: pairedKind,
                PairedSurfaceIndex: pairedSurface,
                PairedConnectionId: pairedConnection,
                GroupObjectIds: groupObjectIds));
        }

        return rows;
    }

    private static IReadOnlyList<uint> ReadWindowGroupObjectIds(Pm4KnownChunkSet chunks, Pm4MsurEntry surface)
    {
        long start = surface.MslkFirstIndex;
        long end = start + surface.MslkIndexCount;
        if (start < 0 || end > chunks.Mslk.Count)
            return [];

        var ids = new List<uint>();
        for (long k = start; k < end; k++)
        {
            uint id = chunks.Mslk[(int)k].GroupObjectId;
            if (!ids.Contains(id))
                ids.Add(id);
        }

        ids.Sort();
        return ids;
    }

    private static IReadOnlyList<Pm4GhostMspvBorderRow> ReadMspvBorder(TileState state)
    {
        Pm4KnownChunkSet chunks = state.Chunks;
        if (chunks.Mspv.Count == 0)
            return [];

        (float lo, float hi) uBand = Pm4TitiPlacementMath.ComputeTileBorderPlanes(state.TileY);
        (float lo, float hi) vBand = Pm4TitiPlacementMath.ComputeTileBorderPlanes(state.TileX);

        var referencedBy = new SortedDictionary<int, List<int>>();
        for (int linkIndex = 0; linkIndex < chunks.Mslk.Count; linkIndex++)
        {
            foreach (PortalVertex vertex in ReadPortalVertices(chunks, chunks.Mslk[linkIndex]))
            {
                if (!referencedBy.TryGetValue(vertex.Index, out List<int>? list))
                {
                    list = [];
                    referencedBy[vertex.Index] = list;
                }

                if (!list.Contains(linkIndex))
                    list.Add(linkIndex);
            }
        }

        var rows = new List<Pm4GhostMspvBorderRow>();
        for (int i = 0; i < chunks.Mspv.Count; i++)
        {
            Vector3 point = chunks.Mspv[i];
            if (!IsFinite(point))
                continue;

            if (!TryNearestBorder(point.X, point.Y, uBand, vBand, out string side, out float distance))
                continue;

            rows.Add(new Pm4GhostMspvBorderRow(
                Index: i,
                X: point.X,
                Y: point.Y,
                Z: point.Z,
                BorderSide: side,
                BorderDistanceYards: distance,
                ReferencedByLinkIndices: referencedBy.TryGetValue(i, out List<int>? links) ? [.. links] : []));
        }

        return rows;
    }

    /// <summary>
    /// Names the nearest of the four tile border lines for a raw <c>(u, v)</c> pair, or returns
    /// false when it is farther than <see cref="BorderToleranceYards"/> from all of them. The
    /// tie-break order (<c>u_low, u_high, v_low, v_high</c>) is fixed so output is stable.
    /// </summary>
    private static bool TryNearestBorder(
        float u,
        float v,
        (float Lo, float Hi) uBand,
        (float Lo, float Hi) vBand,
        out string side,
        out float distance)
    {
        side = "u_low";
        distance = MathF.Abs(u - uBand.Lo);

        float candidate = MathF.Abs(u - uBand.Hi);
        if (candidate < distance)
        {
            side = "u_high";
            distance = candidate;
        }

        candidate = MathF.Abs(v - vBand.Lo);
        if (candidate < distance)
        {
            side = "v_low";
            distance = candidate;
        }

        candidate = MathF.Abs(v - vBand.Hi);
        if (candidate < distance)
        {
            side = "v_high";
            distance = candidate;
        }

        return distance <= BorderToleranceYards;
    }

    private static (int Dx, int Dy) NeighbourOffset(string side) => side switch
    {
        "u_low" => (0, -1),
        "u_high" => (0, 1),
        "v_low" => (-1, 0),
        _ => (1, 0),
    };

    private static string OppositeSide(string side) => side switch
    {
        "u_low" => "u_high",
        "u_high" => "u_low",
        "v_low" => "v_high",
        _ => "v_low",
    };

    private static float BorderCoordinate(string side, (float Lo, float Hi) uBand, (float Lo, float Hi) vBand)
        => side switch
        {
            "u_low" => uBand.Lo,
            "u_high" => uBand.Hi,
            "v_low" => vBand.Lo,
            _ => vBand.Hi,
        };

    // ================================================================ ghost surface borders

    /// <summary>A surface that reaches the tile border, with the Z its own plane gives on the border line.</summary>
    private sealed record BorderSurface(
        int SurfaceIndex,
        string Side,
        float BorderCoordinate,
        float AlongCoordinate,
        float Z,
        float BorderDistanceYards,
        float NormalZ);

    private static IReadOnlyList<BorderSurface> ComputeBorderSurfaces(
        int tileX, int tileY, Pm4KnownChunkSet chunks)
    {
        if (chunks.Msur.Count == 0)
            return [];

        (float lo, float hi) uBand = Pm4TitiPlacementMath.ComputeTileBorderPlanes(tileY);
        (float lo, float hi) vBand = Pm4TitiPlacementMath.ComputeTileBorderPlanes(tileX);
        var results = new List<BorderSurface>();

        for (int surfaceIndex = 0; surfaceIndex < chunks.Msur.Count; surfaceIndex++)
        {
            Pm4MsurEntry surface = chunks.Msur[surfaceIndex];
            List<Vector3>? corners = ReadPolygon(chunks, surface);
            if (corners is null)
                continue;

            float normalZ = surface.Normal.Z;
            if (!float.IsFinite(normalZ) || MathF.Abs(normalZ) < MinPlaneNormalZ)
                continue;

            float planeD = surface.PlaneDistance;
            if (!float.IsFinite(planeD))
                continue;

            BorderSurface? best = null;
            foreach (Vector3 corner in corners)
            {
                if (!TryNearestBorder(corner.X, corner.Y, uBand, vBand, out string side, out float distance))
                    continue;

                bool isU = side[0] == 'u';
                float borderCoordinate = BorderCoordinate(side, uBand, vBand);
                float along = isU ? corner.Y : corner.X;
                float u = isU ? borderCoordinate : corner.X;
                float v = isU ? corner.Y : borderCoordinate;
                float z = -((planeD + (surface.Normal.X * u)) + (surface.Normal.Y * v)) / normalZ;
                if (!float.IsFinite(z))
                    continue;

                if (best is not null && distance >= best.BorderDistanceYards)
                    continue;

                best = new BorderSurface(surfaceIndex, side, borderCoordinate, along, z, distance, normalZ);
            }

            if (best is not null)
                results.Add(best);
        }

        return results;
    }

    private static List<Vector3>? ReadPolygon(Pm4KnownChunkSet chunks, Pm4MsurEntry surface)
    {
        int count = surface.IndexCount;
        long first = surface.MsviFirstIndex;
        if (count < 3 || first < 0 || first + count > chunks.Msvi.Count)
            return null;

        var corners = new List<Vector3>(count);
        for (long i = first; i < first + count; i++)
        {
            uint vertexIndex = chunks.Msvi[(int)i];
            if (vertexIndex >= chunks.Msvt.Count)
                return null;

            Vector3 corner = chunks.Msvt[(int)vertexIndex];
            if (!IsFinite(corner))
                return null;

            corners.Add(corner);
        }

        return corners;
    }

    // ================================================================ provenance models

    private sealed class RealModelIndex
    {
        private readonly Dictionary<(string Path, uint UniqueId), List<Pm4GhostModelTileRef>> _exact = [];
        private readonly HashSet<string> _paths = new(StringComparer.Ordinal);

        public RealModelIndex(IEnumerable<TileState> states)
        {
            foreach (TileState state in states.Where(static s => !s.IsGhost))
            {
                foreach (Pm4SurfaceProvenance provenance in state.Provenance)
                {
                    string path = NormalizeModelPath(provenance.ModelPath);
                    _paths.Add(path);

                    var key = (path, provenance.UniqueId);
                    if (!_exact.TryGetValue(key, out List<Pm4GhostModelTileRef>? list))
                    {
                        list = [];
                        _exact[key] = list;
                    }

                    if (list.Any(r => r.TileX == state.TileX && r.TileY == state.TileY))
                        continue;

                    list.Add(new Pm4GhostModelTileRef(
                        TileX: state.TileX,
                        TileY: state.TileY,
                        FileName: state.FileName,
                        PlacementZ: provenance.PlacementZ,
                        BoundsMinX: provenance.WorldBoundsMin.X,
                        BoundsMinY: provenance.WorldBoundsMin.Y,
                        BoundsMinZ: provenance.WorldBoundsMin.Z,
                        BoundsMaxX: provenance.WorldBoundsMax.X,
                        BoundsMaxY: provenance.WorldBoundsMax.Y,
                        BoundsMaxZ: provenance.WorldBoundsMax.Z));
                }
            }
        }

        public IReadOnlyList<Pm4GhostModelTileRef> Find(string modelPath, uint uniqueId)
            => _exact.TryGetValue((NormalizeModelPath(modelPath), uniqueId), out List<Pm4GhostModelTileRef>? list)
                ? list.OrderBy(static r => r.TileX).ThenBy(static r => r.TileY).ToArray()
                : [];

        public bool ContainsPath(string modelPath) => _paths.Contains(NormalizeModelPath(modelPath));
    }

    private static string NormalizeModelPath(string modelPath)
        => modelPath.Replace('/', '\\').Trim();

    private static IReadOnlyList<Pm4GhostProvenanceModel> ReadProvenanceModels(
        TileState state, RealModelIndex realModels)
    {
        if (state.Provenance.Count == 0)
            return [];

        var grouped = new SortedDictionary<(string Path, uint UniqueId), List<Pm4SurfaceProvenance>>();
        foreach (Pm4SurfaceProvenance provenance in state.Provenance)
        {
            var key = (NormalizeModelPath(provenance.ModelPath), provenance.UniqueId);
            if (!grouped.TryGetValue(key, out List<Pm4SurfaceProvenance>? list))
            {
                list = [];
                grouped[key] = list;
            }

            list.Add(provenance);
        }

        var models = new List<Pm4GhostProvenanceModel>(grouped.Count);
        foreach (((string path, uint uniqueId), List<Pm4SurfaceProvenance> rows) in grouped)
        {
            Pm4SurfaceProvenance first = rows[0];
            Vector3 boundsMin = new(float.PositiveInfinity);
            Vector3 boundsMax = new(float.NegativeInfinity);
            var surfaceIndices = new List<int>();
            foreach (Pm4SurfaceProvenance row in rows)
            {
                boundsMin = Vector3.Min(boundsMin, row.WorldBoundsMin);
                boundsMax = Vector3.Max(boundsMax, row.WorldBoundsMax);
                if (!surfaceIndices.Contains(row.MsurIndex))
                    surfaceIndices.Add(row.MsurIndex);
            }

            surfaceIndices.Sort();
            IReadOnlyList<Pm4GhostModelTileRef> realTileRefs = realModels.Find(path, uniqueId);
            models.Add(new Pm4GhostProvenanceModel(
                AssetKind: first.AssetKind,
                ModelPath: first.ModelPath,
                UniqueId: uniqueId,
                PositionX: first.Position.X,
                PositionY: first.Position.Y,
                PositionZ: first.Position.Z,
                PlacementZ: first.PlacementZ,
                Scale: first.Scale,
                BoundsMinX: boundsMin.X,
                BoundsMinY: boundsMin.Y,
                BoundsMinZ: boundsMin.Z,
                BoundsMaxX: boundsMax.X,
                BoundsMaxY: boundsMax.Y,
                BoundsMaxZ: boundsMax.Z,
                SurfaceIndices: surfaceIndices,
                AppearsInRealTile: realTileRefs.Count > 0,
                PathAppearsInRealTile: realModels.ContainsPath(path),
                RealTileRefs: realTileRefs));
        }

        return models;
    }

    private static IReadOnlyList<Pm4SurfaceProvenance> LoadProvenance(
        string? provenanceDirectory, string pm4FileName, List<string> notes)
    {
        if (provenanceDirectory is null)
            return [];

        string[] candidates =
        [
            Path.Combine(provenanceDirectory, pm4FileName + ".provenance.json"),
            Path.Combine(provenanceDirectory, Path.GetFileNameWithoutExtension(pm4FileName) + ".provenance.json"),
        ];

        foreach (string candidate in candidates)
        {
            if (!File.Exists(candidate))
                continue;

            try
            {
                using FileStream stream = File.OpenRead(candidate);
                List<Pm4SurfaceProvenance>? rows = JsonSerializer.Deserialize<List<Pm4SurfaceProvenance>>(
                    stream, ProvenanceJsonOptions);
                return rows ?? [];
            }
            catch (Exception exception) when (exception is IOException or JsonException or UnauthorizedAccessException)
            {
                notes.Add($"Ignored provenance '{Path.GetFileName(candidate)}': {exception.Message}");
                return [];
            }
        }

        return [];
    }

    private static readonly JsonSerializerOptions ProvenanceJsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true,
        IncludeFields = true,
    };

    // ================================================================ recovered constraints

    private static IReadOnlyList<Pm4RecoveredConstraint> RecoverConstraints(
        TileState state,
        IReadOnlyDictionary<(int X, int Y), TileState> byCoordinates,
        IReadOnlyList<CrossTileRow> crossTile,
        IReadOnlyList<Pm4GhostProvenanceModel> provenanceModels)
    {
        string tileKey = $"{state.TileX}_{state.TileY}";
        (float lo, float hi) uBand = Pm4TitiPlacementMath.ComputeTileBorderPlanes(state.TileY);
        (float lo, float hi) vBand = Pm4TitiPlacementMath.ComputeTileBorderPlanes(state.TileX);

        var constraints = new List<Pm4RecoveredConstraint>();

        // 1. border_surface_z: a ghost surface whose own plane reaches a border line.
        foreach (BorderSurface border in state.BorderSurfaces)
        {
            string confidence = MathF.Abs(border.NormalZ) < SteepNormalZ
                ? "low"
                : border.BorderDistanceYards <= CollinearToleranceYards
                    ? "high"
                    : "medium";

            constraints.Add(new Pm4RecoveredConstraint(
                Kind: ConstraintKinds.BorderSurfaceZ,
                Confidence: confidence,
                Tile: tileKey,
                TargetTile: null,
                SurfaceIndex: border.SurfaceIndex,
                LinkIndex: null,
                Z: border.Z,
                ReferenceZ: null,
                ModelPath: null,
                UniqueId: null,
                Detail: $"side={border.Side};border={border.BorderCoordinate:F4};along={border.AlongCoordinate:F4};corner_distance={border.BorderDistanceYards:F4};normal_z={border.NormalZ:F6}"));
        }

        // 2. cross_tile_portal: resolved cross-tile MSLK links only.
        foreach (CrossTileRow row in crossTile)
        {
            if (row.Row.Status != "resolved" || row.TargetSurface is null)
                continue;

            float? referenceZ = null;
            if (row.Row.PortalZMean is float portalZ)
            {
                Pm4MsurEntry target = row.TargetSurface;
                float normalZ = target.Normal.Z;
                if (float.IsFinite(normalZ) && MathF.Abs(normalZ) >= MinPlaneNormalZ && row.Row.PortalVertices.Count > 0)
                {
                    Pm4GhostPortalVertex portal = row.Row.PortalVertices[0];
                    float z = -((target.PlaneDistance + (target.Normal.X * portal.X)) + (target.Normal.Y * portal.Y)) / normalZ;
                    if (float.IsFinite(z))
                        referenceZ = z;
                }

                constraints.Add(new Pm4RecoveredConstraint(
                    Kind: ConstraintKinds.CrossTilePortal,
                    Confidence: referenceZ is null ? "low" : row.TargetIsReal ? "high" : "medium",
                    Tile: tileKey,
                    TargetTile: $"{row.Row.TargetTileX}_{row.Row.TargetTileY}",
                    SurfaceIndex: row.Row.SourceSurfaceIndex,
                    LinkIndex: row.Row.LinkIndex,
                    Z: portalZ,
                    ReferenceZ: referenceZ,
                    ModelPath: null,
                    UniqueId: null,
                    Detail: $"target_tile_id=0x{row.Row.TargetTileId:X8};target_ref={row.Row.TargetRefIndex};target_is_real={row.TargetIsReal.ToString().ToLowerInvariant()};type_flags=0x{row.Row.TypeFlags:X2};portal_z_min={row.Row.PortalZMin:F4};portal_z_max={row.Row.PortalZMax:F4}"));
            }
            else
            {
                constraints.Add(new Pm4RecoveredConstraint(
                    Kind: ConstraintKinds.CrossTilePortal,
                    Confidence: "low",
                    Tile: tileKey,
                    TargetTile: $"{row.Row.TargetTileX}_{row.Row.TargetTileY}",
                    SurfaceIndex: row.Row.SourceSurfaceIndex,
                    LinkIndex: row.Row.LinkIndex,
                    Z: null,
                    ReferenceZ: null,
                    ModelPath: null,
                    UniqueId: null,
                    Detail: $"target_tile_id=0x{row.Row.TargetTileId:X8};target_ref={row.Row.TargetRefIndex};no_portal_vertices"));
            }
        }

        // 3. mprl_anchor: a contact near a border, against the real neighbour's border Z.
        foreach (Pm4GhostMprlRow contact in state.MprlRows)
        {
            if (!TryNearestBorder(contact.S0, contact.S1, uBand, vBand, out string side, out float distance))
                continue;

            (int dx, int dy) = NeighbourOffset(side);
            byCoordinates.TryGetValue((state.TileX + dx, state.TileY + dy), out TileState? neighbour);
            bool neighbourIsReal = neighbour is not null && !neighbour.IsGhost;
            float along = side[0] == 'u' ? contact.S1 : contact.S0;

            float? referenceZ = null;
            string neighbourKey = $"{state.TileX + dx}_{state.TileY + dy}";
            string detail = $"side={side};border_distance={distance:F4};neighbour={(neighbourIsReal ? neighbourKey : "none")}";
            if (neighbourIsReal)
            {
                BorderSurface? match = null;
                foreach (BorderSurface candidate in neighbour!.BorderSurfaces)
                {
                    if (candidate.Side != OppositeSide(side))
                        continue;

                    if (match is null || MathF.Abs(candidate.AlongCoordinate - along) < MathF.Abs(match.AlongCoordinate - along))
                        match = candidate;
                }

                if (match is not null)
                {
                    referenceZ = match.Z;
                    detail += $";neighbour_surface={match.SurfaceIndex};neighbour_along={match.AlongCoordinate:F4}";
                }
            }

            string confidence = referenceZ is null
                ? "low"
                : MathF.Abs(contact.Z - referenceZ.Value) <= AgreeingDeltaYards
                    ? "high"
                    : "medium";

            constraints.Add(new Pm4RecoveredConstraint(
                Kind: ConstraintKinds.MprlAnchor,
                Confidence: confidence,
                Tile: tileKey,
                TargetTile: neighbourIsReal ? neighbourKey : null,
                SurfaceIndex: contact.TouchedMsurIndex,
                LinkIndex: null,
                Z: contact.Z,
                ReferenceZ: referenceZ,
                ModelPath: null,
                UniqueId: null,
                Detail: detail));
        }

        // 4. shared_model_geometry: the same WMO/M2 path + unique id in a real tile.
        foreach (Pm4GhostProvenanceModel model in provenanceModels)
        {
            if (!model.AppearsInRealTile)
                continue;

            Pm4GhostModelTileRef reference = model.RealTileRefs[0];
            constraints.Add(new Pm4RecoveredConstraint(
                Kind: ConstraintKinds.SharedModelGeometry,
                Confidence: "high",
                Tile: tileKey,
                TargetTile: $"{reference.TileX}_{reference.TileY}",
                SurfaceIndex: model.SurfaceIndices.Count > 0 ? model.SurfaceIndices[0] : null,
                LinkIndex: null,
                Z: model.PlacementZ,
                ReferenceZ: reference.PlacementZ,
                ModelPath: model.ModelPath,
                UniqueId: model.UniqueId,
                Detail: $"asset_kind={model.AssetKind};real_tile_count={model.RealTileRefs.Count};real_bounds_min=({reference.BoundsMinX:F4},{reference.BoundsMinY:F4},{reference.BoundsMinZ:F4});real_bounds_max=({reference.BoundsMaxX:F4},{reference.BoundsMaxY:F4},{reference.BoundsMaxZ:F4})"));
        }

        // 5. liquid_water_table: ghost MPRR liquid heights against the nearest real neighbour.
        (IReadOnlyList<float>? neighbourLiquid, int neighbourTileX, int neighbourTileY) =
            FindNeighbourLiquidHeights(state, byCoordinates);

        foreach (Pm4GhostMprrLiquidLeaf leaf in state.Mprr.LiquidHeights)
        {
            float? referenceZ = null;
            if (neighbourLiquid is { Count: > 0 })
            {
                float nearest = neighbourLiquid[0];
                foreach (float height in neighbourLiquid)
                {
                    if (MathF.Abs(height - leaf.HeightYards) < MathF.Abs(nearest - leaf.HeightYards))
                        nearest = height;
                }

                referenceZ = nearest;
            }

            string confidence = referenceZ is null
                ? "low"
                : MathF.Abs(leaf.HeightYards - referenceZ.Value) <= AgreeingLiquidDeltaYards
                    ? "high"
                    : "medium";

            constraints.Add(new Pm4RecoveredConstraint(
                Kind: ConstraintKinds.LiquidWaterTable,
                Confidence: confidence,
                Tile: tileKey,
                TargetTile: referenceZ is null ? null : $"{neighbourTileX}_{neighbourTileY}",
                SurfaceIndex: null,
                LinkIndex: null,
                Z: leaf.HeightYards,
                ReferenceZ: referenceZ,
                ModelPath: null,
                UniqueId: null,
                Detail: $"mprr_block={leaf.BlockIndex};quarter_yards={leaf.QuarterYards};cell_bounds=({leaf.MinX},{leaf.MinY})-({leaf.MaxX},{leaf.MaxY})"));
        }

        return constraints;
    }

    private static (IReadOnlyList<float>? Heights, int TileX, int TileY) FindNeighbourLiquidHeights(
        TileState state, IReadOnlyDictionary<(int X, int Y), TileState> byCoordinates)
    {
        (int Dx, int Dy)[] offsets = [(0, -1), (0, 1), (-1, 0), (1, 0)];
        foreach ((int dx, int dy) in offsets)
        {
            if (!byCoordinates.TryGetValue((state.TileX + dx, state.TileY + dy), out TileState? neighbour))
                continue;

            if (neighbour.IsGhost || neighbour.LiquidHeights.Count == 0)
                continue;

            return (neighbour.LiquidHeights, neighbour.TileX, neighbour.TileY);
        }

        return (null, state.TileX, state.TileY);
    }

    private static IReadOnlyList<MprrBlock16> ParseMprrBlocks(Pm4ResearchDocument document)
    {
        Pm4ChunkRecord? chunk = document.Chunks.FirstOrDefault(static c => c.Signature == "MPRR");
        return chunk is null || chunk.Payload.Length == 0 ? [] : Pm4MprrAnalyzer.ParseBlocks(chunk.Payload);
    }

    private static bool IsFinite(Vector3 value)
        => float.IsFinite(value.X) && float.IsFinite(value.Y) && float.IsFinite(value.Z);
}
