using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.IO.PM4Terrain;

public sealed record Pm4AdtExportResult(
    string AdtPath,
    string ManifestPath,
    int ChunksWritten,
    int DonorChunks,
    int FallbackChunks,
    int LiquidChunks,
    int MprrLeafCount,
    int CoveredCells,
    bool TextureOverlayApplied = false);

/// <summary>
/// Builds a complete LK v18 ADT terrain mesh from PM4 MPRR classification and a hybrid Z source.
/// Owned service: no viewer/god-class state, no frozen-reader edits, deterministic output.
/// </summary>
public sealed class Pm4AdtTerrainExporter
{
    private const int ChunkCount = 256;
    private const float TileSize = 533.33333f;
    private const float ChunkSize = TileSize / 16f;

    // Matches AlphaToLkConverter's verified LK chunk placement. BlankAdtFactory uses a different
    // (swapped, unmirrored) convention that leaves visible gaps between adjacent chunks.
    private static (float X, float Y) ChunkPosition(int cx, int cy, int tileX, int tileY)
        => (-(ChunkSize * cy) - (TileSize * tileY) + (TileSize * 32f),
            -(ChunkSize * cx) - (TileSize * tileX) + (TileSize * 32f));

    /// <summary>
    /// Forces shared chunk edges to one absolute Z. LK MCVT is INTERLEAVED: outer vertex
    /// (row R, col C) lives at flat index R*17 + C (9 outer vertices on even rows, 8 inner on
    /// odd rows). The old grouped row*9+col indexing hit wrong entries for row >= 1, corrupting
    /// generated-tile edges and producing the reported "[_/" seam. cx-adjacent chunks share the
    /// column edge (col 8 vs col 0); cy-adjacent share the row edge (row 8 vs row 0). Both sides
    /// are set to the mean so no chunk owns a discontinuous seam.
    /// </summary>
    private static void SnapChunkEdges(LkMcnkData[] chunks)
    {
        const int stride = 17; // interleaved MCVT row stride (9 outer + 8 inner)
        static float Absolute(LkMcnkData c, int index) => c.BaseHeight + c.Heights[index];
        static void SetAbsolute(LkMcnkData c, int index, float z) => c.Heights[index] = z - c.BaseHeight;

        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 15; cx++)
            {
                LkMcnkData left = chunks[(cy * 16) + cx];
                LkMcnkData right = chunks[(cy * 16) + cx + 1];
                for (int row = 0; row < 9; row++)
                {
                    int leftIndex = (row * stride) + 8;
                    int rightIndex = row * stride;
                    float z = (Absolute(left, leftIndex) + Absolute(right, rightIndex)) * 0.5f;
                    SetAbsolute(left, leftIndex, z);
                    SetAbsolute(right, rightIndex, z);
                }
            }
        }

        for (int cy = 0; cy < 15; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                LkMcnkData top = chunks[(cy * 16) + cx];
                LkMcnkData bottom = chunks[((cy + 1) * 16) + cx];
                for (int col = 0; col < 9; col++)
                {
                    int topIndex = (8 * stride) + col;
                    int bottomIndex = col;
                    float z = (Absolute(top, topIndex) + Absolute(bottom, bottomIndex)) * 0.5f;
                    SetAbsolute(top, topIndex, z);
                    SetAbsolute(bottom, bottomIndex, z);
                }
            }
        }
    }

    public Pm4AdtExportResult Export(
        string pm4Path,
        string outputDirectory,
        string mapName,
        int tileX,
        int tileY,
        string? donorAdtPath = null,
        string? wdlPath = null,
        string? textureOverlayAdtPath = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pm4Path);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(mapName);
        if ((uint)tileX >= 64u || (uint)tileY >= 64u)
            throw new ArgumentOutOfRangeException(nameof(tileX));

        IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseFile(pm4Path);
        MprrTerrainGrid grid = MprrTerrainGrid.Build(blocks);

        HybridTerrainHeightResolver resolver;
        bool donorUsable = false;
        LkAdtData? donorData = null;
        if (!string.IsNullOrWhiteSpace(donorAdtPath) && File.Exists(donorAdtPath))
        {
            LkAdtData candidate = LkAdtReader.Read(File.ReadAllBytes(donorAdtPath), null, null, tileX, tileY);
            donorUsable = candidate.Chunks.Any(static chunk => chunk.Heights.Length == 145);
            if (donorUsable) donorData = candidate;
        }

        if (donorUsable)
        {
            resolver = HybridTerrainHeightResolver.FromDonor(donorAdtPath!, tileX, tileY);
        }
        else
        {
            WdlTileSummary? wdl = null;
            if (!string.IsNullOrWhiteSpace(wdlPath) && File.Exists(wdlPath))
            {
                WdlSummary summary = WdlSummaryReader.Read(wdlPath);
                if (summary.TryGetTile(tileX, tileY, out WdlTileSummary? tile))
                    wdl = tile;
            }

            Pm4ResearchDocument document = Pm4ResearchReader.ReadFile(pm4Path);
            var mprlWorld = document.KnownChunks.Mprl
                .Select(static point => Pm4CoordinateService.MprlToAdtPlacement(point.Position))
                .ToList();
            // WDL lattice supplies the initial Z; MPRR refines it with a bounded steep-cell relief.
            resolver = HybridTerrainHeightResolver
                .FromFallback(wdl, mprlWorld, tileX, tileY)
                .RefineWithMprr(grid);
        }

        // Slice F amendment (operator-approved 2026-12-09): transfer Museum-authored texturing
        // (MTEX names + per-chunk MCLY layers + MCAL alpha) onto the freshly generated terrain ADT
        // when a Museum ADT exists for the tile. Terrain (MCVT/MCNR), liquid and MCCV are untouched;
        // only the texture layer payload is replaced. The overlay ADT is read-only input; the
        // generated file is still written once by this exporter (no round-trip on existing tiles).
        LkAdtData? textureOverlay = null;
        bool textureOverlayApplied = false;
        if (!string.IsNullOrWhiteSpace(textureOverlayAdtPath) && File.Exists(textureOverlayAdtPath))
        {
            LkAdtData candidate = LkAdtReader.Read(File.ReadAllBytes(textureOverlayAdtPath), null, null, tileX, tileY);
            if (candidate.TextureNames.Count > 0 && candidate.Chunks.Count == ChunkCount)
            {
                textureOverlay = candidate;
                textureOverlayApplied = true;
            }
        }

        LkAdtData blank = BlankAdtFactory.CreateBlank(mapName, tileX, tileY);
        var chunks = new LkMcnkData[ChunkCount];
        int donorChunks = 0, fallbackChunks = 0, liquidChunks = 0;

        for (int cy = 0; cy < 16; cy++)
        {
            for (int cx = 0; cx < 16; cx++)
            {
                int index = (cy * 16) + cx;
                LkMcnkData source = blank.Chunks[index];
                TerrainChunkHeights heights = resolver.ResolveChunk(cx, cy);
                bool liquid = grid.ChunkHasLiquid(cx, cy);
                if (liquid)
                    liquidChunks++;
                if (heights.Source == TerrainHeightSource.DonorMcvt)
                    donorChunks++;
                else
                    fallbackChunks++;

                // MCVT stores offsets relative to the chunk's BaseHeight (MCNK +0x6C). Using a
                // different BaseHeight per chunk — or writing absolute Z as offsets — breaks the
                // shared edge between adjacent chunks and makes each chunk an isolated island.
                // Donor heights are already relative to the donor's BaseHeight; fallback heights
                // are absolute Z from the dense field and must be rebased onto a single datum.
                (float chunkPosX, float chunkPosY) = ChunkPosition(cx, cy, tileX, tileY);

                float baseHeight;
                float[] relativeHeights;
                if (heights.Source == TerrainHeightSource.DonorMcvt && donorData is not null)
                {
                    baseHeight = donorData.Chunks[index].BaseHeight;
                    relativeHeights = heights.Heights;
                }
                else
                {
                    baseHeight = heights.Heights.Length > 0 ? heights.Heights[0] : 0f;
                    relativeHeights = heights.Heights.Length > 0
                        ? heights.Heights.Select(h => h - baseHeight).ToArray()
                        : heights.Heights;
                }

                LkMcnkData tex = textureOverlayApplied && textureOverlay!.Chunks[index].Layers.Count > 0
                    ? textureOverlay.Chunks[index]
                    : source;

                chunks[index] = new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    Flags = source.Flags | (liquid ? 0x04 : 0),
                    AreaId = source.AreaId,
                    NLayers = tex.NLayers,
                    HoleMask = source.HoleMask,
                    BaseHeight = baseHeight,
                    Heights = relativeHeights,
                    Normals = heights.Normals,
                    ShadowMap = source.ShadowMap,
                    AlphaMapData = tex.AlphaMapData,
                    AlphaMapSize = tex.AlphaMapSize,
                    Layers = tex.Layers,
                    DoodadRefs = source.DoodadRefs,
                    WorldModelRefs = source.WorldModelRefs,
                    LiquidData = source.LiquidData,
                    MccvColors = source.MccvColors,
                    MclvLighting = source.MclvLighting,
                    PosX = chunkPosX,
                    PosY = chunkPosY,
                    PosZ = baseHeight
                };
            }
        }

        // Explicit edge snap for inferred tiles only. Donor tiles already carry authored seams
        // and must remain bit-faithful; averaging those seams would shift real data.
        if (!donorUsable)
            SnapChunkEdges(chunks);

        var adt = new LkAdtData
        {
            MapName = mapName,
            TileX = tileX,
            TileY = tileY,
            TextureNames = textureOverlayApplied ? textureOverlay!.TextureNames : blank.TextureNames,
            ModelNames = blank.ModelNames,
            WorldModelNames = blank.WorldModelNames,
            ModelPlacements = blank.ModelPlacements,
            WorldModelPlacements = blank.WorldModelPlacements,
            Chunks = chunks,
            MhdrFlags = blank.MhdrFlags,
            MfboFlightBounds = blank.MfboFlightBounds
        };

        Directory.CreateDirectory(outputDirectory);
        string adtPath = Path.Combine(outputDirectory, $"{mapName}_{tileX}_{tileY}.adt");
        string manifestPath = Path.Combine(outputDirectory, $"{mapName}_{tileX}_{tileY}.terrain-manifest.json");
        LkAdtWriter.Write(adtPath, adt);

        var manifest = new
        {
            spec = "304-A1",
            sourcePm4 = Path.GetFileName(pm4Path),
            donorAdt = string.IsNullOrWhiteSpace(donorAdtPath) ? null : Path.GetFileName(donorAdtPath),
            textureOverlay = textureOverlayApplied
                ? Path.GetFileName(textureOverlayAdtPath)
                : null,
            wdl = string.IsNullOrWhiteSpace(wdlPath) ? null : Path.GetFileName(wdlPath),
            tileX,
            tileY,
            zSource = resolver.Source.ToString(),
            chunksWritten = ChunkCount,
            donorChunks,
            fallbackChunks,
            liquidChunks,
            mprrLeafCount = grid.LeafCount,
            coveredCells = grid.CoveredCellCount,
            liquidCells = grid.LiquidCellCount
        };
        File.WriteAllText(manifestPath, JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true }));

        return new Pm4AdtExportResult(adtPath, manifestPath, ChunkCount, donorChunks, fallbackChunks,
            liquidChunks, grid.LeafCount, grid.CoveredCellCount, textureOverlayApplied);
    }
}
