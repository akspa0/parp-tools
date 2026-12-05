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
    int CoveredCells);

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

    public Pm4AdtExportResult Export(
        string pm4Path,
        string outputDirectory,
        string mapName,
        int tileX,
        int tileY,
        string? donorAdtPath = null,
        string? wdlPath = null)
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
            resolver = HybridTerrainHeightResolver.FromFallback(wdl, mprlWorld, tileX, tileY);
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

                chunks[index] = new LkMcnkData
                {
                    IndexX = cx,
                    IndexY = cy,
                    Flags = source.Flags | (liquid ? 0x04 : 0),
                    AreaId = source.AreaId,
                    NLayers = source.NLayers,
                    HoleMask = source.HoleMask,
                    BaseHeight = baseHeight,
                    Heights = relativeHeights,
                    Normals = heights.Normals,
                    ShadowMap = source.ShadowMap,
                    AlphaMapData = source.AlphaMapData,
                    AlphaMapSize = source.AlphaMapSize,
                    Layers = source.Layers,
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

        var adt = new LkAdtData
        {
            MapName = mapName,
            TileX = tileX,
            TileY = tileY,
            TextureNames = blank.TextureNames,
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
            liquidChunks, grid.LeafCount, grid.CoveredCellCount);
    }
}
