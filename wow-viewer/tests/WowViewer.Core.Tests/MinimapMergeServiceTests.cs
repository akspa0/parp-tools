using System.Buffers.Binary;
using System.Numerics;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// Spec 317 Amendment A6 (T049-T052): the minimap + PM4 + WL* + objects merge. The terrain stays
/// the A5 output; the merge adds objects, copies PM4/WL* data and verifies the low-res data.
/// </summary>
public sealed class MinimapMergeServiceTests
{
    [Fact]
    public void PreservedTileWithBlankBasePassesBaseAnchorGate()
    {
        string work = NewWorkDirectory();
        try
        {
            string rebuiltDir = Path.Combine(work, "rebuilt");
            string museumDir = Path.Combine(work, "museum");
            string pm4Dir = Path.Combine(work, "pm4");
            string outDir = Path.Combine(work, "out");
            Directory.CreateDirectory(rebuiltDir);
            Directory.CreateDirectory(museumDir);
            Directory.CreateDirectory(pm4Dir);

            // Base is blank (height 0); the Museum has real terrain (height 100). A preserved tile
            // is the base terrain (FR-004), so the Museum anchor check must not apply to it.
            WriteAdt(Path.Combine(rebuiltDir, "development_0_0.adt"), baseHeight: 0f);
            WriteAdt(Path.Combine(museumDir, "development_0_0.adt"), baseHeight: 100f);
            WriteWdl(Path.Combine(pm4Dir, "development.wdl"), 0, 0, height: 0);
            string manifest = Path.Combine(work, "manifest.parquet");
            DevelopmentRebuildManifest.WriteManifestParquet(manifest, [Row(0, 0, "preserved")]);

            MinimapMergeResult result = MinimapMergeService.MergeDirectory(new MinimapMergeOptions(
                rebuiltDir, museumDir, pm4Dir, outDir, ManifestPath: manifest, CopyPm4: false, CopyWl: false));

            Assert.Equal(1, result.TilesMerged);
            Assert.Equal(0, result.TilesFailed);
            MinimapMergeTileResult tile = Assert.Single(result.Tiles);
            Assert.Equal(0f, tile.BaseAnchorMaxErrorYd);
            Assert.Empty(tile.Failures);
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void RebuiltTileWithMuseumAnchorsPassesMuseumAnchorGate()
    {
        string work = NewWorkDirectory();
        try
        {
            string rebuiltDir = Path.Combine(work, "rebuilt");
            string museumDir = Path.Combine(work, "museum");
            string pm4Dir = Path.Combine(work, "pm4");
            string outDir = Path.Combine(work, "out");
            Directory.CreateDirectory(rebuiltDir);
            Directory.CreateDirectory(museumDir);
            Directory.CreateDirectory(pm4Dir);

            WriteAdt(Path.Combine(rebuiltDir, "development_0_0.adt"), baseHeight: 100f);
            WriteAdt(Path.Combine(museumDir, "development_0_0.adt"), baseHeight: 100f);
            WriteWdl(Path.Combine(pm4Dir, "development.wdl"), 0, 0, height: 100);
            string manifest = Path.Combine(work, "manifest.parquet");
            DevelopmentRebuildManifest.WriteManifestParquet(manifest, [Row(0, 0, "rebuilt")]);

            MinimapMergeResult result = MinimapMergeService.MergeDirectory(new MinimapMergeOptions(
                rebuiltDir, museumDir, pm4Dir, outDir, ManifestPath: manifest, CopyPm4: false, CopyWl: false));

            Assert.Equal(0, result.TilesFailed);
            MinimapMergeTileResult tile = Assert.Single(result.Tiles);
            Assert.Equal(0f, tile.MuseumAnchorMaxErrorYd);
            Assert.Empty(tile.Failures);
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    [Fact]
    public void ObjectMergeDeduplicatesAndKeepsUniqueIdsDistinct()
    {
        string work = NewWorkDirectory();
        try
        {
            string rebuiltDir = Path.Combine(work, "rebuilt");
            string museumDir = Path.Combine(work, "museum");
            string pm4Dir = Path.Combine(work, "pm4");
            string outDir = Path.Combine(work, "out");
            Directory.CreateDirectory(rebuiltDir);
            Directory.CreateDirectory(museumDir);
            Directory.CreateDirectory(pm4Dir);

            var shared = new LkMddfEntry(0, 1, new Vector3(100f, 100f, 0f), Vector3.Zero, 1f);
            var museumOnly = new LkMddfEntry(0, 2, new Vector3(200f, 200f, 0f), Vector3.Zero, 1f);
            WriteAdt(
                Path.Combine(rebuiltDir, "development_0_0.adt"), baseHeight: 0f,
                modelNames: ["A.m2"], modelPlacements: [shared]);
            WriteAdt(
                Path.Combine(museumDir, "development_0_0.adt"), baseHeight: 0f,
                modelNames: ["A.m2", "B.m2"], modelPlacements: [shared, museumOnly]);
            WriteWdl(Path.Combine(pm4Dir, "development.wdl"), 0, 0, height: 0);
            string manifest = Path.Combine(work, "manifest.parquet");
            DevelopmentRebuildManifest.WriteManifestParquet(manifest, [Row(0, 0, "rebuilt")]);

            MinimapMergeResult result = MinimapMergeService.MergeDirectory(new MinimapMergeOptions(
                rebuiltDir, museumDir, pm4Dir, outDir, ManifestPath: manifest, CopyPm4: false, CopyWl: false));

            Assert.Equal(0, result.TilesFailed);
            MinimapMergeTileResult tile = Assert.Single(result.Tiles);
            Assert.Equal(1, tile.BaseModelPlacements);
            Assert.Equal(1, tile.MuseumModelPlacements);
            Assert.Equal(2, tile.MergedModelPlacements);

            LkAdtData merged = LkAdtReader.Read(
                File.ReadAllBytes(Path.Combine(outDir, "development_0_0.adt")), null, null, 0, 0);
            Assert.Equal(2, merged.ModelPlacements.Count);
            Assert.Equal(2, merged.ModelPlacements.Select(static p => p.UniqueId).Distinct().Count());
            Assert.Contains("B.m2", merged.ModelNames);
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    private static RebuildManifestRow Row(int tileX, int tileY, string action) => new(
        tileX, tileY, action, null, "base", "test", 1f, "accepted", "", "unavailable",
        0, 0, 0, 0, 0, 0f, false, false, new string('a', 64), new string('a', 64));

    private static void WriteAdt(
        string path,
        float baseHeight,
        IReadOnlyList<string>? modelNames = null,
        IReadOnlyList<LkMddfEntry>? modelPlacements = null)
    {
        LkAdtData blank = BlankAdtFactory.CreateBlank("development", 0, 0);
        var chunks = blank.Chunks.Select(c => new LkMcnkData
        {
            IndexX = c.IndexX,
            IndexY = c.IndexY,
            Flags = c.Flags,
            AreaId = c.AreaId,
            NLayers = c.NLayers,
            HoleMask = c.HoleMask,
            BaseHeight = baseHeight,
            Heights = c.Heights,
            Normals = c.Normals,
            ShadowMap = c.ShadowMap,
            AlphaMapData = c.AlphaMapData,
            AlphaMapSize = c.AlphaMapSize,
            Layers = c.Layers,
            DoodadRefs = c.DoodadRefs,
            WorldModelRefs = c.WorldModelRefs,
            LiquidData = c.LiquidData,
            MccvColors = c.MccvColors,
            MclvLighting = c.MclvLighting,
            McseData = c.McseData,
            PosX = c.PosX,
            PosY = c.PosY,
            PosZ = c.PosZ,
        }).ToList();
        var adt = new LkAdtData
        {
            MapName = "development",
            TileX = 0,
            TileY = 0,
            TextureNames = blank.TextureNames,
            ModelNames = modelNames ?? blank.ModelNames,
            WorldModelNames = blank.WorldModelNames,
            ModelPlacements = modelPlacements ?? blank.ModelPlacements,
            WorldModelPlacements = blank.WorldModelPlacements,
            Chunks = chunks,
            MhdrFlags = blank.MhdrFlags,
            MfboFlightBounds = blank.MfboFlightBounds,
        };
        File.WriteAllBytes(path, LkAdtWriter.Build(adt, MapConversionTargetFormat.LkAdtV18));
    }

    private static void WriteWdl(string path, int tileX, int tileY, short height)
    {
        const int grid = 64;
        const int tileCount = grid * grid;
        const int marePayload = (17 * 17 + 16 * 16) * 2;
        const int mverSize = 8 + 4;
        const int maofSize = 8 + (tileCount * 4);
        int tileOffset = mverSize + maofSize;
        var data = new byte[tileOffset + 8 + marePayload];

        WriteTag(data, 0, "MVER");
        BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(4), 4);
        BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(8), 18);

        WriteTag(data, mverSize, "MAOF");
        BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(mverSize + 4), tileCount * 4);
        int index = (tileY * grid) + tileX;
        BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(mverSize + 8 + (index * 4)), (uint)tileOffset);

        WriteTag(data, tileOffset, "MARE");
        BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(tileOffset + 4), marePayload);
        int cursor = tileOffset + 8;
        for (int i = 0; i < (17 * 17) + (16 * 16); i++)
            BinaryPrimitives.WriteInt16LittleEndian(data.AsSpan(cursor + (i * 2)), height);

        File.WriteAllBytes(path, data);
    }

    private static void WriteTag(byte[] data, int offset, string tag)
    {
        byte[] bytes = System.Text.Encoding.ASCII.GetBytes(tag);
        Array.Copy(bytes, 0, data, offset, 4);
    }

    private static string NewWorkDirectory()
    {
        string path = Path.Combine(
            Path.GetTempPath(), "wowviewer-317-merge-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }
}
