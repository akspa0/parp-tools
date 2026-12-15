using System.Numerics;
using System.Text.Json;
using Parquet;
using Parquet.Schema;
using SixLabors.ImageSharp;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>Inputs for the Spec 317 Amendment A6 minimap + PM4 + WL* + objects merge.</summary>
public sealed record MinimapMergeOptions(
    string RebuiltDirectory,
    string MuseumDirectory,
    string Pm4Directory,
    string OutputDirectory,
    string MapName = "development",
    string? MinimapDirectory = null,
    string? ManifestPath = null,
    IReadOnlyList<(int X, int Y)>? Tiles = null,
    bool CopyPm4 = true,
    bool CopyWl = true);

/// <summary>Per-tile merge and low-res verification record.</summary>
public sealed record MinimapMergeTileResult(
    int TileX,
    int TileY,
    int BaseModelPlacements,
    int MuseumModelPlacements,
    int MergedModelPlacements,
    int BaseWorldModelPlacements,
    int MuseumWorldModelPlacements,
    int MergedWorldModelPlacements,
    int Pm4MprlCount,
    int Pm4MprrCount,
    bool Pm4Copied,
    bool Mh2oFilled,
    float WdlAnchorMaeYd,
    float WdlAnchorMaxYd,
    float MuseumAnchorMaxErrorYd,
    float BaseAnchorMaxErrorYd,
    int MprrLeaves,
    int MprrCoveredCells,
    int MccvChunks,
    string WlSource,
    IReadOnlyList<string> Failures);

/// <summary>Whole-map merge result.</summary>
public sealed record MinimapMergeResult(
    int TilesMerged,
    int TilesFailed,
    int Pm4FilesCopied,
    int WlFilesCopied,
    IReadOnlyList<string> WlFiles,
    int TotalModelPlacements,
    int TotalWorldModelPlacements,
    int TotalPm4Mprl,
    int TotalPm4Mprr,
    IReadOnlyList<MinimapMergeTileResult> Tiles,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Spec 317 Amendment A6: merges the A5 Museum-anchored terrain output with the other
/// reconstruction sources. The terrain stays the A5 smooth residual; this service adds the objects
/// (base <c>_obj0</c> + Museum placements, deduplicated, with MMDX/MWMO names), the PM4 data
/// (MPRL/MPRR counts, MH2O liquid from the PM4, PM4 files copied alongside) and the WL* liquid
/// files (copied alongside), and verifies the low-res data (WDL 17x17 anchors, PM4 MPRR 512 grid,
/// minimap 256x256, MCCV 256 chunks).
/// </summary>
public static class MinimapMergeService
{
    private const float ChunkSize = 33.333332f;
    private const int DenseSize = 257;
    private const int Outer = 17;
    private const int Inner = 16;
    private const int Cell = 16;
    private const int HalfCell = 8;
    // A transposition error (wrong tile or flipped axis) puts the WDL anchors hundreds of yards
    // away; the known WDL-vs-Museum divergence on the development map is at most ~85 yd MAE.
    private const float WdlTranspositionMaeYd = 120f;
    // Each tile owns a 65,536-ID block: models 0..32767, WMOs 32768..65535. The previous 2,048
    // offset collided on tiles with more than 2,048 model placements (max observed 11,161).
    private const int UniqueIdBlock = 65536;
    private const int WorldModelIdOffset = 32768;

    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
    };

    public static MinimapMergeResult MergeDirectory(MinimapMergeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        Directory.CreateDirectory(options.OutputDirectory);

        var rebuilt = EnumerateTiles(options.RebuiltDirectory);
        var wanted = options.Tiles is null ? null : new HashSet<(int X, int Y)>(options.Tiles);
        var tiles = rebuilt.Keys
            .Where(t => wanted is null || wanted.Contains(t))
            .OrderBy(t => t.Y)
            .ThenBy(t => t.X)
            .ToList();

        WdlSummary? wdl = null;
        string wdlPath = Path.Combine(options.Pm4Directory, $"{options.MapName}.wdl");
        if (File.Exists(wdlPath))
            wdl = WdlSummaryReader.Read(wdlPath);
        Dictionary<(int X, int Y), string>? actions = string.IsNullOrWhiteSpace(options.ManifestPath)
            ? null
            : ReadManifestActions(options.ManifestPath!);

        // WL* liquid files are map-level (one set per map), so copy them once and record the
        // source list on every tile result (T051 provenance).
        var wlFiles = new List<string>();
        int wlCopied = 0;
        if (options.CopyWl)
        {
            foreach (string pattern in new[] { "*.wlw", "*.wlm", "*.wll" })
            {
                foreach (string src in Directory.EnumerateFiles(options.Pm4Directory, pattern))
                {
                    File.Copy(src, Path.Combine(options.OutputDirectory, Path.GetFileName(src)), overwrite: true);
                    wlFiles.Add(Path.GetFileName(src));
                    wlCopied++;
                }
            }
        }
        wlFiles.Sort(StringComparer.OrdinalIgnoreCase);
        // WL* files are map-level; the per-tile record names the map-level set, the full list is on
        // the map result.
        string wlSource = wlFiles.Count == 0 ? "none" : $"map:{wlFiles.Count}";

        var results = new List<MinimapMergeTileResult>(tiles.Count);
        var warnings = new List<string>();
        foreach ((int x, int y) in tiles)
        {
            string action = actions is not null && actions.TryGetValue((x, y), out string? a) ? a : "rebuilt";
            MinimapMergeTileResult result = MergeTile(options, x, y, rebuilt[(x, y)], wdl, action, wlSource, warnings);
            results.Add(result);
        }

        int pm4Copied = 0;
        if (options.CopyPm4)
        {
            foreach (string src in Directory.EnumerateFiles(options.Pm4Directory, "*.pm4"))
            {
                File.Copy(src, Path.Combine(options.OutputDirectory, Path.GetFileName(src)), overwrite: true);
                pm4Copied++;
            }
        }

        var report = new MinimapMergeResult(
            results.Count,
            results.Count(r => r.Failures.Count > 0),
            pm4Copied,
            wlCopied,
            wlFiles,
            results.Sum(r => r.MergedModelPlacements),
            results.Sum(r => r.MergedWorldModelPlacements),
            results.Sum(r => r.Pm4MprlCount),
            results.Sum(r => r.Pm4MprrCount),
            results,
            warnings);
        File.WriteAllText(
            Path.Combine(options.OutputDirectory, "merge-report.json"),
            JsonSerializer.Serialize(report, Json));
        return report;
    }

    private static MinimapMergeTileResult MergeTile(
        MinimapMergeOptions options,
        int tileX,
        int tileY,
        string rebuiltPath,
        WdlSummary? wdl,
        string action,
        string wlSource,
        List<string> warnings)
    {
        var failures = new List<string>();
        bool preserved = string.Equals(action, "preserved", StringComparison.OrdinalIgnoreCase);
        float[,] baseLattice = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(rebuiltPath);
        LkAdtData rebuilt = LkAdtReader.Read(File.ReadAllBytes(rebuiltPath), null, null, tileX, tileY);

        string museumPath = Path.Combine(options.MuseumDirectory, $"development_{tileX}_{tileY}.adt");
        LkAdtData? museum = File.Exists(museumPath)
            ? LkAdtReader.Read(File.ReadAllBytes(museumPath), null, null, tileX, tileY)
            : null;

        // Objects: base _obj0 placements + Museum placements, deduplicated, names merged.
        var modelNames = new List<string>(rebuilt.ModelNames);
        var worldModelNames = new List<string>(rebuilt.WorldModelNames);
        var modelPlacements = new List<LkMddfEntry>(rebuilt.ModelPlacements);
        var worldModelPlacements = new List<LkModfEntry>(rebuilt.WorldModelPlacements);
        int baseModel = modelPlacements.Count;
        int baseWorld = worldModelPlacements.Count;
        int museumModel = 0, museumWorld = 0;

        if (museum is not null)
        {
            foreach (string name in museum.ModelNames)
            {
                if (!modelNames.Contains(name, StringComparer.OrdinalIgnoreCase))
                    modelNames.Add(name);
            }
            foreach (string name in museum.WorldModelNames)
            {
                if (!worldModelNames.Contains(name, StringComparer.OrdinalIgnoreCase))
                    worldModelNames.Add(name);
            }

            var seenModels = new HashSet<string>(modelPlacements.Select(p => ModelKey(modelNames, p)), StringComparer.Ordinal);
            foreach (LkMddfEntry placement in museum.ModelPlacements)
            {
                string name = placement.NameId >= 0 && placement.NameId < museum.ModelNames.Count
                    ? museum.ModelNames[placement.NameId]
                    : "";
                int nameId = IndexOf(modelNames, name);
                var candidate = placement with { NameId = nameId };
                if (seenModels.Add(ModelKey(modelNames, candidate)))
                {
                    modelPlacements.Add(candidate);
                    museumModel++;
                }
            }

            var seenWorld = new HashSet<string>(worldModelPlacements.Select(p => WorldModelKey(worldModelNames, p)), StringComparer.Ordinal);
            foreach (LkModfEntry placement in museum.WorldModelPlacements)
            {
                string name = placement.NameId >= 0 && placement.NameId < museum.WorldModelNames.Count
                    ? museum.WorldModelNames[placement.NameId]
                    : "";
                int nameId = IndexOf(worldModelNames, name);
                var candidate = placement with { NameId = nameId };
                if (seenWorld.Add(WorldModelKey(worldModelNames, candidate)))
                {
                    worldModelPlacements.Add(candidate);
                    museumWorld++;
                }
            }
        }

        // Deterministic unique IDs (the viewer keys placements by uniqueID). Each tile owns a
        // 65,536-ID block: models 0..32767, WMOs 32768..65535.
        int idBase = ((tileX * 64) + tileY) * UniqueIdBlock;
        modelPlacements = modelPlacements.Select((p, i) => p with { UniqueId = idBase + i }).ToList();
        worldModelPlacements = worldModelPlacements.Select((p, i) => p with { UniqueId = idBase + WorldModelIdOffset + i }).ToList();

        // No silent drop: every source placement is either kept or deduplicated into an existing one.
        if (modelPlacements.Count != baseModel + museumModel)
            failures.Add($"object_count_mismatch:model:{baseModel}+{museumModel}!={modelPlacements.Count}");
        if (worldModelPlacements.Count != baseWorld + museumWorld)
            failures.Add($"object_count_mismatch:wmo:{baseWorld}+{museumWorld}!={worldModelPlacements.Count}");
        if (modelPlacements.Select(static p => p.UniqueId).Distinct().Count() != modelPlacements.Count ||
            worldModelPlacements.Select(static p => p.UniqueId).Distinct().Count() != worldModelPlacements.Count)
            failures.Add("duplicate_unique_id");

        // Recompute the per-chunk MCRF refs from the merged placement positions.
        var mddfByChunk = AssignToChunks(rebuilt, modelPlacements, static p => p.Position);
        var modfByChunk = AssignToChunks(rebuilt, worldModelPlacements, static p => p.Position);
        var chunks = new List<LkMcnkData>(rebuilt.Chunks.Count);
        for (int i = 0; i < rebuilt.Chunks.Count; i++)
        {
            LkMcnkData chunk = rebuilt.Chunks[i];
            chunks.Add(new LkMcnkData
            {
                IndexX = chunk.IndexX,
                IndexY = chunk.IndexY,
                Flags = chunk.Flags,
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
                DoodadRefs = mddfByChunk.TryGetValue(i, out List<int>? doodads) ? doodads : chunk.DoodadRefs,
                WorldModelRefs = modfByChunk.TryGetValue(i, out List<int>? wmos) ? wmos : chunk.WorldModelRefs,
                LiquidData = chunk.LiquidData,
                MccvColors = chunk.MccvColors,
                MclvLighting = chunk.MclvLighting,
                McseData = chunk.McseData,
                PosX = chunk.PosX,
                PosY = chunk.PosY,
                PosZ = chunk.PosZ,
            });
        }

        var merged = new LkAdtData
        {
            MapName = options.MapName,
            TileX = tileX,
            TileY = tileY,
            TextureNames = rebuilt.TextureNames,
            ModelNames = modelNames,
            WorldModelNames = worldModelNames,
            ModelPlacements = modelPlacements,
            WorldModelPlacements = worldModelPlacements,
            Chunks = chunks,
            MhdrFlags = rebuilt.MhdrFlags,
            MfboFlightBounds = rebuilt.MfboFlightBounds,
        };

        string outPath = Path.Combine(options.OutputDirectory, $"development_{tileX}_{tileY}.adt");
        File.WriteAllBytes(outPath, LkAdtWriter.Build(merged, MapConversionTargetFormat.LkAdtV18));

        // PM4: read the MPRL/MPRR counts, fill the MH2O liquid from the PM4, copy the PM4 file.
        string? pm4Path = FindPm4(options.Pm4Directory, tileX, tileY);
        int mprlCount = 0, mprrCount = 0;
        bool pm4Copied = false;
        bool mh2oFilled = false;
        Pm4ResearchDocument? document = null;
        if (pm4Path is not null)
        {
            try
            {
                document = Pm4ResearchReader.ReadFile(pm4Path);
                mprlCount = document.KnownChunks.Mprl.Count;
                mprrCount = document.KnownChunks.Mprr.Count;
            }
            catch (Exception ex) when (ex is InvalidDataException or IOException)
            {
                warnings.Add($"{tileX}_{tileY}: PM4 unreadable ({ex.Message})");
            }

            if (options.CopyPm4)
            {
                File.Copy(pm4Path, Path.Combine(options.OutputDirectory, Path.GetFileName(pm4Path)), overwrite: true);
                pm4Copied = true;
            }

            var liquidWarnings = new List<string>();
            mh2oFilled = MuseumPm4MapMerger.FillMissingMh2oFromPm4(outPath, pm4Path, outPath, liquidWarnings);
            warnings.AddRange(liquidWarnings);
        }

        // Low-res verification (T052).
        float wdlMae = 0f, wdlMax = 0f, museumAnchorMax = 0f, baseAnchorMax = 0f;
        int mprrLeaves = 0, mprrCovered = 0;
        float[,] outputLattice = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(outPath);
        if (wdl is not null && wdl.TryGetTile(tileX, tileY, out WdlTileSummary? summary) && summary is not null)
        {
            (wdlMae, wdlMax) = AnchorError(outputLattice, summary.OuterHeights, summary.InnerHeights);
            if (wdlMae > WdlTranspositionMaeYd)
                failures.Add($"wdl_transposition_mismatch:{wdlMae:F2}");
        }
        else
        {
            failures.Add("wdl_anchor_missing");
        }

        if (preserved)
        {
            // FR-004: a preserved tile is the base terrain; the merge must not move it. The Museum
            // anchor check applies to rebuilt tiles only (the A5 residual restores Museum anchors).
            baseAnchorMax = AnchorMaxError(outputLattice, baseLattice);
            if (baseAnchorMax > 0.01f)
                failures.Add($"base_anchor_mismatch:{baseAnchorMax:F4}");
        }
        else if (museum is not null)
        {
            float[,] museumLattice = MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(museumPath);
            museumAnchorMax = AnchorMaxError(outputLattice, museumLattice);
            if (museumAnchorMax > 0.01f)
                failures.Add($"museum_anchor_mismatch:{museumAnchorMax:F4}");
        }

        // MPRR resolution: the 16-byte quadtree leaves must tile the 512x512 cell grid.
        if (document is not null)
        {
            Pm4ChunkRecord? mprrChunk = document.Chunks.FirstOrDefault(static c => c.Signature == "MPRR");
            if (mprrChunk is not null)
            {
                IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseBlocks(mprrChunk.Payload);
                if (blocks.Count > 0)
                {
                    MprrTerrainGrid grid = MprrTerrainGrid.Build(blocks);
                    mprrLeaves = grid.LeafCount;
                    mprrCovered = grid.CoveredCellCount;
                    bool boundsOk = blocks.All(static b => !b.IsLeaf || b.BoundsOrdered);
                    if (mprrLeaves == 0 || !boundsOk ||
                        mprrCovered != MprrTerrainGrid.GridSize * MprrTerrainGrid.GridSize)
                    {
                        failures.Add($"mprr_resolution_mismatch:leaves={mprrLeaves},covered={mprrCovered}");
                    }
                }
            }
        }

        int mccvChunks = chunks.Count(c => c.MccvColors is { Length: > 0 });
        if (mccvChunks == 0 && !preserved)
            failures.Add("mccv_missing");

        if (!string.IsNullOrWhiteSpace(options.MinimapDirectory))
        {
            string minimapPath = Path.Combine(options.MinimapDirectory, $"development_{tileX}_{tileY}.png");
            if (!File.Exists(minimapPath))
            {
                failures.Add("minimap_missing");
            }
            else
            {
                using Image image = Image.Load(minimapPath);
                if (image.Width != 256 || image.Height != 256)
                    failures.Add($"minimap_resolution_mismatch:{image.Width}x{image.Height}");
            }
        }

        if (pm4Path is not null && mprrCount == 0)
            warnings.Add($"{tileX}_{tileY}: PM4 has no MPRR blocks");

        return new MinimapMergeTileResult(
            tileX, tileY,
            baseModel, museumModel, modelPlacements.Count,
            baseWorld, museumWorld, worldModelPlacements.Count,
            mprlCount, mprrCount, pm4Copied, mh2oFilled,
            wdlMae, wdlMax, museumAnchorMax, baseAnchorMax,
            mprrLeaves, mprrCovered, mccvChunks, wlSource, failures);
    }

    private static (float Mae, float Max) AnchorError(
        float[,] lattice, short[] outer, short[] inner)
    {
        double sum = 0;
        float max = 0f;
        int count = 0;
        for (int y = 0; y < Outer; y++)
        for (int x = 0; x < Outer; x++)
        {
            float d = MathF.Abs(lattice[y * Cell, x * Cell] - outer[(y * Outer) + x]);
            sum += d;
            max = MathF.Max(max, d);
            count++;
        }
        for (int y = 0; y < Inner; y++)
        for (int x = 0; x < Inner; x++)
        {
            float d = MathF.Abs(lattice[(y * Cell) + HalfCell, (x * Cell) + HalfCell] - inner[(y * Inner) + x]);
            sum += d;
            max = MathF.Max(max, d);
            count++;
        }
        return ((float)(sum / Math.Max(1, count)), max);
    }

    private static float AnchorMaxError(float[,] a, float[,] b)
    {
        float max = 0f;
        for (int y = 0; y < Outer; y++)
        for (int x = 0; x < Outer; x++)
            max = MathF.Max(max, MathF.Abs(a[y * Cell, x * Cell] - b[y * Cell, x * Cell]));
        for (int y = 0; y < Inner; y++)
        for (int x = 0; x < Inner; x++)
            max = MathF.Max(max, MathF.Abs(
                a[(y * Cell) + HalfCell, (x * Cell) + HalfCell]
                - b[(y * Cell) + HalfCell, (x * Cell) + HalfCell]));
        return max;
    }

    private static string? FindPm4(string directory, int tileX, int tileY)
    {
        string padded = Path.Combine(directory, $"development_{tileX:D2}_{tileY:D2}.pm4");
        if (File.Exists(padded))
            return padded;
        string plain = Path.Combine(directory, $"development_{tileX}_{tileY}.pm4");
        return File.Exists(plain) ? plain : null;
    }

    private static Dictionary<int, List<int>> AssignToChunks<T>(
        LkAdtData adt, IReadOnlyList<T> placements, Func<T, Vector3> positionSelector)
    {
        var result = new Dictionary<int, List<int>>();
        for (int p = 0; p < placements.Count; p++)
        {
            int chunkIdx = FindChunkForPosition(adt, positionSelector(placements[p]));
            if (chunkIdx < 0)
                continue;
            if (!result.TryGetValue(chunkIdx, out List<int>? list))
                result[chunkIdx] = list = [];
            list.Add(p);
        }
        return result;
    }

    private static int FindChunkForPosition(LkAdtData adt, Vector3 position)
    {
        for (int i = 0; i < adt.Chunks.Count; i++)
        {
            LkMcnkData c = adt.Chunks[i];
            float minX = c.PosX;
            float minY = c.PosY - ChunkSize;
            float maxX = c.PosX + ChunkSize;
            float maxY = c.PosY;
            if (position.X >= minX && position.X < maxX && position.Y >= minY && position.Y < maxY)
                return i;
        }
        return -1;
    }

    private static string ModelKey(IReadOnlyList<string> names, LkMddfEntry p)
    {
        string name = p.NameId >= 0 && p.NameId < names.Count ? names[p.NameId] : "";
        return $"{name}|{p.Position.X:F2}|{p.Position.Y:F2}|{p.Position.Z:F2}|{p.Rotation.X:F2}|{p.Rotation.Y:F2}|{p.Rotation.Z:F2}|{p.Scale:F2}";
    }

    private static string WorldModelKey(IReadOnlyList<string> names, LkModfEntry p)
    {
        string name = p.NameId >= 0 && p.NameId < names.Count ? names[p.NameId] : "";
        return $"{name}|{p.Position.X:F2}|{p.Position.Y:F2}|{p.Position.Z:F2}|{p.Rotation.X:F2}|{p.Rotation.Y:F2}|{p.Rotation.Z:F2}|{p.Scale:F2}";
    }

    private static int IndexOf(IReadOnlyList<string> names, string name)
    {
        for (int i = 0; i < names.Count; i++)
        {
            if (string.Equals(names[i], name, StringComparison.OrdinalIgnoreCase))
                return i;
        }
        return 0;
    }

    private static Dictionary<(int X, int Y), string> ReadManifestActions(string path)
    {
        var result = new Dictionary<(int X, int Y), string>();
        using FileStream stream = File.OpenRead(path);
        using ParquetReader reader = ParquetReader.CreateAsync(stream).GetAwaiter().GetResult();
        DataField[] fields = reader.Schema.GetDataFields();
        DataField tileXField = fields.First(static f => f.Name == "tile_x");
        DataField tileYField = fields.First(static f => f.Name == "tile_y");
        DataField actionField = fields.First(static f => f.Name == "action");
        for (int rg = 0; rg < reader.RowGroupCount; rg++)
        {
            using ParquetRowGroupReader group = reader.OpenRowGroupReader(rg);
            Array tileXData = group.ReadColumnAsync(tileXField).GetAwaiter().GetResult().Data;
            Array tileYData = group.ReadColumnAsync(tileYField).GetAwaiter().GetResult().Data;
            Array actionData = group.ReadColumnAsync(actionField).GetAwaiter().GetResult().Data;
            int?[] tileX = ToNullableInts(tileXData);
            int?[] tileY = ToNullableInts(tileYData);
            string?[] action = ToNullableStrings(actionData);
            for (int i = 0; i < tileX.Length; i++)
            {
                if (tileX[i] is int tx && tileY[i] is int ty && action[i] is string a)
                    result[(tx, ty)] = a;
            }
        }
        return result;
    }

    private static int?[] ToNullableInts(Array data) => data switch
    {
        int[] plain => plain.Select(static v => (int?)v).ToArray(),
        int?[] nullable => nullable,
        _ => throw new InvalidOperationException($"unexpected int column type: {data.GetType().Name}"),
    };

    private static string?[] ToNullableStrings(Array data) => data switch
    {
        string[] plain => plain,
        _ => throw new InvalidOperationException($"unexpected string column type: {data.GetType().Name}"),
    };

    private static Dictionary<(int X, int Y), string> EnumerateTiles(string directory)
    {
        var tiles = new Dictionary<(int X, int Y), string>();
        foreach (string path in Directory.EnumerateFiles(directory, "development_*.adt", SearchOption.TopDirectoryOnly))
        {
            string stem = Path.GetFileNameWithoutExtension(path);
            if (stem.EndsWith("_tex0", StringComparison.OrdinalIgnoreCase) ||
                stem.EndsWith("_obj0", StringComparison.OrdinalIgnoreCase) ||
                stem.EndsWith("_tex1", StringComparison.OrdinalIgnoreCase) ||
                stem.EndsWith("_obj1", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }
            string[] parts = stem.Split('_');
            if (parts.Length != 3 || !string.Equals(parts[0], "development", StringComparison.OrdinalIgnoreCase))
                continue;
            if (int.TryParse(parts[1], out int x) && int.TryParse(parts[2], out int y))
                tiles[(x, y)] = path;
        }
        return tiles;
    }
}
