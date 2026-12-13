using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Spec 316 T035: build a complete LK ADT from archive signals only. Terrain,
/// MCCV and MCLY are carried; placements/texture names remain open until the
/// ragged lanes land. The output is validated structurally.
/// </summary>
internal static class DonorArchiveTransferSupport
{
    private const float TileWorldSize = 533.33333f;

    public static int Run(string[] args)
    {
        string? archive = null, revId = null, map = null, tile = null, output = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--archive": archive = Next(args, ref i); break;
                case "--rev-id": revId = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--tile": tile = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                default:
                    Console.Error.WriteLine($"donor-archive-transfer: unknown option {args[i]}");
                    return 2;
            }
        }
        if (string.IsNullOrWhiteSpace(archive) || string.IsNullOrWhiteSpace(revId) ||
            string.IsNullOrWhiteSpace(map) || string.IsNullOrWhiteSpace(tile) ||
            string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine(
                "donor-archive-transfer --archive <root> --rev-id <rev> --map <map> --tile x_y --out <file.adt>");
            return 2;
        }
        string[] parts = tile.Split('_');
        if (parts.Length != 2 || !int.TryParse(parts[0], out int tileX) || !int.TryParse(parts[1], out int tileY))
        {
            Console.Error.WriteLine("donor-archive-transfer: --tile must be x_y");
            return 2;
        }

        try
        {
            float[]? mcvt = DonorArchiveReader.ReadSignal(archive, revId, map, "mcvt", tileX, tileY, 0) as float[];
            if (mcvt is null)
            {
                Console.Error.WriteLine("donor-archive-transfer: mcvt is absent for this tile");
                return 1;
            }
            byte[]? mcnr = DonorArchiveReader.ReadSignal(archive, revId, map, "mcnr", tileX, tileY, 0) as byte[];
            byte[]? mcsh = DonorArchiveReader.ReadSignal(archive, revId, map, "mcsh", tileX, tileY, 0) as byte[];
            int[]? flags = DonorArchiveReader.ReadSignal(archive, revId, map, "mcnk_flags_16", tileX, tileY) as int[];
            ushort[]? holes = DonorArchiveReader.ReadSignal(archive, revId, map, "hole_mask_16", tileX, tileY) as ushort[];
            int[]? layers = DonorArchiveReader.ReadSignal(archive, revId, map, "mcly_texture_ids", tileX, tileY) as int[];
            byte[]? mccv = DonorArchiveReader.ReadSignal(archive, revId, map, "mccv_rgb", tileX, tileY) as byte[];
            float[]? alpha = DonorArchiveReader.ReadSignal(archive, revId, map, "alpha_256", tileX, tileY) as float[];

            var chunks = new List<LkMcnkData>(256);
            bool anyAlpha = false;
            for (int index = 0; index < 256; index++)
            {
                int row = index / 16, col = index % 16;
                float[] heights = ReadChunk<float>(archive, revId, map, "mcvt", tileX, tileY, index) ?? new float[145];
                byte[] normals = ReadChunk<byte>(archive, revId, map, "mcnr", tileX, tileY, index) ?? [];
                byte[] shadow = ReadChunk<byte>(archive, revId, map, "mcsh", tileX, tileY, index) ?? [];
                var textureIds = new List<uint>();
                var layerSlots = new List<int>();
                if (layers is { Length: >= 1024 })
                {
                    for (int layer = 0; layer < 4; layer++)
                    {
                        int textureId = layers[(index * 4) + layer];
                        if (textureId != 0)
                        {
                            textureIds.Add(unchecked((uint)textureId));
                            layerSlots.Add(layer);
                        }
                    }
                }
                (IReadOnlyList<LkMclyEntry> chunkLayers, byte[]? chunkAlpha) =
                    LkAdtAlphaEncoder.BuildLayers(textureIds, layerSlots, alpha, row, col);
                anyAlpha |= chunkAlpha is { Length: > 0 };
                chunks.Add(new LkMcnkData
                {
                    IndexX = col,
                    IndexY = row,
                    Flags = flags is { Length: >= 256 } ? flags[index] : 0,
                    AreaId = -1,
                    NLayers = chunkLayers.Count,
                    HoleMask = holes is { Length: >= 256 } ? holes[index] : 0,
                    BaseHeight = 0f,
                    Heights = heights,
                    Normals = normals,
                    ShadowMap = shadow.Length == 512 ? shadow : null,
                    AlphaMapData = chunkAlpha,
                    AlphaMapSize = chunkAlpha?.Length ?? 0,
                    Layers = chunkLayers,
                    MccvColors = mccv is not null ? SliceMccv(mccv, row, col) : null,
                    PosX = (32 - tileY) * TileWorldSize,
                    PosY = (32 - tileX) * TileWorldSize,
                    PosZ = 0f,
                });
            }

            var adt = new LkAdtData
            {
                MapName = map,
                TileX = tileX,
                TileY = tileY,
                Chunks = chunks,
            };
            byte[] outputBytes = LkAdtWriter.Build(adt);
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(output))!);
            File.WriteAllBytes(output, outputBytes);

            StructuralValidationResult validation = AdtStructuralValidator.Validate(
                outputBytes, outputBytes, $"{map}_{tileX}_{tileY}");
            var summary = new
            {
                rev_id = revId,
                map,
                tile,
                output,
                bytes = outputBytes.Length,
                chunks = chunks.Count,
                mccv = mccv is not null,
                mcly_layers = layers is not null,
                mcal = anyAlpha,
                placements = false,
                texture_names = false,
                validation = new
                {
                    valid = validation.Valid,
                    issues = validation.Violations,
                },
            };
            Console.WriteLine(JsonSerializer.Serialize(summary));
            return validation.Valid ? 0 : 1;
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"donor-archive-transfer: {e.Message}");
            return 2;
        }
    }

    private static T[]? ReadChunk<T>(
        string archive, string revId, string map, string kind,
        int tileX, int tileY, int chunk) where T : struct
    {
        return DonorArchiveReader.ReadSignal(archive, revId, map, kind, tileX, tileY, chunk) as T[];
    }

    private static byte[] SliceMccv(byte[] grid, int chunkRow, int chunkCol)
    {
        const int size = 257;
        var values = new byte[145 * 4];
        int vertex = 0;
        for (int row = 0; row < 9; row++)
        {
            for (int col = 0; col < 9; col++)
            {
                int source = (((chunkRow * 16) + (row * 2)) * size + ((chunkCol * 16) + (col * 2))) * 3;
                WriteBgra(values, vertex++, grid, source);
            }
            if (row < 8)
            {
                for (int col = 0; col < 8; col++)
                {
                    int source = (((chunkRow * 16) + (row * 2) + 1) * size + ((chunkCol * 16) + (col * 2) + 1)) * 3;
                    WriteBgra(values, vertex++, grid, source);
                }
            }
        }
        return values;
    }

    private static void WriteBgra(byte[] target, int vertex, byte[] grid, int source)
    {
        int offset = vertex * 4;
        target[offset] = grid[source + 2];
        target[offset + 1] = grid[source + 1];
        target[offset + 2] = grid[source];
        target[offset + 3] = 255;
    }

    private static string? Next(string[] args, ref int index) =>
        index + 1 < args.Length ? args[++index] : null;
}
