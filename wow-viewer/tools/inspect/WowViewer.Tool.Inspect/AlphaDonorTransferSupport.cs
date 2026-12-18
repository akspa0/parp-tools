using System.Numerics;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Rebuild a complete LK ADT from an alpha-era (0.5.3) donor tile in the Spec 316 archive.
/// The alpha signals are decoded into <see cref="AlphaTileData"/> and passed through the
/// proven <see cref="AlphaToLkConverter"/>, so MCAL is converted with the correct alpha
/// convention (256x256x4 archive grid → 64x64 big-alpha per MCNK, MCLY flag 0x100) instead
/// of being copied raw. No alpha WDT/WDL is converted; only the selected donor tile is.
/// </summary>
internal static class AlphaDonorTransferSupport
{
    internal sealed record AlphaTransferResult(
        bool Ok, string? Error, int Bytes, int Chunks, bool Valid,
        IReadOnlyList<string> Issues, bool Mcal, bool Layers, bool Placements,
        int Mddf, int Modf, float MinHeight, float MaxHeight);

    internal static AlphaTransferResult TransferTile(
        string archive, string revId, string map, int tileX, int tileY, string output,
        float zOffset = 0f)
    {
        try
        {
            float[]? heights = DonorArchiveReader.ReadSignal(
                archive, revId, map, "height_257", tileX, tileY) as float[];
            if (heights is null || heights.Length != 257 * 257)
                return Fail("height_257 missing or wrong shape");

            float[]? alpha = DonorArchiveReader.ReadSignal(
                archive, revId, map, "alpha_256", tileX, tileY) as float[];
            int[]? textureIds = DonorArchiveReader.ReadSignal(
                archive, revId, map, "mcly_texture_ids", tileX, tileY) as int[];
            float[]? layerMask = DonorArchiveReader.ReadSignal(
                archive, revId, map, "mcly_layer_mask", tileX, tileY) as float[];
            ushort[]? holes = DonorArchiveReader.ReadSignal(
                archive, revId, map, "hole_mask_16", tileX, tileY) as ushort[];
            int[]? flags = DonorArchiveReader.ReadSignal(
                archive, revId, map, "mcnk_flags_16", tileX, tileY) as int[];
            int[]? areas = DonorArchiveReader.ReadSignal(
                archive, revId, map, "area_id_16", tileX, tileY) as int[];
            float[]? normals = DonorArchiveReader.ReadSignal(
                archive, revId, map, "normal_xyz", tileX, tileY) as float[];

            List<string> textureNames = DonorArchiveTransferSupport.ParseStringRows(
                DonorArchiveReader.ReadRagged(archive, revId, map, "mtex_texture_paths", tileX, tileY));
            if (textureNames.Count == 0)
                return Fail($"donor tile {map}_{tileX}_{tileY} has no MTEX texture names (texture-less tile refused)");
            List<string> modelNames = DonorArchiveTransferSupport.ParseStringRows(
                DonorArchiveReader.ReadRagged(archive, revId, map, "mmdx", tileX, tileY));
            List<string> worldModelNames = DonorArchiveTransferSupport.ParseStringRows(
                DonorArchiveReader.ReadRagged(archive, revId, map, "mwmo", tileX, tileY));
            var mddf = DonorArchiveTransferSupport.ParseMddf(
                DonorArchiveReader.ReadRagged(archive, revId, map, "mddf", tileX, tileY));
            var modf = DonorArchiveTransferSupport.ParseModf(
                DonorArchiveReader.ReadRagged(archive, revId, map, "modf", tileX, tileY));

            var heightmap = new float[257, 257];
            for (int y = 0; y < 257; y++)
                for (int x = 0; x < 257; x++)
                    heightmap[y, x] = heights[(y * 257) + x] + zOffset;

            float[,,]? mcal = null;
            if (alpha is { Length: 256 * 256 * 4 })
            {
                mcal = new float[256, 256, 4];
                for (int y = 0; y < 256; y++)
                    for (int x = 0; x < 256; x++)
                        for (int l = 0; l < 4; l++)
                            mcal[y, x, l] = alpha[(((y * 256) + x) * 4) + l];
            }

            var ids = new int[16, 16, 4];
            var mask = new bool[16, 16, 4];
            for (int y = 0; y < 16; y++)
            {
                for (int x = 0; x < 16; x++)
                {
                    for (int l = 0; l < 4; l++)
                    {
                        int index = (((y * 16) + x) * 4) + l;
                        ids[y, x, l] = textureIds is { Length: >= 1024 } ? textureIds[index] : 0;
                        mask[y, x, l] = layerMask is { Length: >= 1024 }
                            ? layerMask[index] > 0.5f
                            : ids[y, x, l] != 0;
                    }
                }
            }

            var hole = new bool[16, 16];
            var mcnkFlags = new int[16, 16];
            var areaIds = new int[16, 16];
            for (int y = 0; y < 16; y++)
            {
                for (int x = 0; x < 16; x++)
                {
                    int index = (y * 16) + x;
                    hole[y, x] = holes is { Length: >= 256 } && holes[index] != 0;
                    mcnkFlags[y, x] = flags is { Length: >= 256 } ? flags[index] : 0;
                    areaIds[y, x] = areas is { Length: >= 256 } ? areas[index] : 0;
                }
            }

            float[,,]? normalXyz = null;
            if (normals is { Length: 257 * 257 * 3 })
            {
                normalXyz = new float[257, 257, 3];
                for (int y = 0; y < 257; y++)
                    for (int x = 0; x < 257; x++)
                        for (int c = 0; c < 3; c++)
                            normalXyz[y, x, c] = normals[(((y * 257) + x) * 3) + c];
            }

            var modelPlacements = mddf.Select(p => new AlphaModelPlacement(
                p.NameId, NameOf(modelNames, p.NameId), p.UniqueId, p.Position, p.Rotation, p.Scale)).ToList();
            var worldPlacements = modf.Select(p => new AlphaWorldModelPlacement(
                p.NameId, NameOf(worldModelNames, p.NameId), p.UniqueId, p.Position, p.Rotation,
                p.BoundsMin, p.BoundsMax, p.Flags)).ToList();

            var tile = new AlphaTileData(
                $"archive://{revId}/{map}/{tileX}_{tileY}",
                heightmap, mcal, ids, mask, hole, textureNames,
                modelPlacements, worldPlacements, BuildLiquids(archive, revId, map, tileX, tileY, mcnkFlags),
                mcnrNormalXyz: normalXyz, areaIds: areaIds, mcnkFlags16: mcnkFlags);

            LkAdtData lk = AlphaToLkConverter.ConvertTile(tile, tileX, tileY);
            byte[] bytes = LkAdtWriter.Build(lk);
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(output))!);
            File.WriteAllBytes(output, bytes);
            StructuralValidationResult validation = AdtStructuralValidator.Validate(
                bytes, bytes, $"{map}_{tileX}_{tileY}");

            float min = float.MaxValue, max = float.MinValue;
            foreach (float h in heights)
            {
                if (float.IsNaN(h) || float.IsInfinity(h)) continue;
                min = MathF.Min(min, h);
                max = MathF.Max(max, h);
            }
            return new AlphaTransferResult(true, null, bytes.Length, lk.Chunks.Count, validation.Valid,
                validation.Violations, mcal is not null, ids.Length > 0,
                modelPlacements.Count > 0 || worldPlacements.Count > 0,
                modelPlacements.Count, worldPlacements.Count,
                min == float.MaxValue ? 0 : min, max == float.MinValue ? 0 : max);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return Fail(e.Message);
        }
    }

    private static AlphaTransferResult Fail(string error) =>
        new(false, $"alpha-donor-transfer: {error}", 0, 0, false, [], false, false, false, 0, 0, 0, 0);

    private static string NameOf(IReadOnlyList<string> names, int id) =>
        id >= 0 && id < names.Count ? names[id] : $"unknown_{id}";

    private static List<AlphaLiquidChunk> BuildLiquids(
        string archive, string revId, string map, int tileX, int tileY, int[,] mcnkFlags)
    {
        var result = new List<AlphaLiquidChunk>();
        var present = DonorArchiveReader.ReadSignal(
            archive, revId, map, "liquid_present", tileX, tileY) as byte[];
        var heights = DonorArchiveReader.ReadSignal(
            archive, revId, map, "liquid_height", tileX, tileY) as float[];
        var types = DonorArchiveReader.ReadSignal(
            archive, revId, map, "liquid_type_256", tileX, tileY) as byte[];
        if (present is null || present.Length < 256 * 81) return result;

        for (int chunk = 0; chunk < 256; chunk++)
        {
            int baseIndex = chunk * 81;
            bool any = false;
            float min = float.MaxValue, max = float.MinValue;
            var chunkHeights = new float[81];
            for (int i = 0; i < 81; i++)
            {
                float h = heights is { Length: >= 20736 } ? heights[baseIndex + i] : 0f;
                chunkHeights[i] = h;
                if (present[baseIndex + i] == 0 || float.IsNaN(h)) continue;
                any = true;
                min = MathF.Min(min, h);
                max = MathF.Max(max, h);
            }
            if (!any) continue;
            int cx = chunk % 16, cy = chunk / 16;
            byte type = types is { Length: >= 20736 } ? types[baseIndex] : (byte)0;
            result.Add(new AlphaLiquidChunk(chunk, cx, cy,
                min == float.MaxValue ? 0 : min, max == float.MinValue ? 0 : max,
                [type], (uint)mcnkFlags[cy, cx], chunkHeights));
        }
        return result;
    }
}
