using System.Globalization;
using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// <c>inspect minimap-to-adt</c>: one shot, image in → ADT out. Reads the 257×257
/// height NPZ produced by the minimap→height correlation model, writes a blank LK
/// ADT, patches the terrain from the height field, and bakes MCCV from the minimap.
/// </summary>
internal static class MinimapToAdtSupport
{
    private const string Usage =
        "minimap-to-adt --minimap <png> --height <npz> --tile-x <x> --tile-y <y> --out <adt> " +
        "[--map-name <name>]";

    public static int Run(string[] args)
    {
        string? minimap = null, height = null, outPath = null;
        int tileX = -1, tileY = -1;
        string mapName = "development";
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--minimap": minimap = Next(args, ref i); break;
                case "--height": height = Next(args, ref i); break;
                case "--tile-x":
                    int.TryParse(Next(args, ref i), NumberStyles.Integer, CultureInfo.InvariantCulture, out tileX);
                    break;
                case "--tile-y":
                    int.TryParse(Next(args, ref i), NumberStyles.Integer, CultureInfo.InvariantCulture, out tileY);
                    break;
                case "--out": outPath = Next(args, ref i); break;
                case "--map-name": mapName = Next(args, ref i) ?? mapName; break;
                default:
                    Console.Error.WriteLine($"minimap-to-adt: unknown option {args[i]}");
                    Console.Error.WriteLine(Usage);
                    return 2;
            }
        }

        if (string.IsNullOrWhiteSpace(minimap) || string.IsNullOrWhiteSpace(height) ||
            string.IsNullOrWhiteSpace(outPath) || tileX < 0 || tileY < 0)
        {
            Console.Error.WriteLine(Usage);
            return 2;
        }

        try
        {
            float[,] height257 = HeightNpzReader.ReadHeight257(height);
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outPath))!);
            string blank = outPath + ".blank.tmp";
            File.WriteAllBytes(blank, LkAdtWriter.Build(BlankAdtFactory.CreateBlank(mapName, tileX, tileY)));
            var warnings = new List<string>();
            string staged = outPath + ".terrain.tmp";
            MuseumPm4MapMerger.PatchTileTerrainFromHeight257(blank, height257, staged, warnings);
            MccvBakeTileResult bake = MccvMinimapBaker.BakeTileFile(
                staged, minimap, outPath, MccvBrightnessMode.Full, warnings);
            if (!bake.Baked)
                File.Copy(staged, outPath, overwrite: true);
            if (File.Exists(staged)) File.Delete(staged);
            if (File.Exists(blank)) File.Delete(blank);

            byte[] bytes = File.ReadAllBytes(outPath);
            StructuralValidationResult validation = AdtStructuralValidator.Validate(
                bytes, bytes, $"{mapName}_{tileX}_{tileY}");
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                verb = "minimap-to-adt",
                tile = $"{tileX}_{tileY}",
                output = outPath,
                bytes = bytes.Length,
                mccv = bake.Baked,
                valid = validation.Valid,
                issues = validation.Violations,
                warnings,
            }));
            return validation.Valid ? 0 : 1;
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"minimap-to-adt: {e.Message}");
            return 2;
        }
    }

    private static string? Next(string[] args, ref int i) => ++i < args.Length ? args[i] : null;
}
