using System.Globalization;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Spec 321 T013: stage a qualified early-era (0.5.3) Alpha WDT donor tile into the development
/// map as an LK ADT. The donor tile is read from the monolithic Alpha WDT through the frozen
/// <see cref="MpqArchiveCatalog"/> + <see cref="AlphaWdtReader"/>, converted with the native
/// 1024x1024 alpha pack and <c>[cx, cy]</c> layer indexing, then rebased from the donor tile
/// frame to the target tile frame: MCNK positions via
/// <see cref="LkAdtWriter.RelocateMcnkPositions"/> and placements/WMO bounds via
/// <see cref="AdtPlacementEditor.Apply"/>.
/// </summary>
internal static class DevelopmentAlphaDonorTransferSupport
{
    private const float TileSize = 1600f / 3f;

    private const string Usage =
        "development-alpha-donor-transfer --client-root <dir> --map <donor map> " +
        "--donor-tile <x>_<y> --target-tile <x>_<y> --out <out dir> " +
        "[--map-name <target map name>]";

    internal sealed record TransferSummary(
        string Verb,
        string DonorMap,
        int DonorTileX,
        int DonorTileY,
        int TargetTileX,
        int TargetTileY,
        int OffsetX,
        int OffsetY,
        float TranslationX,
        float TranslationY,
        string Output,
        int Bytes,
        string Sha256,
        int Chunks,
        int Mddf,
        int Modf,
        bool Valid,
        IReadOnlyList<string> Issues);

    public static int Run(string[] args)
    {
        string? clientRoot = null, map = null, donorTile = null, targetTile = null, outDir = null;
        string mapName = "development";
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--client-root": clientRoot = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--donor-tile": donorTile = Next(args, ref i); break;
                case "--target-tile": targetTile = Next(args, ref i); break;
                case "--out": outDir = Next(args, ref i); break;
                case "--map-name": mapName = Next(args, ref i) ?? mapName; break;
                default:
                    Console.Error.WriteLine($"development-alpha-donor-transfer: unknown option {args[i]}");
                    Console.Error.WriteLine(Usage);
                    return 2;
            }
        }

        if (string.IsNullOrWhiteSpace(clientRoot) || string.IsNullOrWhiteSpace(map) ||
            string.IsNullOrWhiteSpace(donorTile) || string.IsNullOrWhiteSpace(targetTile) ||
            string.IsNullOrWhiteSpace(outDir))
        {
            Console.Error.WriteLine(Usage);
            return 2;
        }

        if (!TryParseTile(donorTile!, out int donorX, out int donorY) ||
            !TryParseTile(targetTile!, out int targetX, out int targetY))
        {
            Console.Error.WriteLine("development-alpha-donor-transfer: --donor-tile and --target-tile must be x_y");
            return 2;
        }

        try
        {
            TransferSummary summary = Transfer(
                clientRoot!, map!, donorX, donorY, targetX, targetY, outDir!, mapName);
            Console.WriteLine(JsonSerializer.Serialize(summary, new JsonSerializerOptions { WriteIndented = true }));
            return summary.Valid ? 0 : 1;
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"development-alpha-donor-transfer: {e.Message}");
            return 2;
        }
    }

    internal static TransferSummary Transfer(
        string clientRoot, string donorMap, int donorX, int donorY,
        int targetX, int targetY, string outDir, string mapName)
    {
        using var catalog = new MpqArchiveCatalog();
        catalog.LoadArchives([clientRoot]);

        string wdtPath = $"World\\Maps\\{donorMap}\\{donorMap}.wdt";
        byte[]? wdtBytes = catalog.ReadFile(wdtPath);
        if (wdtBytes is null || wdtBytes.Length == 0)
            throw new InvalidDataException($"donor WDT not found: {wdtPath}");
        if (!AlphaWdtReader.IsAlphaWdt(wdtBytes))
            throw new InvalidDataException($"donor WDT is not an Alpha WDT: {wdtPath}");
        if (!AlphaWdtReader.TryReadTile(wdtBytes, donorX, donorY, wdtPath, out AlphaTileData? tile) || tile is null)
            throw new InvalidDataException($"donor tile {donorMap}_{donorX}_{donorY} not found in {wdtPath}");

        // Convert in the donor's own coordinates so the MCNK positions and placement frame are
        // internally consistent, then rebase the whole tile to the target.
        LkAdtData lk = AlphaToLkConverter.ConvertTile(tile, donorX, donorY);
        byte[] sourceFrame = LkAdtWriter.Build(lk);
        byte[] relocated = LkAdtWriter.RelocateMcnkPositions(sourceFrame, targetX, targetY);

        int offsetX = targetX - donorX;
        int offsetY = targetY - donorY;
        (float translationX, float translationY) =
            PhaseCompositionPolicy.TileOffsetToWorldTranslation(offsetX, offsetY, TileSize);
        var translation = new Vector3(translationX, translationY, 0f);

        string output = Path.Combine(outDir, "World", "Maps", mapName, $"{mapName}_{targetX}_{targetY}.adt");
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(output))!);

        AdtPlacementCatalog placements = ReadPlacements(relocated, output);
        var edits = new List<AdtPlacementEdit>(
            placements.ModelPlacements.Count + placements.WorldModelPlacements.Count);
        for (int i = 0; i < placements.ModelPlacements.Count; i++)
        {
            AdtModelPlacement placement = placements.ModelPlacements[i];
            edits.Add(new AdtPlacementMoveEdit(
                AdtPlacementKind.Model, i, placement.UniqueId, placement.Position + translation));
        }
        for (int i = 0; i < placements.WorldModelPlacements.Count; i++)
        {
            AdtWorldModelPlacement placement = placements.WorldModelPlacements[i];
            edits.Add(new AdtPlacementMoveEdit(
                AdtPlacementKind.WorldModel, i, placement.UniqueId, placement.Position + translation));
        }

        byte[] finalBytes = edits.Count > 0
            ? AdtPlacementEditor.Apply(relocated, output, edits).Bytes
            : relocated;

        File.WriteAllBytes(output, finalBytes);

        StructuralValidationResult validation = AdtStructuralValidator.Validate(
            finalBytes, finalBytes, $"{mapName}_{targetX}_{targetY}");
        return new TransferSummary(
            "development-alpha-donor-transfer",
            donorMap, donorX, donorY, targetX, targetY,
            offsetX, offsetY, translationX, translationY,
            output, finalBytes.Length, Sha256(finalBytes),
            lk.Chunks.Count, placements.ModelPlacements.Count, placements.WorldModelPlacements.Count,
            validation.Valid, validation.Violations);
    }

    private static AdtPlacementCatalog ReadPlacements(byte[] adtBytes, string sourcePath)
    {
        using var stream = new MemoryStream(adtBytes, writable: false);
        MapFileSummary summary = MapFileSummaryReader.Read(stream, sourcePath);
        return AdtPlacementReader.Read(stream, summary);
    }

    private static bool TryParseTile(string token, out int tileX, out int tileY)
    {
        tileX = 0;
        tileY = 0;
        string[] parts = token.Split('_');
        return parts.Length == 2 &&
               int.TryParse(parts[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out tileX) &&
               int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out tileY);
    }

    private static string Sha256(byte[] bytes) =>
        Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();

    private static string? Next(string[] args, ref int i) => ++i < args.Length ? args[i] : null;
}
