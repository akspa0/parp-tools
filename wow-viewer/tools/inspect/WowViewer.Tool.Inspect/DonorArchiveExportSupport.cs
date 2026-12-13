using System.Buffers.Binary;
using System.Numerics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using WowViewer.Core.IO.Blp;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WowViewer.Core.Terrain;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Spec 316 T012: export a client's map data as <c>donor-stream-v1</c> frames.
/// The C# side only decodes client data; it never opens the Zarr archive (FR09).
/// </summary>
internal static class DonorArchiveExportSupport
{
    private const string StreamVersion = "donor-stream-v1";
    private static readonly byte[] Magic = "D316"u8.ToArray();
    private static readonly byte[] Sentinel = "ENDS"u8.ToArray();

    // A12 (contracts/signal-requirements.md): the 33 required kinds. This mirrors
    // Python's REQUIRED_KINDS. The exporter emits what the source carries; an
    // era-gated kind is recorded absent with a named reason, never fabricated.
    private static readonly string[] RequiredKinds =
    [
        // Terrain / geometry (11)
        "mcvt", "base_height", "mcnr", "height_257", "normal_xyz",
        "mcnk_flags_16", "hole_mask_16", "area_id_16", "wdt_flags",
        "mfbo_flight_bounds", "mcrf",
        // Textures / layers (7)
        "mcly_texture_ids", "mcly_layer_mask", "alpha_256", "mccv_rgb",
        "mtex_texture_paths", "mmdx", "mwmo",
        // Liquid (4)
        "liquid_present", "liquid_height", "liquid_type_256", "liquid_instances",
        // WDL (2)
        "wdl_outer_17", "wdl_inner_16",
        // Minimap (1)
        "minimap_rgb",
        // Objects / placements (2)
        "mddf", "modf",
        // PM4 (3)
        "pm4_mprr", "pm4_mprl", "pm4_provenance",
        // Custody (3)
        "raw_adt", "raw_wdl", "raw_wdt",
    ];

    // Whole-WDT custody stays opt-in: a WDT can exceed the 512 MiB frame cap.
    // raw_adt is default-on for ADTs (A2 ground truth).
    private static readonly HashSet<string> OptInCustody =
        new(["raw_wdl", "raw_wdt"], StringComparer.OrdinalIgnoreCase);

    // Mirrors contracts.py SIGNAL_SPECS dtype/shape for the required kinds. The
    // store validates dtype even on absent frames, so a named reason must carry
    // the kind's real layout rather than a generic bytes/[0].
    private static readonly Dictionary<string, (string Dtype, int[] Shape)> RequiredKindLayout =
        new(StringComparer.OrdinalIgnoreCase)
        {
            ["mcvt"] = ("float32", [145]),
            ["base_height"] = ("float32", [1]),
            ["mcnr"] = ("uint8", [448]),
            ["height_257"] = ("float32", [257, 257]),
            ["normal_xyz"] = ("float32", [257, 257, 3]),
            ["mcnk_flags_16"] = ("int32", [16, 16]),
            ["hole_mask_16"] = ("uint16", [16, 16]),
            ["area_id_16"] = ("int32", [16, 16]),
            ["wdt_flags"] = ("int32", [1]),
            ["mfbo_flight_bounds"] = ("int32", [2, 3, 3]),
            ["mcrf"] = ("bytes", [0]),
            ["mcly_texture_ids"] = ("int32", [16, 16, 4]),
            ["mcly_layer_mask"] = ("float32", [16, 16, 4]),
            ["alpha_256"] = ("float32", [256, 256, 4]),
            ["mccv_rgb"] = ("uint8", [257, 257, 3]),
            ["mtex_texture_paths"] = ("bytes", [0]),
            ["mmdx"] = ("bytes", [0]),
            ["mwmo"] = ("bytes", [0]),
            ["liquid_present"] = ("uint8", [81]),
            ["liquid_height"] = ("float32", [81]),
            ["liquid_type_256"] = ("uint8", [81]),
            ["liquid_instances"] = ("bytes", [0]),
            ["wdl_outer_17"] = ("float32", [17, 17]),
            ["wdl_inner_16"] = ("float32", [16, 16]),
            ["minimap_rgb"] = ("uint8", [256, 256, 3]),
            ["mddf"] = ("bytes", [0]),
            ["modf"] = ("bytes", [0]),
            ["pm4_mprr"] = ("bytes", [0]),
            ["pm4_mprl"] = ("bytes", [0]),
            ["pm4_provenance"] = ("bytes", [0]),
            ["raw_adt"] = ("bytes", [0]),
            ["raw_wdl"] = ("bytes", [0]),
            ["raw_wdt"] = ("bytes", [0]),
        };

    // MCSH is deliberately not harvested: the operator does not use it in any
    // downstream consumer. The signal stays registered for old archives, but new
    // exports do not emit it.
    private static readonly string[] LkDefaultKinds =
    [
        "mcvt", "base_height", "mcnr", "normal_xyz", "normal_mask", "mcnr_mask_257",
        "mcnk_flags_16", "hole_mask_16",
        "area_id_16", "wdt_flags", "mfbo_flight_bounds", "mcly_texture_ids",
        "mcly_layer_mask", "alpha_256", "mccv_rgb", "mtex_texture_paths",
        "mmdx", "mwmo", "mddf", "modf", "mcrf", "liquid_present",
        "liquid_height", "liquid_type_256", "liquid_instances",
        "pm4_mprr", "pm4_mprl", "wdl_outer_17", "wdl_inner_16",
    ];

    private static readonly string[] AlphaDefaultKinds =
    [
        "height_257", "normal_xyz", "shadow_mask", "mcnk_flags_16",
        "hole_mask_16", "area_id_16", "wdt_flags", "mfbo_flight_bounds",
        "mcly_texture_ids", "mcly_layer_mask", "alpha_256",
        "mtex_texture_paths", "mmdx", "mwmo", "mddf", "modf", "mcrf",
        "liquid_present", "liquid_height", "liquid_type_256",
        "liquid_instances", "pm4_mprr", "pm4_mprl", "wdl_outer_17",
        "wdl_inner_16",
    ];

    private static readonly string[] RawKinds = ["raw_adt", "raw_wdl", "raw_wdt"];

    public static int Run(string[] args)
    {
        string? clientRoot = null, buildId = null, mapsValue = "all", tilesValue = null;
        string? kindsValue = null, outFrames = "-", outSummary = null;
        string sourceMode = "auto";
        int workers = Math.Min(8, Environment.ProcessorCount);
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--client-root": clientRoot = Next(args, ref i); break;
                case "--build-id": buildId = Next(args, ref i); break;
                case "--maps": mapsValue = Next(args, ref i) ?? "all"; break;
                case "--tiles": tilesValue = Next(args, ref i); break;
                case "--kinds": kindsValue = Next(args, ref i); break;
                case "--source": sourceMode = Next(args, ref i) ?? "auto"; break;
                case "--workers":
                    if (!int.TryParse(Next(args, ref i), out workers) || workers < 1)
                    {
                        Console.Error.WriteLine("donor-archive-export: --workers must be a positive integer");
                        return 2;
                    }
                    break;
                case "--out-frames": outFrames = Next(args, ref i) ?? "-"; break;
                case "--out-summary": outSummary = Next(args, ref i); break;
                default:
                    Console.Error.WriteLine($"donor-archive-export: unknown option {args[i]}");
                    return 2;
            }
        }

        if (string.IsNullOrWhiteSpace(clientRoot) || string.IsNullOrWhiteSpace(buildId))
        {
            Console.Error.WriteLine(
                "donor-archive-export --client-root <root> --build-id <build> " +
                "[--maps all|<csv>] [--tiles x_y,...] [--kinds required|all|<csv>] " +
                "[--source auto|loose|mpq] [--workers N] " +
                "[--out-frames -|<file>] [--out-summary <file>]");
            return 2;
        }
        if (sourceMode is not ("auto" or "loose" or "mpq"))
        {
            Console.Error.WriteLine("donor-archive-export: --source must be auto, loose or mpq");
            return 2;
        }

        try
        {
            var started = DateTime.UtcNow;
            var summary = Export(clientRoot, buildId, mapsValue, tilesValue, kindsValue,
                sourceMode, workers, outFrames);
            summary["wall_clock_s"] = Math.Round((DateTime.UtcNow - started).TotalSeconds, 3);
            string json = JsonSerializer.Serialize(summary, JsonOptions);
            if (!string.IsNullOrWhiteSpace(outSummary))
            {
                Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outSummary))!);
                File.WriteAllText(outSummary, json);
            }
            Console.WriteLine(json);
            return 0;
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            Console.Error.WriteLine($"donor-archive-export: {e}");
            return 2;
        }
    }

    private static Dictionary<string, object?> Export(
        string clientRoot, string buildId, string mapsValue, string? tilesValue,
        string? kindsValue, string sourceMode, int workers, string outFrames)
    {
        string era = EraProfile(buildId);
        string[] defaultKinds = era == "alpha-0.5.3" ? AlphaDefaultKinds : LkDefaultKinds;
        HashSet<string> kinds = ParseKinds(kindsValue, defaultKinds);
        HashSet<string>? maps = mapsValue == "all"
            ? null
            : new HashSet<string>(mapsValue.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
                StringComparer.OrdinalIgnoreCase);
        HashSet<(int X, int Y)>? tiles = ParseTiles(tilesValue);

        using var reader = new ClientSourceReader(clientRoot, sourceMode);
        using Stream stream = outFrames == "-"
            ? Console.OpenStandardOutput()
            : File.Create(outFrames);
        var writer = new FrameWriter(stream, buildId, era);

        var mapNames = reader.MapNames(maps).ToArray();
        int tileCount = 0;
        foreach (string map in mapNames)
        {
            byte[]? wdtBytes = reader.Read($@"World\Maps\{map}\{map}.wdt");
            byte[]? wdlBytes = reader.Read($@"World\Maps\{map}\{map}.wdl");
            WdlSummary? wdl = null;
            if (wdlBytes is { Length: > 0 })
            {
                try { wdl = WdlSummaryReader.Read(new MemoryStream(wdlBytes), $"{map}.wdl"); }
                catch (InvalidDataException) { wdl = null; }
            }

            if (kinds.Contains("raw_wdt") && wdtBytes is { Length: > 0 })
                writer.WriteBlob(map, -1, -1, "raw_wdt", wdtBytes,
                    $@"world/maps/{map}/{map}.wdt", Digest(wdtBytes), "wdt");
            if (kinds.Contains("raw_wdl") && wdlBytes is { Length: > 0 })
                writer.WriteBlob(map, -1, -1, "raw_wdl", wdlBytes,
                    $@"world/maps/{map}/{map}.wdl", Digest(wdlBytes), "wdl");

            // Alpha 0.5.3 stores every tile inside the WDT; there are no loose ADTs to
            // enumerate. Read the WDT's MAIN table instead.
            if (era == "alpha-0.5.3")
            {
                if (wdtBytes is { Length: > 0 })
                {
                    string alphaSourcePath = $@"world/maps/{map}/{map}.wdt";
                    string alphaSourceSha = Digest(wdtBytes);
                    foreach ((int x, int y) in AlphaWdtReader.ReadExistingTiles(wdtBytes)
                        .OrderBy(static t => t.X).ThenBy(static t => t.Y))
                    {
                        if (tiles is not null && !tiles.Contains((x, y)))
                            continue;
                        tileCount++;
                        if (kinds.Contains("wdt_flags"))
                            writer.WriteGrid(map, x, y, "wdt_flags", "int32", [1],
                                Ints([ReadMphdFlags(wdtBytes)]), alphaSourcePath, alphaSourceSha);
                        ExportAlpha(writer, reader, map, x, y, wdtBytes, wdtBytes,
                            alphaSourcePath, alphaSourceSha, kinds, wdl);
                        WriteMinimap(writer, reader, map, x, y, alphaSourcePath, alphaSourceSha, kinds);
                        RecordUnwrittenRequired(writer, map, x, y, alphaSourcePath, alphaSourceSha, kinds);
                    }
                }
                continue;
            }

            foreach (var tile in DonorTileInventory.Enumerate([map], reader.Exists))
            {
                if (tiles is not null && !tiles.Contains((tile.X, tile.Y)))
                    continue;
                tileCount++;
                string sourcePath = tile.Path.Replace('\\', '/').ToLowerInvariant();
                byte[]? rootBytes = reader.Read(tile.Path);
                if (rootBytes is not { Length: > 0 })
                {
                    writer.WriteAbsent(map, tile.X, tile.Y, -1, -1, "mcvt", "float32",
                        [145], sourcePath, "", "adt_missing");
                    RecordUnwrittenRequired(writer, map, tile.X, tile.Y, sourcePath, "", kinds);
                    continue;
                }
                string sourceSha = Digest(rootBytes);
                if (kinds.Contains("raw_adt"))
                    writer.WriteBlob(map, tile.X, tile.Y, "raw_adt", rootBytes,
                        sourcePath, sourceSha, "adt");
                if (kinds.Contains("wdt_flags"))
                    writer.WriteGrid(map, tile.X, tile.Y, "wdt_flags", "int32", [1],
                        Ints([ReadMphdFlags(wdtBytes)]), sourcePath, sourceSha);

                if (era == "alpha-0.5.3")
                {
                    ExportAlpha(writer, reader, map, tile.X, tile.Y, wdtBytes, rootBytes,
                        sourcePath, sourceSha, kinds, wdl);
                }
                else
                {
                    byte[]? tex0 = reader.Read($@"World\Maps\{map}\{map}_{tile.X}_{tile.Y}_tex0.adt");
                    byte[]? obj0 = reader.Read($@"World\Maps\{map}\{map}_{tile.X}_{tile.Y}_obj0.adt");
                    ExportLk(writer, reader, map, tile.X, tile.Y, rootBytes, tex0, obj0,
                        sourcePath, sourceSha, kinds, wdl);
                    WriteMinimap(writer, reader, map, tile.X, tile.Y, sourcePath, sourceSha, kinds);
                    RecordUnwrittenRequired(writer, map, tile.X, tile.Y, sourcePath, sourceSha, kinds);
                }
            }
        }

        writer.WriteSentinel();
        return new Dictionary<string, object?>
        {
            ["build_id"] = buildId,
            ["era_profile"] = era,
            ["maps"] = mapNames.Length,
            ["tiles"] = tileCount,
            ["workers"] = workers,
            ["frames"] = writer.Frames,
            ["by_kind"] = writer.ByKind,
            ["absent"] = writer.Absent,
            // A12: make the requested set explicit in the summary so a required-set
            // export is distinguishable from an explicit CSV or an "all" export.
            ["kind_set"] = string.IsNullOrWhiteSpace(kindsValue)
                ? "required"
                : kindsValue,
            ["kinds"] = kinds.OrderBy(static k => k, StringComparer.Ordinal).ToArray(),
            ["schema_version"] = "donor-archive-v1",
        };
    }

    /// <summary>
    /// A12 §7.2: a required kind the source tile does not carry is recorded absent
    /// with a named reason, never silently skipped. Called once per tile after all
    /// lanes have run, so coverage sees recorded-absent instead of not-harvested.
    /// </summary>
    internal static void RecordUnwrittenRequired(
        FrameWriter writer, string map, int tileX, int tileY,
        string sourcePath, string sourceSha, HashSet<string> kinds)
    {
        foreach (string kind in RequiredKinds)
        {
            if (writer.HasTileKind(map, tileX, tileY, kind))
                continue;
            bool requested = kinds.Contains(kind);
            // Opt-in custody is excluded from the default requested set, but it is
            // still a required kind: record why it was not written, never skip it.
            if (!requested && !OptInCustody.Contains(kind))
                continue;
            string reason = kind switch
            {
                "height_257" => "alpha_only_kind",
                "pm4_provenance" => "pm4_provenance_not_in_stream",
                "raw_wdl" or "raw_wdt" when !requested => "custody_opt_in",
                _ => "not_available_for_tile",
            };
            var (dtype, shape) = RequiredKindLayout[kind];
            writer.WriteAbsent(map, tileX, tileY, -1, -1, kind, dtype, shape,
                sourcePath, sourceSha, reason);
        }
    }

    private static void ExportLk(
        FrameWriter writer, ClientSourceReader reader, string map, int tileX, int tileY,
        byte[] rootBytes, byte[]? tex0, byte[]? obj0, string sourcePath, string sourceSha,
        HashSet<string> kinds, WdlSummary? wdl)
    {
        LkAdtData adt;
        try
        {
            adt = LkAdtReader.Read(rootBytes, tex0, obj0, tileX, tileY);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            writer.WriteAbsent(map, tileX, tileY, -1, -1, "mcvt", "float32", [145],
                sourcePath, sourceSha, $"decode_failed: {e.Message}");
            return;
        }

        var chunks = adt.Chunks.ToDictionary(c => (c.IndexY * 16) + c.IndexX);
        for (int index = 0; index < 256; index++)
        {
            int row = index / 16, col = index % 16;
            if (!chunks.TryGetValue(index, out LkMcnkData? chunk))
            {
                if (kinds.Contains("mcvt"))
                    writer.WriteAbsent(map, tileX, tileY, row, col, "mcvt", "float32",
                        [145], sourcePath, sourceSha, "chunk_missing");
                continue;
            }
            if (kinds.Contains("mcvt"))
            {
                if (chunk.Heights.Length == 145)
                    writer.WriteChunk(map, tileX, tileY, row, col, "mcvt", "float32",
                        [145], Floats(chunk.Heights), sourcePath, sourceSha,
                        chunk.AreaId, chunk.Flags, chunk.PosX, chunk.PosY, chunk.PosZ,
                        chunk.NLayers);
                else
                    writer.WriteAbsent(map, tileX, tileY, row, col, "mcvt", "float32",
                        [145], sourcePath, sourceSha, $"mcvt_size_{chunk.Heights.Length}");
            }
            if (kinds.Contains("base_height"))
                writer.WriteChunk(map, tileX, tileY, row, col, "base_height", "float32",
                    [1], Floats([chunk.BaseHeight]), sourcePath, sourceSha,
                    chunk.AreaId, chunk.Flags, chunk.PosX, chunk.PosY, chunk.PosZ,
                    chunk.NLayers);
            if (kinds.Contains("mcnr"))
            {
                if (chunk.Normals.Length == 448)
                    writer.WriteChunk(map, tileX, tileY, row, col, "mcnr", "uint8",
                        [448], chunk.Normals, sourcePath, sourceSha,
                        chunk.AreaId, chunk.Flags, chunk.PosX, chunk.PosY, chunk.PosZ,
                        chunk.NLayers);
                else
                    writer.WriteAbsent(map, tileX, tileY, row, col, "mcnr", "uint8",
                        [448], sourcePath, sourceSha, $"mcnr_size_{chunk.Normals.Length}");
            }
            if (kinds.Contains("mcsh"))
            {
                if (chunk.ShadowMap is { Length: 512 })
                    writer.WriteChunk(map, tileX, tileY, row, col, "mcsh", "uint8",
                        [512], chunk.ShadowMap, sourcePath, sourceSha,
                        chunk.AreaId, chunk.Flags, chunk.PosX, chunk.PosY, chunk.PosZ,
                        chunk.NLayers);
                else
                    writer.WriteAbsent(map, tileX, tileY, row, col, "mcsh", "uint8",
                        [512], sourcePath, sourceSha,
                        chunk.ShadowMap is null ? "mcsh_missing" : $"mcsh_size_{chunk.ShadowMap.Length}");
            }
            if (kinds.Contains("liquid_present") || kinds.Contains("liquid_height") ||
                kinds.Contains("liquid_type_256"))
            {
                (byte[] liquidPresent, float[] liquidHeights, byte[] liquidTypes) =
                    BuildLiquidCells(chunk.LiquidData);
                if (kinds.Contains("liquid_present"))
                    writer.WriteChunk(map, tileX, tileY, row, col, "liquid_present", "uint8",
                        [81], liquidPresent, sourcePath, sourceSha,
                        chunk.AreaId, chunk.Flags, chunk.PosX, chunk.PosY, chunk.PosZ,
                        chunk.NLayers);
                if (kinds.Contains("liquid_height"))
                    writer.WriteChunk(map, tileX, tileY, row, col, "liquid_height", "float32",
                        [81], Floats(liquidHeights), sourcePath, sourceSha,
                        chunk.AreaId, chunk.Flags, chunk.PosX, chunk.PosY, chunk.PosZ,
                        chunk.NLayers);
                if (kinds.Contains("liquid_type_256"))
                    writer.WriteChunk(map, tileX, tileY, row, col, "liquid_type_256", "uint8",
                        [81], liquidTypes, sourcePath, sourceSha,
                        chunk.AreaId, chunk.Flags, chunk.PosX, chunk.PosY, chunk.PosZ,
                        chunk.NLayers);
            }
        }

        // A12 T056: normals are required for every era. Alpha emits the decoded
        // grid in ExportAlpha; LK/Cata decode their raw MCNR here. The validity
        // masks are derived-optional and label real normals vs the neutral fallback.
        if (kinds.Contains("normal_xyz") || kinds.Contains("normal_mask") ||
            kinds.Contains("mcnr_mask_257"))
        {
            (float[] xyz, byte[] mask) = BuildLkNormalGrid(chunks);
            if (kinds.Contains("normal_xyz"))
                writer.WriteGrid(map, tileX, tileY, "normal_xyz", "float32", [257, 257, 3],
                    Floats(xyz), sourcePath, sourceSha);
            if (kinds.Contains("normal_mask"))
                writer.WriteGrid(map, tileX, tileY, "normal_mask", "bool", [257, 257],
                    mask, sourcePath, sourceSha, "derived:normal-validity");
            if (kinds.Contains("mcnr_mask_257"))
                writer.WriteGrid(map, tileX, tileY, "mcnr_mask_257", "bool", [257, 257],
                    mask, sourcePath, sourceSha, "derived:mcnr-validity");
        }
        if (kinds.Contains("mcnk_flags_16"))
            writer.WriteGrid(map, tileX, tileY, "mcnk_flags_16", "int32", [16, 16],
                Ints(Enumerable.Range(0, 256).Select(i =>
                    chunks.TryGetValue(i, out var c) ? c.Flags : 0)), sourcePath, sourceSha);
        if (kinds.Contains("hole_mask_16"))
            writer.WriteGrid(map, tileX, tileY, "hole_mask_16", "uint16", [16, 16],
                UShorts(Enumerable.Range(0, 256).Select(i =>
                    (ushort)(chunks.TryGetValue(i, out var c) ? c.HoleMask : 0))), sourcePath, sourceSha);
        if (kinds.Contains("area_id_16"))
            writer.WriteGrid(map, tileX, tileY, "area_id_16", "int32", [16, 16],
                Ints(Enumerable.Range(0, 256).Select(i =>
                    chunks.TryGetValue(i, out var c) ? c.AreaId : -1)), sourcePath, sourceSha);
        if (kinds.Contains("mfbo_flight_bounds"))
        {
            if (adt.MfboFlightBounds is not null)
                writer.WriteGrid(map, tileX, tileY, "mfbo_flight_bounds", "int32", [2, 3, 3],
                    Ints3D(adt.MfboFlightBounds), sourcePath, sourceSha);
            else
                writer.WriteAbsent(map, tileX, tileY, -1, -1, "mfbo_flight_bounds", "int32",
                    [2, 3, 3], sourcePath, sourceSha, "mfbo_missing");
        }
        if (kinds.Contains("mcly_texture_ids"))
            writer.WriteGrid(map, tileX, tileY, "mcly_texture_ids", "int32", [16, 16, 4],
                Ints(LayerIds(chunks)), sourcePath, sourceSha);
        if (kinds.Contains("mcly_layer_mask"))
            writer.WriteGrid(map, tileX, tileY, "mcly_layer_mask", "float32", [16, 16, 4],
                Floats(LayerMask(chunks)), sourcePath, sourceSha);
        if (kinds.Contains("alpha_256"))
        {
            float[]? alpha = BuildAlpha256(chunks);
            if (alpha is not null)
                writer.WriteGrid(map, tileX, tileY, "alpha_256", "float32", [256, 256, 4],
                    Floats(alpha), sourcePath, sourceSha);
            else
                writer.WriteAbsent(map, tileX, tileY, -1, -1, "alpha_256", "float32",
                    [256, 256, 4], sourcePath, sourceSha, "mcal_missing");
        }
        if (kinds.Contains("mccv_rgb"))
        {
            byte[]? mccv = BuildMccv257(chunks);
            if (mccv is not null)
                writer.WriteGrid(map, tileX, tileY, "mccv_rgb", "uint8", [257, 257, 3],
                    mccv, sourcePath, sourceSha);
            else
                writer.WriteAbsent(map, tileX, tileY, -1, -1, "mccv_rgb", "uint8",
                    [257, 257, 3], sourcePath, sourceSha, "mccv_missing");
        }
        if (kinds.Contains("mtex_texture_paths"))
        {
            byte[] rows = SerializeMtexRows(adt.TextureNames);
            writer.WriteRagged(map, tileX, tileY, "mtex_texture_paths",
                adt.TextureNames.Count, 0, rows, sourcePath, sourceSha);
        }
        if (kinds.Contains("mmdx"))
        {
            byte[] rows = SerializeMtexRows(adt.ModelNames);
            writer.WriteRagged(map, tileX, tileY, "mmdx",
                adt.ModelNames.Count, 0, rows, sourcePath, sourceSha);
        }
        if (kinds.Contains("mwmo"))
        {
            byte[] rows = SerializeMtexRows(adt.WorldModelNames);
            writer.WriteRagged(map, tileX, tileY, "mwmo",
                adt.WorldModelNames.Count, 0, rows, sourcePath, sourceSha);
        }
        if (kinds.Contains("mddf"))
        {
            byte[] rows = SerializeMddf(adt.ModelPlacements);
            writer.WriteRagged(map, tileX, tileY, "mddf",
                adt.ModelPlacements.Count, 36, rows, sourcePath, sourceSha);
        }
        if (kinds.Contains("modf"))
        {
            byte[] rows = SerializeModf(adt.WorldModelPlacements);
            writer.WriteRagged(map, tileX, tileY, "modf",
                adt.WorldModelPlacements.Count, 64, rows, sourcePath, sourceSha);
        }
        if (kinds.Contains("mcrf"))
            writer.WriteRagged(map, tileX, tileY, "mcrf", 256, 0,
                SerializeMcrf(chunks), sourcePath, sourceSha);
        if (kinds.Contains("liquid_instances"))
        {
            (int rows, byte[] payload) = SerializeLiquidInstances(chunks);
            writer.WriteRagged(map, tileX, tileY, "liquid_instances", rows, 0,
                payload, sourcePath, sourceSha);
        }

        WritePm4(writer, reader, map, tileX, tileY, sourcePath, sourceSha, kinds);
        WriteWdl(writer, map, tileX, tileY, sourcePath, sourceSha, kinds, wdl);
    }

    /// <summary>
    /// Flatten a chunk's MH2O/MCLQ layers into the 9x9 (81-cell) liquid grid.
    /// Absent cells are present=0, height=0, type=0. Heights must stay finite:
    /// the A2 gate rejects NaN payloads, and ``liquid_present`` already marks
    /// which cells are real.
    /// </summary>
    private static (byte[] Present, float[] Heights, byte[] Types) BuildLiquidCells(
        AdtLiquidChunk? liquid)
    {
        var present = new byte[81];
        var heights = new float[81];
        var types = new byte[81];
        if (liquid is not { Layers.Count: > 0 })
            return (present, heights, types);

        foreach (AdtLiquidLayer layer in liquid.Layers)
        {
            for (int vy = 0; vy <= 8; vy++)
            {
                for (int vx = 0; vx <= 8; vx++)
                {
                    if (vx < layer.XOffset || vx > layer.XOffset + layer.Width ||
                        vy < layer.YOffset || vy > layer.YOffset + layer.Height)
                        continue;
                    int cell = (vy * 9) + vx;
                    present[cell] = 1;
                    types[cell] = (byte)Math.Min(255, (int)layer.LiquidTypeId);
                    int localX = vx - layer.XOffset;
                    int localY = vy - layer.YOffset;
                    int index = (localY * (layer.Width + 1)) + localX;
                    heights[cell] = layer.Heights is { Length: > 0 } && index < layer.Heights.Length
                        ? layer.Heights[index]
                        : layer.MinHeight;
                }
            }
        }
        return (present, heights, types);
    }

    /// <summary>
    /// Alpha MCLQ liquid: one 81-cell grid per chunk from the tile's liquid chunks.
    /// Absent chunks are present=0, height=0, type=0.
    /// </summary>
    private static (byte[] Present, float[] Heights, byte[] Types) BuildAlphaLiquidCells(
        AlphaTileData data, int chunkIndex, int row, int col)
    {
        var present = new byte[81];
        var heights = new float[81];
        var types = new byte[81];
        AlphaLiquidChunk? liquid = data.LiquidChunks?
            .FirstOrDefault(l => l.ChunkIndex == chunkIndex);
        if (liquid is null)
            return (present, heights, types);

        int type = data.MclqTypeMask is not null ? data.MclqTypeMask[row, col] : 0;
        float fallback = float.IsFinite(liquid.MinHeight) &&
            liquid.MinHeight is > -100000f and < 100000f
            ? liquid.MinHeight
            : 0f;
        for (int i = 0; i < 81; i++)
        {
            present[i] = 1;
            float h = liquid.Heights is { Length: >= 81 } ? liquid.Heights[i] : fallback;
            // Alpha MCLQ can carry float.MaxValue sentinels for absent vertices.
            heights[i] = float.IsFinite(h) && h is > -100000f and < 100000f ? h : fallback;
            types[i] = (byte)Math.Clamp(type, 0, 255);
        }
        return (present, heights, types);
    }

    private static byte[] SerializeMtexRows(IReadOnlyList<string> names)
    {
        using var ms = new MemoryStream();
        foreach (string name in names)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(name);
            ms.Write(BitConverter.GetBytes((uint)bytes.Length));
            ms.Write(bytes);
        }
        return ms.ToArray();
    }

    private static byte[] SerializeMddf(IReadOnlyList<LkMddfEntry> placements)
    {
        byte[] data = new byte[placements.Count * 36];
        for (int i = 0; i < placements.Count; i++)
        {
            LkMddfEntry p = placements[i];
            int off = i * 36;
            BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(off), p.NameId);
            BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(off + 4), p.UniqueId);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 8), 17066.666f - p.Position.Y);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 12), p.Position.Z);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 16), 17066.666f - p.Position.X);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 20), p.Rotation.X);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 24), p.Rotation.Z);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 28), p.Rotation.Y);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 32), (ushort)MathF.Round(p.Scale * 1024f));
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 34), 0);
        }
        return data;
    }

    private static byte[] SerializeModf(IReadOnlyList<LkModfEntry> placements)
    {
        byte[] data = new byte[placements.Count * 64];
        for (int i = 0; i < placements.Count; i++)
        {
            LkModfEntry p = placements[i];
            int off = i * 64;
            BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(off), p.NameId);
            BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(off + 4), p.UniqueId);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 8), 17066.666f - p.Position.Y);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 12), p.Position.Z);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 16), 17066.666f - p.Position.X);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 20), p.Rotation.X);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 24), p.Rotation.Z);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 28), p.Rotation.Y);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 32), 17066.666f - p.BoundsMax.Y);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 36), p.BoundsMin.Z);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 40), 17066.666f - p.BoundsMax.X);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 44), 17066.666f - p.BoundsMin.Y);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 48), p.BoundsMax.Z);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 52), 17066.666f - p.BoundsMin.X);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 56), p.Flags);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 58), p.DoodadSet);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 60), p.NameSet);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 62), (ushort)MathF.Round(p.Scale * 1024f));
        }
        return data;
    }

    private static byte[] SerializeAlphaMddf(
        IReadOnlyList<AlphaModelPlacement> placements, IReadOnlyList<string> names)
    {
        var index = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < names.Count; i++)
            index[names[i]] = i;

        byte[] data = new byte[placements.Count * 36];
        for (int i = 0; i < placements.Count; i++)
        {
            AlphaModelPlacement p = placements[i];
            int off = i * 36;
            BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(off),
                index.TryGetValue(p.ModelPath, out int id) ? id : 0);
            BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(off + 4), p.UniqueId);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 8), 17066.666f - p.Position.Y);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 12), p.Position.Z);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 16), 17066.666f - p.Position.X);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 20), p.Rotation.X);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 24), p.Rotation.Z);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 28), p.Rotation.Y);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 32), (ushort)MathF.Round(p.Scale * 1024f));
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 34), 0);
        }
        return data;
    }

    private static byte[] SerializeAlphaModf(
        IReadOnlyList<AlphaWorldModelPlacement> placements, IReadOnlyList<string> names)
    {
        var index = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < names.Count; i++)
            index[names[i]] = i;

        byte[] data = new byte[placements.Count * 64];
        for (int i = 0; i < placements.Count; i++)
        {
            AlphaWorldModelPlacement p = placements[i];
            int off = i * 64;
            BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(off),
                index.TryGetValue(p.ModelPath, out int id) ? id : 0);
            BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(off + 4), p.UniqueId);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 8), 17066.666f - p.Position.Y);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 12), p.Position.Z);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 16), 17066.666f - p.Position.X);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 20), p.Rotation.X);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 24), p.Rotation.Z);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 28), p.Rotation.Y);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 32), 17066.666f - p.BoundsMax.Y);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 36), p.BoundsMin.Z);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 40), 17066.666f - p.BoundsMax.X);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 44), 17066.666f - p.BoundsMin.Y);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 48), p.BoundsMax.Z);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 52), 17066.666f - p.BoundsMin.X);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 56), p.Flags);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 58), 0);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 60), 0);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 62), 1024);
        }
        return data;
    }

    /// <summary>
    /// A8 variable-row table: each row is <c>uint32 length</c> followed by the row bytes.
    /// </summary>
    private static byte[] WriteVariableRows(IReadOnlyList<byte[]> rows)
    {
        using var ms = new MemoryStream();
        foreach (byte[] row in rows)
        {
            ms.Write(BitConverter.GetBytes((uint)row.Length));
            ms.Write(row);
        }
        return ms.ToArray();
    }

    /// <summary>
    /// Per-chunk MCRF refs as 256 variable-length rows:
    /// <c>uint32 doodadCount, uint32 wmoCount, int32[doodadCount], int32[wmoCount]</c>.
    /// </summary>
    private static byte[] SerializeMcrf(Dictionary<int, LkMcnkData> chunks)
    {
        var rows = new List<byte[]>(256);
        for (int index = 0; index < 256; index++)
        {
            IReadOnlyList<int> doodads = chunks.TryGetValue(index, out LkMcnkData? chunk)
                ? chunk.DoodadRefs
                : Array.Empty<int>();
            IReadOnlyList<int> wmos = chunks.TryGetValue(index, out LkMcnkData? chunk2)
                ? chunk2.WorldModelRefs
                : Array.Empty<int>();
            using var row = new MemoryStream();
            row.Write(BitConverter.GetBytes((uint)doodads.Count));
            row.Write(BitConverter.GetBytes((uint)wmos.Count));
            foreach (int reference in doodads)
                row.Write(BitConverter.GetBytes(reference));
            foreach (int reference in wmos)
                row.Write(BitConverter.GetBytes(reference));
            rows.Add(row.ToArray());
        }
        return WriteVariableRows(rows);
    }

    /// <summary>
    /// Multi-layer MH2O instances, one variable-length row per layer:
    /// <c>u8 chunkRow, u8 chunkCol, u8 xOffset, u8 yOffset, u8 width, u8 height,
    /// u16 liquidType, f32 minHeight, u32 vertexCount, f32[vertexCount] heights</c>.
    /// </summary>
    private static (int Rows, byte[] Data) SerializeLiquidInstances(
        Dictionary<int, LkMcnkData> chunks)
    {
        var rows = new List<byte[]>();
        for (int index = 0; index < 256; index++)
        {
            if (!chunks.TryGetValue(index, out LkMcnkData? chunk) ||
                chunk.LiquidData is not { Layers.Count: > 0 })
                continue;
            int chunkRow = index / 16, chunkCol = index % 16;
            foreach (AdtLiquidLayer layer in chunk.LiquidData.Layers)
            {
                float[] heights = layer.Heights ?? Array.Empty<float>();
                using var row = new MemoryStream();
                row.WriteByte((byte)chunkRow);
                row.WriteByte((byte)chunkCol);
                row.WriteByte((byte)Math.Clamp(layer.XOffset, 0, 255));
                row.WriteByte((byte)Math.Clamp(layer.YOffset, 0, 255));
                row.WriteByte((byte)Math.Clamp(layer.Width, 0, 255));
                row.WriteByte((byte)Math.Clamp(layer.Height, 0, 255));
                row.Write(BitConverter.GetBytes((ushort)Math.Clamp((int)layer.LiquidTypeId, 0, 65535)));
                row.Write(BitConverter.GetBytes(layer.MinHeight));
                row.Write(BitConverter.GetBytes((uint)heights.Length));
                foreach (float height in heights)
                    row.Write(BitConverter.GetBytes(height));
                rows.Add(row.ToArray());
            }
        }
        return (rows.Count, WriteVariableRows(rows));
    }

    /// <summary>Alpha MCRF refs, same 256-row layout as the LK serializer.</summary>
    private static byte[] SerializeAlphaMcrf(AlphaTileData data)
    {
        var rows = new List<byte[]>(256);
        for (int index = 0; index < 256; index++)
        {
            IReadOnlyList<int>? doodads = data.McrfDoodadRefsByChunk is { Length: > 0 } d &&
                index < d.Length ? d[index] : null;
            IReadOnlyList<int>? wmos = data.McrfWorldModelRefsByChunk is { Length: > 0 } w &&
                index < w.Length ? w[index] : null;
            using var row = new MemoryStream();
            row.Write(BitConverter.GetBytes((uint)(doodads?.Count ?? 0)));
            row.Write(BitConverter.GetBytes((uint)(wmos?.Count ?? 0)));
            if (doodads is not null)
                foreach (int reference in doodads)
                    row.Write(BitConverter.GetBytes(reference));
            if (wmos is not null)
                foreach (int reference in wmos)
                    row.Write(BitConverter.GetBytes(reference));
            rows.Add(row.ToArray());
        }
        return WriteVariableRows(rows);
    }

    /// <summary>Alpha MCLQ instances, one row per liquid chunk (81-cell grid).</summary>
    private static (int Rows, byte[] Data) SerializeAlphaLiquidInstances(AlphaTileData data)
    {
        var rows = new List<byte[]>();
        foreach (AlphaLiquidChunk liquid in data.LiquidChunks ?? Array.Empty<AlphaLiquidChunk>())
        {
            int index = liquid.ChunkIndex;
            int chunkRow = index / 16, chunkCol = index % 16;
            int type = data.MclqTypeMask is not null ? data.MclqTypeMask[chunkRow, chunkCol] : 0;
            float minHeight = float.IsFinite(liquid.MinHeight) &&
                liquid.MinHeight is > -100000f and < 100000f
                ? liquid.MinHeight
                : 0f;
            float[] heights = liquid.Heights ?? Array.Empty<float>();
            using var row = new MemoryStream();
            row.WriteByte((byte)chunkRow);
            row.WriteByte((byte)chunkCol);
            row.WriteByte(0);
            row.WriteByte(0);
            row.WriteByte(8);
            row.WriteByte(8);
            row.Write(BitConverter.GetBytes((ushort)Math.Clamp(type, 0, 65535)));
            row.Write(BitConverter.GetBytes(minHeight));
            row.Write(BitConverter.GetBytes((uint)heights.Length));
            foreach (float height in heights)
                row.Write(BitConverter.GetBytes(
                    float.IsFinite(height) && height is > -100000f and < 100000f
                        ? height
                        : minHeight));
            rows.Add(row.ToArray());
        }
        return (rows.Count, WriteVariableRows(rows));
    }

    /// <summary>
    /// PM4/MPRR rows for one tile. MPRL is 24 bytes (Titi's field layout), MPRR is
    /// 4 bytes. A missing PM4 file is recorded absent with a named reason.
    /// </summary>
    private static void WritePm4(
        FrameWriter writer, ClientSourceReader reader, string map, int tileX, int tileY,
        string sourcePath, string sourceSha, HashSet<string> kinds)
    {
        if (!kinds.Contains("pm4_mprr") && !kinds.Contains("pm4_mprl"))
            return;
        byte[]? pm4 = reader.Read($@"World\Maps\{map}\{map}_{tileX}_{tileY}.pm4");
        if (pm4 is not { Length: > 0 })
        {
            if (kinds.Contains("pm4_mprl"))
                writer.WriteAbsent(map, tileX, tileY, -1, -1, "pm4_mprl", "bytes", [0],
                    sourcePath, sourceSha, "pm4_missing");
            if (kinds.Contains("pm4_mprr"))
                writer.WriteAbsent(map, tileX, tileY, -1, -1, "pm4_mprr", "bytes", [0],
                    sourcePath, sourceSha, "pm4_missing");
            return;
        }

        Pm4ResearchDocument document;
        try
        {
            document = Pm4ResearchReader.Read(pm4, $"{map}_{tileX}_{tileY}.pm4");
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            if (kinds.Contains("pm4_mprl"))
                writer.WriteAbsent(map, tileX, tileY, -1, -1, "pm4_mprl", "bytes", [0],
                    sourcePath, sourceSha, $"pm4_decode_failed: {e.Message}");
            if (kinds.Contains("pm4_mprr"))
                writer.WriteAbsent(map, tileX, tileY, -1, -1, "pm4_mprr", "bytes", [0],
                    sourcePath, sourceSha, $"pm4_decode_failed: {e.Message}");
            return;
        }

        if (kinds.Contains("pm4_mprl"))
            writer.WriteRagged(map, tileX, tileY, "pm4_mprl",
                document.KnownChunks.Mprl.Count, 24,
                SerializePm4Mprl(document.KnownChunks.Mprl), sourcePath, sourceSha);
        if (kinds.Contains("pm4_mprr"))
            writer.WriteRagged(map, tileX, tileY, "pm4_mprr",
                document.KnownChunks.Mprr.Count, 4,
                SerializePm4Mprr(document.KnownChunks.Mprr), sourcePath, sourceSha);
    }

    private static byte[] SerializePm4Mprl(IReadOnlyList<Pm4MprlEntry> entries)
    {
        byte[] data = new byte[entries.Count * 24];
        for (int i = 0; i < entries.Count; i++)
        {
            Pm4MprlEntry entry = entries[i];
            int off = i * 24;
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off), entry.TileId);
            BinaryPrimitives.WriteInt16LittleEndian(data.AsSpan(off + 2), entry.Unk02);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 4), entry.TouchedMsurIndex);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 6), entry.Unk06);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 8), entry.Position.X);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 12), entry.Position.Y);
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(off + 16), entry.Position.Z);
            BinaryPrimitives.WriteInt16LittleEndian(data.AsSpan(off + 20), entry.PolygonEdgeIndex);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(off + 22), entry.InteriorMarker);
        }
        return data;
    }

    private static byte[] SerializePm4Mprr(IReadOnlyList<Pm4MprrEntry> entries)
    {
        byte[] data = new byte[entries.Count * 4];
        for (int i = 0; i < entries.Count; i++)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(i * 4), entries[i].Value1);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan((i * 4) + 2), entries[i].Value2);
        }
        return data;
    }

    /// <summary>
    /// Assemble every chunk's MCCV vertex colours into the tile-wide 257x257 RGB grid.
    /// Each chunk's 9x9 outer vertices land on even grid coordinates and its 8x8 inner
    /// vertices on odd coordinates, matching the transfer's <c>SliceMccv</c>.
    /// Returns null when no chunk carries MCCV.
    /// </summary>
    private static byte[]? BuildMccv257(Dictionary<int, LkMcnkData> chunks)
    {
        const int size = 257;
        var grid = new byte[size * size * 3];
        bool any = false;
        for (int index = 0; index < 256; index++)
        {
            if (!chunks.TryGetValue(index, out LkMcnkData? chunk) ||
                chunk.MccvColors is not { Length: >= 580 })
                continue;

            any = true;
            int row = index / 16, col = index % 16;
            int vertex = 0;
            for (int r = 0; r < 9; r++)
            {
                for (int c = 0; c < 9; c++)
                {
                    int source = (((row * 16) + (r * 2)) * size + ((col * 16) + (c * 2))) * 3;
                    WriteRgb(grid, source, chunk.MccvColors, vertex++);
                }
                if (r < 8)
                {
                    for (int c = 0; c < 8; c++)
                    {
                        int source = (((row * 16) + (r * 2) + 1) * size + ((col * 16) + (c * 2) + 1)) * 3;
                        WriteRgb(grid, source, chunk.MccvColors, vertex++);
                    }
                }
            }
        }
        return any ? grid : null;
    }

    private static void WriteRgb(byte[] grid, int source, byte[] mccv, int vertex)
    {
        int offset = vertex * 4;
        grid[source] = mccv[offset + 2];     // R
        grid[source + 1] = mccv[offset + 1]; // G
        grid[source + 2] = mccv[offset];     // B
    }

    /// <summary>
    /// Decode every chunk's MCAL into the tile-wide 256x256x4 alpha grid. Layer 0 is the
    /// opaque base and is left at 1.0; overlay layers are decoded with the LK profile.
    /// Returns null when no chunk carries MCAL.
    /// </summary>
    private static float[]? BuildAlpha256(Dictionary<int, LkMcnkData> chunks)
    {
        var grid = new float[256 * 256 * 4];
        bool any = false;
        for (int index = 0; index < 256; index++)
        {
            if (!chunks.TryGetValue(index, out LkMcnkData? chunk) ||
                chunk.AlphaMapData is not { Length: > 0 } ||
                chunk.Layers.Count <= 1)
                continue;

            int row = index / 16, col = index % 16;
            var descriptors = new List<AdtTextureLayerDescriptor>(chunk.Layers.Count);
            for (int layer = 0; layer < chunk.Layers.Count; layer++)
            {
                LkMclyEntry entry = chunk.Layers[layer];
                descriptors.Add(new AdtTextureLayerDescriptor(
                    layer, entry.TextureId, entry.Flags, entry.AlphaOffset, entry.EffectId));
            }

            // The tile-wide grid has four layer slots; a chunk with more than four
            // MCLY layers must not index past it.
            int layerCount = Math.Min(descriptors.Count, 4);
            for (int layer = 1; layer < layerCount; layer++)
            {
                AdtMcalDecodedLayer? decoded = AdtMcalDecoder.DecodeLayer(
                    chunk.AlphaMapData,
                    descriptors[layer],
                    layer + 1 < descriptors.Count ? descriptors[layer + 1] : null,
                    useBigAlpha: true,
                    doNotFixAlphaMap: false,
                    AdtMcalDecodeProfile.LichKingStrict);
                if (decoded is null || decoded.AlphaMap.Length < 64 * 64)
                    continue;
                any = true;
                // The tile grid is 256x256 (16x16 pixels per chunk); the native MCAL
                // block is 64x64, so downsample 4x into the tile grid.
                for (int y = 0; y < 16; y++)
                {
                    int rowBase = ((row * 16) + y) * 256;
                    for (int x = 0; x < 16; x++)
                    {
                        int sum = 0;
                        for (int sy = 0; sy < 4; sy++)
                            for (int sx = 0; sx < 4; sx++)
                                sum += decoded.AlphaMap[(((y * 4) + sy) * 64) + ((x * 4) + sx)];
                        int target = ((rowBase + (col * 16) + x) * 4) + layer;
                        grid[target] = (sum / 16f) / 255f;
                    }
                }
            }
        }

        return any ? grid : null;
    }

    private static void ExportAlpha(
        FrameWriter writer, ClientSourceReader reader, string map, int tileX, int tileY,
        byte[]? wdtBytes, byte[] rootBytes, string sourcePath, string sourceSha,
        HashSet<string> kinds, WdlSummary? wdl)
    {
        if (wdtBytes is not { Length: > 0 } ||
            !AlphaWdtReader.TryReadTile(wdtBytes, tileX, tileY, sourcePath, out AlphaTileData? data) ||
            data is null)
        {
            writer.WriteAbsent(map, tileX, tileY, -1, -1, "height_257", "float32",
                [257, 257], sourcePath, sourceSha, "alpha_tile_missing");
            return;
        }

        if (kinds.Contains("height_257"))
            writer.WriteGrid(map, tileX, tileY, "height_257", "float32", [257, 257],
                Floats2D(data.Heightmap), sourcePath, sourceSha);
        if (kinds.Contains("normal_xyz") && data.McnrNormalXyz is not null)
            writer.WriteGrid(map, tileX, tileY, "normal_xyz", "float32", [257, 257, 3],
                Floats3D(data.McnrNormalXyz), sourcePath, sourceSha);
        if (kinds.Contains("shadow_mask") && data.McshShadowMask256 is not null)
            writer.WriteGrid(map, tileX, tileY, "shadow_mask", "float32", [256, 256],
                Floats2D(data.McshShadowMask256), sourcePath, sourceSha);
        if (kinds.Contains("mcnk_flags_16") && data.McnkFlags16 is not null)
            writer.WriteGrid(map, tileX, tileY, "mcnk_flags_16", "int32", [16, 16],
                Ints2D(data.McnkFlags16), sourcePath, sourceSha);
        if (kinds.Contains("hole_mask_16") && data.HoleFullMasks is not null)
            writer.WriteGrid(map, tileX, tileY, "hole_mask_16", "uint16", [16, 16],
                UShorts2D(data.HoleFullMasks), sourcePath, sourceSha);
        if (kinds.Contains("area_id_16") && data.AreaIds is not null)
            writer.WriteGrid(map, tileX, tileY, "area_id_16", "int32", [16, 16],
                Ints2D(data.AreaIds), sourcePath, sourceSha);
        if (kinds.Contains("mfbo_flight_bounds"))
        {
            if (data.MfboFlightBounds is not null)
                writer.WriteGrid(map, tileX, tileY, "mfbo_flight_bounds", "int32", [2, 3, 3],
                    Ints3D(data.MfboFlightBounds), sourcePath, sourceSha);
            else
                writer.WriteAbsent(map, tileX, tileY, -1, -1, "mfbo_flight_bounds", "int32",
                    [2, 3, 3], sourcePath, sourceSha, "mfbo_missing");
        }
        if (kinds.Contains("mcly_texture_ids"))
            writer.WriteGrid(map, tileX, tileY, "mcly_texture_ids", "int32", [16, 16, 4],
                Ints3D(data.MclyTextureIds), sourcePath, sourceSha);
        if (kinds.Contains("mcly_layer_mask"))
            writer.WriteGrid(map, tileX, tileY, "mcly_layer_mask", "float32", [16, 16, 4],
                Floats3DBool(data.MclyLayerMask), sourcePath, sourceSha);
        if (kinds.Contains("alpha_256") && data.McalAlphaPack is not null)
            writer.WriteGrid(map, tileX, tileY, "alpha_256", "float32", [256, 256, 4],
                Floats3D(data.McalAlphaPack), sourcePath, sourceSha);

        List<string> alphaModelNames = data.ModelPlacements
            .Select(static p => p.ModelPath).Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase).ToList();
        List<string> alphaWmoNames = data.WorldModelPlacements
            .Select(static p => p.ModelPath).Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase).ToList();
        if (kinds.Contains("mtex_texture_paths"))
            writer.WriteRagged(map, tileX, tileY, "mtex_texture_paths",
                data.TextureNames.Count, 0, SerializeMtexRows(data.TextureNames), sourcePath, sourceSha);
        if (kinds.Contains("mmdx"))
            writer.WriteRagged(map, tileX, tileY, "mmdx",
                alphaModelNames.Count, 0, SerializeMtexRows(alphaModelNames), sourcePath, sourceSha);
        if (kinds.Contains("mwmo"))
            writer.WriteRagged(map, tileX, tileY, "mwmo",
                alphaWmoNames.Count, 0, SerializeMtexRows(alphaWmoNames), sourcePath, sourceSha);
        if (kinds.Contains("mddf"))
            writer.WriteRagged(map, tileX, tileY, "mddf",
                data.ModelPlacements.Count, 36,
                SerializeAlphaMddf(data.ModelPlacements, alphaModelNames), sourcePath, sourceSha);
        if (kinds.Contains("modf"))
            writer.WriteRagged(map, tileX, tileY, "modf",
                data.WorldModelPlacements.Count, 64,
                SerializeAlphaModf(data.WorldModelPlacements, alphaWmoNames), sourcePath, sourceSha);
        if (kinds.Contains("liquid_present") || kinds.Contains("liquid_height") ||
            kinds.Contains("liquid_type_256"))
        {
            for (int index = 0; index < 256; index++)
            {
                int row = index / 16, col = index % 16;
                (byte[] present, float[] heights, byte[] types) = BuildAlphaLiquidCells(data, index, row, col);
                float posX = ((32 - tileY) * 533.33333f) - (row * (533.33333f / 16f));
                float posY = ((32 - tileX) * 533.33333f) - (col * (533.33333f / 16f));
                if (kinds.Contains("liquid_present"))
                    writer.WriteChunk(map, tileX, tileY, row, col, "liquid_present", "uint8",
                        [81], present, sourcePath, sourceSha, -1, 0, posX, posY, 0f, 0);
                if (kinds.Contains("liquid_height"))
                    writer.WriteChunk(map, tileX, tileY, row, col, "liquid_height", "float32",
                        [81], Floats(heights), sourcePath, sourceSha, -1, 0, posX, posY, 0f, 0);
                if (kinds.Contains("liquid_type_256"))
                    writer.WriteChunk(map, tileX, tileY, row, col, "liquid_type_256", "uint8",
                        [81], types, sourcePath, sourceSha, -1, 0, posX, posY, 0f, 0);
            }
        }
        if (kinds.Contains("mcrf"))
            writer.WriteRagged(map, tileX, tileY, "mcrf", 256, 0,
                SerializeAlphaMcrf(data), sourcePath, sourceSha);
        if (kinds.Contains("liquid_instances"))
        {
            (int rows, byte[] payload) = SerializeAlphaLiquidInstances(data);
            writer.WriteRagged(map, tileX, tileY, "liquid_instances", rows, 0,
                payload, sourcePath, sourceSha);
        }

        WritePm4(writer, reader, map, tileX, tileY, sourcePath, sourceSha, kinds);
        WriteWdl(writer, map, tileX, tileY, sourcePath, sourceSha, kinds, wdl);
    }

    private static void WriteWdl(
        FrameWriter writer, string map, int tileX, int tileY, string sourcePath,
        string sourceSha, HashSet<string> kinds, WdlSummary? wdl)
    {
        bool hasTile = wdl is not null && wdl.TryGetTile(tileX, tileY, out WdlTileSummary? tile) && tile is not null;
        if (kinds.Contains("wdl_outer_17"))
        {
            if (hasTile)
                writer.WriteGrid(map, tileX, tileY, "wdl_outer_17", "float32", [17, 17],
                    ShortsToFloats(wdl!.TryGetTile(tileX, tileY, out var t) ? t!.OuterHeights : []),
                    sourcePath, sourceSha);
            else
                writer.WriteAbsent(map, tileX, tileY, -1, -1, "wdl_outer_17", "float32",
                    [17, 17], sourcePath, sourceSha, "wdl_tile_missing");
        }
        if (kinds.Contains("wdl_inner_16"))
        {
            if (hasTile)
                writer.WriteGrid(map, tileX, tileY, "wdl_inner_16", "float32", [16, 16],
                    ShortsToFloats(wdl!.TryGetTile(tileX, tileY, out var t) ? t!.InnerHeights : []),
                    sourcePath, sourceSha);
            else
                writer.WriteAbsent(map, tileX, tileY, -1, -1, "wdl_inner_16", "float32",
                    [16, 16], sourcePath, sourceSha, "wdl_tile_missing");
        }
    }

    private static int[] LayerIds(Dictionary<int, LkMcnkData> chunks)
    {
        var ids = new int[16 * 16 * 4];
        for (int index = 0; index < 256; index++)
        {
            if (!chunks.TryGetValue(index, out LkMcnkData? chunk))
                continue;
            for (int layer = 0; layer < Math.Min(4, chunk.Layers.Count); layer++)
                ids[(index * 4) + layer] = unchecked((int)chunk.Layers[layer].TextureId);
        }
        return ids;
    }

    private static float[] LayerMask(Dictionary<int, LkMcnkData> chunks)
    {
        var mask = new float[16 * 16 * 4];
        for (int index = 0; index < 256; index++)
        {
            if (!chunks.TryGetValue(index, out LkMcnkData? chunk))
                continue;
            for (int layer = 0; layer < Math.Min(4, chunk.Layers.Count); layer++)
                mask[(index * 4) + layer] = 1f;
        }
        return mask;
    }

    /// <summary>
    /// A12 T056: decode LK/Cata MCNR (145 signed-byte normals per chunk) into the
    /// 257x257x3 <c>normal_xyz</c> grid. The component order is the measured LK
    /// order (b0,b1,b2) from AdtTensorPackBuilder; alpha keeps its own decode.
    /// The returned mask marks vertices backed by a real MCNR normal; the rest
    /// stay zero (the transfer's neutral up-normal fallback).
    /// </summary>
    internal static (float[] Xyz, byte[] Mask) BuildLkNormalGrid(
        IReadOnlyDictionary<int, LkMcnkData> chunks)
    {
        var xyz = new float[257 * 257 * 3];
        var mask = new byte[257 * 257];
        foreach (LkMcnkData chunk in chunks.Values)
        {
            if (chunk.Normals.Length < 145 * 3)
                continue;
            int chunkX = chunk.IndexX;
            int chunkY = chunk.IndexY;
            if ((uint)chunkX >= 16 || (uint)chunkY >= 16)
                continue;
            for (int sample = 0; sample < 145; sample++)
            {
                int offset = sample * 3;
                var normal = new Vector3(
                    (sbyte)chunk.Normals[offset] / 127f,
                    (sbyte)chunk.Normals[offset + 1] / 127f,
                    (sbyte)chunk.Normals[offset + 2] / 127f);
                normal = normal.LengthSquared() > 1e-6f
                    ? Vector3.Normalize(normal)
                    : Vector3.UnitZ;
                TerrainVertexLattice.ResolveDenseCoordinates(
                    chunkX, chunkY, sample, out int px, out int py);
                int index = (py * 257) + px;
                xyz[index * 3] = normal.X;
                xyz[index * 3 + 1] = normal.Y;
                xyz[index * 3 + 2] = normal.Z;
                mask[index] = 1;
            }
        }
        return (xyz, mask);
    }

    /// <summary>
    /// A12 T053: harvest the authored client minimap BLP for one tile into the
    /// required <c>minimap_rgb</c> grid (256x256x3). A missing or undecodable BLP is
    /// recorded absent with a named reason — never synthesized into the source layer.
    /// </summary>
    private static void WriteMinimap(
        FrameWriter writer, ClientSourceReader reader, string map, int tileX, int tileY,
        string sourcePath, string sourceSha, HashSet<string> kinds)
    {
        if (!kinds.Contains("minimap_rgb"))
            return;

        string lower = map.ToLowerInvariant();
        string[] candidates =
        [
            MinimapService.GetMinimapTilePath(map, tileX, tileY),
            $@"textures/minimap/{lower}/{lower}_{tileX}_{tileY}.blp",
            $@"world/minimaps/{lower}/map{tileX}_{tileY}.blp",
        ];
        foreach (string candidate in candidates)
        {
            byte[]? blp = reader.Read(candidate);
            if (blp is not { Length: > 0 })
                continue;
            BlpRgbResult decoded = BlpRgbReader.ReadRgb(blp, candidate);
            if (decoded.LoadError != 0 || decoded.Rgb is not { Length: > 0 })
            {
                writer.WriteAbsent(map, tileX, tileY, -1, -1, "minimap_rgb", "uint8",
                    [256, 256, 3], candidate, Digest(blp), "minimap_blp_decode_failed");
                return;
            }
            byte[] rgb = ResampleRgb(decoded.Rgb, decoded.Width, decoded.Height, 256, 256);
            writer.WriteGrid(map, tileX, tileY, "minimap_rgb", "uint8", [256, 256, 3],
                rgb, candidate, Digest(blp));
            return;
        }
        writer.WriteAbsent(map, tileX, tileY, -1, -1, "minimap_rgb", "uint8", [256, 256, 3],
            candidates[0], sourceSha, "minimap_blp_missing");
    }

    /// <summary>Nearest-neighbour RGB resample; returns the source array unchanged at 1:1.</summary>
    private static byte[] ResampleRgb(byte[] src, int srcW, int srcH, int dstW, int dstH)
    {
        if (srcW == dstW && srcH == dstH)
            return src;
        var dst = new byte[dstW * dstH * 3];
        for (int y = 0; y < dstH; y++)
        {
            int sy = Math.Min(srcH - 1, y * srcH / dstH);
            for (int x = 0; x < dstW; x++)
            {
                int sx = Math.Min(srcW - 1, x * srcW / dstW);
                int s = ((sy * srcW) + sx) * 3;
                int d = ((y * dstW) + x) * 3;
                dst[d] = src[s];
                dst[d + 1] = src[s + 1];
                dst[d + 2] = src[s + 2];
            }
        }
        return dst;
    }

    private static HashSet<string> ParseKinds(string? value, string[] eraAllKinds)
    {
        // A12: the default is the required set (raw_adt on, whole-WDT custody opt-in).
        if (string.IsNullOrWhiteSpace(value) ||
            string.Equals(value, "required", StringComparison.OrdinalIgnoreCase))
            return RequiredDefaultKinds();
        // "all" keeps the old full-set behaviour: every supported non-custody kind
        // for this era plus the required kinds. Whole-WDT custody stays opt-in
        // because a WDT can exceed the 512 MiB frame cap.
        if (string.Equals(value, "all", StringComparison.OrdinalIgnoreCase))
        {
            var all = new HashSet<string>(eraAllKinds, StringComparer.OrdinalIgnoreCase);
            all.UnionWith(RequiredKinds);
            all.ExceptWith(OptInCustody);
            return all;
        }
        return new HashSet<string>(
            value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
            StringComparer.OrdinalIgnoreCase);
    }

    internal static HashSet<string> RequiredDefaultKinds()
    {
        var kinds = new HashSet<string>(RequiredKinds, StringComparer.OrdinalIgnoreCase);
        kinds.ExceptWith(OptInCustody);
        return kinds;
    }

    private static HashSet<(int X, int Y)>? ParseTiles(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
            return null;
        var tiles = new HashSet<(int, int)>();
        foreach (string part in value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string[] xy = part.Split('_');
            if (xy.Length != 2 || !int.TryParse(xy[0], out int x) || !int.TryParse(xy[1], out int y))
                throw new FormatException($"tile '{part}' must be x_y");
            tiles.Add((x, y));
        }
        return tiles;
    }

    private static string EraProfile(string buildId)
    {
        if (buildId.StartsWith("0_5_3", StringComparison.Ordinal)) return "alpha-0.5.3";
        if (buildId.StartsWith("4_0_1", StringComparison.Ordinal)) return "cata-split";
        return "lk-monolithic";
    }

    private static string Digest(byte[] bytes) =>
        Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();

    private static byte[] Floats(IEnumerable<float> values)
    {
        float[] array = values.ToArray();
        var bytes = new byte[array.Length * 4];
        for (int i = 0; i < array.Length; i++)
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4, 4), array[i]);
        return bytes;
    }

    private static byte[] Floats2D(float[,] values)
    {
        int rows = values.GetLength(0), cols = values.GetLength(1);
        var bytes = new byte[rows * cols * 4];
        int offset = 0;
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++, offset += 4)
                BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(offset, 4), values[r, c]);
        return bytes;
    }

    private static byte[] Floats3DBool(bool[,,] values)
    {
        int a = values.GetLength(0), b = values.GetLength(1), c = values.GetLength(2);
        var bytes = new byte[a * b * c * 4];
        int offset = 0;
        for (int i = 0; i < a; i++)
            for (int j = 0; j < b; j++)
                for (int k = 0; k < c; k++, offset += 4)
                    BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(offset, 4), values[i, j, k] ? 1f : 0f);
        return bytes;
    }

    private static byte[] Floats3D(float[,,] values)
    {
        int a = values.GetLength(0), b = values.GetLength(1), c = values.GetLength(2);
        var bytes = new byte[a * b * c * 4];
        int offset = 0;
        for (int i = 0; i < a; i++)
            for (int j = 0; j < b; j++)
                for (int k = 0; k < c; k++, offset += 4)
                    BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(offset, 4), values[i, j, k]);
        return bytes;
    }

    private static byte[] Ints(IEnumerable<int> values)
    {
        int[] array = values.ToArray();
        var bytes = new byte[array.Length * 4];
        for (int i = 0; i < array.Length; i++)
            BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(i * 4, 4), array[i]);
        return bytes;
    }

    private static byte[] Ints2D(int[,] values)
    {
        int rows = values.GetLength(0), cols = values.GetLength(1);
        var bytes = new byte[rows * cols * 4];
        int offset = 0;
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++, offset += 4)
                BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(offset, 4), values[r, c]);
        return bytes;
    }

    private static byte[] Ints3D(int[,,] values)
    {
        int a = values.GetLength(0), b = values.GetLength(1), c = values.GetLength(2);
        var bytes = new byte[a * b * c * 4];
        int offset = 0;
        for (int i = 0; i < a; i++)
            for (int j = 0; j < b; j++)
                for (int k = 0; k < c; k++, offset += 4)
                    BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(offset, 4), values[i, j, k]);
        return bytes;
    }

    private static byte[] UShorts(IEnumerable<ushort> values)
    {
        ushort[] array = values.ToArray();
        var bytes = new byte[array.Length * 2];
        for (int i = 0; i < array.Length; i++)
            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * 2, 2), array[i]);
        return bytes;
    }

    private static byte[] UShorts2D(ushort[,] values)
    {
        int rows = values.GetLength(0), cols = values.GetLength(1);
        var bytes = new byte[rows * cols * 2];
        int offset = 0;
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++, offset += 2)
                BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(offset, 2), values[r, c]);
        return bytes;
    }

    private static byte[] ShortsToFloats(short[] values) => Floats(values.Select(v => (float)v));

    /// <summary>
    /// Read the WDT MPHD flags (the first uint32 of the MPHD payload). Returns 0 when the
    /// WDT is absent or malformed; the value is stored as the per-tile <c>wdt_flags</c> signal.
    /// </summary>
    private static int ReadMphdFlags(byte[]? wdt)
    {
        if (wdt is not { Length: >= 12 })
            return 0;
        for (int offset = 0; offset + 8 <= wdt.Length;)
        {
            string tag = Encoding.ASCII.GetString(wdt, offset, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(wdt.AsSpan(offset + 4, 4));
            if (size < 0 || offset + 8 + size > wdt.Length)
                return 0;
            if (tag == "MPHD" && size >= 4)
                return BinaryPrimitives.ReadInt32LittleEndian(wdt.AsSpan(offset + 8, 4));
            offset += 8 + size;
        }
        return 0;
    }

    private static string? Next(string[] args, ref int index) =>
        index + 1 < args.Length ? args[++index] : null;

    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web);

    private sealed class ClientSourceReader : IDisposable
    {
        private readonly string _root;
        private readonly MpqArchiveCatalog? _catalog;
        private readonly bool _loose;

        public ClientSourceReader(string root, string sourceMode = "auto")
        {
            _root = Path.GetFullPath(root);
            bool hasLoose = Directory.Exists(Path.Combine(_root, "World", "Maps"));
            _loose = sourceMode switch
            {
                "loose" => true,
                "mpq" => false,
                _ => hasLoose,
            };
            if (!_loose)
            {
                _catalog = new MpqArchiveCatalog();
                _catalog.LoadArchives([_root]);
            }
        }

        public bool Exists(string virtualPath) => _loose
            ? File.Exists(LoosePath(virtualPath))
            : _catalog!.FileExists(virtualPath);

        public byte[]? Read(string virtualPath) => _loose
            ? (File.Exists(LoosePath(virtualPath)) ? File.ReadAllBytes(LoosePath(virtualPath)) : null)
            : _catalog!.ReadFile(virtualPath);

        public IEnumerable<string> MapNames(HashSet<string>? filter)
        {
            IEnumerable<string> names;
            if (_loose)
            {
                string mapsDir = Path.Combine(_root, "World", "Maps");
                names = Directory.EnumerateDirectories(mapsDir)
                    .Select(path => Path.GetFileName(path))
                    .Where(name => !string.IsNullOrWhiteSpace(name))
                    .Select(name => name!);
            }
            else
            {
                byte[]? dbc = _catalog!.ReadFile(@"DBFilesClient\Map.dbc");
                IEnumerable<string> fromDbc = dbc is null
                    ? Enumerable.Empty<string>()
                    : DonorTileInventory.ReadMapNames(dbc);
                var fromList = DonorTileInventory.DiscoverMaps(_catalog.ExtractInternalListfiles());
                names = fromDbc.Union(fromList, StringComparer.OrdinalIgnoreCase);
            }
            return names
                .Where(name => filter is null || filter.Contains(name))
                .Order(StringComparer.OrdinalIgnoreCase);
        }

        private string LoosePath(string virtualPath) =>
            Path.Combine(_root, virtualPath.Replace('\\', Path.DirectorySeparatorChar));

        public void Dispose() => _catalog?.Dispose();
    }

    internal sealed class FrameWriter
    {
        private readonly Stream _stream;
        private readonly string _buildId;
        private readonly string _era;
        private readonly Dictionary<string, int> _byKind = new(StringComparer.OrdinalIgnoreCase);
        private readonly HashSet<(string Map, int X, int Y, string Kind)> _writtenByTile = [];

        public FrameWriter(Stream stream, string buildId, string era)
        {
            _stream = stream;
            _buildId = buildId;
            _era = era;
        }

        public int Frames { get; private set; }
        public int Absent { get; private set; }
        public IReadOnlyDictionary<string, int> ByKind => _byKind;

        public void WriteChunk(
            string map, int tileX, int tileY, int chunkRow, int chunkCol, string kind,
            string dtype, int[] shape, byte[] payload, string sourcePath, string sourceSha,
            int areaId, int mcnkFlags, float posX, float posY, float posZ, int layerCount)
        {
            Write(map, tileX, tileY, chunkRow, chunkCol, kind, dtype, shape, payload,
                sourcePath, sourceSha, raw: false, areaId, mcnkFlags, -1, -1,
                "harvested", null, posX, posY, posZ, layerCount);
        }

        public void WriteGrid(
            string map, int tileX, int tileY, string kind, string dtype, int[] shape,
            byte[] payload, string sourcePath, string sourceSha, string derivation = "harvested")
        {
            Write(map, tileX, tileY, -1, -1, kind, dtype, shape, payload,
                sourcePath, sourceSha, raw: false, -1, -1, -1, -1,
                derivation, null, null, null, null, null);
        }

        public void WriteBlob(
            string map, int tileX, int tileY, string kind, byte[] payload,
            string sourcePath, string sourceSha, string chunkKind)
        {
            Write(map, tileX, tileY, -1, -1, kind, "bytes", [payload.Length], payload,
                sourcePath, sourceSha, raw: true, -1, -1, -1, -1,
                "harvested", null, null, null, null, null, chunkKind);
        }

        /// <summary>
        /// A8 ragged frame: ``uint32 row_count, uint32 row_bytes`` then the rows.
        /// ``row_bytes == 0`` means variable-length rows (MTEX strings).
        /// </summary>
        public void WriteRagged(
            string map, int tileX, int tileY, string kind, int rowCount, int rowBytes,
            byte[] rows, string sourcePath, string sourceSha)
        {
            using var body = new MemoryStream();
            body.Write(BitConverter.GetBytes((uint)rowCount));
            body.Write(BitConverter.GetBytes((uint)rowBytes));
            body.Write(rows);
            Write(map, tileX, tileY, -1, -1, kind, "bytes", [rowCount, rowBytes],
                body.ToArray(), sourcePath, sourceSha, raw: false, -1, -1, -1, -1,
                "harvested", null, null, null, null, null);
        }

        public void WriteAbsent(
            string map, int tileX, int tileY, int chunkRow, int chunkCol, string kind,
            string dtype, int[] shape, string sourcePath, string sourceSha, string reason)
        {
            Write(map, tileX, tileY, chunkRow, chunkCol, kind, dtype, shape, [],
                sourcePath, sourceSha, raw: false, -1, -1, -1, -1,
                "harvested", reason, null, null, null, null);
            Absent++;
        }

        private void Write(
            string map, int tileX, int tileY, int chunkRow, int chunkCol, string kind,
            string dtype, int[] shape, byte[] payload, string sourcePath, string sourceSha,
            bool raw, int areaId, int mcnkFlags, int liquidType, int wdlRegionId,
            string derivation, string? absentReason, float? posX, float? posY, float? posZ,
            int? layerCount, string? chunkKind = null)
        {
            var header = new Dictionary<string, object?>
            {
                ["stream_version"] = StreamVersion,
                ["build_id"] = _buildId,
                ["map"] = map,
                ["tile_x"] = tileX,
                ["tile_y"] = tileY,
                ["chunk_row"] = chunkRow,
                ["chunk_col"] = chunkCol,
                ["kind"] = kind,
                ["dtype"] = dtype,
                ["shape"] = shape,
                ["payload_sha256"] = Digest(payload),
                ["source_path"] = sourcePath,
                ["source_sha256"] = sourceSha,
                ["source_bytes_sha256"] = Digest(payload),
                ["era_profile"] = _era,
                ["raw"] = raw,
                ["area_id"] = areaId,
                ["mcnk_flags"] = mcnkFlags,
                ["liquid_type"] = liquidType,
                ["wdl_region_id"] = wdlRegionId,
                ["derivation"] = derivation,
            };
            if (absentReason is not null) header["absent_reason"] = absentReason;
            if (posX is not null) header["pos_x"] = posX;
            if (posY is not null) header["pos_y"] = posY;
            if (posZ is not null) header["pos_z"] = posZ;
            if (layerCount is not null) header["layer_count"] = layerCount;
            if (chunkKind is not null) header["chunk_kind"] = chunkKind;

            byte[] headerBytes = JsonSerializer.SerializeToUtf8Bytes(header, JsonOptions);
            using var body = new MemoryStream();
            body.Write(BitConverter.GetBytes((uint)headerBytes.Length));
            body.Write(headerBytes);
            body.Write(payload);
            byte[] bodyBytes = body.ToArray();
            _stream.Write(Magic);
            _stream.Write(BitConverter.GetBytes((uint)bodyBytes.Length));
            _stream.Write(bodyBytes);
            Frames++;
            _byKind[kind] = _byKind.GetValueOrDefault(kind) + 1;
            _writtenByTile.Add((map, tileX, tileY, kind));
        }

        public bool HasTileKind(string map, int tileX, int tileY, string kind) =>
            _writtenByTile.Contains((map, tileX, tileY, kind));

        public void WriteSentinel() => _stream.Write(Sentinel);
    }
}
