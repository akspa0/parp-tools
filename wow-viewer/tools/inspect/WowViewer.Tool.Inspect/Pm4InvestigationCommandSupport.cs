using WowViewer.Core.IO.PM4Investigation;

namespace WowViewer.Tool.Inspect;

/// <summary>Thin CLI wrapper for Spec 305 source/topology receipts.</summary>
public static class Pm4InvestigationCommandSupport
{
    public static void Run(string[] args)
    {
        if (args.Length == 0)
        {
            ShowUsage();
            return;
        }

        if (args[0] == "field-trace")
        {
            RunFieldTrace(args);
            return;
        }

        if (args[0] == "steep-shadow")
        {
            RunSteepShadow(args);
            return;
        }

        if (args[0] == "export-folder")
        {
            RunExportFolder(args);
            return;
        }

        if (args[0] == "export-pm4-only-adts")
        {
            Pm4OnlyAdtExportSupport.Run(args);
            return;
        }

        if (args[0] == "verify-adt-edge-continuity")
        {
            Pm4AdtEdgeContinuitySupport.Run(args);
            return;
        }

        if (args[0] == "stitch-tile-boundaries")
        {
            Pm4TileBoundaryStitchSupport.Run(args);
            return;
        }

        if (args[0] == "merge-museum-pm4")
        {
            RunMergeMuseumPm4(args);
            return;
        }

        if (args[0] == "merge-three-way")
        {
            Pm4ThreeWayMergeSupport.Run(args);
            return;
        }

        if (args[0] == "bake-minimap-mccv")
        {
            Pm4MccvBakeSupport.Run(args);
            return;
        }

        if (args[0] == "ghost-portal-adt")
        {
            GhostPortalAdtSupport.Run(args);
            return;
        }

        if (args[0] == "clean-development-map")
        {
            RunCleanDevelopmentMap(args);
            return;
        }

        if (args[0] == "wl-terrain-prior")
        {
            RunWlTerrainPrior(args);
            return;
        }

        if (args[0] == "arathi-object-shift")
        {
            RunArathiObjectShift(args);
            return;
        }

        if (args[0] == "rosetta-calibrate")
        {
            RunRosettaCalibrate(args);
            return;
        }

        if (args[0] == "ghost-portal-wdl")
        {
            RunGhostPortalWdl(args);
            return;
        }

        if (args[0] == "wdl-search")
        {
            RunWdlSearch(args);
            return;
        }

        if (args[0] == "donor-mesh-transfer")
        {
            RunDonorMeshTransfer(args);
            return;
        }

        if (args[0] == "donor-adt-transfer")
        {
            DonorAdtTransferSupport.RunDonorAdtTransfer(args);
            return;
        }

        if (args[0] == "harvest-terrain")
        {
            TerrainHarvestSupport.RunTerrainHarvest(args);
            return;
        }

        if (args[0] == "harvest-fields")
        {
            FieldHarvestSupport.RunFieldHarvest(args);
            return;
        }

        if (args[0] == "verify-harvest")
        {
            HarvestVerificationSupport.Run(args);
            return;
        }

        if (args[0] != "source-topology")
        {
            ShowUsage();
            return;
        }

        string? root = null, map = "development", output = null;
        string camera = "fixed", layers = "base+pm4";
        var tiles = new List<string>();
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--root": root = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--tile":
                    string? value = Next(args, ref i);
                    if (!string.IsNullOrWhiteSpace(value))
                        tiles.Add(value);
                    break;
                case "--out": output = Next(args, ref i); break;
                case "--camera": camera = Next(args, ref i) ?? camera; break;
                case "--layers": layers = Next(args, ref i) ?? layers; break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(root) || tiles.Count == 0)
        {
            Console.Error.WriteLine("--root and at least one --tile are required.");
            Environment.ExitCode = 1;
            return;
        }

        var resolver = new SourceResolver(root, map ?? "development");
        var capture = new PassCaptureService(resolver);
        var witnesses = new List<TileWitness>();
        foreach (string tile in tiles)
        {
            TileWitness witness = capture.Capture(tile, camera, layers);
            witnesses.Add(witness);
            Console.WriteLine($"{witness.TileLabel} -> viewer ({witness.ViewerTileX},{witness.ViewerTileY}) " +
                              $"{witness.Topology} triangles={witness.TriangleCount} cells={witness.ClassificationCoverage} " +
                              $"native={witness.NativeSampleCount} fallback={witness.FallbackSampleCount}");
        }

        if (!string.IsNullOrWhiteSpace(output))
        {
            ReceiptWriter.Write(output, "phase0-source-topology-receipt", witnesses);
            Console.WriteLine($"Receipt written to {output}");
        }
    }

    private static void RunFieldTrace(string[] args)
    {
        string? pm4 = null, tile = null, digest = "UNSPECIFIED", output = null;
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--pm4": pm4 = Next(args, ref i); break;
                case "--tile": tile = Next(args, ref i); break;
                case "--digest": digest = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(pm4) || string.IsNullOrWhiteSpace(tile))
        {
            Console.Error.WriteLine("--pm4 and --tile are required for field-trace.");
            Environment.ExitCode = 1;
            return;
        }

        var observations = WowViewer.Core.PM4.Research.FieldTraceService.TraceFile(pm4, tile, digest ?? "UNSPECIFIED");
        foreach (var group in observations.GroupBy(o => o.HypothesisId).OrderBy(g => g.Key))
            Console.WriteLine($"{group.Key} {group.Count()} observations");

        if (!string.IsNullOrWhiteSpace(output))
        {
            Directory.CreateDirectory(output);
            string path = Path.Combine(output, "field-observations.json");
            File.WriteAllText(path, System.Text.Json.JsonSerializer.Serialize(observations, new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"Observations written to {path}");
        }
    }

    private static void RunSteepShadow(string[] args)
    {
        string? root = null, map = "development", output = null;
        var tiles = new List<string>();
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--root": root = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--tile":
                    string? value = Next(args, ref i);
                    if (!string.IsNullOrWhiteSpace(value)) tiles.Add(value);
                    break;
                case "--out": output = Next(args, ref i); break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(root) || tiles.Count == 0)
        {
            Console.Error.WriteLine("--root and at least one --tile are required for steep-shadow.");
            Environment.ExitCode = 1;
            return;
        }

        var results = new List<WowViewer.Core.IO.PM4Terrain.SteepShadowCorrelation>();
        foreach (string tile in tiles)
        {
            var result = WowViewer.Core.IO.PM4Terrain.SteepShadowCorrelationProbe.Run(root, map ?? "development", tile);
            if (result is null)
            {
                Console.WriteLine($"{tile}: skipped — {WowViewer.Core.IO.PM4Terrain.SteepShadowCorrelationProbe.Diagnose(root, map ?? "development", tile)}");
                continue;
            }

            results.Add(result);
            Console.WriteLine($"{tile}: steepPixels={result.SteepPixels} shadow={result.ShadowCorrelation:F4} " +
                              $"shadowEdge={result.ShadowEdgeCorrelation:F4} lumEdge={result.LuminanceGradientCorrelation:F4} " +
                              $"shuffled={result.ShuffledControlCorrelation:F4} flipped={result.FlippedControlCorrelation:F4} " +
                              $"edgeSteep={result.EdgeSteepFraction:F4} interiorSteep={result.InteriorSteepFraction:F4}");
        }

        if (!string.IsNullOrWhiteSpace(output) && results.Count > 0)
        {
            Directory.CreateDirectory(output);
            string path = Path.Combine(output, "steep-shadow-correlation.json");
            File.WriteAllText(path, System.Text.Json.JsonSerializer.Serialize(results, new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"Results written to {path}");
        }
    }

    private static void RunExportFolder(string[] args)
    {
        string? pm4Dir = null, output = null, map = "development", donor = null, wdl = null;
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--pm4-dir": pm4Dir = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--donor-dir": donor = Next(args, ref i); break;
                case "--wdl": wdl = Next(args, ref i); break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(pm4Dir) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("--pm4-dir and --out are required for export-folder.");
            Environment.ExitCode = 1;
            return;
        }

        var exporter = new WowViewer.Core.IO.PM4Terrain.Pm4TerrainFolderExporter();
        var result = exporter.Export(pm4Dir, output, map ?? "development", donor, wdl);
        Console.WriteLine($"Exported {result.TilesExported} tiles ({result.TilesPatched} patched, {result.TilesInferred} inferred)");
        Console.WriteLine($"WDT: {result.WdtPath}");
        Console.WriteLine($"WDL: {result.WdlPath}");
        Console.WriteLine($"Manifest: {result.ManifestPath}");
    }

    private static void RunMergeMuseumPm4(string[] args)
    {
        string? museum = null, pm4Src = null, wdl = null, output = null, map = "development";
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--museum": museum = Next(args, ref i); break;
                case "--pm4-src": pm4Src = Next(args, ref i); break;
                case "--wdl": wdl = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--map": map = Next(args, ref i) ?? map; break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(museum) || string.IsNullOrWhiteSpace(pm4Src) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("--museum, --pm4-src and --out are required for merge-museum-pm4.");
            Environment.ExitCode = 1;
            return;
        }

        var merger = new WowViewer.Core.IO.PM4Terrain.MuseumPm4MapMerger();
        var result = merger.Merge(museum, pm4Src, wdl, output, map ?? "development");
        Console.WriteLine($"output: {result.OutputDirectory}");
        Console.WriteLine($"  museum tiles: {result.MuseumTiles}");
        Console.WriteLine($"  PM4 tiles: {result.Pm4Tiles}");
        Console.WriteLine($"  museum-only tiles copied verbatim: {result.TilesMuseumOnly}");
        Console.WriteLine($"  PM4-only tiles added: {result.TilesPm4Only}");
        Console.WriteLine($"  tiles with PM4 MPRR-refined terrain: {result.TilesTerrainRefined}");
        Console.WriteLine($"  chunks terrain replaced: {result.ChunksTerrainReplaced}");
        Console.WriteLine($"  chunks kept from Museum: {result.ChunksKeptFromMuseum}");
        Console.WriteLine($"  ghost tiles rebuilt from PM4 links: {result.GhostTilesWritten}");
        Console.WriteLine($"  ghost tiles without link geometry: {result.GhostTilesWithoutGeometry}");
        Console.WriteLine($"  PM4 files copied: {result.Pm4FilesCopied}");
        Console.WriteLine($"  WDT union tiles: {result.WdtUnionTiles}");
        foreach (string warning in result.Warnings)
            Console.WriteLine($"  warning: {warning}");
    }

    private static void RunCleanDevelopmentMap(string[] args)
    {
        string? museum = null, devAdt = null, pm4Src = null, wdl = null, output = null, map = "development";
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--museum": museum = Next(args, ref i); break;
                case "--dev-adt": devAdt = Next(args, ref i); break;
                case "--pm4-src": pm4Src = Next(args, ref i); break;
                case "--wdl": wdl = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--map": map = Next(args, ref i) ?? map; break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(museum) || string.IsNullOrWhiteSpace(devAdt)
            || string.IsNullOrWhiteSpace(pm4Src) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("--museum, --dev-adt, --pm4-src and --out are required for clean-development-map.");
            Environment.ExitCode = 1;
            return;
        }

        var merger = new WowViewer.Core.IO.PM4Terrain.MuseumPm4MapMerger();
        var result = merger.MergeWithDevelopmentTerrain(museum, devAdt, pm4Src, wdl, output, map ?? "development");
        Console.WriteLine($"output: {result.OutputDirectory}");
        Console.WriteLine($"  museum tiles: {result.MuseumTiles}");
        Console.WriteLine($"  development ADTs: {result.DevelopmentTiles}");
        Console.WriteLine($"  tiles patched from development terrain: {result.TilesDevelopmentPatched}");
        Console.WriteLine($"  museum-only tiles copied verbatim: {result.TilesMuseumOnly}");
        Console.WriteLine($"  chunks terrain replaced: {result.ChunksTerrainReplaced}");
        Console.WriteLine($"  chunks kept: {result.ChunksKept}");
        Console.WriteLine($"  ghost tiles rebuilt from PM4 links: {result.GhostTilesWritten}");
        Console.WriteLine($"  ghost tiles without link geometry: {result.GhostTilesWithoutGeometry}");
        Console.WriteLine($"  PM4 files copied: {result.Pm4FilesCopied}");
        Console.WriteLine($"  WDT tiles: {result.WdtTiles}");
        Console.WriteLine($"  WL* files: {result.WlTerrainPrior.WlFiles}");
        Console.WriteLine($"  WL* tiles with a body: {result.WlTerrainPrior.TilesWithBody}");
        Console.WriteLine($"  WL* tiles with real terrain: {result.WlTerrainPrior.TilesWithRealTerrain}");
        Console.WriteLine($"  WL* ghost-rebuilt tiles: {result.WlTerrainPrior.TilesGhostRebuilt}");
        Console.WriteLine($"  WL* prior-only tiles: {result.WlTerrainPrior.PriorOnlyTiles} " +
                          $"(written: {result.WlTerrainPrior.PriorOnlyWritten})");
        Console.WriteLine($"  WL* prior manifest: " +
                          $"{Path.Combine(result.OutputDirectory, WowViewer.Core.IO.PM4Terrain.WlTerrainPriorManifest.FileName)}");
        foreach (string warning in result.Warnings)
            Console.WriteLine($"  warning: {warning}");
    }

    private static void RunWlTerrainPrior(string[] args)
    {
        string? output = null, manifest = null;
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--out": output = Next(args, ref i); break;
                case "--manifest": manifest = Next(args, ref i); break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("--out is required for wl-terrain-prior.");
            Environment.ExitCode = 1;
            return;
        }

        WowViewer.Core.IO.PM4Terrain.WlTerrainPriorProbeReport report =
            WowViewer.Core.IO.PM4Terrain.WlTerrainPriorProbe.Run(output, manifest);
        Console.WriteLine($"output: {report.OutputDirectory}");
        Console.WriteLine($"manifest: {report.ManifestPath}");
        Console.WriteLine($"  WL* tiles with a body: {report.TilesWithBody}");
        Console.WriteLine($"  real-terrain tiles: {report.RealTerrainTiles}");
        Console.WriteLine($"  ghost-rebuilt tiles: {report.GhostTiles}");
        Console.WriteLine($"  prior-only tiles: {report.PriorOnlyTiles} (written: {report.PriorOnlyWritten})");
        Console.WriteLine($"  prior-only verified flat at plane Z: {report.PriorOnlyVerified}/{report.PriorOnlyTiles}");
        Console.WriteLine($"  prior-only / real-terrain overlap: {report.Overlap}");
        Console.WriteLine($"  failures: {report.Failures}");
        foreach (WowViewer.Core.IO.PM4Terrain.WlTerrainPriorProbeTile tile in report.Tiles)
        {
            if (!tile.PriorOnly) continue;
            string error = tile.Error is null ? "" : $" error={tile.Error}";
            Console.WriteLine($"    {tile.TileX}_{tile.TileY}: planeZ={tile.PlaneZ:F3} " +
                              $"band=[{tile.BandLow:F3}, {tile.BandHigh:F3}] " +
                              $"maxDev={tile.MaxDeviationYd:F4} flat={tile.Flat} inBand={tile.InBand}{error}");
        }
        if (report.Failures > 0)
            Environment.ExitCode = 1;
    }

    private static void RunArathiObjectShift(string[] args)
    {
        string? input = null, fit = null, output = null, map = "development";
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--in": input = Next(args, ref i); break;
                case "--fit": fit = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--map": map = Next(args, ref i) ?? map; break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(input) || string.IsNullOrWhiteSpace(fit) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("--in, --fit and --out are required for arathi-object-shift.");
            Environment.ExitCode = 1;
            return;
        }

        if (!Directory.Exists(input))
        {
            Console.Error.WriteLine($"input directory not found: {input}");
            Environment.ExitCode = 1;
            return;
        }

        using var document = System.Text.Json.JsonDocument.Parse(File.ReadAllText(fit));
        if (!document.RootElement.TryGetProperty("tiles", out System.Text.Json.JsonElement tiles))
        {
            Console.Error.WriteLine("fit JSON has no 'tiles' array.");
            Environment.ExitCode = 1;
            return;
        }

        Directory.CreateDirectory(output);
        int shiftedTiles = 0, shiftedModels = 0, shiftedWmos = 0;
        foreach (System.Text.Json.JsonElement tile in tiles.EnumerateArray())
        {
            string tileName = tile.GetProperty("tile").GetString() ?? "";
            double dx = tile.GetProperty("dx").GetDouble();
            double dy = tile.GetProperty("dy").GetDouble();
            string sourcePath = Path.Combine(input, $"development_{tileName}.adt");
            if (!File.Exists(sourcePath))
            {
                Console.WriteLine($"  {tileName}: missing {sourcePath}");
                continue;
            }

            byte[] source = File.ReadAllBytes(sourcePath);
            WowViewer.Core.Maps.AdtPlacementCatalog catalog =
                WowViewer.Core.IO.Maps.AdtPlacementReader.Read(sourcePath);

            var edits = new List<WowViewer.Core.IO.Maps.AdtPlacementEdit>();
            // Renderer frame is (MapOrigin - rawY, MapOrigin - rawX, rawZ). A raw shift (dx, dy)
            // becomes (-dy, -dx) in the renderer frame.
            for (int i = 0; i < catalog.ModelPlacements.Count; i++)
            {
                WowViewer.Core.Maps.AdtModelPlacement p = catalog.ModelPlacements[i];
                var moved = new System.Numerics.Vector3(
                    p.Position.X - (float)dy, p.Position.Y - (float)dx, p.Position.Z);
                edits.Add(new WowViewer.Core.IO.Maps.AdtPlacementMoveEdit(
                    WowViewer.Core.Maps.AdtPlacementKind.Model, i, p.UniqueId, moved));
            }
            for (int i = 0; i < catalog.WorldModelPlacements.Count; i++)
            {
                WowViewer.Core.Maps.AdtWorldModelPlacement p = catalog.WorldModelPlacements[i];
                var moved = new System.Numerics.Vector3(
                    p.Position.X - (float)dy, p.Position.Y - (float)dx, p.Position.Z);
                edits.Add(new WowViewer.Core.IO.Maps.AdtPlacementMoveEdit(
                    WowViewer.Core.Maps.AdtPlacementKind.WorldModel, i, p.UniqueId, moved));
            }

            WowViewer.Core.IO.Maps.AdtPlacementEditResult result =
                WowViewer.Core.IO.Maps.AdtPlacementEditor.Apply(source, sourcePath, edits);
            File.WriteAllBytes(Path.Combine(output, $"development_{tileName}.adt"), result.Bytes);
            shiftedTiles++;
            shiftedModels += catalog.ModelPlacements.Count;
            shiftedWmos += catalog.WorldModelPlacements.Count;
            Console.WriteLine($"  {tileName}: dx={dx:F1} dy={dy:F1} models={catalog.ModelPlacements.Count} wmos={catalog.WorldModelPlacements.Count}");
        }

        // Copy every other file so the output is a complete map folder.
        foreach (string src in Directory.EnumerateFiles(input))
        {
            string name = Path.GetFileName(src);
            if (name.EndsWith(".adt", StringComparison.OrdinalIgnoreCase)
                && tiles.EnumerateArray().Any(t => name == $"development_{t.GetProperty("tile").GetString()}.adt"))
                continue;
            File.Copy(src, Path.Combine(output, name), overwrite: true);
        }

        Console.WriteLine($"output: {output}");
        Console.WriteLine($"  tiles shifted: {shiftedTiles}");
        Console.WriteLine($"  MDDF placements shifted: {shiftedModels}");
        Console.WriteLine($"  MODF placements shifted: {shiftedWmos}");
    }

    private static void RunRosettaCalibrate(string[] args)
    {
        string? adt = null, pm4 = null, wdl = null, tile = null;
        bool scanWdl = false;
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--adt": adt = Next(args, ref i); break;
                case "--pm4": pm4 = Next(args, ref i); break;
                case "--wdl": wdl = Next(args, ref i); break;
                case "--tile": tile = Next(args, ref i); break;
                case "--scan-wdl": scanWdl = true; break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(adt) || string.IsNullOrWhiteSpace(pm4) || string.IsNullOrWhiteSpace(tile))
        {
            Console.Error.WriteLine("--adt, --pm4 and --tile are required for rosetta-calibrate.");
            Environment.ExitCode = 1;
            return;
        }

        string[] parts = tile.Split('_');
        if (parts.Length != 2 || !int.TryParse(parts[0], out int tx) || !int.TryParse(parts[1], out int ty))
        {
            Console.Error.WriteLine("--tile must be <x>_<y>, e.g. 0_0.");
            Environment.ExitCode = 1;
            return;
        }

        var r = WowViewer.Core.IO.PM4Terrain.RosettaTileCalibration.Run(adt, pm4, wdl, tx, ty);
        Console.WriteLine($"tile {r.Tile}: samples={r.Samples} mprl={r.MprlCount} mprrBlocks={r.MprrBlocks} steepLeaves={r.SteepLeaves}");
        Console.WriteLine($"  WDL tile present={r.WdlTilePresent} min={r.WdlMinZ:F1} max={r.WdlMaxZ:F1}");
        Console.WriteLine($"  ground Z: mean={r.GroundMeanZ:F3} min={r.GroundMinZ:F3} max={r.GroundMaxZ:F3}");
        Console.WriteLine($"  fallback Z: min={r.FallbackMinZ:F3} max={r.FallbackMaxZ:F3}");
        Console.WriteLine($"  fallback vs ground: meanAbs={r.FallbackMeanAbsDelta:F3} maxAbs={r.FallbackMaxAbsDelta:F3} r={r.FallbackCorrelation:F4} bestOffset={r.FallbackBestOffset:F3}");
        Console.WriteLine($"  refined  vs ground: meanAbs={r.RefinedMeanAbsDelta:F3} maxAbs={r.RefinedMaxAbsDelta:F3} r={r.RefinedCorrelation:F4} bestOffset={r.RefinedBestOffset:F3}");
        Console.WriteLine($"  fallback axis tests (meanAbs): flipY={r.FlipYMeanAbsDelta:F3} flipX={r.FlipXMeanAbsDelta:F3} transpose={r.TransposeMeanAbsDelta:F3}");
        Console.WriteLine($"  fallback axis tests (r):       flipY={r.FlipYCorrelation:F4} flipX={r.FlipXCorrelation:F4} transpose={r.TransposeCorrelation:F4}");
        Console.WriteLine($"  MPRL Z: min={r.MprlMinZ:F3} max={r.MprlMaxZ:F3} vs ground r={r.MprlGroundCorrelation:F4} meanAbs={r.MprlGroundMeanAbsDelta:F3}");

        if (scanWdl && !string.IsNullOrWhiteSpace(wdl))
        {
            Console.WriteLine("  WDL tile scan (best |r| against this ADT):");
            foreach (var m in WowViewer.Core.IO.PM4Terrain.RosettaTileCalibration.ScanWdl(adt, wdl, tx, ty))
                Console.WriteLine($"    wdl {m.TileX}_{m.TileY}: r={m.Correlation:F4} meanAbs={m.MeanAbsDelta:F3}");
        }
    }

    private static void RunGhostPortalWdl(string[] args)
    {
        string? pm4Src = null, wdl = null;
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--pm4-src": pm4Src = Next(args, ref i); break;
                case "--wdl": wdl = Next(args, ref i); break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(pm4Src) || string.IsNullOrWhiteSpace(wdl))
        {
            Console.Error.WriteLine("--pm4-src and --wdl are required for ghost-portal-wdl.");
            Environment.ExitCode = 1;
            return;
        }

        var r = WowViewer.Core.IO.PM4Terrain.GhostPortalWdlProbe.Run(pm4Src, wdl);
        Console.WriteLine($"referenced absent tiles: {r.ReferencedAbsentTiles}");
        Console.WriteLine($"  with portal geometry: {r.TilesWithGeometry}");
        Console.WriteLine($"  without portal geometry: {r.TilesWithoutGeometry}");
        Console.WriteLine($"  portal vs WDL within 5 yd (per-sample mean): {r.TilesWithin5Yd}/{r.Tiles.Count}");
        Console.WriteLine($"  portal vs WDL r >= 0.5: {r.TilesCorrelated}/{r.Tiles.Count}");
        Console.WriteLine($"  portal MIN vs WDL MIN within 5 yd: {r.TilesMinWithin5Yd}/{r.Tiles.Count}");
        Console.WriteLine("  tile      n  portalZ(min..max,mean)      wdlZ(min..max,mean)        meanAbs     r   minDelta");
        foreach (var t in r.Tiles)
        {
            Console.WriteLine(
                $"  {t.TileX,2}_{t.TileY,-2} {t.PortalSamples,4}  " +
                $"{t.PortalMinZ,7:F1}..{t.PortalMaxZ,7:F1},{t.PortalMeanZ,7:F1}  " +
                $"{t.WdlMinZ,7:F1}..{t.WdlMaxZ,7:F1},{t.WdlMeanZ,7:F1}  " +
                $"{t.MeanAbsDelta,8:F2} {t.Correlation,6:F3} {t.MinDelta,8:F2}");
        }
    }

    private static void RunWdlSearch(string[] args)
    {
        string? devPath = null, donorPath = null;
        int tolerance = 0;
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--dev-wdl": devPath = Next(args, ref i); break;
                case "--donor-wdl": donorPath = Next(args, ref i); break;
                case "--tolerance":
                    if (int.TryParse(Next(args, ref i), out int t)) tolerance = t;
                    break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(devPath) || string.IsNullOrWhiteSpace(donorPath))
        {
            Console.Error.WriteLine("--dev-wdl and --donor-wdl are required for wdl-search.");
            Environment.ExitCode = 1;
            return;
        }

        var dev = WowViewer.Core.IO.Maps.WdlSummaryReader.Read(devPath);
        var donor = WowViewer.Core.IO.Maps.WdlSummaryReader.Read(donorPath);
        Console.WriteLine($"development tiles: {dev.TileCount}");
        Console.WriteLine($"donor tiles: {donor.TileCount}");

        int exact = 0, near = 0;
        var pairs = new List<(int Dx, int Dy, int Nx, int Ny, int Delta)>();
        foreach (var d in dev.Tiles)
        {
            int best = int.MaxValue;
            WowViewer.Core.Maps.WdlTileSummary? bestTile = null;
            foreach (var n in donor.Tiles)
            {
                int maxDelta = 0;
                for (int k = 0; k < WowViewer.Core.Maps.WdlTileSummary.OuterHeightCount; k++)
                {
                    int delta = Math.Abs(d.OuterHeights[k] - n.OuterHeights[k]);
                    if (delta > maxDelta) maxDelta = delta;
                    if (maxDelta >= best) break;
                }
                if (maxDelta < best)
                {
                    best = maxDelta;
                    bestTile = n;
                    if (best == 0) break;
                }
            }
            if (bestTile is null) continue;
            pairs.Add((d.TileX, d.TileY, bestTile.TileX, bestTile.TileY, best));
            if (best == 0) exact++;
            else if (best <= tolerance) near++;
        }

        Console.WriteLine($"exact WDL matches (max|dZ| = 0): {exact}");
        Console.WriteLine($"near WDL matches (0 < max|dZ| <= {tolerance} shorts): {near}");
        if (pairs.Count > 0)
        {
            double median = pairs.Select(p => p.Delta).OrderBy(v => v).ElementAt(pairs.Count / 2);
            Console.WriteLine($"median best max|dZ|: {median:F0} shorts ({median / 8.0:F2} yd)");
            foreach (var p in pairs.Where(p => p.Delta == 0).Take(20))
                Console.WriteLine($"  exact: {p.Dx}_{p.Dy} -> {p.Nx}_{p.Ny}");
        }
    }

    /// <summary>
    /// Spec 307 T021/T022: patches MCVT/MCNR in each accepted self-donor pair's source tile from the
    /// matched development tile's 257x257 height lattice, then exports only the changed tiles plus
    /// the WDT and PM4 files. Loose development ADTs only; no MPQ reads.
    /// </summary>
    private static void RunDonorMeshTransfer(string[] args)
    {
        string? devAdt = null, gate = null, output = null, map = "development";
        for (int i = 1; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--dev-adt": devAdt = Next(args, ref i); break;
                case "--gate": gate = Next(args, ref i); break;
                case "--out": output = Next(args, ref i); break;
                case "--map": map = Next(args, ref i) ?? map; break;
                default:
                    Console.Error.WriteLine($"Unknown option: {args[i]}");
                    Environment.ExitCode = 1;
                    return;
            }
        }

        if (string.IsNullOrWhiteSpace(devAdt) || string.IsNullOrWhiteSpace(gate) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("--dev-adt, --gate and --out are required for donor-mesh-transfer.");
            Environment.ExitCode = 1;
            return;
        }

        if (!Directory.Exists(devAdt))
        {
            Console.Error.WriteLine($"development ADT directory not found: {devAdt}");
            Environment.ExitCode = 1;
            return;
        }

        if (!File.Exists(gate))
        {
            Console.Error.WriteLine($"gate ledger not found: {gate}");
            Environment.ExitCode = 1;
            return;
        }

        var pairs = new List<(string Tile, string MatchedTile)>();
        using (var document = System.Text.Json.JsonDocument.Parse(File.ReadAllText(gate)))
        {
            if (!document.RootElement.TryGetProperty("selfDonorGate", out System.Text.Json.JsonElement selfGate)
                || !selfGate.TryGetProperty("acceptedPairs", out System.Text.Json.JsonElement accepted)
                || accepted.ValueKind != System.Text.Json.JsonValueKind.Array)
            {
                Console.Error.WriteLine("gate ledger has no selfDonorGate.acceptedPairs array.");
                Environment.ExitCode = 1;
                return;
            }

            foreach (System.Text.Json.JsonElement pair in accepted.EnumerateArray())
            {
                if (pair.TryGetProperty("accepted", out System.Text.Json.JsonElement flag)
                    && flag.ValueKind == System.Text.Json.JsonValueKind.False)
                    continue;
                string? tile = pair.TryGetProperty("tile", out System.Text.Json.JsonElement t) ? t.GetString() : null;
                string? matched = pair.TryGetProperty("matchedTile", out System.Text.Json.JsonElement m) ? m.GetString() : null;
                if (string.IsNullOrWhiteSpace(tile) || string.IsNullOrWhiteSpace(matched)) continue;
                pairs.Add((tile, matched));
            }
        }

        Directory.CreateDirectory(output);

        var warnings = new List<string>();
        int written = 0, unchanged = 0, skipped = 0, replaced = 0, kept = 0;
        var writtenTiles = new HashSet<(int X, int Y)>();
        foreach (var (tile, matchedTile) in pairs)
        {
            string sourcePath = Path.Combine(devAdt, $"{tile}.adt");
            string donorPath = Path.Combine(devAdt, $"{matchedTile}.adt");
            if (!IsUsableAdt(sourcePath) || !IsUsableAdt(donorPath))
            {
                skipped++;
                continue;
            }

            float[,] donorHeight257 =
                WowViewer.Core.IO.PM4Terrain.MuseumPm4MapMerger.ReadDevelopmentAdtHeight257(donorPath);
            string outPath = Path.Combine(output, $"{tile}.adt");
            (int tileReplaced, int tileKept) = WowViewer.Core.IO.PM4Terrain.MuseumPm4MapMerger
                .PatchTileTerrainFromHeight257(sourcePath, donorHeight257, outPath, warnings);
            replaced += tileReplaced;
            kept += tileKept;

            if (tileReplaced > 0)
            {
                written++;
                writtenTiles.Add(ParseTile(tile));
            }
            else
            {
                // Only changed tiles belong in the export.
                File.Delete(outPath);
                unchanged++;
            }
        }

        // Copy every source ADT that was not regenerated so the map is structurally complete. The
        // viewer expects the WDT's tile set to be backed by real ADTs; a 59-tile subset is not a
        // valid map.
        int copied = 0;
        foreach (string src in Directory.EnumerateFiles(devAdt, "*.adt"))
        {
            string dst = Path.Combine(output, Path.GetFileName(src));
            if (!File.Exists(dst))
            {
                File.Copy(src, dst, overwrite: true);
                copied++;
            }
        }

        // WDT + PM4 files complete the map folder. Keep the source WDT unchanged so its tile set
        // matches the complete ADT set.
        string wdt = Path.Combine(devAdt, $"{map}.wdt");
        bool wdtCopied = File.Exists(wdt);
        if (wdtCopied)
            File.Copy(wdt, Path.Combine(output, $"{map}.wdt"), overwrite: true);
        else
            warnings.Add($"missing WDT: {wdt}");

        int pm4Copied = 0;
        foreach (string pm4 in Directory.EnumerateFiles(devAdt, "*.pm4"))
        {
            File.Copy(pm4, Path.Combine(output, Path.GetFileName(pm4)), overwrite: true);
            pm4Copied++;
        }

        Console.WriteLine($"output: {output}");
        Console.WriteLine($"  accepted pairs: {pairs.Count}");
        Console.WriteLine($"  tiles regenerated: {written}");
        Console.WriteLine($"  tiles unchanged (regenerated to identical): {unchanged}");
        Console.WriteLine($"  source ADTs copied verbatim: {copied}");
        Console.WriteLine($"  pairs skipped (missing/empty ADT): {skipped}");
        Console.WriteLine($"  chunks replaced: {replaced}");
        Console.WriteLine($"  chunks kept: {kept}");
        Console.WriteLine($"  WDT copied: {(wdtCopied ? 1 : 0)}");
        Console.WriteLine($"  PM4 files copied: {pm4Copied}");
        foreach (string warning in warnings)
            Console.WriteLine($"  warning: {warning}");
    }

    private static (int X, int Y) ParseTile(string tile)
    {
        string[] parts = tile.Split('_');
        return (int.Parse(parts[^2]), int.Parse(parts[^1]));
    }

    /// <summary>
    /// Clears the WDT MAIN HasAdt flag for every tile not in <paramref name="tiles"/> and sets it for
    /// the written tiles. The alpha WDT stores MAIN as 64x64 entries of 8 bytes (flags + asyncId);
    /// HasAdt is bit 0. Without this, a partial export declares 1,496 tiles but ships 59 ADTs.
    /// </summary>
    private static void RewriteWdtMainTiles(string wdtPath, HashSet<(int X, int Y)> tiles)
    {
        byte[] d = File.ReadAllBytes(wdtPath);
        int pos = 0;
        while (pos + 8 <= d.Length)
        {
            string tag = System.Text.Encoding.ASCII.GetString(d, pos, 4);
            int size = System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(d.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > d.Length) break;
            if (tag is "MAIN" or "NIAM")
            {
                int data = pos + 8;
                for (int y = 0; y < 64; y++)
                {
                    for (int x = 0; x < 64; x++)
                    {
                        int off = data + (((y * 64) + x) * 8);
                        if (off + 4 > pos + 8 + size) break;
                        uint flags = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(d.AsSpan(off, 4));
                        flags = tiles.Contains((x, y)) ? (flags | 0x1u) : (flags & ~0x1u);
                        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(d.AsSpan(off, 4), flags);
                    }
                }
                File.WriteAllBytes(wdtPath, d);
                return;
            }
            pos += 8 + size;
        }
    }

    private static bool IsUsableAdt(string path)
        => File.Exists(path) && new FileInfo(path).Length > 0;

    private static void ShowUsage()
    {
        Console.Error.WriteLine("Usage: inspect pm4-investigation source-topology --root <dir> [--map development] --tile <y_x> [--out <dir>] [--camera <state>] [--layers <state>]");
        Console.Error.WriteLine("       inspect pm4-investigation field-trace --pm4 <file> --tile <y_x> [--digest <sha>] [--out <dir>]");
        Console.Error.WriteLine("       inspect pm4-investigation rosetta-calibrate --adt <real.adt> --pm4 <file.pm4> --tile <x_y> [--wdl <file>]");
        Console.Error.WriteLine("       inspect pm4-investigation ghost-portal-wdl --pm4-src <dir> --wdl <file>");
        Console.Error.WriteLine("       inspect pm4-investigation steep-shadow --root <dir> [--map development] --tile <y_x> [--out <dir>]");
        Console.Error.WriteLine("       inspect pm4-investigation export-folder --pm4-dir <dir> --out <dir> [--map development] [--donor-dir <dir>] [--wdl <file>]");
        Console.Error.WriteLine("       inspect pm4-investigation verify-adt-edge-continuity --dir <adt-dir> --map <name> --manifest <json> [--tolerance <yd>]");
        Console.Error.WriteLine("       inspect pm4-investigation stitch-tile-boundaries --dir <adt-dir> --map <name> --manifest <json> [--apply]");
        Console.Error.WriteLine("       inspect pm4-investigation merge-museum-pm4 --museum <dir> --pm4-src <dir> --out <dir> [--wdl <file>] [--map development]");
        Console.Error.WriteLine("       inspect pm4-investigation merge-three-way --propose --base <dir> --pm4-src <dir> --cell-ledger <json> --donor-adt <dir> --out <dir> [--map development] [--tile <x_y>] [--donor-build <s>] [--donor-map <s>] [--donor-archive <s>] [--donor-wdl <s>] [--tolerance <yd>=133]");
        Console.Error.WriteLine("       inspect pm4-investigation merge-three-way --apply --proposals <dir> --base <dir> --out <dir> [--map development] [--donor-adt <dir>] [--pm4-src <dir>]");
        Console.Error.WriteLine("       inspect pm4-investigation ghost-portal-adt --pm4-src <dir> --base <dir> --out <dir> [--wdl <file>] [--map development]");
        Console.Error.WriteLine("       inspect pm4-investigation clean-development-map --museum <dir> --dev-adt <dir> --pm4-src <dir> --out <dir> [--wdl <file>] [--map development]");
        Console.Error.WriteLine("       inspect pm4-investigation wl-terrain-prior --out <dir> [--manifest <path>]");
        Console.Error.WriteLine("       inspect pm4-investigation arathi-object-shift --in <dir> --fit <json> --out <dir> [--map development]");
        Console.Error.WriteLine("       inspect pm4-investigation donor-mesh-transfer --dev-adt <dir> --gate <wdl_gate_50.json> --out <dir> [--map development]");
        Console.Error.WriteLine("       inspect pm4-investigation donor-adt-transfer --ledger <json> --client-root <root> --base <dir> --out <dir> [--tolerance <yd>=133] [--map development] [--tile <x_y>] [--accept]");
        Console.Error.WriteLine("       inspect pm4-investigation harvest-terrain --ledger <json> --client-root <root> --base <dir> --out <dir> [--ghost-dir <dir>] [--generated-dir <dir>] [--tolerance <yd>=133] [--map development] [--tile <x_y>]");
        Console.Error.WriteLine("       inspect pm4-investigation harvest-fields --ledger <json> --client-root <root> --base <dir> --out <dir> [--minimap-dir <dir>] [--museum-dir <dir>] [--guide-dir <dir>] [--tolerance <yd>=133] [--map development] [--tile <x_y>]");
        Console.Error.WriteLine("       inspect pm4-investigation verify-harvest --root <dir> [--root <dir> ...] [--source-root <dir>] [--client-root <root>]");
        Environment.ExitCode = 1;
    }

    private static string? Next(string[] args, ref int index)
        => ++index < args.Length ? args[index] : null;
}
