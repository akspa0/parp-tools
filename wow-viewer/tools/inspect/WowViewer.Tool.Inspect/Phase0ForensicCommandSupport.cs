using System.Text.Json;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// CLI entry point for Spec 304 Phase 0 read-only forensic probes (PM4 + WL*).
/// </summary>
public static class Phase0ForensicCommandSupport
{
    public static void Run(string[] args)
    {
        string? pm4Directory = GetOption(args, "--pm4-dir");
        string? wlDirectory = GetOption(args, "--wl-dir");
        string? output = GetOption(args, "--output", "-o");
        string? diagnoseFile = GetOption(args, "--diagnose-file");
        bool anomalySweep = args.Any(static arg => string.Equals(arg, "--anomaly-sweep", StringComparison.OrdinalIgnoreCase));
        int maxFiles = 0;
        string? maxFilesValue = GetOption(args, "--max-files");
        if (!string.IsNullOrWhiteSpace(maxFilesValue))
            int.TryParse(maxFilesValue, out maxFiles);

        if (anomalySweep)
        {
            if (string.IsNullOrWhiteSpace(pm4Directory))
            {
                Console.Error.WriteLine("--anomaly-sweep requires --pm4-dir.");
                Environment.ExitCode = 1;
                return;
            }
            Pm4AnomalyReport sweep = Pm4AnomalySweep.AnalyzeDirectory(pm4Directory, pm4Directory, maxFiles);
            PrintAnomalySweep(sweep);
            if (!string.IsNullOrWhiteSpace(output))
            {
                string sweepPath = Path.GetFullPath(output);
                string? sweepDir = Path.GetDirectoryName(sweepPath);
                if (!string.IsNullOrWhiteSpace(sweepDir))
                    Directory.CreateDirectory(sweepDir);
                File.WriteAllText(sweepPath, JsonSerializer.Serialize(sweep, new JsonSerializerOptions { WriteIndented = true }));
                Console.WriteLine($"Wrote {sweepPath}");
            }
            return;
        }

        if (!string.IsNullOrWhiteSpace(diagnoseFile))
        {
            if (!File.Exists(diagnoseFile))
            {
                Console.Error.WriteLine($"File not found: {diagnoseFile}");
                Environment.ExitCode = 1;
                return;
            }
            foreach (string line in Pm4Phase0ForensicProbe.DiagnoseMprrFrame(diagnoseFile))
                Console.WriteLine(line);
            return;
        }
        if (string.IsNullOrWhiteSpace(pm4Directory) && string.IsNullOrWhiteSpace(wlDirectory))
        {
            Console.Error.WriteLine("Usage: inspect phase0-forensic [--pm4-dir <dir>] [--wl-dir <dir>] [--max-files <n>] [--output <file.json>]");
            Environment.ExitCode = 1;
            return;
        }

        Pm4Phase0Report? pm4 = null;
        WlWeldSlotReport? wl = null;

        if (!string.IsNullOrWhiteSpace(pm4Directory))
        {
            if (!Directory.Exists(pm4Directory))
            {
                Console.Error.WriteLine($"PM4 directory not found: {pm4Directory}");
                Environment.ExitCode = 1;
                return;
            }
            pm4 = Pm4Phase0ForensicProbe.AnalyzeDirectory(pm4Directory, maxFiles);
            PrintPm4(pm4);
        }

        if (!string.IsNullOrWhiteSpace(wlDirectory))
        {
            if (!Directory.Exists(wlDirectory))
            {
                Console.Error.WriteLine($"WL* directory not found: {wlDirectory}");
                Environment.ExitCode = 1;
                return;
            }
            wl = WlWeldSlotProbe.AnalyzeDirectory(wlDirectory, maxFiles);
            PrintWl(wl);
        }

        if (!string.IsNullOrWhiteSpace(output))
        {
            string outputPath = Path.GetFullPath(output);
            string? directory = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrWhiteSpace(directory))
                Directory.CreateDirectory(directory);

            File.WriteAllText(outputPath, JsonSerializer.Serialize(
                new Phase0ForensicBundle(pm4, wl),
                new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"Wrote {outputPath}");
        }
    }

    private static string? GetOption(string[] args, params string[] names)
    {
        for (int i = 0; i < args.Length; i++)
        {
            foreach (string name in names)
            {
                if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                    return args[i + 1];
            }
        }
        return null;
    }

    private static void PrintAnomalySweep(Pm4AnomalyReport r)
    {
        Console.WriteLine("PM4 anomaly sweep — data that does not match other data");
        Console.WriteLine($"  Files: {r.FilesScanned}  zero-byte: {r.EmptyFiles.Count}  empty-stub (MSHD.b=1): {r.StubFiles.Count}");
        Console.WriteLine($"  Chunks: {string.Join(", ", r.Chunks.Select(c => c.Signature + "=" + c.Files))}");
        Console.WriteLine($"  Diagnostics: {r.Diagnostics.Count}");
        Console.WriteLine($"  Cross-tile MSLK: {r.CrossTileLinks}  target missing: {r.CrossTileTargetMissing}  target empty: {r.CrossTileTargetEmpty}  index OOR: {r.CrossTileIndexOutOfRange}  reciprocal: {r.CrossTileReciprocal}");
        Console.WriteLine($"  Missing targets: {string.Join(", ", r.MissingTargets.Take(8).Select(t => t.Value + ":" + t.Count))}");
        Console.WriteLine($"  MDOS entries: {r.MdosEntries}  index fits: {r.MdosIndexFits}  uniqueId fits: {r.MdosUniqueIdFits}");
        foreach (string example in r.MdosExamples.Take(4))
            Console.WriteLine($"    {example}");
        Console.WriteLine($"  ADT tiles: with={r.TilesWithAdt} without={r.TilesWithoutAdt}");
        Console.WriteLine($"  MPRR liquid leaves: total={r.TotalLiquidLeaves} tiles={r.LiquidLeafTiles} withMH2O={r.LiquidLeafTilesWithMh2o} withoutMH2O={r.LiquidLeafTilesWithoutMh2o}");
        Console.WriteLine($"  MSUR placement-Z: values={r.PlacementZValues} matched={r.PlacementZMatched} unmatched={r.PlacementZUnmatched}");
        foreach (string example in r.UnmatchedZExamples.Take(4))
            Console.WriteLine($"    {example}");
    }

    private static void PrintPm4(Pm4Phase0Report r)
    {
        Console.WriteLine("Spec 304 Phase 0 — PM4 forensic probes");
        Console.WriteLine($"  Files: {r.FilesScanned}  MPRR files: {r.FilesWithMprr}  nodes: {r.MprrNodes} (leaves {r.LeafNodes}, inner {r.InnerNodes})");
        Console.WriteLine($"  M1 leaf types: {string.Join(", ", r.M1.Types.Take(8).Select(t => $"{t.Value}={t.Count}"))}");
        Console.WriteLine($"  M1 liquid leaves: {r.M1.LiquidLeaves} (with height {r.M1.LiquidWithHeight}, without {r.M1.LiquidWithoutHeight}); non-liquid without height {r.M1.NonLiquidWithoutHeight}/{r.M1.NonLiquidLeaves}");
        Console.WriteLine($"  M1 bounds in 512 grid: {r.M1.BoundsIn512Grid}/{r.M1.Leaves}");
        Console.WriteLine($"  M2 MPRL covered exactly once: {r.M2.CoveredOnce}/{r.M2.MprlPoints} ({r.M2.CoveredOnceFraction:P2}); permuted control {r.M2.PermutedCoveredOnceFraction:P2}");
        Console.WriteLine($"  M2 containment: 0-cell {r.M2.ContainedZeroMarginFraction:P2}, 1-cell {r.M2.ContainedOneCellFraction:P2}, 3-cell {r.M2.ContainedThreeCellFraction:P2}, 8-cell {r.M2.ContainedEightCellFraction:P2}");
        Console.WriteLine($"  L1 reciprocal links: {r.L1.Reciprocal}; full-share edge match {r.L1.FullShareEdgeMatches}/{r.L1.FullShareLinks} ({r.L1.FullShareEdgeMatchFraction:P2}); step-up {r.L1.StepUpLinks}");
        Console.WriteLine($"  L2 non-reciprocal: {r.L2.NonReciprocal}; adjacent back-link {r.L2.AdjacentBackLink}; distance {r.L2.MeanNonReciprocalDistance:F2} vs random {r.L2.MeanRandomPairDistance:F2} yd");
        Console.WriteLine($"  C1 MSCN count matches: {r.C1.CountMatches}/{r.C1.Files}; portal match {r.C1.PortalMatches}/{r.C1.PortalSamples} ({r.C1.PortalMatchFraction:P2})");
        Console.WriteLine($"  C2 exact polygon centroids: {r.C2.ExactCentroids}/{r.C2.PolygonPointSamples} ({r.C2.ExactCentroidFraction:P2}); near {r.C2.NearCentroidFraction:P2}; duplicate twins {r.C2.TwinsWithinEight}");
        Console.WriteLine($"  S1 placement-Z vs floor-Z Spearman {r.S1.RealCorrelation:F3} vs shuffled {r.S1.ShuffledCorrelation:F3}");
        Console.WriteLine($"  S2 steep class normal Z {r.S2.MeanSteepNormalZ:F3} vs non-steep {r.S2.MeanNonSteepNormalZ:F3}; M2 zero-height {r.S2.M2ZeroHeight}/{r.S2.M2ClassSurfaces}");
        Console.WriteLine($"  P1 edge points on polygon edge: {r.P1.EdgeOnPolygon}/{r.P1.EdgePoints} ({r.P1.EdgeOnPolygonFraction:P2}), shuffled {r.P1.ShuffledEdgeOnPolygonFraction:P2}; interior marker {r.P1.InteriorMarkerMatches}/{r.P1.InteriorPoints}");
        Console.WriteLine($"  H1 MSHD a<=534 {r.H1.Field00Within534}/{r.H1.Headers}, c<=534 {r.H1.Field08Within534}/{r.H1.Headers}, b=1 {r.H1.Field04Ones}");
    }

    private static void PrintWl(WlWeldSlotReport r)
    {
        Console.WriteLine("Spec 304 Phase 0 — WL* weld-slot probe (Exp W1)");
        Console.WriteLine($"  Files: {r.FilesRead}  blocks: {r.Blocks}  links: {r.Links}  valid neighbors: {r.ValidNeighbors}");
        Console.WriteLine($"  subIndex out of range: {r.SubIndexOutOfRange}; Data[64..79] non-zero: {r.TrailingPaddingNonZero}");
        Console.WriteLine($"  Best-slot geometric hit rate: {r.RealHitFraction:P2} vs shuffled control {r.ControlHitFraction:P2}");
        Console.WriteLine($"  Shared-boundary-vertex rate: {r.Slots.Average(static s => s.SharedVertexFraction):P2} vs shuffled control {r.Slots.Average(static s => s.ControlSharedVertexFraction):P2}");
        foreach (WlWeldSlotResult slot in r.Slots)
            Console.WriteLine($"    slot {slot.Slot,2}: edge {slot.BestEdge} order {slot.PositionOrder,-8} hits {slot.BestHits}/{slot.BestSamples} ({slot.BestHitFraction:P2}) control {slot.ControlHitFraction:P2} sharedVertex {slot.SharedVertexFraction:P2} offsets {string.Join(",", slot.TopCenterOffsets.Select(o => o.Value + ":" + o.Count))} verts {string.Join(",", slot.TopSharedSourceVertices.Select(v => v.Value + ":" + v.Count))}");
    }

    private sealed record Phase0ForensicBundle(Pm4Phase0Report? Pm4, WlWeldSlotReport? Wl);
}
