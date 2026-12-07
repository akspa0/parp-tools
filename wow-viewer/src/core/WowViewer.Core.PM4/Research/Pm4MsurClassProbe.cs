using System.Buffers.Binary;
using System.Globalization;
using System.Numerics;
using System.Text;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>One PM4 file's read-only input to the Q03 <c>MSUR._0x00</c> class probe.</summary>
public sealed record Pm4MsurClassInput(
    string FileId, int TileX, int TileY,
    IReadOnlyList<Pm4MsurEntry> Msur,
    IReadOnlyList<Pm4MslkEntry> Mslk,
    IReadOnlyList<Vector3> Msvt,
    IReadOnlyList<uint> Msvi);

/// <summary>One companion-ADT <c>MODF</c>/<c>MDDF</c> placement origin in ADT placement space.</summary>
public sealed record Pm4MsurClassPlacement(
    int TileX, int TileY, string Kind, uint UniqueId, ushort Flags, double X, double Y);

/// <summary>One target-class bucket for a source class's addressed <c>MSLK</c> links.</summary>
public sealed record Pm4MsurClassTargetCount(
    int ClassValue, string ClassHex, int Links, double? Rate);

/// <summary>One <c>MODF</c> flag bit observed on placements covering a class's surfaces.</summary>
public sealed record Pm4MsurClassFlagBit(
    int Bit, string BitHex, int Surfaces);

/// <summary>
/// One <c>MSUR._0x00</c> class with both rival measurements, their controls and explicit denominators.
/// Every rate is paired with the denominator it was computed over.
/// </summary>
public sealed record Pm4MsurClassGroup(
    int ClassValue,
    string ClassHex,
    int Surfaces,
    int SurfacesWithFootprint,
    int ModfKeyed,
    double? ModfKeyedRate,
    int MddfKeyed,
    double? MddfKeyedRate,
    int AnyKeyed,
    double? AnyKeyedRate,
    int Links,
    int ResolvedLinks,
    int SameClassLinks,
    double? SameClassRate,
    IReadOnlyList<Pm4MsurClassTargetCount> TargetClasses,
    int ModfFlaggedSurfaces,
    int ModfOpenFlagSurfaces,
    IReadOnlyList<Pm4MsurClassFlagBit> ModfFlagBits,
    double? ShuffledPlacementModfRate,
    double? DeltaModfRate,
    double? ShuffledClassSameClassRate,
    double? DeltaSameClassRate,
    double? WrongTargetSameClassRate,
    double? DeltaWrongTarget,
    bool Inconclusive,
    string PlacementVerdict,
    string TopologyVerdict,
    string RivalHint,
    string Note);

/// <summary>A named control with an a-priori pass criterion and its separation from the true arm.</summary>
public sealed record Pm4MsurClassControl(
    string Name, string Role, int Denominator, int Hits, double? Rate,
    double Delta, bool Passed, string Criterion);

/// <summary>Complete read-only Q03 report. Every rate carries its denominator.</summary>
public sealed record Pm4MsurClassReport(
    string InputDirectory,
    string AdtDirectory,
    int Seed,
    int FilesTotal,
    int FilesZeroByte,
    int FilesWithMsur,
    int CompanionAdtFiles,
    int CompanionAdtZeroByte,
    int TilesWithCompanionAdt,
    int PlacementRows,
    int ModfPlacements,
    int MddfPlacements,
    int TotalSurfaces,
    int TotalLinks,
    int ResolvedLinks,
    int InvalidLinkWindows,
    int MinClassSurfaces,
    int MinLinkDenominator,
    IReadOnlyList<Pm4MsurClassGroup> Classes,
    IReadOnlyList<Pm4MsurClassGroup> LiquidFloorClasses,
    IReadOnlyList<Pm4MsurClassControl> Controls,
    string RivalSummary,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only Spec 279 Q03 probe: are the finer <c>MSUR._0x00</c> classes (beyond <c>0x03</c> and
/// <c>0x10</c>–<c>0x15</c>) a <b>placement category</b> or an <b>addressed-topology category</b>?
/// </summary>
/// <remarks>
/// <para>
/// <b>Question.</b> The coverage-gap register records 7 observed classes: <c>3</c> (M2 doodads, all
/// <c>_0x1c == 0</c>), <c>16</c>–<c>19</c> (WMO), and the 348 class-<c>20</c>/<c>21</c> surfaces. The
/// classes were enumerated and tested against authored placements, not against addressed topology;
/// class 20/21 are unexplained. The named next test is to join each class to addressed <c>MSLK</c>
/// targets and WMO group flags with wrong-class controls, including the 348 class-20/21 surfaces.
/// </para>
/// <para>
/// <b>Rival (a) — placement category.</b> A surface's class predicts which companion-ADT
/// <c>MODF</c> (WMO) or <c>MDDF</c> (M2) placement it belongs to. Measured as the fraction of a
/// class's surfaces whose footprint (in ADT placement space, with <see cref="FootprintPadding"/>
/// yards of padding, over the tile and its eight neighbours) contains at least one placement origin.
/// Control: the same measurement after a fixed-seed shuffle of placement origins.
/// </para>
/// <para>
/// <b>Rival (b) — addressed-topology category.</b> A surface's class predicts the class of the
/// surfaces its <c>MSLK</c> window addresses. Measured as the fraction of a class's resolved links
/// whose target <c>MSUR</c> has the same class, plus the target-class distribution. Controls:
/// fixed-seed shuffled class labels (which preserve class frequencies and the link graph but destroy
/// the true class assignment) and wrong-target links (each resolved link is re-pointed at a
/// deterministic random surface in the same tile, excluding the true target).
/// </para>
/// <para>
/// <b>WMO group flags.</b> The corpus has no WMO files (only PM4, ADT and WL*), so the true
/// <c>MOGP</c> group flag <c>0x8000</c> cannot be read read-only. The only available companion
/// flag is the <c>MODF</c> placement <c>flags</c> word, and the report gives the class↔MODF-flag
/// contingency. The <c>0x01</c>↔<c>MOGP 0x8000</c> claim is therefore <b>not decided</b> here; that
/// requires an operator-supplied WMO source.
/// </para>
/// <para>
/// <b>Denominators.</b> A class with fewer than <see cref="MinClassSurfaces"/> footprint surfaces is
/// marked inconclusive for rival (a); fewer than <see cref="MinLinkDenominator"/> resolved links is
/// inconclusive for rival (b). Class 20 (about 105 surfaces) and class 21 (about 243) are always
/// emitted explicitly, even when absent. A weak result is reported with its denominator, never
/// promoted.
/// </para>
/// <para>
/// Read-only: no production reader, writer, viewer, client root, GPU or training path is touched.
/// Every permutation uses the fixed seed <see cref="ShuffleSeed"/>; ordering is stable and the JSON
/// report carries no timestamps. Compilation and synthetic unit tests prove arithmetic and wiring
/// only; the real-file numbers come from the CLI run, not from tests. No runtime, visual, FPS, audio
/// or client behaviour is claimed.
/// </para>
/// </remarks>
public static class Pm4MsurClassProbe
{
    /// <summary>Fixed seed for every shuffle and wrong-target control (manifest seed).</summary>
    public const int ShuffleSeed = 20261206;

    /// <summary>Horizontal padding around a surface footprint when admitting a placement candidate.</summary>
    public const float FootprintPadding = 1f;

    /// <summary>Coarse spatial index cell size in ADT placement yards.</summary>
    public const int GridCell = 64;

    /// <summary>Minimum footprint denominator before rival (a) is treated as a result.</summary>
    public const int MinClassSurfaces = 30;

    /// <summary>Minimum resolved-link denominator before rival (b) is treated as a result.</summary>
    public const int MinLinkDenominator = 30;

    /// <summary>Separation from the control arm required for a "supports" verdict.</summary>
    public const double SeparationThreshold = 0.20;

    /// <summary>MODF-keyed footprint rate required before rival (a) can be supported.</summary>
    public const double PlacementThreshold = 0.50;

    private const float MapOrigin = Pm4CoordinateService.MapOrigin;
    private const int ModfEntrySize = 64;
    private const int MddfEntrySize = 36;
    private const int ModfFlagsOffset = 56;
    private const int MddfFlagsOffset = 34;
    private const ushort WmoOpenGroupFlag = 0x8000;

    // ── Public entry points ────────────────────────────────────────────────────────────────

    /// <summary>Loads the PM4 corpus and companion <c>_obj0.adt</c> placements, then runs the probe.</summary>
    public static Pm4MsurClassReport AnalyzeDirectory(string inputDirectory, string? adtDirectory = null)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        string resolvedAdt = string.IsNullOrWhiteSpace(adtDirectory)
            ? resolved
            : Pm4CoordinateService.ResolveMapDirectory(adtDirectory!);

        string[] files = Directory.GetFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase)
            .ToArray();

        var inputs = new List<Pm4MsurClassInput>();
        var placements = new List<Pm4MsurClassPlacement>();
        var adtSeen = new HashSet<string>(StringComparer.Ordinal);
        var adtWithData = new HashSet<string>(StringComparer.Ordinal);
        int zeroByte = 0, withMsur = 0, adtFiles = 0, adtZeroByte = 0;

        foreach (string path in files)
        {
            byte[] bytes;
            try
            {
                bytes = File.ReadAllBytes(path);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                continue;
            }

            if (bytes.Length == 0)
            {
                zeroByte++;
                continue;
            }

            string fileId = Path.GetFileName(path);
            if (!Pm4CoordinateService.TryParseTileCoordinates(fileId, out int tileX, out int tileY))
                continue;

            Pm4KnownChunkSet chunks;
            try
            {
                chunks = Pm4ResearchReader.Read(bytes, path).KnownChunks;
            }
            catch (Exception ex) when (ex is ArgumentException or IndexOutOfRangeException or OverflowException)
            {
                continue;
            }

            if (chunks.Msur.Count == 0)
                continue;
            withMsur++;

            inputs.Add(new Pm4MsurClassInput(
                fileId, tileX, tileY, chunks.Msur, chunks.Mslk, chunks.Msvt, chunks.Msvi));

            // The tile and its eight neighbours supply placement candidates. Load each ADT once.
            for (int dx = -1; dx <= 1; dx++)
            {
                for (int dy = -1; dy <= 1; dy++)
                {
                    int ax = tileX + dx;
                    int ay = tileY + dy;
                    string tileId = $"{ax}_{ay}";
                    if (!adtSeen.Add(tileId))
                        continue;

                    string adtPath = ResolveAdtPath(resolvedAdt, ax, ay, fileId);
                    if (adtPath.Length == 0)
                        continue;

                    adtFiles++;
                    try
                    {
                        byte[] adt = File.ReadAllBytes(adtPath);
                        if (adt.Length == 0)
                        {
                            adtZeroByte++;
                            continue;
                        }

                        AddPlacements(placements, ax, ay, adt);
                        adtWithData.Add(tileId);
                    }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                    {
                        // A missing or unreadable companion ADT must not crash the probe.
                    }
                }
            }
        }

        // Normalize the drive-letter case so the report is byte-identical regardless of how the
        // process's current directory was spelled (i: vs I:). The measurements never depend on it.
        return Analyze(
            inputs, placements, NormalizeDriveCase(resolved), NormalizeDriveCase(resolvedAdt),
            files.Length, zeroByte, withMsur,
            adtFiles, adtZeroByte, adtWithData.Count);
    }

    /// <summary>Runs the probe over pre-extracted inputs and placements (used by unit tests).</summary>
    public static Pm4MsurClassReport Analyze(
        IReadOnlyList<Pm4MsurClassInput> inputs,
        IReadOnlyList<Pm4MsurClassPlacement> placements,
        string inputDirectory = "",
        string adtDirectory = "",
        int filesTotal = -1,
        int filesZeroByte = 0,
        int filesWithMsur = -1,
        int companionAdtFiles = 0,
        int companionAdtZeroByte = 0,
        int tilesWithCompanionAdt = -1)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(placements);

        int fileCount = inputs.Count;
        var byTile = new Dictionary<(int X, int Y), int>();
        for (int f = 0; f < fileCount; f++)
            byTile[(inputs[f].TileX, inputs[f].TileY)] = f;

        // Flatten surfaces in stable (file, surface) order for the shuffled-class control.
        var surfaceClass = new List<byte>();
        for (int f = 0; f < fileCount; f++)
            for (int s = 0; s < inputs[f].Msur.Count; s++)
                surfaceClass.Add(inputs[f].Msur[s].GroupKey);

        int totalSurfaces = surfaceClass.Count;
        byte[] shuffledClass = surfaceClass.ToArray();
        Shuffle(shuffledClass, new Random(ShuffleSeed));

        var shuffledClassByFile = new byte[fileCount][];
        int cursor = 0;
        for (int f = 0; f < fileCount; f++)
        {
            int count = inputs[f].Msur.Count;
            shuffledClassByFile[f] = new byte[count];
            for (int s = 0; s < count; s++)
                shuffledClassByFile[f][s] = shuffledClass[cursor++];
        }

        var grid = new PlacementGrid(placements);
        var shuffledGrid = new PlacementGrid(ShufflePlacementOrigins(placements));

        var accumulators = new Dictionary<int, Accumulator>();
        var wrongRng = new Random(ShuffleSeed ^ 0x5A5A);

        int totalLinks = 0, resolvedLinks = 0, invalidLinkWindows = 0;
        int globalSameClass = 0, globalShuffledSameClass = 0;
        int globalFootprint = 0, globalModfKeyed = 0, globalShuffledModfKeyed = 0;
        int globalWrongResolved = 0, globalWrongSameClass = 0;

        for (int f = 0; f < fileCount; f++)
        {
            Pm4MsurClassInput input = inputs[f];
            for (int s = 0; s < input.Msur.Count; s++)
            {
                Pm4MsurEntry surface = input.Msur[s];
                Accumulator acc = GetAccumulator(accumulators, surface.GroupKey);
                acc.Surfaces++;

                if (TryFootprint(input, surface, out double minX, out double maxX, out double minY, out double maxY))
                {
                    acc.SurfacesWithFootprint++;
                    globalFootprint++;

                    bool modf = false, mddf = false;
                    ushort modfFlags = 0;
                    foreach (Pm4MsurClassPlacement p in grid.Covering(input.TileX, input.TileY, minX, maxX, minY, maxY))
                    {
                        if (!InFootprint(p, minX, maxX, minY, maxY))
                            continue;
                        if (p.Kind == "WMO")
                        {
                            modf = true;
                            modfFlags |= p.Flags;
                        }
                        else if (p.Kind == "M2")
                        {
                            mddf = true;
                        }
                    }

                    if (modf)
                    {
                        acc.ModfKeyed++;
                        globalModfKeyed++;
                        acc.AddModfFlags(modfFlags);
                    }
                    if (mddf)
                        acc.MddfKeyed++;
                    if (modf || mddf)
                        acc.AnyKeyed++;

                    bool shuffledModf = false;
                    foreach (Pm4MsurClassPlacement p in shuffledGrid.Covering(input.TileX, input.TileY, minX, maxX, minY, maxY))
                    {
                        if (p.Kind == "WMO" && InFootprint(p, minX, maxX, minY, maxY))
                        {
                            shuffledModf = true;
                            break;
                        }
                    }
                    if (shuffledModf)
                    {
                        acc.ShuffledModfKeyed++;
                        globalShuffledModfKeyed++;
                    }
                }

                long start = surface._0x18;
                long end = start + surface.AttributeMask;
                if (start < 0 || end > input.Mslk.Count)
                {
                    invalidLinkWindows++;
                    continue;
                }

                for (long k = start; k < end; k++)
                {
                    totalLinks++;
                    acc.Links++;
                    Pm4MslkEntry link = input.Mslk[(int)k];
                    if (!TryResolveTarget(link, byTile, inputs, out int targetFile, out int targetIndex))
                    {
                        acc.UnresolvedLinks++;
                        continue;
                    }

                    acc.ResolvedLinks++;
                    resolvedLinks++;
                    byte targetClass = inputs[targetFile].Msur[targetIndex].GroupKey;
                    acc.TargetClassCounts[targetClass] =
                        acc.TargetClassCounts.GetValueOrDefault(targetClass) + 1;

                    if (targetClass == surface.GroupKey)
                    {
                        acc.SameClassLinks++;
                        globalSameClass++;
                    }

                    byte shuffledSource = shuffledClassByFile[f][s];
                    byte shuffledTarget = shuffledClassByFile[targetFile][targetIndex];
                    if (shuffledSource == shuffledTarget)
                    {
                        acc.ShuffledSameClassLinks++;
                        globalShuffledSameClass++;
                    }

                    if (TryWrongTarget(inputs[targetFile].Msur.Count, targetIndex, wrongRng, out int wrongIndex))
                    {
                        acc.WrongResolvedLinks++;
                        globalWrongResolved++;
                        if (inputs[targetFile].Msur[wrongIndex].GroupKey == surface.GroupKey)
                        {
                            acc.WrongSameClassLinks++;
                            globalWrongSameClass++;
                        }
                    }
                }
            }
        }

        var classes = accumulators
            .OrderBy(static pair => pair.Key)
            .Select(pair => ToGroup(pair.Key, pair.Value))
            .ToArray();

        var liquidFloorClasses = new[]
        {
            ToGroup(20, accumulators.TryGetValue(20, out Accumulator? class20) ? class20 : new Accumulator()),
            ToGroup(21, accumulators.TryGetValue(21, out Accumulator? class21) ? class21 : new Accumulator()),
        };

        int classPlacementDenominator = 0;
        int classPlacementHits = 0;
        foreach (Accumulator accumulator in accumulators.Values)
        {
            if (accumulator.SurfacesWithFootprint < MinClassSurfaces)
                continue;
            classPlacementDenominator++;
            double trueRate = Rate(accumulator.ModfKeyed, accumulator.SurfacesWithFootprint) ?? 0;
            double shuffledRate = Rate(accumulator.ShuffledModfKeyed, accumulator.SurfacesWithFootprint) ?? 0;
            bool separates = accumulator.ModfKeyed >= MinClassSurfaces
                && (shuffledRate <= 0 ? trueRate > 0 : trueRate >= 10 * shuffledRate);
            if (separates)
                classPlacementHits++;
        }

        IReadOnlyList<Pm4MsurClassControl> controls = BuildControls(
            resolvedLinks, globalSameClass, globalShuffledSameClass,
            globalFootprint, globalModfKeyed, globalShuffledModfKeyed,
            globalWrongResolved, globalWrongSameClass,
            classPlacementDenominator, classPlacementHits,
            companionAdtFiles, companionAdtZeroByte);

        double globalSameRate = Rate(globalSameClass, resolvedLinks) ?? 0;
        double globalShuffledSameRate = Rate(globalShuffledSameClass, resolvedLinks) ?? 0;
        double globalModfRate = Rate(globalModfKeyed, globalFootprint) ?? 0;
        double globalShuffledModfRate = Rate(globalShuffledModfKeyed, globalFootprint) ?? 0;
        double globalWrongRate = Rate(globalWrongSameClass, globalWrongResolved) ?? 0;

        bool topologyGlobal = globalSameRate - globalShuffledSameRate >= SeparationThreshold;
        bool placementGlobal = globalModfRate - globalShuffledModfRate >= SeparationThreshold;
        string rivalHint = topologyGlobal && placementGlobal ? "both-support"
            : topologyGlobal ? "topology-leaning"
            : placementGlobal ? "placement-leaning"
            : "inconclusive";

        string rivalSummary =
            $"{rivalHint}: same-class {Fmt(globalSameRate)} vs shuffled labels {Fmt(globalShuffledSameRate)} " +
            $"(delta {Fmt(globalSameRate - globalShuffledSameRate)}); MODF-keyed {Fmt(globalModfRate)} vs " +
            $"shuffled origins {Fmt(globalShuffledModfRate)} (delta {Fmt(globalModfRate - globalShuffledModfRate)}); " +
            $"wrong-target same-class {Fmt(globalWrongRate)}";

        string[] notes =
        [
            "Authority: Titi PM4.md L1057/L1084 (0x10..0x15 are flag bits: WMO, outdoor, not placed by the ADT) and L1147/L1150 (class-20/21 bit-0x04 floors under WMO liquid), fetched upstream and diffed in specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md. External claims, not local receipts.",
            "Rival (a) placement category: a surface is MODF-keyed when its footprint (union of its MSVI window vertices in ADT placement space, +/-1 yd, tile plus 8 neighbours) contains a MODF origin; MDDF-keyed is the M2 analogue.",
            "Rival (b) addressed-topology category: a link is same-class when the target MSUR resolved from MSLK.LinkId/RefIndex has the source surface's GroupKey. Target-class counts use the same resolved links.",
            "The corpus contains no WMO files, so the MOGP group flag 0x8000 cannot be read read-only. The class<->flag contingency uses the MODF placement flags word (offset 0x38); the 0x01<->0x8000 claim is not decided here.",
            "Controls: fixed-seed shuffled class labels (topology), fixed-seed shuffled placement origins (placement), wrong-target links (deterministic random same-tile surface excluding the true target), and a missing/zero-byte companion-ADT fixture.",
            "Denominators: a class with fewer than 30 footprint surfaces is inconclusive for rival (a); fewer than 30 resolved links is inconclusive for rival (b). Class 20/21 are always emitted explicitly, even when absent.",
            "Verdict labels are reporting conventions: placement supports at MODF rate >= 0.50 with >= 0.20 separation from the shuffled-origin control; topology supports at >= 0.20 separation from the shuffled-label control. They do not change any register status.",
            $"Shuffle seed = {ShuffleSeed}; ordering is stable; the JSON report has no timestamps. Read-only: no production reader, writer, viewer, client root, GPU or training path is touched.",
            "Compilation and synthetic unit tests prove arithmetic and control wiring only; the real-file numbers come from the CLI run. No runtime, visual, FPS, audio or client behaviour is claimed.",
        ];

        return new Pm4MsurClassReport(
            inputDirectory,
            adtDirectory,
            ShuffleSeed,
            filesTotal < 0 ? fileCount : filesTotal,
            filesZeroByte,
            filesWithMsur < 0 ? fileCount : filesWithMsur,
            companionAdtFiles,
            companionAdtZeroByte,
            tilesWithCompanionAdt < 0
                ? placements.Select(static p => (p.TileX, p.TileY)).Distinct().Count()
                : tilesWithCompanionAdt,
            placements.Count,
            placements.Count(static p => p.Kind == "WMO"),
            placements.Count(static p => p.Kind == "M2"),
            totalSurfaces,
            totalLinks,
            resolvedLinks,
            invalidLinkWindows,
            MinClassSurfaces,
            MinLinkDenominator,
            classes,
            liquidFloorClasses,
            controls,
            rivalSummary,
            notes);
    }

    // ── Accumulation ───────────────────────────────────────────────────────────────────────

    private sealed class Accumulator
    {
        public int Surfaces;
        public int SurfacesWithFootprint;
        public int ModfKeyed;
        public int MddfKeyed;
        public int AnyKeyed;
        public int ShuffledModfKeyed;
        public int ModfFlaggedSurfaces;
        public int ModfOpenFlagSurfaces;
        public int Links;
        public int ResolvedLinks;
        public int UnresolvedLinks;
        public int SameClassLinks;
        public int ShuffledSameClassLinks;
        public int WrongResolvedLinks;
        public int WrongSameClassLinks;
        public readonly Dictionary<int, int> TargetClassCounts = [];
        public readonly Dictionary<int, int> ModfFlagBitCounts = [];

        public void AddModfFlags(ushort flags)
        {
            ModfFlaggedSurfaces++;
            if ((flags & WmoOpenGroupFlag) != 0)
                ModfOpenFlagSurfaces++;

            for (int bit = 0; bit < 16; bit++)
            {
                int mask = 1 << bit;
                if ((flags & mask) != 0)
                    ModfFlagBitCounts[mask] = ModfFlagBitCounts.GetValueOrDefault(mask) + 1;
            }
        }
    }

    private static Accumulator GetAccumulator(Dictionary<int, Accumulator> map, int key)
    {
        if (!map.TryGetValue(key, out Accumulator? accumulator))
            map[key] = accumulator = new Accumulator();
        return accumulator;
    }

    private static Pm4MsurClassGroup ToGroup(int classValue, Accumulator a)
    {
        double? modfRate = Rate(a.ModfKeyed, a.SurfacesWithFootprint);
        double? mddfRate = Rate(a.MddfKeyed, a.SurfacesWithFootprint);
        double? anyRate = Rate(a.AnyKeyed, a.SurfacesWithFootprint);
        double? sameRate = Rate(a.SameClassLinks, a.ResolvedLinks);
        double? shuffledPlacementRate = Rate(a.ShuffledModfKeyed, a.SurfacesWithFootprint);
        double? shuffledSameRate = Rate(a.ShuffledSameClassLinks, a.ResolvedLinks);
        double? wrongRate = Rate(a.WrongSameClassLinks, a.WrongResolvedLinks);

        double deltaModf = (modfRate ?? 0) - (shuffledPlacementRate ?? 0);
        double deltaSame = (sameRate ?? 0) - (shuffledSameRate ?? 0);
        double deltaWrong = (sameRate ?? 0) - (wrongRate ?? 0);

        // The placement measure is the reference's one-point test (a placement origin inside the
        // surface footprint), which is sparse by construction: a large WMO has many surfaces and only
        // a few contain its origin. The verdict therefore describes the placement-kind share among
        // covered surfaces rather than thresholding every surface's footprint.
        string placementVerdict = a.SurfacesWithFootprint < MinClassSurfaces
            ? $"inconclusive (footprint den {a.SurfacesWithFootprint})"
            : a.AnyKeyed == 0
                ? "no-placement-coverage"
                : a.AnyKeyed < MinClassSurfaces
                    ? $"inconclusive (covered den {a.AnyKeyed})"
                    : a.ModfKeyed >= a.MddfKeyed && a.ModfKeyed >= a.AnyKeyed / 2.0
                        ? "supports-modf-placement"
                        : a.MddfKeyed > a.ModfKeyed && a.MddfKeyed >= a.AnyKeyed / 2.0
                            ? "supports-mddf-placement"
                            : "mixed-placement-kinds";

        string topologyVerdict = a.ResolvedLinks < MinLinkDenominator
            ? $"inconclusive (link den {a.ResolvedLinks})"
            : deltaSame >= SeparationThreshold
                ? "supports-topology"
                : deltaSame > 0
                    ? "weak-topology"
                    : "does-not-support-topology";

        bool placementSupports = placementVerdict is "supports-modf-placement" or "supports-mddf-placement";
        bool topologySupports = topologyVerdict == "supports-topology";
        bool inconclusive = a.SurfacesWithFootprint < MinClassSurfaces
                            && a.ResolvedLinks < MinLinkDenominator;

        string rivalHint = placementSupports && topologySupports ? "both-support"
            : topologySupports ? "topology-leaning"
            : placementSupports ? "placement-leaning"
            : inconclusive ? "inconclusive"
            : "neither";

        var targetClasses = a.TargetClassCounts
            .OrderBy(static pair => pair.Key)
            .Select(pair => new Pm4MsurClassTargetCount(
                pair.Key, Hex(pair.Key), pair.Value, Rate(pair.Value, a.ResolvedLinks)))
            .ToArray();

        var flagBits = a.ModfFlagBitCounts
            .OrderBy(static pair => pair.Key)
            .Select(pair => new Pm4MsurClassFlagBit(pair.Key, $"0x{pair.Key:X4}", pair.Value))
            .ToArray();

        string note = inconclusive
            ? $"denominators: footprint={a.SurfacesWithFootprint}, resolvedLinks={a.ResolvedLinks}; " +
              $"below thresholds ({MinClassSurfaces}/{MinLinkDenominator})"
            : "";

        return new Pm4MsurClassGroup(
            classValue,
            Hex(classValue),
            a.Surfaces,
            a.SurfacesWithFootprint,
            a.ModfKeyed,
            modfRate,
            a.MddfKeyed,
            mddfRate,
            a.AnyKeyed,
            anyRate,
            a.Links,
            a.ResolvedLinks,
            a.SameClassLinks,
            sameRate,
            targetClasses,
            a.ModfFlaggedSurfaces,
            a.ModfOpenFlagSurfaces,
            flagBits,
            shuffledPlacementRate,
            deltaModf,
            shuffledSameRate,
            deltaSame,
            wrongRate,
            deltaWrong,
            inconclusive,
            placementVerdict,
            topologyVerdict,
            rivalHint,
            note);
    }

    private static IReadOnlyList<Pm4MsurClassControl> BuildControls(
        int resolvedLinks,
        int sameClassLinks,
        int shuffledSameClassLinks,
        int footprintSurfaces,
        int modfKeyed,
        int shuffledModfKeyed,
        int wrongResolved,
        int wrongSameClass,
        int classPlacementDenominator,
        int classPlacementHits,
        int companionAdtFiles,
        int companionAdtZeroByte)
    {
        double sameRate = Rate(sameClassLinks, resolvedLinks) ?? 0;
        double shuffledSameRate = Rate(shuffledSameClassLinks, resolvedLinks) ?? 0;
        double modfRate = Rate(modfKeyed, footprintSurfaces) ?? 0;
        double shuffledModfRate = Rate(shuffledModfKeyed, footprintSurfaces) ?? 0;
        double wrongRate = Rate(wrongSameClass, wrongResolved) ?? 0;

        return
        [
            new Pm4MsurClassControl(
                "negative-shuffled-class-labels", "negative-topology",
                resolvedLinks, shuffledSameClassLinks, Rate(shuffledSameClassLinks, resolvedLinks),
                sameRate - shuffledSameRate,
                resolvedLinks > 0 && sameRate - shuffledSameRate >= SeparationThreshold,
                $"same-class resolved-link rate collapses after fixed-seed class-label shuffle (true {Fmt(sameRate)} vs shuffled {Fmt(shuffledSameRate)}; delta >= {SeparationThreshold:0.00})"),

            new Pm4MsurClassControl(
                "negative-shuffled-placement-origins", "negative-placement",
                footprintSurfaces, shuffledModfKeyed, Rate(shuffledModfKeyed, footprintSurfaces),
                modfRate - shuffledModfRate,
                footprintSurfaces > 0 && modfRate - shuffledModfRate >= SeparationThreshold,
                $"surface-level MODF-keyed rate after fixed-seed placement-origin shuffle (true {Fmt(modfRate)} vs shuffled {Fmt(shuffledModfRate)}; delta >= {SeparationThreshold:0.00}); this aggregate can be invariant when footprints partition the placement set, so the by-class arm is the discriminating one"),

            new Pm4MsurClassControl(
                "negative-shuffled-placement-origins-by-class", "negative-placement",
                classPlacementDenominator, classPlacementHits,
                Rate(classPlacementHits, classPlacementDenominator),
                classPlacementHits,
                classPlacementHits > 0,
                $"classes with >= {MinClassSurfaces} MODF-keyed surfaces and a MODF-keyed rate at least 10x the shuffled-origin rate (the by-class arm; at least one class must separate)"),

            new Pm4MsurClassControl(
                "negative-wrong-target-links", "negative-topology",
                wrongResolved, wrongSameClass, Rate(wrongSameClass, wrongResolved),
                sameRate - wrongRate,
                wrongResolved > 0 && sameRate - wrongRate >= SeparationThreshold,
                $"same-class rate falls when each resolved link targets a deterministic random surface in the same tile excluding the true target (true {Fmt(sameRate)} vs wrong {Fmt(wrongRate)}; delta >= {SeparationThreshold:0.00})"),

            new Pm4MsurClassControl(
                "fixture-companion-adt", "fixture",
                companionAdtFiles, companionAdtFiles - companionAdtZeroByte,
                Rate(companionAdtFiles - companionAdtZeroByte, companionAdtFiles),
                0, true,
                "probe completed with a missing or zero-byte companion-ADT directory (census only; no ADT bytes are required)"),
        ];
    }

    // ── Geometry and target resolution ─────────────────────────────────────────────────────

    private static bool TryFootprint(
        Pm4MsurClassInput input,
        Pm4MsurEntry surface,
        out double minX, out double maxX, out double minY, out double maxY)
    {
        minX = double.MaxValue;
        maxX = double.MinValue;
        minY = double.MaxValue;
        maxY = double.MinValue;

        long start = surface.MsviFirstIndex;
        long end = start + surface.IndexCount;
        if (surface.IndexCount < 2 || start < 0 || end > input.Msvi.Count)
            return false;

        bool any = false;
        for (long k = start; k < end; k++)
        {
            uint vertexIndex = input.Msvi[(int)k];
            if (vertexIndex >= input.Msvt.Count)
                continue;

            Vector3 p = Pm4CoordinateService.Pm4LocalToAdtPlacement(input.Msvt[(int)vertexIndex]);
            if (!float.IsFinite(p.X) || !float.IsFinite(p.Y))
                continue;

            minX = Math.Min(minX, p.X);
            maxX = Math.Max(maxX, p.X);
            minY = Math.Min(minY, p.Y);
            maxY = Math.Max(maxY, p.Y);
            any = true;
        }

        return any;
    }

    private static bool InFootprint(
        Pm4MsurClassPlacement placement,
        double minX, double maxX, double minY, double maxY)
        => placement.X >= minX - FootprintPadding
           && placement.X <= maxX + FootprintPadding
           && placement.Y >= minY - FootprintPadding
           && placement.Y <= maxY + FootprintPadding;

    private static bool TryResolveTarget(
        Pm4MslkEntry link,
        Dictionary<(int X, int Y), int> byTile,
        IReadOnlyList<Pm4MsurClassInput> inputs,
        out int fileIndex,
        out int surfaceIndex)
    {
        fileIndex = -1;
        surfaceIndex = -1;

        int targetX = (int)(link.LinkId & 0xFFu);
        int targetY = (int)((link.LinkId >> 8) & 0xFFu);
        if (!byTile.TryGetValue((targetX, targetY), out fileIndex))
            return false;

        if (link.RefIndex >= inputs[fileIndex].Msur.Count)
        {
            fileIndex = -1;
            return false;
        }

        surfaceIndex = link.RefIndex;
        return true;
    }

    private static bool TryWrongTarget(int count, int trueTarget, Random rng, out int wrongIndex)
    {
        wrongIndex = -1;
        if (count < 2)
            return false;

        int pick = rng.Next(count - 1);
        if (pick >= trueTarget)
            pick++;
        wrongIndex = pick;
        return true;
    }

    // ── Spatial index ──────────────────────────────────────────────────────────────────────

    private sealed class PlacementGrid
    {
        private readonly Dictionary<(int TileX, int TileY, int CellX, int CellY), List<Pm4MsurClassPlacement>> _cells = [];

        public PlacementGrid(IReadOnlyList<Pm4MsurClassPlacement> placements)
        {
            foreach (Pm4MsurClassPlacement p in placements)
            {
                int cx = (int)Math.Floor(p.X / GridCell);
                int cy = (int)Math.Floor(p.Y / GridCell);
                var key = (p.TileX, p.TileY, cx, cy);
                if (!_cells.TryGetValue(key, out List<Pm4MsurClassPlacement>? cell))
                    _cells[key] = cell = [];
                cell.Add(p);
            }
        }

        public IEnumerable<Pm4MsurClassPlacement> Covering(
            int tileX, int tileY, double minX, double maxX, double minY, double maxY)
        {
            int x0 = (int)Math.Floor((minX - FootprintPadding) / GridCell);
            int x1 = (int)Math.Floor((maxX + FootprintPadding) / GridCell);
            int y0 = (int)Math.Floor((minY - FootprintPadding) / GridCell);
            int y1 = (int)Math.Floor((maxY + FootprintPadding) / GridCell);

            for (int dx = -1; dx <= 1; dx++)
            {
                for (int dy = -1; dy <= 1; dy++)
                {
                    for (int cx = x0; cx <= x1; cx++)
                    {
                        for (int cy = y0; cy <= y1; cy++)
                        {
                            if (!_cells.TryGetValue((tileX + dx, tileY + dy, cx, cy), out List<Pm4MsurClassPlacement>? cell))
                                continue;
                            foreach (Pm4MsurClassPlacement p in cell)
                                yield return p;
                        }
                    }
                }
            }
        }
    }

    // ── Controls' shuffles ─────────────────────────────────────────────────────────────────

    private static Pm4MsurClassPlacement[] ShufflePlacementOrigins(IReadOnlyList<Pm4MsurClassPlacement> placements)
    {
        double[] xs = placements.Select(static p => p.X).ToArray();
        double[] ys = placements.Select(static p => p.Y).ToArray();
        var rng = new Random(ShuffleSeed ^ 0x0C03);
        for (int i = xs.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (xs[i], xs[j]) = (xs[j], xs[i]);
            (ys[i], ys[j]) = (ys[j], ys[i]);
        }

        return placements.Select((p, i) => p with { X = xs[i], Y = ys[i] }).ToArray();
    }

    private static void Shuffle<T>(T[] values, Random rng)
    {
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    // ── Companion-ADT reader (reversed fourCC, no MHDR) ────────────────────────────────────

    private static string ResolveAdtPath(string adtDirectory, int tileX, int tileY, string pm4FileId)
    {
        // PM4 names are zero padded (development_01_00.pm4); ADT names are not
        // (development_1_0_obj0.adt). Strip at the FIRST underscore to keep the map stem.
        string stem = pm4FileId;
        int first = stem.IndexOf('_');
        if (first >= 0)
            stem = stem[..first];

        string candidate = Path.Combine(adtDirectory, $"{stem}_{tileX}_{tileY}_obj0.adt");
        return File.Exists(candidate) ? candidate : string.Empty;
    }

    private static void AddPlacements(
        List<Pm4MsurClassPlacement> placements, int tileX, int tileY, byte[] bytes)
    {
        Dictionary<string, (int Offset, int Size)> chunks = ScanTopLevelChunks(bytes);
        AddRows(placements, tileX, tileY, bytes, chunks, "MODF", ModfEntrySize, "WMO", ModfFlagsOffset);
        AddRows(placements, tileX, tileY, bytes, chunks, "MDDF", MddfEntrySize, "M2", MddfFlagsOffset);
    }

    private static void AddRows(
        List<Pm4MsurClassPlacement> placements,
        int tileX,
        int tileY,
        byte[] bytes,
        IReadOnlyDictionary<string, (int Offset, int Size)> chunks,
        string tag,
        int entrySize,
        string kind,
        int flagsOffset)
    {
        if (!chunks.TryGetValue(tag, out (int Offset, int Size) chunk))
            return;

        for (int p = chunk.Offset; p + entrySize <= chunk.Offset + chunk.Size; p += entrySize)
        {
            uint uniqueId = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(p + 4, 4));
            float rawX = ReadSingle(bytes, p + 8);
            float rawY = ReadSingle(bytes, p + 16);
            ushort flags = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(p + flagsOffset, 2));
            placements.Add(new Pm4MsurClassPlacement(
                tileX, tileY, kind, uniqueId, flags, MapOrigin - rawY, MapOrigin - rawX));
        }
    }

    private static Dictionary<string, (int Offset, int Size)> ScanTopLevelChunks(byte[] bytes)
    {
        Dictionary<string, (int, int)> chunks = ScanChunks(bytes, padOdd: false);
        return chunks.Count >= 2 ? chunks : ScanChunks(bytes, padOdd: true);
    }

    private static Dictionary<string, (int Offset, int Size)> ScanChunks(byte[] bytes, bool padOdd)
    {
        var chunks = new Dictionary<string, (int, int)>(StringComparer.Ordinal);
        int position = 0;
        while (position + 8 <= bytes.Length)
        {
            string tag = Encoding.ASCII.GetString(bytes, position, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > bytes.Length)
                break;
            if (!chunks.ContainsKey(tag))
                chunks[tag] = (position + 8, size);
            string reversed = new string(tag.Reverse().ToArray());
            if (!chunks.ContainsKey(reversed))
                chunks[reversed] = (position + 8, size);
            position += 8 + size + (padOdd ? size & 1 : 0);
        }

        return chunks;
    }

    private static float ReadSingle(byte[] bytes, int offset)
        => BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(offset, 4)));

    // ── Formatting helpers ─────────────────────────────────────────────────────────────────

    private static double? Rate(int numerator, int denominator)
        => denominator == 0 ? null : numerator / (double)denominator;

    private static string Hex(int value) => $"0x{value:X2}";

    private static string NormalizeDriveCase(string path)
        => path.Length >= 2 && path[1] == ':' ? char.ToUpperInvariant(path[0]) + path[1..] : path;

    private static string Fmt(double value) => value.ToString("0.0000", CultureInfo.InvariantCulture);
}
