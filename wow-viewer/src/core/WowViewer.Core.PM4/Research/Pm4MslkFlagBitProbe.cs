using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>One file's read-only input to the Q07 MSLK flag-bit probe.</summary>
/// <remarks>
/// <see cref="Msvt"/>/<see cref="Msvi"/> are required because the four metrics are geometric: the
/// source polygon edge comes from the owning <c>MSUR</c> vertex window, and the target polygon comes
/// from the addressed <c>MSUR</c> in the same or a neighbouring tile.
/// </remarks>
public sealed record Pm4MslkFlagBitInput(
    string FileId, int TileX, int TileY,
    IReadOnlyList<Pm4MsurEntry> Msur,
    IReadOnlyList<Pm4MslkEntry> Mslk,
    IReadOnlyList<Vector3> Msvt,
    IReadOnlyList<uint> Msvi);

/// <summary>Census of the optional companion-ADT fixture. No ADT bytes are read.</summary>
public sealed record Pm4MslkFlagBitAdtCensus(bool Present, int FilesTotal, int FilesZeroByte);

/// <summary>
/// One flag stratum's four geometric metrics. Every rate carries its denominator
/// (<see cref="ValidGeometry"/>); a stratum below the minimum denominator is marked
/// <see cref="Inconclusive"/> rather than reported as a result.
/// </summary>
public sealed record Pm4MslkFlagBitGroup(
    string Label,
    int FlagValue,
    string Kind,
    long Links,
    long ResolvedTargets,
    long ValidGeometry,
    long BothEndpointsOnTarget,
    double BothEndpointsOnTargetRate,
    long Collinear,
    double CollinearRate,
    double MeanMidpointSeparation,
    double? MedianMidpointSeparation,
    double MeanGap,
    double? MedianGap,
    double MeanHeightDelta,
    double? MedianHeightDelta,
    long TargetHigher,
    double TargetHigherRate,
    long HeightDeltaWithinTolerance,
    double HeightDeltaWithinToleranceRate,
    bool Inconclusive,
    string Note);

/// <summary>
/// A named positive, negative or fixture control with an a priori pass criterion.
/// <see cref="Delta"/> carries the separation from the positive arm where one is defined.
/// </summary>
public sealed record Pm4MslkFlagBitControl(
    string Name, string Role, long Denominator, long Hits, double Rate, bool Passed, string Criterion,
    double Delta = 0);

/// <summary>Complete read-only Q07 report. All rates carry their denominators.</summary>
public sealed record Pm4MslkFlagBitReport(
    string InputDirectory,
    string AdtDirectory,
    bool AdtDirectoryPresent,
    int AdtFilesTotal,
    int AdtFilesZeroByte,
    int FilesTotal,
    int FilesZeroByte,
    int FilesWithGeometry,
    long MslkRecords,
    long ResolvedTargets,
    long UnresolvedTargets,
    long InvalidSourceOrdinal,
    long InvalidSourceGeometry,
    double ToleranceYards,
    int MinGroupDenominator,
    IReadOnlyList<Pm4MslkFlagBitGroup> ExactFlagGroups,
    IReadOnlyList<Pm4MslkFlagBitGroup> BitGroups,
    IReadOnlyList<Pm4MslkFlagBitControl> Controls,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only discriminating probe for Spec 279 Q07: the remaining <c>MSLK._0x00</c> bits.
/// </summary>
/// <remarks>
/// <para>
/// <b>Field layout (verified against <see cref="Pm4ResearchReader.ParseMslk"/>, 20-byte stride).</b>
/// <c>0x00</c> u8 <see cref="Pm4MslkEntry.TypeFlags"/>; <c>0x01</c> u8
/// <see cref="Pm4MslkEntry.Subtype"/> (source-polygon edge ordinal, reference §4.3); <c>0x02</c> u16
/// zero; <c>0x04</c> u32 <see cref="Pm4MslkEntry.GroupObjectId"/>; <c>0x08</c> i24
/// <see cref="Pm4MslkEntry.MspiFirstIndex"/>; <c>0x0B</c> u8
/// <see cref="Pm4MslkEntry.MspiIndexCount"/>; <c>0x0C</c> u32
/// <see cref="Pm4MslkEntry.LinkId"/> (target tile id); <c>0x10</c> <b>u16</b>
/// <see cref="Pm4MslkEntry.RefIndex"/> (target <c>MSUR</c> index); <c>0x14</c> u16
/// <see cref="Pm4MslkEntry.SystemFlag"/>. The task brief's "0x10 u32 target MSUR index" is a
/// mis-width: the reader is the authority and reads a u16 at 0x10 plus a u16 at 0x14.
/// </para>
/// <para>
/// <b>Target edge definition.</b> An <c>MSLK</c> record carries only the <i>source</i> edge ordinal.
/// The target edge is therefore defined as the target-polygon edge nearest to the source edge
/// midpoint (minimum point-to-segment distance). This is a probe definition, not a decoded field:
/// it asks "does the target polygon have an edge that shares this line?", which is exactly the
/// rival set (fully shared / partly shared collinear / non-collinear).
/// </para>
/// <para>
/// <b>Metrics.</b>
/// <list type="number">
/// <item><b>Endpoint-on-target</b>: both source-edge endpoints lie within 0.1 yd of the target
/// polygon boundary (3D point-to-segment distance). This reproduces the register's Exp L1
/// <c>672,246/672,246</c> full-share measurement.</item>
/// <item><b>Collinearity</b>: all four endpoints of the source and nearest target edge lie within
/// 0.1 yd of both infinite edge lines (angle and offset together).</item>
/// <item><b>Edge separation</b>: 3D distance between the source and nearest target edge midpoints,
/// plus the minimum endpoint-to-segment gap (approximate for crossing edges).</item>
/// <item><b>Target height delta</b>: signed Z difference <c>targetMid.Z - sourceMid.Z</c>.</item>
/// </list>
/// </para>
/// <para>
/// <b>Controls.</b> Positive: the bit-0x01 "full-share family" endpoint-on-target rate (register
/// <c>672,246/672,246</c>). Negative: fixed-seed (<see cref="ShuffleSeed"/>) shuffled flag labels and
/// wrong-target links (each source paired with a random same-tile polygon other than itself). Fixture:
/// a missing or zero-byte companion-ADT directory is a census only and must not crash the probe.
/// </para>
/// <para>
/// Read-only: no production reader, writer, viewer, client root, GPU or ADT bytes are touched, and no
/// per-link data is exported. Compilation and unit tests never prove runtime, visual, FPS, audio or
/// real-client behaviour.
/// </para>
/// </remarks>
public static class Pm4MslkFlagBitProbe
{
    /// <summary>Fixed seed for the shuffled-label and wrong-target controls (manifest seed).</summary>
    public const int ShuffleSeed = 20261206;

    /// <summary>Geometric tolerance in yards for "on target" and "collinear".</summary>
    public const float ToleranceYards = 0.1f;

    /// <summary>Minimum valid-geometry denominator before a stratum is treated as a result.</summary>
    public const int MinGroupDenominator = 100;

    private static readonly int[] Bits = [0x01, 0x02, 0x04, 0x08, 0x10];

    /// <summary>Loads every <c>*.pm4</c> in <paramref name="directory"/> and runs the probe.</summary>
    public static Pm4MslkFlagBitReport AnalyzeDirectory(string directory, string? adtDirectory = null)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(directory);
        var inputs = new List<Pm4MslkFlagBitInput>();
        int zeroByte = 0;

        foreach (string path in Directory
                     .EnumerateFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
                     .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase))
        {
            if (!Pm4CoordinateService.TryParseTileCoordinates(path, out int tileX, out int tileY))
                continue;

            byte[] bytes = File.ReadAllBytes(path);
            if (bytes.Length == 0)
            {
                zeroByte++;
                continue;
            }

            Pm4KnownChunkSet chunks = Pm4ResearchReader.Read(bytes, path).KnownChunks;
            inputs.Add(new Pm4MslkFlagBitInput(
                Path.GetFileName(path), tileX, tileY,
                chunks.Msur, chunks.Mslk, chunks.Msvt, chunks.Msvi));
        }

        Pm4MslkFlagBitAdtCensus adt = CensusAdts(adtDirectory);
        return Analyze(inputs, resolved, zeroByte, adt);
    }

    /// <summary>Runs the probe over pre-extracted inputs (used by unit tests).</summary>
    public static Pm4MslkFlagBitReport Analyze(
        IReadOnlyList<Pm4MslkFlagBitInput> inputs,
        string inputDirectory = "",
        int filesZeroByte = 0,
        Pm4MslkFlagBitAdtCensus? adtCensus = null)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        adtCensus ??= new Pm4MslkFlagBitAdtCensus(false, 0, 0);

        int fileCount = inputs.Count;
        var byTile = new Dictionary<(int X, int Y), int>();
        var polygons = new Vector3[]?[fileCount][];
        int invalidSourceGeometry = 0;
        int filesWithGeometry = 0;

        for (int f = 0; f < fileCount; f++)
        {
            Pm4MslkFlagBitInput input = inputs[f];
            if (!byTile.TryAdd((input.TileX, input.TileY), f))
                throw new ArgumentException($"Duplicate tile coordinates ({input.TileX},{input.TileY}).");

            polygons[f] = BuildPolygons(input, out int invalid);
            invalidSourceGeometry += invalid;
            if (Array.Exists(polygons[f], static p => p is not null))
                filesWithGeometry++;
        }

        var exact = new Dictionary<int, Accumulator>();
        var bitSet = new Dictionary<int, Accumulator>();
        var bitClear = new Dictionary<int, Accumulator>();
        foreach (int bit in Bits)
        {
            bitSet[bit] = new Accumulator(collectSamples: false);
            bitClear[bit] = new Accumulator(collectSamples: false);
        }

        long mslkRecords = 0, resolvedTargets = 0, unresolvedTargets = 0, invalidSourceOrdinal = 0;
        long wrongDenominator = 0, wrongHits = 0;
        var validSamples = new List<(byte Flags, bool BothOnTarget)>();
        var wrongRng = new Random(ShuffleSeed ^ 0x5A5A);

        for (int f = 0; f < fileCount; f++)
        {
            Pm4MslkFlagBitInput input = inputs[f];
            IReadOnlyList<Pm4MsurEntry> msur = input.Msur;
            IReadOnlyList<Pm4MslkEntry> mslk = input.Mslk;
            Vector3[]?[] filePolygons = polygons[f];

            var sourceOfLink = new int[mslk.Count];
            Array.Fill(sourceOfLink, -1);
            for (int s = 0; s < msur.Count; s++)
            {
                long start = msur[s]._0x18;
                long end = start + msur[s].AttributeMask;
                if (start < 0 || end > mslk.Count)
                    continue;
                for (long k = start; k < end; k++)
                {
                    // First owning surface wins, matching the receipted adjacency probe's scan order.
                    if (sourceOfLink[(int)k] < 0)
                        sourceOfLink[(int)k] = s;
                }
            }

            for (int k = 0; k < mslk.Count; k++)
            {
                mslkRecords++;
                Pm4MslkEntry link = mslk[k];
                int sourceSurface = sourceOfLink[k];
                Vector3[]? sourcePolygon = sourceSurface >= 0 ? filePolygons[sourceSurface] : null;
                bool sourceEdgeValid = TrySourceEdge(sourcePolygon, link.Subtype, out Edge sourceEdge);
                if (!sourceEdgeValid && sourcePolygon is not null)
                    invalidSourceOrdinal++;

                Vector3[]? targetPolygon = ResolveTarget(link, byTile, inputs, polygons);
                if (targetPolygon is null)
                    unresolvedTargets++;
                else
                    resolvedTargets++;

                Accumulator exactGroup = GetExact(exact, link.TypeFlags);
                exactGroup.Links++;
                if (targetPolygon is not null)
                    exactGroup.ResolvedTargets++;

                foreach (int bit in Bits)
                {
                    Accumulator set = bitSet[bit];
                    Accumulator clear = bitClear[bit];
                    if ((link.TypeFlags & bit) != 0)
                    {
                        set.Links++;
                        if (targetPolygon is not null) set.ResolvedTargets++;
                    }
                    else
                    {
                        clear.Links++;
                        if (targetPolygon is not null) clear.ResolvedTargets++;
                    }
                }

                if (!sourceEdgeValid || targetPolygon is null)
                    continue;

                Measurement measurement = Measure(sourceEdge, targetPolygon, ToleranceYards);
                exactGroup.Add(measurement, ToleranceYards);
                foreach (int bit in Bits)
                {
                    if ((link.TypeFlags & bit) != 0)
                        bitSet[bit].Add(measurement, ToleranceYards);
                    else
                        bitClear[bit].Add(measurement, ToleranceYards);
                }

                validSamples.Add((link.TypeFlags, measurement.BothEndpointsOnTarget));

                // Wrong-target control: pair this source edge with a random same-tile polygon that is
                // not the source itself. A single-polygon tile contributes no denominator.
                if (filePolygons.Length > 1)
                {
                    int pick = wrongRng.Next(filePolygons.Length - 1);
                    if (pick >= sourceSurface)
                        pick++;
                    Vector3[]? wrong = filePolygons[pick];
                    if (wrong is not null && wrong.Length >= 2)
                    {
                        wrongDenominator++;
                        if (BothEndpointsOnTarget(sourceEdge, wrong, ToleranceYards))
                            wrongHits++;
                    }
                }
            }
        }

        IReadOnlyList<Pm4MslkFlagBitGroup> exactGroups = exact
            .OrderBy(static pair => pair.Key)
            .Select(pair => ToGroup($"0x{pair.Key:X2}", pair.Key, "exact", pair.Value))
            .ToArray();

        var bitGroups = new List<Pm4MslkFlagBitGroup>();
        foreach (int bit in Bits)
        {
            bitGroups.Add(ToGroup($"bit 0x{bit:X2} set", bit, "bit-set", bitSet[bit]));
            bitGroups.Add(ToGroup($"bit 0x{bit:X2} clear", bit, "bit-clear", bitClear[bit]));
        }

        IReadOnlyList<Pm4MslkFlagBitControl> controls = BuildControls(
            bitSet, exact, validSamples, wrongDenominator, wrongHits, adtCensus);

        string[] notes =
        [
            "Field layout verified against Pm4ResearchReader.ParseMslk (20-byte stride): 0x10 is a u16 RefIndex and 0x14 a u16 SystemFlag; the brief's '0x10 u32' is a mis-width.",
            "Target edge = the target-polygon edge nearest the source edge midpoint (probe definition, not decoded semantics).",
            "Collinearity = all four endpoints of the source and nearest target edge within 0.1 yd of both infinite edge lines (angle and offset together).",
            "Gap is the minimum endpoint-to-segment distance; it is exact for disjoint/collinear edges and approximate for crossing edges.",
            "Endpoint-on-target reproduces the register's Exp L1 full-share measurement (672,246/672,246) on the bit-0x01 population.",
            $"Shuffled-label and wrong-target controls use the fixed manifest seed {ShuffleSeed}; no per-link data is exported.",
            "The companion ADT is a census-only fixture: no ADT bytes are read, and a missing or zero-byte directory must not crash the probe.",
            "Read-only: no production reader, writer, viewer, client root, GPU or training path is touched. Compilation and unit tests never prove runtime, visual, FPS, audio or real-client behaviour.",
        ];

        return new Pm4MslkFlagBitReport(
            inputDirectory,
            adtCensus.Present ? "(supplied)" : "(none)",
            adtCensus.Present, adtCensus.FilesTotal, adtCensus.FilesZeroByte,
            inputs.Count, filesZeroByte, filesWithGeometry,
            mslkRecords, resolvedTargets, unresolvedTargets,
            invalidSourceOrdinal, invalidSourceGeometry,
            ToleranceYards, MinGroupDenominator,
            exactGroups, bitGroups, controls, notes);
    }

    // ---------- geometry ----------

    private readonly record struct Edge(Vector3 A, Vector3 B)
    {
        public Vector3 Midpoint => (A + B) * 0.5f;
    }

    private readonly record struct Measurement(
        bool BothEndpointsOnTarget, bool Collinear,
        double MidpointSeparation, double Gap, double HeightDelta);

    private static Vector3[]?[] BuildPolygons(Pm4MslkFlagBitInput input, out int invalid)
    {
        var polygons = new Vector3[]?[input.Msur.Count];
        invalid = 0;
        for (int i = 0; i < input.Msur.Count; i++)
        {
            Pm4MsurEntry surface = input.Msur[i];
            long start = surface.MsviFirstIndex;
            long end = start + surface.IndexCount;
            if (surface.IndexCount < 2 || start < 0 || end > input.Msvi.Count)
            {
                invalid++;
                continue;
            }

            var points = new Vector3[surface.IndexCount];
            bool ok = true;
            for (int j = 0; j < surface.IndexCount; j++)
            {
                uint vertexIndex = input.Msvi[(int)(start + j)];
                if (vertexIndex >= input.Msvt.Count)
                {
                    ok = false;
                    break;
                }

                Vector3 vertex = input.Msvt[(int)vertexIndex];
                if (!IsFinite(vertex))
                {
                    ok = false;
                    break;
                }

                points[j] = vertex;
            }

            if (!ok)
            {
                invalid++;
                continue;
            }

            polygons[i] = points;
        }

        return polygons;
    }

    private static bool TrySourceEdge(Vector3[]? polygon, byte ordinal, out Edge edge)
    {
        edge = default;
        if (polygon is null || polygon.Length < 2)
            return false;
        int index = ordinal;
        if (index >= polygon.Length)
            return false;
        edge = new Edge(polygon[index], polygon[(index + 1) % polygon.Length]);
        return true;
    }

    private static Vector3[]? ResolveTarget(
        Pm4MslkEntry link,
        Dictionary<(int X, int Y), int> byTile,
        IReadOnlyList<Pm4MslkFlagBitInput> inputs,
        Vector3[]?[][] polygons)
    {
        // Every record carries the 0xFFFF high half; local links name their own tile (phase-2h).
        int targetX = (int)(link.LinkId & 0xFFu);
        int targetY = (int)((link.LinkId >> 8) & 0xFFu);
        if (!byTile.TryGetValue((targetX, targetY), out int targetFile))
            return null;
        if (link.RefIndex >= inputs[targetFile].Msur.Count)
            return null;
        return polygons[targetFile][link.RefIndex];
    }

    private static Measurement Measure(Edge source, Vector3[] target, float tolerance)
    {
        bool both = BothEndpointsOnTarget(source, target, tolerance);
        Edge nearest = NearestEdge(source.Midpoint, target);
        bool collinear = Collinear(source, nearest, tolerance);
        double separation = Vector3.Distance(source.Midpoint, nearest.Midpoint);
        double gap = SegmentDistance(source, nearest);
        double heightDelta = nearest.Midpoint.Z - source.Midpoint.Z;
        return new Measurement(both, collinear, separation, gap, heightDelta);
    }

    private static bool BothEndpointsOnTarget(Edge source, Vector3[] target, float tolerance)
        => BoundaryDistance(source.A, target) <= tolerance
           && BoundaryDistance(source.B, target) <= tolerance;

    private static Edge NearestEdge(Vector3 point, Vector3[] polygon)
    {
        Edge best = default;
        float bestDistance = float.PositiveInfinity;
        for (int i = 0; i < polygon.Length; i++)
        {
            Edge edge = new(polygon[i], polygon[(i + 1) % polygon.Length]);
            float distance = PointSegmentDistanceSquared(point, edge.A, edge.B);
            if (distance < bestDistance)
            {
                bestDistance = distance;
                best = edge;
            }
        }

        return best;
    }

    private static bool Collinear(Edge a, Edge b, float tolerance)
    {
        if (a.A == a.B || b.A == b.B)
            return false;
        return PointLineDistance(a.A, b) <= tolerance
               && PointLineDistance(a.B, b) <= tolerance
               && PointLineDistance(b.A, a) <= tolerance
               && PointLineDistance(b.B, a) <= tolerance;
    }

    private static float BoundaryDistance(Vector3 point, Vector3[] polygon)
    {
        float best = float.PositiveInfinity;
        for (int i = 0; i < polygon.Length; i++)
        {
            float distance = PointSegmentDistanceSquared(point, polygon[i], polygon[(i + 1) % polygon.Length]);
            if (distance < best)
                best = distance;
        }

        return MathF.Sqrt(best);
    }

    private static float PointLineDistance(Vector3 point, Edge edge)
    {
        Vector3 direction = edge.B - edge.A;
        float lengthSquared = direction.LengthSquared();
        if (lengthSquared <= 1e-12f)
            return Vector3.Distance(point, edge.A);
        float t = Vector3.Dot(point - edge.A, direction) / lengthSquared;
        return Vector3.Distance(point, edge.A + direction * t);
    }

    private static float PointSegmentDistanceSquared(Vector3 point, Vector3 a, Vector3 b)
    {
        Vector3 ab = b - a;
        float lengthSquared = ab.LengthSquared();
        if (lengthSquared <= 1e-12f)
            return Vector3.DistanceSquared(point, a);
        float t = Math.Clamp(Vector3.Dot(point - a, ab) / lengthSquared, 0f, 1f);
        return Vector3.DistanceSquared(point, a + ab * t);
    }

    private static double SegmentDistance(Edge a, Edge b)
    {
        float best = MathF.Min(
            MathF.Min(PointSegmentDistanceSquared(a.A, b.A, b.B), PointSegmentDistanceSquared(a.B, b.A, b.B)),
            MathF.Min(PointSegmentDistanceSquared(b.A, a.A, a.B), PointSegmentDistanceSquared(b.B, a.A, a.B)));
        return MathF.Sqrt(best);
    }

    private static bool IsFinite(Vector3 value)
        => float.IsFinite(value.X) && float.IsFinite(value.Y) && float.IsFinite(value.Z);

    // ---------- accumulation ----------

    private sealed class Accumulator
    {
        private readonly List<double>? _separations;
        private readonly List<double>? _gaps;
        private readonly List<double>? _heightDeltas;

        public Accumulator(bool collectSamples)
        {
            if (!collectSamples)
                return;
            _separations = [];
            _gaps = [];
            _heightDeltas = [];
        }

        public long Links;
        public long ResolvedTargets;
        public long ValidGeometry;
        public long BothEndpointsOnTarget;
        public long Collinear;
        public long TargetHigher;
        public long HeightDeltaWithinTolerance;
        public double SumSeparation;
        public double SumGap;
        public double SumHeightDelta;

        public void Add(in Measurement measurement, float tolerance)
        {
            ValidGeometry++;
            if (measurement.BothEndpointsOnTarget) BothEndpointsOnTarget++;
            if (measurement.Collinear) Collinear++;
            if (measurement.HeightDelta > 0) TargetHigher++;
            if (Math.Abs(measurement.HeightDelta) <= tolerance) HeightDeltaWithinTolerance++;
            SumSeparation += measurement.MidpointSeparation;
            SumGap += measurement.Gap;
            SumHeightDelta += measurement.HeightDelta;
            _separations?.Add(measurement.MidpointSeparation);
            _gaps?.Add(measurement.Gap);
            _heightDeltas?.Add(measurement.HeightDelta);
        }

        public double? MedianSeparation => Median(_separations);
        public double? MedianGap => Median(_gaps);
        public double? MedianHeightDelta => Median(_heightDeltas);
    }

    private static Accumulator GetExact(Dictionary<int, Accumulator> map, int key)
    {
        if (!map.TryGetValue(key, out Accumulator? accumulator))
            map[key] = accumulator = new Accumulator(collectSamples: true);
        return accumulator;
    }

    private static double? Median(List<double>? values)
    {
        if (values is null || values.Count == 0)
            return null;
        values.Sort();
        int n = values.Count;
        return n % 2 == 1 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) * 0.5;
    }

    private static Pm4MslkFlagBitGroup ToGroup(string label, int flagValue, string kind, Accumulator accumulator)
    {
        double Rate(long hits) => accumulator.ValidGeometry == 0
            ? 0
            : (double)hits / accumulator.ValidGeometry;
        double Mean(double sum) => accumulator.ValidGeometry == 0
            ? 0
            : sum / accumulator.ValidGeometry;

        bool inconclusive = accumulator.ValidGeometry < MinGroupDenominator;
        return new Pm4MslkFlagBitGroup(
            label, flagValue, kind,
            accumulator.Links, accumulator.ResolvedTargets, accumulator.ValidGeometry,
            accumulator.BothEndpointsOnTarget, Rate(accumulator.BothEndpointsOnTarget),
            accumulator.Collinear, Rate(accumulator.Collinear),
            Mean(accumulator.SumSeparation), accumulator.MedianSeparation,
            Mean(accumulator.SumGap), accumulator.MedianGap,
            Mean(accumulator.SumHeightDelta), accumulator.MedianHeightDelta,
            accumulator.TargetHigher, Rate(accumulator.TargetHigher),
            accumulator.HeightDeltaWithinTolerance, Rate(accumulator.HeightDeltaWithinTolerance),
            inconclusive,
            inconclusive
                ? $"denominator {accumulator.ValidGeometry} < {MinGroupDenominator}; inconclusive"
                : "");
    }

    // ---------- controls ----------

    private static IReadOnlyList<Pm4MslkFlagBitControl> BuildControls(
        Dictionary<int, Accumulator> bitSet,
        Dictionary<int, Accumulator> exact,
        List<(byte Flags, bool BothOnTarget)> validSamples,
        long wrongDenominator,
        long wrongHits,
        Pm4MslkFlagBitAdtCensus adtCensus)
    {
        var controls = new List<Pm4MslkFlagBitControl>();

        Accumulator flag1 = bitSet[0x01];
        double flag1Rate = flag1.ValidGeometry == 0
            ? 0
            : (double)flag1.BothEndpointsOnTarget / flag1.ValidGeometry;
        controls.Add(new Pm4MslkFlagBitControl(
            "positive_flag1FullShare", "positive",
            flag1.ValidGeometry, flag1.BothEndpointsOnTarget, flag1Rate,
            flag1.ValidGeometry > 0 && flag1Rate > 0.99,
            "bit 0x01 set: both source-edge endpoints on the target polygon within 0.1 yd, rate > 0.99 (register: 672,246/672,246)"));

        Accumulator exact1 = exact.TryGetValue(0x01, out Accumulator? e1) ? e1 : new Accumulator(false);
        double exact1Rate = exact1.ValidGeometry == 0
            ? 0
            : (double)exact1.BothEndpointsOnTarget / exact1.ValidGeometry;
        controls.Add(new Pm4MslkFlagBitControl(
            "alternative_exact0x01", "alternative-metric",
            exact1.ValidGeometry, exact1.BothEndpointsOnTarget, exact1Rate,
            true,
            "reported, not a pass criterion: exact TypeFlags == 0x01 endpoint-on-target rate"));

        byte[] shuffled = validSamples.Select(static sample => sample.Flags).ToArray();
        Shuffle(shuffled, new Random(ShuffleSeed));
        long shuffledDenominator = 0, shuffledHits = 0;
        for (int i = 0; i < validSamples.Count; i++)
        {
            if ((shuffled[i] & 0x01) == 0)
                continue;
            shuffledDenominator++;
            if (validSamples[i].BothOnTarget)
                shuffledHits++;
        }

        double shuffledRate = shuffledDenominator == 0
            ? 0
            : (double)shuffledHits / shuffledDenominator;
        double shuffledDelta = flag1Rate - shuffledRate;
        controls.Add(new Pm4MslkFlagBitControl(
            "negative_shuffledFlagLabels", "negative",
            shuffledDenominator, shuffledHits, shuffledRate,
            shuffledDenominator > 0 && shuffledRate < 0.5,
            "a priori absolute arm: flag-1 endpoint-on-target rate collapses below 0.50 after fixed-seed label shuffle",
            shuffledDelta));
        controls.Add(new Pm4MslkFlagBitControl(
            "negative_shuffledFlagLabels_relative", "negative",
            shuffledDenominator, shuffledHits, shuffledRate,
            shuffledDenominator > 0 && shuffledDelta > 0.20,
            "relative arm: real flag-1 rate minus shuffled-label rate > 0.20 (the absolute <0.50 arm is reported separately)",
            shuffledDelta));

        double wrongRate = wrongDenominator == 0 ? 0 : (double)wrongHits / wrongDenominator;
        controls.Add(new Pm4MslkFlagBitControl(
            "negative_wrongTarget", "negative",
            wrongDenominator, wrongHits, wrongRate,
            wrongDenominator > 0 && wrongRate < 0.5,
            "endpoint-on-target rate < 0.50 when each source edge is paired with a random same-tile polygon other than itself"));

        controls.Add(new Pm4MslkFlagBitControl(
            "fixture_companionAdt", "fixture",
            adtCensus.FilesTotal, adtCensus.FilesTotal - adtCensus.FilesZeroByte,
            adtCensus.FilesTotal == 0 ? 0 : (double)(adtCensus.FilesTotal - adtCensus.FilesZeroByte) / adtCensus.FilesTotal,
            true,
            "probe completed with a missing or zero-byte companion-ADT directory (census only; no ADT bytes are read)"));

        return controls;
    }

    private static void Shuffle<T>(T[] values, Random rng)
    {
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    // ---------- ADT fixture census ----------

    private static Pm4MslkFlagBitAdtCensus CensusAdts(string? adtDirectory)
    {
        if (string.IsNullOrWhiteSpace(adtDirectory) || !Directory.Exists(adtDirectory))
            return new Pm4MslkFlagBitAdtCensus(false, 0, 0);

        try
        {
            int total = 0, zeroByte = 0;
            foreach (string path in Directory.EnumerateFiles(adtDirectory, "*.adt", SearchOption.TopDirectoryOnly))
            {
                total++;
                if (new FileInfo(path).Length == 0)
                    zeroByte++;
            }

            return new Pm4MslkFlagBitAdtCensus(true, total, zeroByte);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // A missing or unreadable companion ADT must not crash the probe.
            return new Pm4MslkFlagBitAdtCensus(false, 0, 0);
        }
    }
}
