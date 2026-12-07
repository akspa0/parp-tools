using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>One walkable WMO source triangle in model coordinates, with its MOPY face flags.</summary>
public sealed record Pm4Stage1Triangle(int GroupIndex, Vector3 A, Vector3 B, Vector3 C, byte Flags);

/// <summary>
/// All source triangles of one WMO group, in MOVI order, plus the face counts under the current
/// MOPY-flag rule and the authority rule (collision 0x08, no 0x04, unit normal z >= 0.6).
/// </summary>
public sealed record Pm4Stage1GroupTriangles(
    int GroupIndex, IReadOnlyList<Pm4Stage1Triangle> Triangles,
    int CurrentRuleFaces = 0, int AuthorityRuleFaces = 0);

/// <summary>Result of applying Titi's stage-1 pipeline to one WMO model.</summary>
public sealed record Pm4Stage1ReconstructionResult(
    int TrianglesIn, int GroupsIn, int PolygonsAfterMerge, int PolygonsAfterCut,
    int GroupsRemoved, IReadOnlyList<IReadOnlyList<Vector3>> Rings,
    int MergePairChecks = 0, int CutterTests = 0);

/// <summary>Per-model comparison of reconstructed rings against PM4 model-space rings.</summary>
public sealed record Pm4Stage1ModelComparison(
    string ModelPath, bool SourceAvailable, string SourcePath, string SourceMethod,
    int TrianglesIn, int GroupsIn, int PolygonsAfterMerge, int PolygonsAfterCut, int GroupsRemoved,
    int ReconstructedRings, int Pm4Rings, int ExactMatches, int NearMatches, int UnmergedBaselineMatches);

/// <summary>One measured criterion with an explicit denominator and control.</summary>
public sealed record Pm4Stage1Criterion(
    string Name, string Claim, string Control,
    int Denominator, int Matches, double? Rate, string Detail, string Verdict);

/// <summary>Complete read-only stage-1 reconstruction report.</summary>
public sealed record Pm4Stage1Report(
    string InputDirectory, string AdtDirectory, string WmoDirectory,
    int FilesTotal, int FilesWithMsur, int MsurPolygons,
    int DistinctModels, int ModelsWithSource, int ModelsMissingSource,
    int SourcesLoose, int SourcesMpq, int SourcesMissing,
    int TrianglesIn, int GroupsIn, int PolygonsAfterMerge, int PolygonsAfterCut, int GroupsRemoved,
    int ReconstructedRings, int Pm4RingsCompared,
    int ExactMatches, int NearMatches, int UnmergedBaselineMatches,
    IReadOnlyList<Pm4Stage1ModelComparison> Models,
    IReadOnlyList<Pm4Stage1Criterion> Criteria,
    IReadOnlyList<string> Notes,
    int DegenerateRings = 0, int MergePairChecks = 0, int CutterTests = 0,
    int MatchComparisons = 0, Pm4Stage1FixtureDiagnostics? Diagnostics = null);

/// <summary>How a model's WMO source bytes were obtained.</summary>
public enum Pm4Stage1SourceMethod
{
    Missing,
    Loose,
    Mpq,
}

/// <summary>Which source-face rule selects walkable WMO triangles.</summary>
public enum Pm4Stage1FaceRule
{
    /// <summary>MOPY 0x08 collision or 0x20 render without 0x04 (the phase-2L/2M rule).</summary>
    Current,
    /// <summary>Authority PM4.md: collision faces (0x08) without 0x04 and unit normal z >= 0.6.</summary>
    Authority,
}

/// <summary>Resolved WMO source location and the method used to obtain it.</summary>
public sealed record Pm4Stage1SourceResolution(Pm4Stage1SourceMethod Method, string SourcePath);

/// <summary>
/// Minimal archive surface the probe needs. The CLI supplies this from <c>IArchiveCatalog</c>; the
/// PM4 project cannot reference WowViewer.Core.IO because IO already references PM4.
/// </summary>
public sealed class Pm4WmoArchiveSource
{
    private readonly Func<string, bool> _fileExists;
    private readonly Func<string, byte[]?> _readFile;
    private readonly Func<IReadOnlyList<string>> _getAllKnownFiles;

    public Pm4WmoArchiveSource(
        Func<string, bool> fileExists,
        Func<string, byte[]?> readFile,
        Func<IReadOnlyList<string>> getAllKnownFiles)
    {
        _fileExists = fileExists ?? throw new ArgumentNullException(nameof(fileExists));
        _readFile = readFile ?? throw new ArgumentNullException(nameof(readFile));
        _getAllKnownFiles = getAllKnownFiles ?? throw new ArgumentNullException(nameof(getAllKnownFiles));
    }

    public bool FileExists(string virtualPath) => _fileExists(virtualPath);

    public byte[]? ReadFile(string virtualPath) => _readFile(virtualPath);

    public IReadOnlyList<string> GetAllKnownFiles() => _getAllKnownFiles();
}

/// <summary>
/// Read-only Spec 279 probe of Titi's 2026-12-07 stage-1 claim. Reconstructs walkable WMO floor
/// polygons from source triangles in MODEL coordinates (directed merge, own-floor cut, step-group
/// removal) and compares the reconstructed rings to PM4 MSUR rings mapped back to model coordinates
/// by <see cref="Pm4GeneratorStageProbe.ToModelCoordinates"/>.
/// </summary>
/// <remarks>
/// <para>
/// Authority: Titi's PM4.md L313-355, fetched 2026-12-07 to
/// <c>output/tmp/titi-pm4-upstream-2026-12-07.md</c>. That text is an external claim, not a local
/// receipt. This probe measures it and decides nothing by itself.
/// </para>
/// <para>
/// The inverse transform, ring matcher and signed-area helper are reused from
/// <see cref="Pm4GeneratorStageProbe"/>; they are not reimplemented here. The minimal PM4/ADT scan
/// below is a thin adapter needed to obtain the ring list (the existing probe exposes only aggregate
/// reports). The WMO group reader reads MOPY/MOVI/MOVT directly because <c>WowViewer.Core.PM4</c>
/// does not reference <c>WowViewer.Core.IO</c>; no frozen reader is modified.
/// </para>
/// <para>
/// The cut is a bounded approximation: for a convex cutter, the floor is clipped by each cutter
/// edge half-plane that excludes the cutter interior and the largest-area convex remainder is kept.
/// Multi-piece remainders are reported as one ring. This is documented as a limitation, not hidden.
/// </para>
/// </remarks>
public static partial class Pm4Stage1ReconstructionProbe
{
    /// <summary>Plane tolerance for the directed merge, in yards (Titi: 1/6 yd).</summary>
    public const double PlaneToleranceYards = 1.0 / 6.0;

    /// <summary>Maximum inward corner bend accepted in float32 xy, in yards (Titi: 0.2 mm).</summary>
    public const double InwardBendYards = 0.0002;

    /// <summary>Maximum corners on a merged polygon (Titi: 10).</summary>
    public const int MaxCorners = 10;

    /// <summary>Cut depth window below a cutter plane, in yards (Titi: 0.1-2 yd).</summary>
    public const double CutMinDepthYards = 0.1;
    public const double CutMaxDepthYards = 2.0;

    /// <summary>Minimum cut area, in square yards (Titi: 0.005 yd^2).</summary>
    public const double MinCutAreaYd2 = 0.005;

    /// <summary>Vertex weld tolerance, in yards (Titi: 2 mm).</summary>
    public const double WeldYards = 0.002;

    /// <summary>Near-match tolerance, in yards; reuses the stage-probe primary tolerance.</summary>
    public const double NearToleranceYards = Pm4GeneratorStageProbe.ToleranceYards;

    /// <summary>Exact-match tolerance, in yards; reuses the stage-probe strict tolerance.</summary>
    public const double ExactToleranceYards = Pm4GeneratorStageProbe.StrictToleranceYards;

    /// <summary>Fixed seed for the shuffled-model-label negative control.</summary>
    public const int ShuffleSeed = 20261208;

    private const byte WmoMopyNoCollide = 0x04;
    private const byte WmoMopyCollisionFace = 0x08;
    private const byte WmoMopyRenderFace = 0x20;
    private const int ModfEntrySize = 64;
    private const float MapOrigin = Pm4CoordinateService.MapOrigin;

    // ── Public geometry primitives (focused tests call these directly) ──────────────────────

    /// <summary>Authority walkable threshold: unit normal z at or above this value (PM4.md).</summary>
    public const double WalkableNormalZ = 0.6;

    /// <summary>True when a MOPY face is walkable under the current MOPY-flag rule.</summary>
    public static bool IsWalkableFace(byte flags)
        => (flags & WmoMopyCollisionFace) != 0
           || ((flags & WmoMopyRenderFace) != 0 && (flags & WmoMopyNoCollide) == 0);

    /// <summary>
    /// Face selection under an explicit rule. The authority rule is PM4.md's recipe: take collision
    /// faces (0x08), leave out 0x04, and keep only faces whose unit normal z is at least
    /// <see cref="WalkableNormalZ"/>. The current rule is the phase-2L/2M MOPY-flag rule.
    /// </summary>
    public static bool IsWalkableFace(
        byte flags, Vector3 a, Vector3 b, Vector3 c, Pm4Stage1FaceRule rule)
    {
        if (rule == Pm4Stage1FaceRule.Current)
            return IsWalkableFace(flags);
        if ((flags & WmoMopyCollisionFace) == 0 || (flags & WmoMopyNoCollide) != 0)
            return false;
        Vector3 normal = Vector3.Cross(b - a, c - a);
        double length = normal.Length();
        return length > 1e-12 && normal.Z / length >= WalkableNormalZ;
    }

    /// <summary>Newell normal of a ring; zero vector for a degenerate ring.</summary>
    public static Vector3 NewellNormal(IReadOnlyList<Vector3> ring)
    {
        Vector3 n = Vector3.Zero;
        for (int i = 0, j = ring.Count - 1; i < ring.Count; j = i++)
        {
            Vector3 a = ring[j], b = ring[i];
            n.X += (a.Y - b.Y) * (a.Z + b.Z);
            n.Y += (a.Z - b.Z) * (a.X + b.X);
            n.Z += (a.X - b.X) * (a.Y + b.Y);
        }
        return n.LengthSquared() > 1e-18 ? Vector3.Normalize(n) : Vector3.Zero;
    }

    /// <summary>Signed perpendicular distance of a point from a ring's plane.</summary>
    public static double PlaneDistance(Vector3 point, Vector3 unitNormal, Vector3 pointOnPlane)
        => Vector3.Dot(point - pointOnPlane, unitNormal);

    /// <summary>
    /// Top-view convexity test. A corner bending inward by more than <paramref name="inwardTolerance"/>
    /// yards from the line joining its neighbours is rejected.
    /// </summary>
    public static bool IsConvexTopView(
        IReadOnlyList<Vector3> ring, double inwardTolerance, out double worstInward)
    {
        worstInward = 0.0;
        if (ring.Count < 3)
            return false;

        double area = Pm4GeneratorStageProbe.SignedArea(ring);
        if (Math.Abs(area) < 1e-9)
            return false;
        int winding = Math.Sign(area);

        for (int i = 0; i < ring.Count; i++)
        {
            Vector3 a = ring[(i - 1 + ring.Count) % ring.Count];
            Vector3 b = ring[i];
            Vector3 c = ring[(i + 1) % ring.Count];
            double cross = (b.X - a.X) * (c.Y - b.Y) - (b.Y - a.Y) * (c.X - b.X);
            double chord = Math.Sqrt((c.X - a.X) * (c.X - a.X) + (c.Y - a.Y) * (c.Y - a.Y));
            if (chord < 1e-9)
                continue;
            double signedDistance = cross / chord;
            if (Math.Sign(signedDistance) != winding && Math.Abs(signedDistance) > inwardTolerance)
            {
                worstInward = Math.Abs(signedDistance);
                return false;
            }
        }
        return true;
    }

    /// <summary>Drops collinear corners whose perpendicular deviation is below the weld tolerance.</summary>
    public static IReadOnlyList<Vector3> DropStraightCorners(IReadOnlyList<Vector3> ring)
    {
        if (ring.Count <= 3)
            return ring.ToArray();
        var kept = new List<Vector3>(ring.Count);
        for (int i = 0; i < ring.Count; i++)
        {
            Vector3 a = ring[(i - 1 + ring.Count) % ring.Count];
            Vector3 b = ring[i];
            Vector3 c = ring[(i + 1) % ring.Count];
            double cross = (b.X - a.X) * (c.Y - b.Y) - (b.Y - a.Y) * (c.X - b.X);
            double chord = Math.Sqrt((c.X - a.X) * (c.X - a.X) + (c.Y - a.Y) * (c.Y - a.Y));
            if (chord > 1e-9 && Math.Abs(cross / chord) < WeldYards)
                continue;
            kept.Add(b);
        }
        return kept.Count >= 3 ? kept : ring.ToArray();
    }

    /// <summary>
    /// Ring matcher reused from the stage probe (equal count, winding, cyclic shift). A ring always
    /// matches itself: the stage-probe matcher rejects zero-area rings, which made the positive-self
    /// control fail on degenerate reconstructed rings (phase 2M: 89.23%).
    /// </summary>
    public static bool RingsMatch(
        IReadOnlyList<Vector3> a, IReadOnlyList<Vector3> b, double tolerance, out double maxDelta)
    {
        if (ReferenceEquals(a, b))
        {
            maxDelta = 0.0;
            return true;
        }
        return Pm4GeneratorStageProbe.RingsMatch(a, b, tolerance, out maxDelta);
    }

    /// <summary>
    /// Shift-invariant canonical key: rotate the ring to the lexicographically smallest quantized
    /// corner sequence, then emit the quantized corner list. Two rings that are cyclic shifts of
    /// each other produce the same key. Ties are broken by the full sequence, so duplicate
    /// quantized corners stay shift-invariant.
    /// </summary>
    public static string CanonicalRingKey(IReadOnlyList<Vector3> ring, double tolerance)
    {
        ArgumentNullException.ThrowIfNull(ring);
        if (ring.Count == 0)
            return string.Empty;
        double cell = tolerance > 0 ? tolerance : 1e-6;
        int start = 0;
        for (int i = 1; i < ring.Count; i++)
            if (CompareRotations(ring, i, start, cell) < 0)
                start = i;

        var builder = new StringBuilder(ring.Count * 24);
        for (int k = 0; k < ring.Count; k++)
        {
            Vector3 v = ring[(start + k) % ring.Count];
            if (k > 0)
                builder.Append(';');
            builder.Append(Quantize(v.X, cell)).Append(',')
                .Append(Quantize(v.Y, cell)).Append(',')
                .Append(Quantize(v.Z, cell));
        }
        return builder.ToString();
    }

    /// <summary>
    /// Canonical ring match: align both rings at their canonical start and compare corner by
    /// corner, falling back to the full cyclic scan when quantization ties or boundary effects
    /// make the canonical starts disagree. Self-match is always true.
    /// </summary>
    public static bool RingsMatchCanonical(
        IReadOnlyList<Vector3> a, IReadOnlyList<Vector3> b, double tolerance, out double maxDelta)
    {
        if (ReferenceEquals(a, b))
        {
            maxDelta = 0.0;
            return true;
        }
        if (a.Count != b.Count || a.Count < 3)
        {
            maxDelta = double.MaxValue;
            return false;
        }

        double areaA = Pm4GeneratorStageProbe.SignedArea(a);
        double areaB = Pm4GeneratorStageProbe.SignedArea(b);
        if (Math.Abs(areaA) < 1e-9 || Math.Abs(areaB) < 1e-9 || Math.Sign(areaA) != Math.Sign(areaB))
        {
            maxDelta = double.MaxValue;
            return false;
        }

        double cell = tolerance > 0 ? tolerance : 1e-6;
        int startA = CanonicalStart(a, cell);
        int startB = CanonicalStart(b, cell);
        double worst = 0.0;
        bool aligned = true;
        for (int i = 0; i < a.Count; i++)
        {
            double d = Vector3.Distance(a[(startA + i) % a.Count], b[(startB + i) % b.Count]);
            if (d > tolerance)
            {
                aligned = false;
                break;
            }
            worst = Math.Max(worst, d);
        }
        if (aligned)
        {
            maxDelta = worst;
            return true;
        }

        // Quantization ties or a corner on a cell boundary can pick different canonical starts.
        return Pm4GeneratorStageProbe.RingsMatch(a, b, tolerance, out maxDelta);
    }

    /// <summary>
    /// True when a ring cannot be scored reliably: fewer than three corners, zero XY area, or a
    /// duplicate consecutive corner within the weld tolerance. These rings are excluded from the
    /// primary denominator and reported separately as <c>degenerate-rings</c>.
    /// </summary>
    public static bool IsDegenerateRing(IReadOnlyList<Vector3> ring)
    {
        ArgumentNullException.ThrowIfNull(ring);
        if (ring.Count < 3)
            return true;
        if (Math.Abs(Pm4GeneratorStageProbe.SignedArea(ring)) < 1e-9)
            return true;
        for (int i = 0; i < ring.Count; i++)
            if (Vector3.Distance(ring[i], ring[(i + 1) % ring.Count]) <= WeldYards)
                return true;
        return false;
    }

    private static int CanonicalStart(IReadOnlyList<Vector3> ring, double cell)
    {
        int start = 0;
        for (int i = 1; i < ring.Count; i++)
            if (CompareRotations(ring, i, start, cell) < 0)
                start = i;
        return start;
    }

    private static int CompareRotations(IReadOnlyList<Vector3> ring, int a, int b, double cell)
    {
        for (int k = 0; k < ring.Count; k++)
        {
            int c = CompareQuantized(ring[(a + k) % ring.Count], ring[(b + k) % ring.Count], cell);
            if (c != 0)
                return c;
        }
        return 0;
    }

    private static int CompareQuantized(Vector3 a, Vector3 b, double cell)
    {
        int c = Quantize(a.X, cell).CompareTo(Quantize(b.X, cell));
        if (c != 0)
            return c;
        c = Quantize(a.Y, cell).CompareTo(Quantize(b.Y, cell));
        if (c != 0)
            return c;
        return Quantize(a.Z, cell).CompareTo(Quantize(b.Z, cell));
    }

    private static long Quantize(double value, double cell)
        => (long)Math.Round(value / cell, MidpointRounding.AwayFromZero);

    // ── Stage-1 pipeline ────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Directed merge: receivers in list order, earlier polygons stay absorbable, donors must come
    /// later in the list. A pair merges only across a welded shared edge, within plane tolerance,
    /// convex in top view, at most <see cref="MaxCorners"/> corners, with straight corners dropped.
    /// </summary>
    /// <remarks>
    /// Adjacency-indexed: an edge-to-polygon map keyed by welded directed endpoints means only
    /// polygons that actually share an edge are tested. The pre-index implementation scanned every
    /// later donor and was O(n^3) worst case; this is O(n * degree * k^2) and reports
    /// <paramref name="pairChecks"/> so the reduction is auditable.
    /// </remarks>
    public static IReadOnlyList<IReadOnlyList<Vector3>> Merge(
        IReadOnlyList<IReadOnlyList<Vector3>> triangles)
        => Merge(triangles, out _);

    /// <summary>Adjacency-indexed merge that also reports how many pair tests were performed.</summary>
    public static IReadOnlyList<IReadOnlyList<Vector3>> Merge(
        IReadOnlyList<IReadOnlyList<Vector3>> triangles, out int pairChecks)
    {
        ArgumentNullException.ThrowIfNull(triangles);
        pairChecks = 0;
        int n = triangles.Count;
        if (n == 0)
            return [];

        var polygons = new List<Vector3>[n];
        for (int i = 0; i < n; i++)
            polygons[i] = new List<Vector3>(triangles[i]);
        var alive = new bool[n];
        Array.Fill(alive, true);

        var welder = new VertexWelder(WeldYards);
        var edgeOwners = new Dictionary<ulong, List<int>>();
        var polygonEdges = new List<ulong>[n];
        for (int i = 0; i < n; i++)
        {
            polygonEdges[i] = EdgeKeys(polygons[i], welder);
            RegisterEdges(edgeOwners, polygonEdges[i], i);
        }

        var candidates = new List<int>();
        var seen = new HashSet<int>();

        for (int r = 0; r < n; r++)
        {
            if (!alive[r])
                continue;
            bool changed = true;
            while (changed)
            {
                changed = false;
                candidates.Clear();
                seen.Clear();
                foreach (ulong key in polygonEdges[r])
                {
                    // Adjacent polygons traverse a shared edge in opposite directions.
                    if (!edgeOwners.TryGetValue(ReverseKey(key), out List<int>? owners))
                        continue;
                    foreach (int d in owners)
                        if (d > r && alive[d] && seen.Add(d))
                            candidates.Add(d);
                }
                candidates.Sort();
                foreach (int d in candidates)
                {
                    pairChecks++;
                    if (!TryMergePair(polygons[r], polygons[d], out List<Vector3>? merged))
                        continue;
                    UnregisterEdges(edgeOwners, polygonEdges[d], d);
                    UnregisterEdges(edgeOwners, polygonEdges[r], r);
                    alive[d] = false;
                    polygons[r] = merged!;
                    polygonEdges[r] = EdgeKeys(polygons[r], welder);
                    RegisterEdges(edgeOwners, polygonEdges[r], r);
                    changed = true;
                    break;
                }
            }
        }

        var result = new List<IReadOnlyList<Vector3>>();
        for (int i = 0; i < n; i++)
            if (alive[i])
                result.Add(polygons[i]);
        return result;
    }

    /// <summary>
    /// Reference implementation of the pre-index merge (O(n^3) worst case), retained so the
    /// adjacency merge can be proven equivalent on a fixture. Not used by the pipeline.
    /// </summary>
    public static IReadOnlyList<IReadOnlyList<Vector3>> MergeLegacy(
        IReadOnlyList<IReadOnlyList<Vector3>> triangles)
    {
        ArgumentNullException.ThrowIfNull(triangles);
        int n = triangles.Count;
        if (n == 0)
            return [];

        var polygons = new List<Vector3>[n];
        for (int i = 0; i < n; i++)
            polygons[i] = new List<Vector3>(triangles[i]);
        var alive = new bool[n];
        Array.Fill(alive, true);

        for (int r = 0; r < n; r++)
        {
            if (!alive[r])
                continue;
            bool changed = true;
            while (changed)
            {
                changed = false;
                for (int d = r + 1; d < n; d++)
                {
                    if (!alive[d])
                        continue;
                    if (TryMergePair(polygons[r], polygons[d], out List<Vector3>? merged))
                    {
                        polygons[r] = merged!;
                        alive[d] = false;
                        changed = true;
                        break;
                    }
                }
            }
        }

        var result = new List<IReadOnlyList<Vector3>>();
        for (int i = 0; i < n; i++)
            if (alive[i])
                result.Add(polygons[i]);
        return result;
    }

    private static List<ulong> EdgeKeys(IReadOnlyList<Vector3> ring, VertexWelder welder)
    {
        var keys = new List<ulong>(ring.Count);
        if (ring.Count < 3)
            return keys;
        int previous = welder.Weld(ring[ring.Count - 1]);
        for (int i = 0; i < ring.Count; i++)
        {
            int current = welder.Weld(ring[i]);
            keys.Add(EdgeKey(previous, current));
            previous = current;
        }
        return keys;
    }

    private static ulong EdgeKey(int from, int to) => ((ulong)(uint)from << 32) | (uint)to;

    private static ulong ReverseKey(ulong key) => (key << 32) | (key >> 32);

    private static void RegisterEdges(Dictionary<ulong, List<int>> map, List<ulong> keys, int index)
    {
        foreach (ulong key in keys)
        {
            if (!map.TryGetValue(key, out List<int>? owners))
                map[key] = owners = [];
            if (!owners.Contains(index))
                owners.Add(index);
        }
    }

    private static void UnregisterEdges(Dictionary<ulong, List<int>> map, List<ulong> keys, int index)
    {
        foreach (ulong key in keys)
        {
            if (!map.TryGetValue(key, out List<int>? owners))
                continue;
            owners.Remove(index);
            if (owners.Count == 0)
                map.Remove(key);
        }
    }

    private static bool TryMergePair(
        IReadOnlyList<Vector3> receiver, IReadOnlyList<Vector3> donor, out List<Vector3>? merged)
    {
        merged = null;
        if (receiver.Count < 3 || donor.Count < 3)
            return false;

        Vector3 normal = NewellNormal(receiver);
        if (normal == Vector3.Zero)
            return false;

        for (int ri = 0; ri < receiver.Count; ri++)
        {
            Vector3 r0 = receiver[ri];
            Vector3 r1 = receiver[(ri + 1) % receiver.Count];
            for (int di = 0; di < donor.Count; di++)
            {
                Vector3 d0 = donor[di];
                Vector3 d1 = donor[(di + 1) % donor.Count];
                // Adjacent polygons traverse a shared edge in opposite directions.
                if (Vector3.Distance(r0, d1) > WeldYards || Vector3.Distance(r1, d0) > WeldYards)
                    continue;

                var candidate = new List<Vector3>(receiver.Count + donor.Count);
                for (int k = 0; k <= ri; k++)
                    candidate.Add(receiver[k]);
                int farCount = donor.Count - 2;
                for (int k = 0; k < farCount; k++)
                    candidate.Add(donor[(di + 2 + k) % donor.Count]);
                for (int k = ri + 1; k < receiver.Count; k++)
                    candidate.Add(receiver[k]);

                candidate = DropStraightCorners(candidate).ToList();
                if (candidate.Count < 3 || candidate.Count > MaxCorners)
                    continue;
                bool planeOk = true;
                for (int k = 0; k < farCount; k++)
                {
                    Vector3 far = donor[(di + 2 + k) % donor.Count];
                    if (Math.Abs(PlaneDistance(far, normal, receiver[0])) > PlaneToleranceYards)
                    {
                        planeOk = false;
                        break;
                    }
                }
                if (!planeOk || !IsConvexTopView(candidate, InwardBendYards, out _))
                    continue;

                merged = candidate;
                return true;
            }
        }
        return false;
    }

    /// <summary>
    /// Subtracts the part of each floor lying 0.1-2 yd under a cutter's plane. The cutter's XY
    /// projection is treated as convex; the largest convex remainder is kept (documented approximation).
    /// </summary>
    /// <remarks>
    /// Cutter normals, XY projections, convexity and bounding boxes are computed once per call, and a
    /// uniform XY grid restricts each floor to cutters whose boxes overlap it. The pre-index version
    /// recomputed all of that for every floor/cutter pair. <paramref name="cutterTests"/> reports how
    /// many cutter pairs survived the index.
    /// </remarks>
    public static IReadOnlyList<IReadOnlyList<Vector3>> Cut(
        IReadOnlyList<IReadOnlyList<Vector3>> floors,
        IReadOnlyList<IReadOnlyList<Vector3>> cutters)
        => Cut(floors, cutters, out _);

    /// <summary>Spatially indexed cut that also reports how many cutter pairs were tested.</summary>
    public static IReadOnlyList<IReadOnlyList<Vector3>> Cut(
        IReadOnlyList<IReadOnlyList<Vector3>> floors,
        IReadOnlyList<IReadOnlyList<Vector3>> cutters,
        out int cutterTests)
    {
        ArgumentNullException.ThrowIfNull(floors);
        ArgumentNullException.ThrowIfNull(cutters);
        cutterTests = 0;
        var result = new List<IReadOnlyList<Vector3>>();

        int m = cutters.Count;
        var clips = new List<Vector2>?[m];
        var convex = new bool[m];
        var bounds = new (double MinX, double MinY, double MaxX, double MaxY)[m];
        var valid = new bool[m];
        for (int j = 0; j < m; j++)
        {
            IReadOnlyList<Vector3> cutter = cutters[j];
            if (cutter.Count < 3)
                continue;
            Vector3 normal = NewellNormal(cutter);
            if (normal == Vector3.Zero)
                continue;
            var clip = new List<Vector2>(cutter.Count);
            double minX = double.MaxValue, minY = double.MaxValue;
            double maxX = double.MinValue, maxY = double.MinValue;
            foreach (Vector3 v in cutter)
            {
                clip.Add(new Vector2(v.X, v.Y));
                minX = Math.Min(minX, v.X);
                maxX = Math.Max(maxX, v.X);
                minY = Math.Min(minY, v.Y);
                maxY = Math.Max(maxY, v.Y);
            }
            clips[j] = clip;
            convex[j] = IsConvexPolygon2D(clip);
            bounds[j] = (minX, minY, maxX, maxY);
            valid[j] = true;
        }

        CutterGrid grid = CutterGrid.Build(bounds, valid);
        var candidateSet = new HashSet<int>();
        var candidates = new List<int>();
        var currentXy = new List<Vector2>();
        var intersectionA = new List<Vector2>();
        var intersectionB = new List<Vector2>();
        var clipScratch = new List<Vector3>();

        foreach (IReadOnlyList<Vector3> floor in floors)
        {
            if (floor.Count < 3)
                continue;
            Vector3 floorNormal = NewellNormal(floor);
            if (floorNormal == Vector3.Zero)
            {
                result.Add(floor.ToArray());
                continue;
            }

            List<Vector3> current = floor.ToList();
            candidateSet.Clear();
            candidates.Clear();
            grid.Query(Bounds2D(floor), candidateSet);
            foreach (int j in candidateSet)
                candidates.Add(j);
            candidates.Sort();

            foreach (int j in candidates)
            {
                IReadOnlyList<Vector3> cutter = cutters[j];
                if (ReferenceEquals(cutter, floor))
                    continue;
                cutterTests++;
                double depth = PlaneDistance(cutter[0], floorNormal, floor[0]);
                if (depth < CutMinDepthYards || depth > CutMaxDepthYards)
                    continue;
                if (!convex[j])
                    continue;

                List<Vector2> clip = clips[j]!;
                currentXy.Clear();
                foreach (Vector3 v in current)
                    currentXy.Add(new Vector2(v.X, v.Y));
                double overlap = IntersectionArea2D(currentXy, clip, intersectionA, intersectionB);
                if (overlap < MinCutAreaYd2)
                    continue;

                List<Vector3>? best = null;
                double bestArea = -1.0;
                for (int e = 0; e < clip.Count; e++)
                {
                    Vector2 a = clip[e], b = clip[(e + 1) % clip.Count];
                    ClipOutsideEdge(current, a, b, clipScratch);
                    double area = Math.Abs(Pm4GeneratorStageProbe.SignedArea(clipScratch));
                    if (area >= MinCutAreaYd2 && area > bestArea)
                    {
                        bestArea = area;
                        best = new List<Vector3>(clipScratch);
                    }
                }
                if (best is null)
                {
                    current = [];
                    break;
                }
                current = best;
            }
            if (current.Count >= 3)
                result.Add(current);
        }
        return result;
    }

    /// <summary>
    /// Reference implementation of the pre-index cut, retained so the spatial cut can be proven
    /// equivalent on a fixture. Not used by the pipeline.
    /// </summary>
    public static IReadOnlyList<IReadOnlyList<Vector3>> CutLegacy(
        IReadOnlyList<IReadOnlyList<Vector3>> floors,
        IReadOnlyList<IReadOnlyList<Vector3>> cutters)
    {
        ArgumentNullException.ThrowIfNull(floors);
        ArgumentNullException.ThrowIfNull(cutters);
        var result = new List<IReadOnlyList<Vector3>>();

        foreach (IReadOnlyList<Vector3> floor in floors)
        {
            if (floor.Count < 3)
                continue;
            Vector3 floorNormal = NewellNormal(floor);
            if (floorNormal == Vector3.Zero)
            {
                result.Add(floor.ToArray());
                continue;
            }

            List<Vector3> current = floor.ToList();
            foreach (IReadOnlyList<Vector3> cutter in cutters)
            {
                if (cutter.Count < 3 || ReferenceEquals(cutter, floor))
                    continue;
                Vector3 cutterNormal = NewellNormal(cutter);
                if (cutterNormal == Vector3.Zero)
                    continue;
                double depth = PlaneDistance(cutter[0], floorNormal, floor[0]);
                if (depth < CutMinDepthYards || depth > CutMaxDepthYards)
                    continue;

                List<Vector2> clip = cutter.Select(static v => new Vector2(v.X, v.Y)).ToList();
                if (!IsConvexPolygon2D(clip))
                    continue;
                double overlap = IntersectionArea2D(
                    current.Select(static v => new Vector2(v.X, v.Y)).ToList(), clip,
                    new List<Vector2>(), new List<Vector2>());
                if (overlap < MinCutAreaYd2)
                    continue;

                List<Vector3>? best = null;
                double bestArea = -1.0;
                for (int e = 0; e < clip.Count; e++)
                {
                    Vector2 a = clip[e], b = clip[(e + 1) % clip.Count];
                    var piece = new List<Vector3>();
                    ClipOutsideEdge(current, a, b, piece);
                    double area = Math.Abs(Pm4GeneratorStageProbe.SignedArea(piece));
                    if (area >= MinCutAreaYd2 && area > bestArea)
                    {
                        bestArea = area;
                        best = piece;
                    }
                }
                if (best is null)
                {
                    current = [];
                    break;
                }
                current = best;
            }
            if (current.Count >= 3)
                result.Add(current);
        }
        return result;
    }

    private static (double MinX, double MinY, double MaxX, double MaxY) Bounds2D(
        IReadOnlyList<Vector3> ring)
    {
        double minX = double.MaxValue, minY = double.MaxValue;
        double maxX = double.MinValue, maxY = double.MinValue;
        foreach (Vector3 v in ring)
        {
            minX = Math.Min(minX, v.X);
            maxX = Math.Max(maxX, v.X);
            minY = Math.Min(minY, v.Y);
            maxY = Math.Max(maxY, v.Y);
        }
        return (minX, minY, maxX, maxY);
    }

    private static bool IsConvexPolygon2D(IReadOnlyList<Vector2> ring)
    {
        if (ring.Count < 3)
            return false;
        double area = SignedArea2D(ring);
        if (Math.Abs(area) < 1e-9)
            return false;
        int winding = Math.Sign(area);
        for (int i = 0; i < ring.Count; i++)
        {
            Vector2 a = ring[(i - 1 + ring.Count) % ring.Count];
            Vector2 b = ring[i];
            Vector2 c = ring[(i + 1) % ring.Count];
            double cross = (b.X - a.X) * (c.Y - b.Y) - (b.Y - a.Y) * (c.X - b.X);
            if (Math.Sign(cross) != winding && Math.Abs(cross) > 1e-9)
                return false;
        }
        return true;
    }

    private static double SignedArea2D(IReadOnlyList<Vector2> ring)
    {
        double sum = 0.0;
        for (int i = 0, j = ring.Count - 1; i < ring.Count; j = i++)
            sum += ring[j].X * ring[i].Y - ring[i].X * ring[j].Y;
        return sum * 0.5;
    }

    private static double IntersectionArea2D(
        IReadOnlyList<Vector2> subject, IReadOnlyList<Vector2> clip,
        List<Vector2> bufferA, List<Vector2> bufferB)
    {
        int winding = Math.Sign(SignedArea2D(clip));
        if (winding == 0)
            return 0.0;
        List<Vector2> poly = bufferA;
        List<Vector2> output = bufferB;
        poly.Clear();
        poly.AddRange(subject);
        for (int e = 0; e < clip.Count && poly.Count > 0; e++)
        {
            Vector2 a = clip[e], b = clip[(e + 1) % clip.Count];
            output.Clear();
            for (int i = 0; i < poly.Count; i++)
            {
                Vector2 p = poly[i], q = poly[(i + 1) % poly.Count];
                double dp = winding * Cross2(a, b, p);
                double dq = winding * Cross2(a, b, q);
                bool inP = dp >= -1e-9, inQ = dq >= -1e-9;
                if (inP && inQ)
                    output.Add(q);
                else if (inP && !inQ)
                    output.Add(LineIntersection(p, q, a, b));
                else if (!inP && inQ)
                {
                    output.Add(LineIntersection(p, q, a, b));
                    output.Add(q);
                }
            }
            (poly, output) = (output, poly);
        }
        return poly.Count >= 3 ? Math.Abs(SignedArea2D(poly)) : 0.0;
    }

    private static double Cross2(Vector2 a, Vector2 b, Vector2 p)
        => (b.X - a.X) * (p.Y - a.Y) - (b.Y - a.Y) * (p.X - a.X);

    private static Vector2 LineIntersection(Vector2 p, Vector2 q, Vector2 a, Vector2 b)
    {
        Vector2 d = q - p, e = b - a;
        double denom = d.X * e.Y - d.Y * e.X;
        if (Math.Abs(denom) < 1e-12)
            return p;
        double t = ((a.X - p.X) * e.Y - (a.Y - p.Y) * e.X) / denom;
        return p + d * (float)t;
    }

    private static void ClipOutsideEdge(
        IReadOnlyList<Vector3> subject, Vector2 a, Vector2 b, List<Vector3> output)
    {
        // Keep the half-plane to the RIGHT of a->b (outside a CCW cutter).
        output.Clear();
        for (int i = 0; i < subject.Count; i++)
        {
            Vector3 p = subject[i], q = subject[(i + 1) % subject.Count];
            double dp = -Cross2(a, b, new Vector2(p.X, p.Y));
            double dq = -Cross2(a, b, new Vector2(q.X, q.Y));
            bool inP = dp >= -1e-9, inQ = dq >= -1e-9;
            if (inP && inQ)
                output.Add(q);
            else if (inP && !inQ)
                output.Add(Interpolate(p, q, dp, dq));
            else if (!inP && inQ)
            {
                output.Add(Interpolate(p, q, dp, dq));
                output.Add(q);
            }
        }
    }

    private static Vector3 Interpolate(Vector3 p, Vector3 q, double dp, double dq)
    {
        double denom = dp - dq;
        float t = Math.Abs(denom) < 1e-12 ? 0f : (float)(dp / denom);
        return p + (q - p) * t;
    }

    /// <summary>
    /// Full stage-1 pipeline: merge per group, drop one-polygon (step) groups, cut under own merged
    /// floors, then merge the pieces again.
    /// </summary>
    public static Pm4Stage1ReconstructionResult Reconstruct(
        IReadOnlyList<Pm4Stage1GroupTriangles> groups)
        => Reconstruct(groups, applyCut: true);

    /// <summary>
    /// Stage-1 pipeline with an explicit cut switch. <paramref name="applyCut"/> = false skips the
    /// cut step (the controlled-fixture arm) but keeps the per-group merge, step-group removal and
    /// final merge, so only the cut is removed from the comparison.
    /// </summary>
    public static Pm4Stage1ReconstructionResult Reconstruct(
        IReadOnlyList<Pm4Stage1GroupTriangles> groups, bool applyCut)
    {
        ArgumentNullException.ThrowIfNull(groups);
        int trianglesIn = groups.Sum(static g => g.Triangles.Count);
        var allMerged = new List<IReadOnlyList<Vector3>>();
        int groupsRemoved = 0;
        int mergePairChecks = 0, cutterTests = 0;

        foreach (Pm4Stage1GroupTriangles group in groups)
        {
            IReadOnlyList<IReadOnlyList<Vector3>> triangles = group.Triangles
                .Select(static t => (IReadOnlyList<Vector3>)new[] { t.A, t.B, t.C }).ToList();
            IReadOnlyList<IReadOnlyList<Vector3>> merged = Merge(triangles, out int checks);
            mergePairChecks += checks;
            if (merged.Count == 1)
            {
                groupsRemoved++;
                continue;
            }
            allMerged.AddRange(merged);
        }
        int polygonsAfterMerge = allMerged.Count;

        IReadOnlyList<IReadOnlyList<Vector3>> cut;
        if (applyCut)
        {
            cut = Cut(allMerged, allMerged, out int cutChecks);
            cutterTests += cutChecks;
        }
        else
        {
            cut = allMerged;
        }
        int polygonsAfterCut = cut.Count;

        IReadOnlyList<IReadOnlyList<Vector3>> finalRings = Merge(cut, out int finalChecks);
        mergePairChecks += finalChecks;
        return new Pm4Stage1ReconstructionResult(
            trianglesIn, groups.Count, polygonsAfterMerge, polygonsAfterCut, groupsRemoved, finalRings,
            mergePairChecks, cutterTests);
    }

    // ── Comparison and report ───────────────────────────────────────────────────────────────

    /// <summary>Compares pre-built reconstructed and PM4 ring sets (used by unit tests).</summary>
    public static Pm4Stage1Report Analyze(
        IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>> reconstructedByModel,
        IReadOnlyDictionary<string, IReadOnlyList<Pm4GeneratorStageRing>> pm4ByModel,
        string inputDirectory = "", string adtDirectory = "", string wmoDirectory = "",
        int filesTotal = -1, int filesWithMsur = -1, int msurPolygons = -1,
        int modelsWithSource = -1, int trianglesIn = 0, int groupsIn = 0,
        int polygonsAfterMerge = 0, int polygonsAfterCut = 0, int groupsRemoved = 0,
        IReadOnlyList<string>? notes = null,
        IReadOnlyDictionary<string, Pm4Stage1SourceResolution>? sourceResolutionByModel = null,
        int mergePairChecks = 0, int cutterTests = 0,
        int singlePlacementModels = 0, double maxTransformResidual = 0.0,
        int transformResidualSamples = 0,
        int currentRuleFaces = 0, int authorityRuleFaces = 0,
        double maxTransformConventionDelta = 0.0, int transformConventionSamples = 0)
    {
        ArgumentNullException.ThrowIfNull(reconstructedByModel);
        ArgumentNullException.ThrowIfNull(pm4ByModel);

        var criteria = new List<Pm4Stage1Criterion>();
        var models = new List<Pm4Stage1ModelComparison>();
        int exactMatches = 0, nearMatches = 0, baselineMatches = 0, denominator = 0, pm4Compared = 0;
        int degenerateRings = 0, matchComparisons = 0;

        foreach (string model in reconstructedByModel.Keys
                     .Intersect(pm4ByModel.Keys, StringComparer.Ordinal)
                     .OrderBy(static k => k, StringComparer.Ordinal))
        {
            IReadOnlyList<IReadOnlyList<Vector3>> reconstructed = reconstructedByModel[model];
            IReadOnlyList<Pm4GeneratorStageRing> pm4 = pm4ByModel[model];
            var nearIndex = new RingMatchIndex(pm4, NearToleranceYards);
            var exactIndex = new RingMatchIndex(pm4, ExactToleranceYards);
            int exact = 0, near = 0, baseline = 0;
            foreach (IReadOnlyList<Vector3> ring in reconstructed)
            {
                if (IsDegenerateRing(ring))
                {
                    degenerateRings++;
                    continue;
                }
                denominator++;
                bool nearMatch = false;
                foreach (IReadOnlyList<Vector3> candidate in nearIndex.Candidates(ring))
                {
                    matchComparisons++;
                    if (RingsMatchCanonical(ring, candidate, NearToleranceYards, out _))
                    {
                        nearMatch = true;
                        break;
                    }
                }
                if (nearMatch)
                {
                    near++;
                    if (ring.Count == 3)
                        baseline++;
                }
                foreach (IReadOnlyList<Vector3> candidate in exactIndex.Candidates(ring))
                {
                    matchComparisons++;
                    if (RingsMatchCanonical(ring, candidate, ExactToleranceYards, out _))
                    {
                        exact++;
                        break;
                    }
                }
            }
            exactMatches += exact;
            nearMatches += near;
            baselineMatches += baseline;
            pm4Compared += pm4.Count;
            Pm4Stage1SourceResolution? resolution = null;
            if (sourceResolutionByModel is not null
                && sourceResolutionByModel.TryGetValue(model, out Pm4Stage1SourceResolution? found))
                resolution = found;
            string sourceMethod = resolution?.Method.ToString() ?? "n/a";
            string sourcePath = resolution?.SourcePath ?? "";
            models.Add(new Pm4Stage1ModelComparison(
                model, true, sourcePath, sourceMethod, 0, 0, 0, 0, 0,
                reconstructed.Count, pm4.Count, exact, near, baseline));
        }

        criteria.Add(new Pm4Stage1Criterion(
            "reconstructed-near-0.05", "stage-1 reconstructed rings match PM4 model-space rings",
            "none (positive claim)", denominator, nearMatches, Rate(nearMatches, denominator),
            $"models with source and PM4 rings={models.Count}; tolerance=+/-{NearToleranceYards} yd; degenerate rings excluded={degenerateRings}",
            denominator == 0 ? "inconclusive" : "pending"));
        criteria.Add(new Pm4Stage1Criterion(
            "reconstructed-exact-0.001", "stage-1 reconstructed rings match PM4 model-space rings",
            "near-tolerance contrast", denominator, exactMatches, Rate(exactMatches, denominator),
            $"tolerance=+/-{ExactToleranceYards} yd; float32 placement noise floor",
            denominator == 0 ? "inconclusive" : "descriptive"));
        criteria.Add(new Pm4Stage1Criterion(
            "control-unmerged-triangle-baseline", "merge is required to reproduce PM4 rings",
            "raw 3-corner triangles vs PM4 rings", denominator, baselineMatches,
            Rate(baselineMatches, denominator),
            "reconstructed 3-corner rings only; a high rate would mean the merge adds nothing",
            denominator == 0 ? "inconclusive" : "descriptive"));

        (int shuffledDen, int shuffledMatches, int shuffledComparisons) =
            EvaluateShuffled(reconstructedByModel, pm4ByModel);
        matchComparisons += shuffledComparisons;
        criteria.Add(new Pm4Stage1Criterion(
            "control-shuffled-model", "stage-1 reconstructed rings match PM4 model-space rings",
            $"shuffled model labels (seed {ShuffleSeed})", shuffledDen, shuffledMatches,
            Rate(shuffledMatches, shuffledDen),
            $"primary rate={FRate(Rate(nearMatches, denominator))}; shuffled rate={FRate(Rate(shuffledMatches, shuffledDen))}",
            shuffledDen == 0 ? "inconclusive"
                : shuffledMatches < nearMatches ? "control-separates" : "control-failed"));

        int selfDen = 0, selfMatches = 0;
        foreach (IReadOnlyList<IReadOnlyList<Vector3>> list in reconstructedByModel.Values)
        {
            foreach (IReadOnlyList<Vector3> ring in list)
            {
                if (IsDegenerateRing(ring))
                    continue;
                selfDen++;
                if (RingsMatch(ring, ring, 0.0, out _))
                    selfMatches++;
            }
        }
        criteria.Add(new Pm4Stage1Criterion(
            "control-positive-self", "ring identity is measurable", "same ring vs itself, tolerance 0",
            selfDen, selfMatches, Rate(selfMatches, selfDen),
            $"every non-degenerate reconstructed ring vs itself at zero tolerance; degenerate rings excluded={degenerateRings}",
            selfDen == 0 ? "inconclusive" : selfMatches == selfDen ? "control-separates" : "control-failed"));

        if (denominator > 0)
        {
            double rate = nearMatches / (double)denominator;
            double control = Math.Max(Rate(shuffledMatches, shuffledDen) ?? 0.0,
                Rate(baselineMatches, denominator) ?? 0.0);
            criteria[0] = criteria[0] with
            {
                Verdict = rate >= 0.5 && rate >= 3.0 * Math.Max(control, 0.001)
                    ? "supports-shared-stage1"
                    : rate <= control ? "refutes-shared-stage1" : "partially-answered",
            };
        }

        string[] finalNotes =
        [
            "Authority: Titi PM4.md L313-355 (https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md), fetched 2026-12-07; delta receipt specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-07.md. External claim, not a local receipt.",
            "Inverse transform, ring matcher and signed area are reused from Pm4GeneratorStageProbe; the PM4/ADT scan here is a thin adapter because that probe exposes only aggregate reports.",
            "Stage-1 rules: source faces F_COLLISION(0x08) or F_RENDER(0x20) without 0x04; directed merge (plane 1/6 yd, inward bend 0.2 mm, <=10 corners, straight corners dropped); cut 0.1-2 yd under own merged floors, skip <0.005 yd^2, weld 2 mm; one-polygon groups removed.",
            "Cut is a bounded approximation: largest convex remainder after clipping by cutter edge half-planes; multi-piece remainders are reported as one ring.",
            "Compilation and synthetic tests prove arithmetic and wiring only; real-file numbers come from the CLI run. No runtime, visual, FPS, audio or client behaviour is claimed.",
        ];
        if (notes is { Count: > 0 })
            finalNotes = [.. finalNotes, .. notes];

        int sourcesLoose = sourceResolutionByModel?.Values.Count(
            static r => r.Method == Pm4Stage1SourceMethod.Loose) ?? 0;
        int sourcesMpq = sourceResolutionByModel?.Values.Count(
            static r => r.Method == Pm4Stage1SourceMethod.Mpq) ?? 0;
        int sourcesMissing = sourceResolutionByModel is not null
            ? sourceResolutionByModel.Values.Count(static r => r.Method == Pm4Stage1SourceMethod.Missing)
            : pm4ByModel.Keys.Count() - models.Count;

        Pm4Stage1FixtureDiagnostics diagnostics = BuildFixtureDiagnostics(
            reconstructedByModel, pm4ByModel, singlePlacementModels,
            maxTransformResidual, transformResidualSamples,
            currentRuleFaces, authorityRuleFaces,
            maxTransformConventionDelta, transformConventionSamples);

        return new Pm4Stage1Report(
            inputDirectory, adtDirectory, wmoDirectory,
            filesTotal < 0 ? reconstructedByModel.Keys.Count() : filesTotal,
            filesWithMsur < 0 ? pm4ByModel.Keys.Count() : filesWithMsur,
            msurPolygons < 0 ? pm4ByModel.Values.Sum(static l => l.Count) : msurPolygons,
            reconstructedByModel.Keys.Union(pm4ByModel.Keys, StringComparer.Ordinal).Count(),
            modelsWithSource < 0 ? reconstructedByModel.Count : modelsWithSource,
            pm4ByModel.Keys.Count() - models.Count,
            sourcesLoose, sourcesMpq, sourcesMissing,
            trianglesIn, groupsIn, polygonsAfterMerge, polygonsAfterCut, groupsRemoved,
            reconstructedByModel.Values.Sum(static l => l.Count), pm4Compared,
            exactMatches, nearMatches, baselineMatches, models, criteria, finalNotes,
            degenerateRings, mergePairChecks, cutterTests, matchComparisons, diagnostics);
    }

    private static (int Denominator, int Matches, int Comparisons) EvaluateShuffled(
        IReadOnlyDictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>> reconstructed,
        IReadOnlyDictionary<string, IReadOnlyList<Pm4GeneratorStageRing>> pm4)
    {
        string[] keys = reconstructed.Keys.Intersect(pm4.Keys, StringComparer.Ordinal)
            .OrderBy(static k => k, StringComparer.Ordinal).ToArray();
        if (keys.Length < 2)
            return (0, 0, 0);
        var rng = new Random(ShuffleSeed);
        int offset = 1 + rng.Next(keys.Length - 1);
        var indices = new Dictionary<string, RingMatchIndex>(StringComparer.Ordinal);
        foreach (string key in keys)
            indices[key] = new RingMatchIndex(pm4[key], NearToleranceYards);
        int den = 0, matches = 0, comparisons = 0;
        for (int i = 0; i < keys.Length; i++)
        {
            string other = keys[(i + offset) % keys.Length];
            RingMatchIndex index = indices[other];
            foreach (IReadOnlyList<Vector3> ring in reconstructed[keys[i]])
            {
                if (IsDegenerateRing(ring))
                    continue;
                den++;
                foreach (IReadOnlyList<Vector3> candidate in index.Candidates(ring))
                {
                    comparisons++;
                    if (RingsMatchCanonical(ring, candidate, NearToleranceYards, out _))
                    {
                        matches++;
                        break;
                    }
                }
            }
        }
        return (den, matches, comparisons);
    }

    private static double? Rate(int numerator, int denominator)
        => denominator == 0 ? null : numerator / (double)denominator;

    private static string FRate(double? rate)
        => rate.HasValue ? rate.Value.ToString("0.0000", System.Globalization.CultureInfo.InvariantCulture) : "n/a";

    // ── Real-corpus orchestration ───────────────────────────────────────────────────────────

    /// <summary>Loads PM4 rings, WMO source models, reconstructs stage 1 and compares them.</summary>
    /// <param name="archive">
    /// Optional MPQ-backed source. Loose files under <paramref name="wmoDirectory"/> are always tried
    /// first; the archive is consulted only for models the loose index cannot resolve.
    /// </param>
    public static Pm4Stage1Report AnalyzeDirectory(
        string inputDirectory, string? adtDirectory, string wmoDirectory,
        Pm4WmoArchiveSource? archive = null, int maxTrianglesPerGroup = 0,
        bool applyCut = true, bool singlePlacementOnly = false,
        Pm4Stage1FaceRule faceRule = Pm4Stage1FaceRule.Current)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        string resolvedAdt = string.IsNullOrWhiteSpace(adtDirectory)
            ? resolved
            : Pm4CoordinateService.ResolveMapDirectory(adtDirectory!);

        string[] files = Directory.GetFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase).ToArray();

        var placements = new List<Pm4GeneratorStagePlacement>();
        var adtTiles = new HashSet<string>(StringComparer.Ordinal);
        int nextIndex = 0;
        foreach (string path in files)
        {
            string fileId = Path.GetFileName(path);
            if (!Pm4CoordinateService.TryParseTileCoordinates(fileId, out int tileX, out int tileY))
                continue;
            for (int dx = -1; dx <= 1; dx++)
            {
                for (int dy = -1; dy <= 1; dy++)
                {
                    string tileId = $"{tileX + dx}_{tileY + dy}";
                    string adtPath = ResolveAdtPath(resolvedAdt, tileX + dx, tileY + dy, fileId);
                    if (!File.Exists(adtPath) || !adtTiles.Add(tileId))
                        continue;
                    AddPlacements(placements, ref nextIndex, tileId, tileX + dx, tileY + dy, adtPath);
                }
            }
        }

        var placementCounts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (Pm4GeneratorStagePlacement placement in placements)
        {
            string model = NormalizeModel(placement.ModelPath);
            if (model.Length == 0)
                continue;
            placementCounts[model] = placementCounts.TryGetValue(model, out int count) ? count + 1 : 1;
        }

        var byTile = placements.GroupBy(static p => (p.TileX, p.TileY))
            .ToDictionary(static g => g.Key, static g => g.ToList());
        var pm4ByModel = new Dictionary<string, List<Pm4GeneratorStageRing>>(StringComparer.Ordinal);
        int filesWithMsur = 0, msurPolygons = 0;
        double maxTransformResidual = 0.0, maxTransformConventionDelta = 0.0;
        int transformResidualSamples = 0, transformConventionSamples = 0;

        foreach (string path in files)
        {
            byte[] bytes = File.ReadAllBytes(path);
            if (bytes.Length == 0)
                continue;
            string fileId = Path.GetFileName(path);
            if (!Pm4CoordinateService.TryParseTileCoordinates(fileId, out int tileX, out int tileY))
                continue;
            Pm4KnownChunkSet chunks = Pm4ResearchReader.Read(bytes, path).KnownChunks;
            if (chunks.Msur.Count == 0)
                continue;
            filesWithMsur++;
            for (int i = 0; i < chunks.Msur.Count; i++)
            {
                msurPolygons++;
                if (!TryBuildRing(chunks, i, fileId, tileX, tileY, byTile,
                        out Pm4GeneratorStageRing? ring,
                        out double transformResidual, out double transformConventionDelta))
                    continue;
                maxTransformResidual = Math.Max(maxTransformResidual, transformResidual);
                transformResidualSamples++;
                maxTransformConventionDelta = Math.Max(maxTransformConventionDelta, transformConventionDelta);
                transformConventionSamples++;
                string model = NormalizeModel(ring!.ModelPath);
                if (model.Length == 0)
                    continue;
                if (!pm4ByModel.TryGetValue(model, out List<Pm4GeneratorStageRing>? list))
                    pm4ByModel[model] = list = [];
                list.Add(ring);
            }
        }

        int singlePlacementModels = pm4ByModel.Keys.Count(
            k => placementCounts.TryGetValue(k, out int count) && count == 1);
        if (singlePlacementOnly)
        {
            foreach (string model in pm4ByModel.Keys
                         .Where(k => !placementCounts.TryGetValue(k, out int count) || count != 1)
                         .ToArray())
                pm4ByModel.Remove(model);
        }

        var resolver = new WmoSourceResolver(wmoDirectory, archive, faceRule);
        var reconstructedByModel = new Dictionary<string, IReadOnlyList<IReadOnlyList<Vector3>>>(StringComparer.Ordinal);
        var sourceResolutionByModel = new Dictionary<string, Pm4Stage1SourceResolution>(StringComparer.Ordinal);
        int trianglesIn = 0, groupsIn = 0, polygonsAfterMerge = 0, polygonsAfterCut = 0, groupsRemoved = 0;
        int truncatedGroups = 0, mergePairChecks = 0, cutterTests = 0;
        int currentRuleFaces = 0, authorityRuleFaces = 0;

        foreach (string model in pm4ByModel.Keys.OrderBy(static k => k, StringComparer.Ordinal))
        {
            Pm4Stage1SourceResolution resolution = resolver.Resolve(model);
            sourceResolutionByModel[model] = resolution;
            if (resolution.Method == Pm4Stage1SourceMethod.Missing)
                continue;
            if (!resolver.TryReadGroups(resolution, out List<Pm4Stage1GroupTriangles>? groups))
                continue;
            if (maxTrianglesPerGroup > 0)
            {
                var bounded = new List<Pm4Stage1GroupTriangles>(groups!.Count);
                foreach (Pm4Stage1GroupTriangles group in groups!)
                {
                    if (group.Triangles.Count > maxTrianglesPerGroup)
                    {
                        bounded.Add(new Pm4Stage1GroupTriangles(
                            group.GroupIndex, group.Triangles.Take(maxTrianglesPerGroup).ToArray(),
                            group.CurrentRuleFaces, group.AuthorityRuleFaces));
                        truncatedGroups++;
                    }
                    else
                        bounded.Add(group);
                }
                groups = bounded;
            }
            foreach (Pm4Stage1GroupTriangles group in groups!)
            {
                currentRuleFaces += group.CurrentRuleFaces;
                authorityRuleFaces += group.AuthorityRuleFaces;
            }
            Pm4Stage1ReconstructionResult result = Reconstruct(groups!, applyCut);
            trianglesIn += result.TrianglesIn;
            groupsIn += result.GroupsIn;
            polygonsAfterMerge += result.PolygonsAfterMerge;
            polygonsAfterCut += result.PolygonsAfterCut;
            groupsRemoved += result.GroupsRemoved;
            mergePairChecks += result.MergePairChecks;
            cutterTests += result.CutterTests;
            reconstructedByModel[model] = result.Rings;
        }

        int looseCount = sourceResolutionByModel.Values.Count(
            static r => r.Method == Pm4Stage1SourceMethod.Loose);
        int mpqCount = sourceResolutionByModel.Values.Count(
            static r => r.Method == Pm4Stage1SourceMethod.Mpq);
        int missingCount = sourceResolutionByModel.Values.Count(
            static r => r.Method == Pm4Stage1SourceMethod.Missing);
        string[] coverageNotes =
        [
            $"WMO source root: {wmoDirectory}; loose root models indexed={resolver.LooseRootCount}; loose group files indexed={resolver.LooseGroupCount}; MPQ .wmo virtual paths indexed={resolver.ArchiveWmoCount}.",
            $"PM4 distinct models={pm4ByModel.Count}; models with a resolved source file={looseCount + mpqCount}; models missing source={missingCount}; models entering reconstruction={reconstructedByModel.Count}.",
            $"Source resolution method counts: loose={looseCount}; mpq={mpqCount}; missing={missingCount}. Loose files are always tried before MPQ virtual paths.",
            $"Bounded sample: max triangles per group={maxTrianglesPerGroup} (0=unlimited); groups truncated={truncatedGroups}. A positive cap samples the first N triangles of each group; it is not a whole-geometry census.",
            $"Fixture: cut={(applyCut ? "on" : "off")}; single-placement-only={singlePlacementOnly}; face-rule={faceRule}; single-placement models among PM4 models={singlePlacementModels}; models compared={pm4ByModel.Count}.",
            $"Constants audit: current-rule faces={currentRuleFaces}; authority-rule faces={authorityRuleFaces} (collision 0x08, no 0x04, unit normal z >= {WalkableNormalZ}); transform round-trip max residual={maxTransformResidual:F6} over {transformResidualSamples} rings; current-vs-authority transform max delta={maxTransformConventionDelta:F6} over {transformConventionSamples} rings.",
        ];

        return Analyze(reconstructedByModel,
            pm4ByModel.ToDictionary(static kv => kv.Key, static kv => (IReadOnlyList<Pm4GeneratorStageRing>)kv.Value),
            resolved, resolvedAdt, wmoDirectory, files.Length, filesWithMsur, msurPolygons,
            reconstructedByModel.Count, trianglesIn, groupsIn, polygonsAfterMerge, polygonsAfterCut,
            groupsRemoved, coverageNotes, sourceResolutionByModel, mergePairChecks, cutterTests,
            singlePlacementModels, maxTransformResidual, transformResidualSamples,
            currentRuleFaces, authorityRuleFaces,
            maxTransformConventionDelta, transformConventionSamples);
    }

    private static bool TryBuildRing(
        Pm4KnownChunkSet chunks, int surfaceIndex, string fileId, int tileX, int tileY,
        IReadOnlyDictionary<(int TileX, int TileY), List<Pm4GeneratorStagePlacement>> byTile,
        out Pm4GeneratorStageRing? ring,
        out double transformResidual, out double transformConventionDelta)
    {
        ring = null;
        transformResidual = 0.0;
        transformConventionDelta = 0.0;
        Pm4MsurEntry surface = chunks.Msur[surfaceIndex];
        long start = surface.MsviFirstIndex, end = start + surface.IndexCount;
        if (end > chunks.Msvi.Count || surface.IndexCount < 3)
            return false;

        var placementCorners = new List<Vector3>(surface.IndexCount);
        for (long k = start; k < end; k++)
        {
            uint vi = chunks.Msvi[(int)k];
            if (vi >= chunks.Msvt.Count)
                return false;
            placementCorners.Add(Pm4CoordinateService.Pm4LocalToAdtPlacement(chunks.Msvt[(int)vi]));
        }
        Vector3 centroid = Vector3.Zero;
        foreach (Vector3 v in placementCorners)
            centroid += v;
        centroid /= placementCorners.Count;

        Pm4GeneratorStagePlacement? best = null;
        double bestArea = double.MaxValue;
        for (int dx = -1; dx <= 1 && best is null; dx++)
        {
            for (int dy = -1; dy <= 1 && best is null; dy++)
            {
                if (!byTile.TryGetValue((tileX + dx, tileY + dy), out List<Pm4GeneratorStagePlacement>? candidates))
                    continue;
                foreach (Pm4GeneratorStagePlacement p in candidates)
                {
                    if (centroid.X < p.BoundsMin.X - Pm4GeneratorStageProbe.BoundsPadding
                        || centroid.X > p.BoundsMax.X + Pm4GeneratorStageProbe.BoundsPadding
                        || centroid.Y < p.BoundsMin.Y - Pm4GeneratorStageProbe.BoundsPadding
                        || centroid.Y > p.BoundsMax.Y + Pm4GeneratorStageProbe.BoundsPadding
                        || centroid.Z < p.BoundsMin.Z - Pm4GeneratorStageProbe.BoundsPadding
                        || centroid.Z > p.BoundsMax.Z + Pm4GeneratorStageProbe.BoundsPadding)
                        continue;
                    double area = (p.BoundsMax.X - p.BoundsMin.X) * (p.BoundsMax.Y - p.BoundsMin.Y);
                    if (area < bestArea - 1e-6)
                    {
                        bestArea = area;
                        best = p;
                    }
                }
            }
        }
        if (best is null)
            return false;

        var modelCorners = new List<Vector3>(placementCorners.Count);
        foreach (Vector3 v in placementCorners)
            modelCorners.Add(Pm4GeneratorStageProbe.ToModelCoordinates(
                v, best.Position, best.RotationRadians, Pm4GeneratorStageTransform.Generator));

        // Constants audit: (1) the current inverse must round-trip to the placement corner;
        // (2) the authority PM4.md transform is Rz(rot[1] + 180) * local + position, so its inverse
        // is a single Z rotation. The delta quantifies how far the current 3-axis inverse is from it.
        float authorityAngle = -(best.RotationRadians.Z + MathF.PI);
        Matrix4x4 authorityInverse = Matrix4x4.CreateRotationZ(authorityAngle);
        double residual = 0.0, conventionDelta = 0.0;
        for (int i = 0; i < placementCorners.Count; i++)
        {
            Vector3 roundTrip = ToPlacementCoordinates(
                modelCorners[i], best.Position, best.RotationRadians,
                Pm4GeneratorStageTransform.Generator);
            residual = Math.Max(residual, Vector3.Distance(placementCorners[i], roundTrip));
            Vector3 authority = Vector3.Transform(
                placementCorners[i] - best.Position, authorityInverse);
            conventionDelta = Math.Max(conventionDelta, Vector3.Distance(modelCorners[i], authority));
        }
        transformResidual = residual;
        transformConventionDelta = conventionDelta;

        ring = new Pm4GeneratorStageRing(fileId, tileX, tileY, surfaceIndex, surface.GroupKey,
            best.Index, best.ModelPath, best.UniqueId, centroid, modelCorners,
            Pm4GeneratorStageProbe.SignedArea(modelCorners), false);
        return true;
    }

    private static string NormalizeModel(string path)
        => string.IsNullOrWhiteSpace(path) ? string.Empty : path.Replace('\\', '/').ToLowerInvariant();

    private static string StripVersion(string name)
    {
        int dot = name.LastIndexOf(".v", StringComparison.Ordinal);
        return dot >= 0 ? name[..dot] : name;
    }

    // ── Minimal companion-ADT reader (reuses the stage-probe placement record) ──────────────

    private static string ResolveAdtPath(string adtDirectory, int tileX, int tileY, string pm4FileId)
    {
        string stem = pm4FileId;
        int first = stem.IndexOf('_');
        if (first >= 0)
            stem = stem[..first];
        return Path.Combine(adtDirectory, $"{stem}_{tileX}_{tileY}_obj0.adt");
    }

    private static void AddPlacements(
        List<Pm4GeneratorStagePlacement> placements, ref int nextIndex,
        string tileId, int tileX, int tileY, string adtPath)
    {
        byte[] bytes = File.ReadAllBytes(adtPath);
        Dictionary<string, (int Offset, int Size)> chunks = ScanTopLevelChunks(bytes);
        if (!chunks.TryGetValue("MODF", out (int Offset, int Size) modf))
            return;
        ReadOnlySpan<byte> nameBlock = chunks.TryGetValue("MWMO", out (int O, int S) mwmo)
            ? bytes.AsSpan(mwmo.O, mwmo.S) : ReadOnlySpan<byte>.Empty;
        uint[] offsets = ReadIndexEntries(chunks.TryGetValue("MWID", out (int O2, int S2) mwid)
            ? bytes.AsSpan(mwid.O2, mwid.S2) : ReadOnlySpan<byte>.Empty);

        for (int p = modf.Offset; p + ModfEntrySize <= modf.Offset + modf.Size; p += ModfEntrySize)
        {
            uint nameId = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(p, 4));
            int uniqueId = unchecked((int)BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(p + 4, 4)));
            float rawX = ReadSingle(bytes, p + 8);
            float rawZ = ReadSingle(bytes, p + 12);
            float rawY = ReadSingle(bytes, p + 16);
            float rotX = ReadSingle(bytes, p + 20);
            float rotZ = ReadSingle(bytes, p + 24);
            float rotY = ReadSingle(bytes, p + 28);
            float bbMinX = ReadSingle(bytes, p + 32);
            float bbMinZ = ReadSingle(bytes, p + 36);
            float bbMinY = ReadSingle(bytes, p + 40);
            float bbMaxX = ReadSingle(bytes, p + 44);
            float bbMaxZ = ReadSingle(bytes, p + 48);
            float bbMaxY = ReadSingle(bytes, p + 52);
            placements.Add(new Pm4GeneratorStagePlacement(
                nextIndex++, tileId, tileX, tileY, (p - modf.Offset) / ModfEntrySize,
                ResolveName(nameId, offsets, nameBlock), uniqueId,
                new Vector3(MapOrigin - rawY, MapOrigin - rawX, rawZ),
                new Vector3(rotX, rotY, rotZ),
                new Vector3(MapOrigin - bbMaxY, MapOrigin - bbMaxX, bbMinZ),
                new Vector3(MapOrigin - bbMinY, MapOrigin - bbMinX, bbMaxZ)));
        }
    }

    private static uint[] ReadIndexEntries(ReadOnlySpan<byte> block)
    {
        var result = new uint[block.Length / 4];
        for (int i = 0; i < result.Length; i++)
            result[i] = BinaryPrimitives.ReadUInt32LittleEndian(block.Slice(i * 4, 4));
        return result;
    }

    private static string ResolveName(uint nameId, IReadOnlyList<uint> offsets, ReadOnlySpan<byte> stringBlock)
    {
        if (nameId >= offsets.Count || offsets[(int)nameId] >= stringBlock.Length)
            return $"unknown_{nameId}";
        int start = checked((int)offsets[(int)nameId]);
        int end = start;
        while (end < stringBlock.Length && stringBlock[end] != 0)
            end++;
        return Encoding.ASCII.GetString(stringBlock.Slice(start, end - start));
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

    // ── WMO source resolution (loose files first, then MPQ virtual paths) ────────────────────

    /// <summary>
    /// Resolves a normalized model path against a set of known MPQ virtual paths. Tries, in order:
    /// the exact normalized path, the <c>.vNN</c>-stripped full path, then the version-stripped
    /// basename. Returns the original (un-normalized) virtual path from <paramref name="knownVirtualPaths"/>.
    /// </summary>
    public static string? ResolveMpqVirtualPath(
        string modelPath, IReadOnlyCollection<string> knownVirtualPaths)
    {
        string normalized = NormalizeModel(modelPath);
        if (normalized.Length == 0 || knownVirtualPaths.Count == 0)
            return null;

        foreach (string known in knownVirtualPaths)
            if (string.Equals(NormalizeModel(known), normalized, StringComparison.Ordinal))
                return known;

        string stripped = StripVersionFromPath(normalized);
        foreach (string known in knownVirtualPaths)
            if (string.Equals(StripVersionFromPath(NormalizeModel(known)), stripped, StringComparison.Ordinal))
                return known;

        string wantedBase = StripVersion(Path.GetFileNameWithoutExtension(stripped));
        foreach (string known in knownVirtualPaths)
        {
            string knownBase = StripVersion(Path.GetFileNameWithoutExtension(NormalizeModel(known)));
            if (string.Equals(knownBase, wantedBase, StringComparison.Ordinal))
                return known;
        }
        return null;
    }

    /// <summary>Removes a trailing <c>.vNN</c> immediately before the <c>.wmo</c> extension.</summary>
    public static string StripVersionFromPath(string normalizedPath)
    {
        int extension = normalizedPath.LastIndexOf(".wmo", StringComparison.Ordinal);
        if (extension < 0)
            return normalizedPath;
        int version = normalizedPath.LastIndexOf(".v", extension, StringComparison.Ordinal);
        return version >= 0 ? normalizedPath[..version] + normalizedPath[extension..] : normalizedPath;
    }

    // ── Minimal WMO source index and MOPY/MOVI/MOVT reader ──────────────────────────────────

    private sealed class WmoSourceIndex
    {
        private readonly Dictionary<string, string> _byRelativePath = new(StringComparer.Ordinal);
        private readonly Dictionary<string, string> _byBaseName = new(StringComparer.Ordinal);

        public int RootCount { get; private set; }
        public int GroupCount { get; private set; }

        public static WmoSourceIndex Build(string directory)
        {
            var index = new WmoSourceIndex();
            if (string.IsNullOrWhiteSpace(directory) || !Directory.Exists(directory))
                return index;
            foreach (string path in Directory.GetFiles(directory, "*.wmo", SearchOption.AllDirectories))
            {
                string relative = Path.GetRelativePath(directory, path).Replace('\\', '/').ToLowerInvariant();
                string baseName = Path.GetFileNameWithoutExtension(path).ToLowerInvariant();
                bool isGroup = System.Text.RegularExpressions.Regex.IsMatch(baseName, @"_\d{3}$");
                if (isGroup)
                    index.GroupCount++;
                else
                {
                    index.RootCount++;
                    index._byRelativePath.TryAdd(relative, path);
                    index._byBaseName.TryAdd(StripVersion(baseName), path);
                }
            }
            return index;
        }

        public bool TryResolve(string modelPath, out string? sourcePath)
        {
            string normalized = NormalizeModel(modelPath);
            if (_byRelativePath.TryGetValue(normalized, out string? exact))
            {
                sourcePath = exact;
                return true;
            }
            string baseName = StripVersion(Path.GetFileNameWithoutExtension(normalized));
            if (_byBaseName.TryGetValue(baseName, out string? byName))
            {
                sourcePath = byName;
                return true;
            }
            sourcePath = null;
            return false;
        }

        private static string StripVersion(string name)
        {
            int dot = name.LastIndexOf(".v", StringComparison.Ordinal);
            return dot >= 0 ? name[..dot] : name;
        }
    }

    /// <summary>
    /// Resolves each model to loose WMO files first, then to MPQ virtual paths, and reads the group
    /// bytes for either source. Nested so it can reuse the probe's private readers without exposing
    /// them or adding a WowViewer.Core.IO reference (IO already references PM4).
    /// </summary>
    public sealed class WmoSourceResolver
    {
        private readonly WmoSourceIndex _loose;
        private readonly Pm4WmoArchiveSource? _archive;
        private readonly IReadOnlyList<string> _archiveWmoPaths;
        private readonly Pm4Stage1FaceRule _faceRule;

        public WmoSourceResolver(
            string wmoDirectory, Pm4WmoArchiveSource? archive,
            Pm4Stage1FaceRule faceRule = Pm4Stage1FaceRule.Current)
        {
            _loose = WmoSourceIndex.Build(wmoDirectory);
            _archive = archive;
            _faceRule = faceRule;
            _archiveWmoPaths = archive is null
                ? []
                : archive.GetAllKnownFiles()
                    .Where(static p => p.EndsWith(".wmo", StringComparison.OrdinalIgnoreCase))
                    .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase)
                    .ToArray();
        }

        public int LooseRootCount => _loose.RootCount;
        public int LooseGroupCount => _loose.GroupCount;
        public int ArchiveWmoCount => _archiveWmoPaths.Count;

        public Pm4Stage1SourceResolution Resolve(string modelPath)
        {
            if (_loose.TryResolve(modelPath, out string? loosePath) && !string.IsNullOrEmpty(loosePath))
                return new(Pm4Stage1SourceMethod.Loose, loosePath!);
            if (_archive is not null)
            {
                string? virtualPath = ResolveMpqVirtualPath(modelPath, _archiveWmoPaths);
                if (!string.IsNullOrEmpty(virtualPath) && _archive.FileExists(virtualPath!))
                    return new(Pm4Stage1SourceMethod.Mpq, virtualPath!);
            }
            return new(Pm4Stage1SourceMethod.Missing, string.Empty);
        }

        public bool TryReadGroups(
            Pm4Stage1SourceResolution resolution, out List<Pm4Stage1GroupTriangles>? groups)
        {
            groups = null;
            if (resolution.Method == Pm4Stage1SourceMethod.Loose)
                return TryReadWmoGroups(resolution.SourcePath, _faceRule, out groups);
            if (resolution.Method == Pm4Stage1SourceMethod.Mpq && _archive is not null)
                return TryReadArchiveGroups(resolution.SourcePath, _faceRule, out groups);
            return false;
        }

        private bool TryReadArchiveGroups(
            string rootVirtualPath, Pm4Stage1FaceRule faceRule,
            out List<Pm4Stage1GroupTriangles>? groups)
        {
            groups = null;
            string normalizedRoot = NormalizeModel(rootVirtualPath);
            int slash = normalizedRoot.LastIndexOf('/');
            if (slash < 0)
                return false;
            string directory = normalizedRoot[..(slash + 1)];
            string stem = StripVersion(Path.GetFileNameWithoutExtension(normalizedRoot));
            string[] groupPaths = _archiveWmoPaths.Where(p =>
            {
                string normalized = NormalizeModel(p);
                if (!normalized.StartsWith(directory, StringComparison.Ordinal))
                    return false;
                string baseName = StripVersion(Path.GetFileNameWithoutExtension(normalized));
                return System.Text.RegularExpressions.Regex.IsMatch(baseName, @"_\d{3}$")
                       && baseName[..^4] == stem;
            }).ToArray();

            var result = new List<Pm4Stage1GroupTriangles>();
            for (int i = 0; i < groupPaths.Length; i++)
            {
                byte[]? bytes = _archive!.ReadFile(groupPaths[i]);
                if (bytes is null || !TryReadGroupTriangles(
                        bytes, i, faceRule, out List<Pm4Stage1Triangle>? triangles,
                        out int currentRuleFaces, out int authorityRuleFaces))
                    continue;
                result.Add(new Pm4Stage1GroupTriangles(
                    i, triangles!, currentRuleFaces, authorityRuleFaces));
            }
            groups = result;
            return true;
        }
    }

    private static bool TryReadWmoGroups(
        string rootPath, Pm4Stage1FaceRule faceRule,
        out List<Pm4Stage1GroupTriangles>? groups)
    {
        groups = null;
        try
        {
            string directory = Path.GetDirectoryName(rootPath) ?? string.Empty;
            string stem = Path.GetFileNameWithoutExtension(rootPath);
            string pattern = stem + ".*.wmo";
            var groupPaths = Directory.GetFiles(directory, pattern, SearchOption.TopDirectoryOnly)
                .Where(p => System.Text.RegularExpressions.Regex.IsMatch(
                    Path.GetFileNameWithoutExtension(p), @"_\d{3}$"))
                .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase).ToArray();

            var result = new List<Pm4Stage1GroupTriangles>();
            for (int i = 0; i < groupPaths.Length; i++)
            {
                byte[] bytes = File.ReadAllBytes(groupPaths[i]);
                if (!TryReadGroupTriangles(
                        bytes, i, faceRule, out List<Pm4Stage1Triangle>? triangles,
                        out int currentRuleFaces, out int authorityRuleFaces))
                    continue;
                result.Add(new Pm4Stage1GroupTriangles(
                    i, triangles!, currentRuleFaces, authorityRuleFaces));
            }
            groups = result;
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException)
        {
            return false;
        }
    }

    private static bool TryReadGroupTriangles(
        byte[] bytes, int groupIndex, Pm4Stage1FaceRule faceRule,
        out List<Pm4Stage1Triangle>? triangles,
        out int currentRuleFaces, out int authorityRuleFaces)
    {
        triangles = null;
        currentRuleFaces = 0;
        authorityRuleFaces = 0;
        Dictionary<string, (int Offset, int Size)> top = ScanTopLevelChunks(bytes);
        if (!top.TryGetValue("MOGP", out (int Offset, int Size) mogp))
            return false;
        // ScanChunks already stores the chunk DATA offset (tag+size skipped); adding 8 again
        // walks past the buffer and throws once a source file actually resolves.
        int headerSize = FindGroupHeaderSize(bytes, mogp.Offset, mogp.Size);
        if (headerSize <= 0)
            return false;

        byte[]? mopy = FindSubchunk(bytes, mogp.Offset + headerSize, mogp.Offset + mogp.Size, "MOPY");
        byte[]? movi = FindSubchunk(bytes, mogp.Offset + headerSize, mogp.Offset + mogp.Size, "MOVI")
                       ?? FindSubchunk(bytes, mogp.Offset + headerSize, mogp.Offset + mogp.Size, "MOIN");
        byte[]? movt = FindSubchunk(bytes, mogp.Offset + headerSize, mogp.Offset + mogp.Size, "MOVT");
        if (mopy is null || movi is null || movt is null)
            return false;

        int mopyStride;
        if (top.TryGetValue("MVER", out (int MverOffset, int MverSize) mver) && mver.MverSize >= 4)
        {
            uint version = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(mver.MverOffset, 4));
            mopyStride = version >= 17 ? 2 : 4;
        }
        else
        {
            mopyStride = mopy.Length % 4 == 0 ? 4 : 2;
        }
        int faceCount = mopy.Length / mopyStride;
        int vertexCount = movt.Length / 12;
        var vertices = new Vector3[vertexCount];
        for (int i = 0; i < vertexCount; i++)
            vertices[i] = new Vector3(ReadSingle(movt, i * 12), ReadSingle(movt, i * 12 + 4), ReadSingle(movt, i * 12 + 8));

        var result = new List<Pm4Stage1Triangle>();
        for (int f = 0; f < faceCount; f++)
        {
            byte flags = mopy[f * mopyStride];
            int baseIndex = f * 6;
            if (baseIndex + 5 >= movi.Length)
                break;
            int i0 = BinaryPrimitives.ReadUInt16LittleEndian(movi.AsSpan(baseIndex, 2));
            int i1 = BinaryPrimitives.ReadUInt16LittleEndian(movi.AsSpan(baseIndex + 2, 2));
            int i2 = BinaryPrimitives.ReadUInt16LittleEndian(movi.AsSpan(baseIndex + 4, 2));
            if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount)
                continue;
            bool current = IsWalkableFace(flags);
            bool authority = IsWalkableFace(
                flags, vertices[i0], vertices[i1], vertices[i2], Pm4Stage1FaceRule.Authority);
            if (current)
                currentRuleFaces++;
            if (authority)
                authorityRuleFaces++;
            if (faceRule == Pm4Stage1FaceRule.Authority ? !authority : !current)
                continue;
            result.Add(new Pm4Stage1Triangle(groupIndex, vertices[i0], vertices[i1], vertices[i2], flags));
        }
        triangles = result;
        return true;
    }

    private static int FindGroupHeaderSize(byte[] bytes, int start, int size)
    {
        int end = start + size;
        foreach (int candidate in new[] { 0x44, 0x80, 0x38 })
        {
            if (start + candidate + 8 <= end && IsKnownSubchunk(bytes, start + candidate, end))
                return candidate;
        }
        for (int offset = 0x38; start + offset + 8 <= end; offset += 4)
            if (IsKnownSubchunk(bytes, start + offset, end))
                return offset;
        return -1;
    }

    // This client's WMO files store chunk tags byte-reversed (REVM/PGOM/YPOM/IVOM/TVOM), both
    // loose and inside MPQs. ScanChunks already indexes both orientations at top level; the
    // subchunk reader must do the same or every real group is skipped as "unknown".
    private static bool IsTag(byte[] bytes, int position, string tag)
    {
        if (position + 4 > bytes.Length)
            return false;
        string forward = Encoding.ASCII.GetString(bytes, position, 4);
        if (string.Equals(forward, tag, StringComparison.Ordinal))
            return true;
        return string.Equals(new string(forward.Reverse().ToArray()), tag, StringComparison.Ordinal);
    }

    private static bool IsKnownSubchunk(byte[] bytes, int position, int end)
    {
        if (position + 8 > end)
            return false;
        if (!(IsTag(bytes, position, "MOPY") || IsTag(bytes, position, "MOVI")
              || IsTag(bytes, position, "MOIN") || IsTag(bytes, position, "MOVT")
              || IsTag(bytes, position, "MONR") || IsTag(bytes, position, "MOTV")
              || IsTag(bytes, position, "MOBA") || IsTag(bytes, position, "MOBN")
              || IsTag(bytes, position, "MOBR")))
            return false;
        int chunkSize = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(position + 4, 4));
        return chunkSize >= 0 && position + 8 + chunkSize <= end;
    }

    private static byte[]? FindSubchunk(byte[] bytes, int start, int end, string tag)
    {
        int position = start;
        while (position + 8 <= end)
        {
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > end)
                return null;
            if (IsTag(bytes, position, tag))
                return bytes.AsSpan(position + 8, size).ToArray();
            position += 8 + size;
        }
        return null;
    }
}
