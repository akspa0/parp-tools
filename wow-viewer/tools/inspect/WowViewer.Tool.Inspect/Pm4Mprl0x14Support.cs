using System.Globalization;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Read-only Rank 1 Q11 discriminating probe for <c>MPRL._0x14</c>.
/// </summary>
/// <remarks>
/// Reuses the exact P1 geometry from <c>Pm4Phase0ForensicProbe.ObserveP1</c>: MPRL (a,b,c) is read in
/// the MSVT frame (c,a,b), the polygon is <c>MSVI[MSUR.MsviFirstIndex .. +IndexCount]</c> into MSVT,
/// interior is <c>PolygonEdgeIndex == -1</c>, the recorded edge ordinal is
/// <c>PolygonEdgeIndex % vertices.Count</c>, the interior marker is <c>InteriorMarker == 0x3FFF</c>
/// and the on-edge tolerance is 0.05 yd. Every metric uses one denominator: MPRL records whose
/// <c>TouchedMsurIndex</c> resolves to a non-degenerate MSUR polygon. Names follow Titi's PM4
/// reference (<see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/>) and the
/// local receipt <c>wow-viewer/specs/279-decode-pm4-format/evidence/phase-2e-mprl-0x14-2026-12-06.md</c>.
/// The six-domain cross-tab reuses the MPRR run logic from <c>Pm4OpenQuestionFollowupProbe</c>
/// (run index i-2, node level round(log2(width)), run length count-3) plus MPRL group size and MSLK
/// link count. All shuffles use the fixed seed 20261206. No production code is modified.
/// </remarks>
internal static class Pm4Mprl0x14Support
{
    private const int ShuffleSeed = 20261206;
    private const double EdgeTolerance = 0.05;
    private const ushort InteriorMarker = 0x3FFF;

    public static void Run(string[] args)
    {
        if (args.Length == 0 || args.Contains("--help", StringComparer.OrdinalIgnoreCase))
        {
            PrintUsage();
            return;
        }

        string? input = Option(args, "--input", "-i") ?? args.FirstOrDefault(static a => !a.StartsWith('-'));
        if (string.IsNullOrWhiteSpace(input))
        {
            Console.Error.WriteLine("Error: --input <file.pm4|directory> is required.");
            Environment.ExitCode = 1;
            return;
        }

        HashSet<string>? tiles = ParseTileFilter(Option(args, "--tiles"));
        string? output = Option(args, "--output");

        var files = new List<string>();
        if (Directory.Exists(input))
        {
            files.AddRange(Directory
                .GetFiles(input, "*.pm4", SearchOption.TopDirectoryOnly)
                .Where(p => tiles is null || tiles.Contains(TileOf(p)))
                .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase));
        }
        else if (File.Exists(input))
        {
            files.Add(input);
        }
        else
        {
            Console.Error.WriteLine($"Error: input path not found: {input}");
            Environment.ExitCode = 1;
            return;
        }

        if (files.Count == 0)
        {
            Console.Error.WriteLine("Error: no PM4 files matched the requested tiles.");
            Environment.ExitCode = 1;
            return;
        }

        Console.WriteLine("MPRL._0x14 discriminating probe (read-only; Rank 1 Q11)");
        Console.WriteLine($"shuffle seed: {ShuffleSeed}; edge tolerance: {EdgeTolerance:0.00} yd; interior marker: 0x{InteriorMarker:X4}");
        Console.WriteLine($"files: {files.Count}");
        Console.WriteLine();

        var perFile = new List<FileMetrics>();
        var aggregate = new FileMetrics { File = "ALL", Tile = "ALL", Sha256 = "-" };
        int skipped = 0;

        foreach (string file in files)
        {
            FileMetrics? metrics = AnalyzeFile(file, out string skipReason);
            if (metrics is null)
            {
                skipped++;
                Console.WriteLine($"--- {Path.GetFileName(file)}: SKIPPED ({skipReason})");
                Console.WriteLine();
                continue;
            }

            perFile.Add(metrics);
            aggregate.Add(metrics);
            PrintMetrics(metrics);
        }

        aggregate.RecomputeRates();
        Console.WriteLine("=== AGGREGATE (all analysed files)");
        PrintMetrics(aggregate);
        Console.WriteLine($"skipped files: {skipped}");

        if (!string.IsNullOrWhiteSpace(output))
            WriteJson(output, perFile, aggregate, skipped);
    }

    private static FileMetrics? AnalyzeFile(string path, out string skipReason)
    {
        skipReason = string.Empty;
        byte[] bytes = File.ReadAllBytes(path);
        string sha = Convert.ToHexString(SHA256.HashData(bytes));

        if (bytes.Length == 0)
        {
            skipReason = "zero-byte file";
            return null;
        }

        Pm4ResearchDocument doc = Pm4ResearchReader.Read(bytes, path);
        Pm4KnownChunkSet c = doc.KnownChunks;
        if (c.Mprl.Count == 0 || c.Msur.Count == 0)
        {
            skipReason = $"missing MPRL ({c.Mprl.Count}) or MSUR ({c.Msur.Count}) chunk";
            return null;
        }

        var metrics = new FileMetrics
        {
            File = Path.GetFileName(path),
            Tile = TileOf(path),
            Sha256 = sha,
        };

        // One RNG per file keeps each file's controls reproducible regardless of iteration order.
        var rng = new Random(ShuffleSeed);
        var polygonCache = new Dictionary<int, IReadOnlyList<Vector3>>();

        IReadOnlyList<Vector3> VerticesFor(int polygonIndex)
        {
            if (!polygonCache.TryGetValue(polygonIndex, out IReadOnlyList<Vector3>? vertices))
            {
                vertices = PolygonVertices(c.Msur[polygonIndex], c);
                polygonCache[polygonIndex] = vertices;
            }
            return vertices;
        }

        // Unified denominator: valid TouchedMsurIndex polygon ref with at least three usable vertices.
        var denominator = new List<DenormRecord>();
        var byFullIndex = new Dictionary<int, DenormRecord>();
        for (int i = 0; i < c.Mprl.Count; i++)
        {
            Pm4MprlEntry point = c.Mprl[i];
            int polygonIndex = point.TouchedMsurIndex;
            if (polygonIndex >= c.Msur.Count)
            {
                metrics.InvalidPolygonRefs++;
                continue;
            }

            IReadOnlyList<Vector3> vertices = VerticesFor(polygonIndex);
            if (vertices.Count < 3)
            {
                metrics.DegeneratePolygonRefs++;
                continue;
            }

            Vector3 inMsvtFrame = new(point.Position.Z, point.Position.X, point.Position.Y);
            (int nearestEdge, double nearestDistance) = NearestEdge(inMsvtFrame, vertices);
            bool inside = PointInPolygon(inMsvtFrame, vertices);
            var record = new DenormRecord(i, point, vertices, nearestEdge, nearestDistance, inside);
            denominator.Add(record);
            byFullIndex[i] = record;
        }
        metrics.Denominator = denominator.Count;

        Dictionary<int, MprrDomain> domainMap = BuildMprrDomainMap(c);
        Dictionary<ushort, int> groupSizes = c.Mprl.GroupBy(static p => p.TouchedMsurIndex).ToDictionary(static g => g.Key, static g => g.Count());
        Dictionary<ushort, int> linkCounts = c.Mslk.GroupBy(static l => (ushort)l.GroupObjectId).ToDictionary(static g => g.Key, static g => g.Count());

        CoreResult original = ComputeCore(denominator, domainMap, groupSizes, linkCounts);
        ApplyCore(original, metrics);
        metrics.UnifiedDomains = original.Domains;

        // Control (i): random edge ordinal on the same polygon, scored against the nearest edge.
        long shuffledMatches = 0, shuffledTotal = 0;
        foreach (DenormRecord record in denominator)
        {
            if (record.Point.PolygonEdgeIndex == -1)
                continue;
            shuffledTotal++;
            if (rng.Next(record.Vertices.Count) == record.NearestEdge)
                shuffledMatches++;
        }
        metrics.ShuffledEdgeMatchCount = shuffledMatches;
        metrics.ShuffledEdgeMatchRate = Fraction(shuffledMatches, shuffledTotal);

        // Control (iii): force recorded interior points onto a random edge label.
        long forcedMatches = 0, forcedTotal = 0;
        foreach (DenormRecord record in denominator)
        {
            if (record.Point.PolygonEdgeIndex != -1)
                continue;
            forcedTotal++;
            if (rng.Next(record.Vertices.Count) == record.NearestEdge)
                forcedMatches++;
        }
        metrics.ForcedInteriorMatchCount = forcedMatches;
        metrics.ForcedInteriorMatchRate = Fraction(forcedMatches, forcedTotal);

        // Control (ii): permute the MPRL record order. MPRR domains are keyed by list position, so
        // re-keying each record to its permuted position decorrelates the index-based domains while
        // geometry travels with the record (edge-match is therefore order-invariant).
        int n = c.Mprl.Count;
        int[] order = Enumerable.Range(0, n).ToArray();
        Shuffle(order, rng);
        var permuted = new List<DenormRecord>(denominator.Count);
        for (int j = 0; j < n; j++)
        {
            if (byFullIndex.TryGetValue(order[j], out DenormRecord record))
                permuted.Add(record with { Index = j });
        }
        CoreResult permutedResult = ComputeCore(permuted, domainMap, groupSizes, linkCounts);
        metrics.PermutedEdgeMatchCount = permutedResult.EdgeMatch;
        metrics.PermutedEdgeMatchRate = permutedResult.EdgeMatchRate;
        metrics.PermutedDomains = permutedResult.Domains;

        metrics.RestrictedDomains = ComputeRestrictedDomainCounts(c);
        metrics.RecomputeRates();
        return metrics;
    }

    private static CoreResult ComputeCore(
        IReadOnlyList<DenormRecord> records,
        IReadOnlyDictionary<int, MprrDomain> domainMap,
        IReadOnlyDictionary<ushort, int> groupSizes,
        IReadOnlyDictionary<ushort, int> linkCounts)
    {
        long recordedInterior = 0, recordedEdge = 0, geometricInterior = 0, geometricEdge = 0;
        long pointInPolygon = 0, interiorInside = 0, edgeOnPolygon = 0, edgeMatch = 0;
        long interiorMarker = 0, mismatch = 0;
        var interiorUnk16 = new Dictionary<ushort, long>();
        var mismatchBuckets = new Dictionary<string, long>(StringComparer.Ordinal)
        {
            ["<=0.05"] = 0,
            ["0.05-0.2"] = 0,
            ["0.2-1.0"] = 0,
            [">1.0"] = 0,
        };
        var mismatchUnk16 = new Dictionary<ushort, long>();
        var domains = new DomainCounts();

        foreach (DenormRecord record in records)
        {
            Pm4MprlEntry point = record.Point;
            if (record.Inside)
                pointInPolygon++;
            if (record.NearestDistance <= EdgeTolerance)
                geometricEdge++;
            else
                geometricInterior++;

            if (point.PolygonEdgeIndex == -1)
            {
                recordedInterior++;
                if (point.InteriorMarker == InteriorMarker)
                    interiorMarker++;
                AddCount(interiorUnk16, point.InteriorMarker);
                if (record.Inside)
                    interiorInside++;
            }
            else
            {
                recordedEdge++;
                int edge = point.PolygonEdgeIndex % record.Vertices.Count;
                if (record.NearestDistance <= EdgeTolerance)
                    edgeOnPolygon++;
                if (record.NearestEdge == edge)
                {
                    edgeMatch++;
                }
                else
                {
                    mismatch++;
                    AddCount(mismatchUnk16, point.InteriorMarker);
                    string bucket = record.NearestDistance <= 0.05 ? "<=0.05"
                        : record.NearestDistance <= 0.2 ? "0.05-0.2"
                        : record.NearestDistance <= 1.0 ? "0.2-1.0"
                        : ">1.0";
                    AddCount(mismatchBuckets, bucket);
                }
            }

            bool matchedAny = false;
            if (domainMap.TryGetValue(record.Index, out MprrDomain md))
            {
                if (point.PolygonEdgeIndex == md.RunIndex) { domains.RunIndex++; matchedAny = true; }
                if (point.PolygonEdgeIndex == md.NodeLevel) { domains.NodeLevel++; matchedAny = true; }
                if (point.PolygonEdgeIndex == md.RunLength) { domains.RunLength++; matchedAny = true; }
            }
            if (groupSizes.TryGetValue(point.TouchedMsurIndex, out int groupSize) && point.PolygonEdgeIndex == groupSize)
            {
                domains.GroupSize++;
                matchedAny = true;
            }
            if (linkCounts.TryGetValue(point.TouchedMsurIndex, out int linkCount) && point.PolygonEdgeIndex == linkCount)
            {
                domains.LinkCount++;
                matchedAny = true;
            }
            if (!matchedAny)
                domains.None++;
        }

        return new CoreResult(
            recordedInterior, recordedEdge, geometricInterior, geometricEdge, pointInPolygon,
            interiorInside, edgeOnPolygon, edgeMatch, Fraction(edgeMatch, recordedEdge),
            interiorMarker, interiorUnk16, mismatch, mismatchBuckets, mismatchUnk16, domains);
    }

    private static void ApplyCore(CoreResult r, FileMetrics m)
    {
        m.RecordedInterior = r.RecordedInterior;
        m.RecordedEdge = r.RecordedEdge;
        m.GeometricInterior = r.GeometricInterior;
        m.GeometricEdge = r.GeometricEdge;
        m.PointInPolygonTrue = r.PointInPolygon;
        m.RecordedInteriorInsidePolygon = r.InteriorInside;
        m.RecordedEdgeOnPolygon = r.EdgeOnPolygon;
        m.EdgeMatchCount = r.EdgeMatch;
        m.EdgeMatchRate = r.EdgeMatchRate;
        m.InteriorMarkerCount = r.InteriorMarker;
        m.InteriorUnk16Distribution = r.InteriorUnk16;
        m.MismatchCount = r.Mismatch;
        m.MismatchDistanceBuckets = r.MismatchBuckets;
        m.MismatchUnk16Distribution = r.MismatchUnk16;
    }

    /// <summary>Reference restricted-denominator counts, using the original else-if priority.</summary>
    private static DomainCounts ComputeRestrictedDomainCounts(Pm4KnownChunkSet c)
    {
        var result = new DomainCounts();
        var current = new List<Pm4MprrEntry>();

        void Flush()
        {
            if (current.Count == 0)
                return;
            if (current.Count >= 3)
            {
                int minX = current[0].Value1, minY = current[0].Value2;
                int maxX = current[1].Value1, maxY = current[1].Value2;
                int width = maxX - minX + 1;
                int level = width > 0 ? (int)MathF.Round(MathF.Log2(width)) : 0;
                for (int i = 2; i < current.Count - 1; i++)
                {
                    int index = current[i].Value1;
                    if (index >= c.Mprl.Count)
                        continue;
                    short value = c.Mprl[index].PolygonEdgeIndex;
                    if (value == i - 2) result.RunIndex++;
                    else if (value == level) result.NodeLevel++;
                    else if (value == current.Count - 3) result.RunLength++;
                    else result.Other++;
                }
            }
            current.Clear();
        }

        foreach (Pm4MprrEntry record in c.Mprr)
        {
            if (record.IsSentinel)
                Flush();
            else
                current.Add(record);
        }
        Flush();

        Dictionary<ushort, int> groupSizes = c.Mprl.GroupBy(static p => p.TouchedMsurIndex).ToDictionary(static g => g.Key, static g => g.Count());
        Dictionary<ushort, int> linkCounts = c.Mslk.GroupBy(static l => (ushort)l.GroupObjectId).ToDictionary(static g => g.Key, static g => g.Count());
        foreach (Pm4MprlEntry point in c.Mprl)
        {
            if (point.PolygonEdgeIndex == 0xFFFF)
                continue;
            if (groupSizes.TryGetValue(point.TouchedMsurIndex, out int size) && point.PolygonEdgeIndex == size) result.GroupSize++;
            else if (linkCounts.TryGetValue(point.TouchedMsurIndex, out int links) && point.PolygonEdgeIndex == links) result.LinkCount++;
            else result.Other++;
        }
        return result;
    }

    private static Dictionary<int, MprrDomain> BuildMprrDomainMap(Pm4KnownChunkSet c)
    {
        var map = new Dictionary<int, MprrDomain>();
        var current = new List<Pm4MprrEntry>();

        void Flush()
        {
            if (current.Count == 0)
                return;
            if (current.Count >= 3)
            {
                int minX = current[0].Value1, minY = current[0].Value2;
                int maxX = current[1].Value1, maxY = current[1].Value2;
                int width = maxX - minX + 1;
                int level = width > 0 ? (int)MathF.Round(MathF.Log2(width)) : 0;
                int runLength = current.Count - 3;
                for (int i = 2; i < current.Count - 1; i++)
                {
                    int index = current[i].Value1;
                    if (index >= c.Mprl.Count)
                        continue;
                    map.TryAdd(index, new MprrDomain(i - 2, level, runLength));
                }
            }
            current.Clear();
        }

        foreach (Pm4MprrEntry record in c.Mprr)
        {
            if (record.IsSentinel)
                Flush();
            else
                current.Add(record);
        }
        Flush();
        return map;
    }

    // Exact P1 geometry from Pm4Phase0ForensicProbe (do not invent a rival metric).
    private static IReadOnlyList<Vector3> PolygonVertices(Pm4MsurEntry surface, Pm4KnownChunkSet c)
    {
        var vertices = new List<Vector3>(surface.IndexCount);
        for (int i = 0; i < surface.IndexCount; i++)
        {
            uint vi = surface.MsviFirstIndex + (uint)i;
            if (vi >= c.Msvi.Count)
                continue;
            uint vertex = c.Msvi[(int)vi];
            if (vertex < c.Msvt.Count)
                vertices.Add(c.Msvt[(int)vertex]);
        }
        return vertices;
    }

    private static (int Ordinal, double Distance) NearestEdge(Vector3 point, IReadOnlyList<Vector3> vertices)
    {
        int nearestEdge = -1;
        double nearestDistance = double.MaxValue;
        for (int e = 0; e < vertices.Count; e++)
        {
            Vector3 a = vertices[e], b = vertices[(e + 1) % vertices.Count];
            Vector3 ab = b - a;
            float lengthSquared = ab.LengthSquared();
            if (lengthSquared <= 1e-8f)
                continue;
            float t = Math.Clamp(Vector3.Dot(point - a, ab) / lengthSquared, 0f, 1f);
            double d = Vector3.Distance(point, a + ab * t);
            if (d < nearestDistance)
            {
                nearestDistance = d;
                nearestEdge = e;
            }
        }
        return (nearestEdge, nearestDistance);
    }

    private static bool PointInPolygon(Vector3 point, IReadOnlyList<Vector3> polygon)
    {
        bool inside = false;
        for (int i = 0, j = polygon.Count - 1; i < polygon.Count; j = i++)
        {
            Vector3 a = polygon[i], b = polygon[j];
            if ((a.Y > point.Y) != (b.Y > point.Y)
                && point.X < (b.X - a.X) * (point.Y - a.Y) / (b.Y - a.Y) + a.X)
                inside = !inside;
        }
        return inside;
    }

    private static void Shuffle(int[] values, Random rng)
    {
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    private static void PrintMetrics(FileMetrics m)
    {
        Console.WriteLine($"=== file={m.File} tile={m.Tile} sha256={m.Sha256}");
        Console.WriteLine($"denominator={m.Denominator} invalidPolygonRefs={m.InvalidPolygonRefs} degeneratePolygonRefs={m.DegeneratePolygonRefs}");
        Console.WriteLine($"recorded: interior={m.RecordedInterior} edge={m.RecordedEdge}");
        Console.WriteLine($"geometric: edge(<=0.05yd)={m.GeometricEdge} interior={m.GeometricInterior} pointInPolygon={m.PointInPolygonTrue}");
        Console.WriteLine($"recordedInteriorInsidePolygon={m.RecordedInteriorInsidePolygon} recordedEdgeOnPolygon={m.RecordedEdgeOnPolygon}");
        Console.WriteLine($"edgeMatch={m.EdgeMatchCount}/{m.RecordedEdge} rate={Pct(m.EdgeMatchRate)}");
        Console.WriteLine($"interiorMarker(Unk16==0x3FFF)={m.InteriorMarkerCount}/{m.RecordedInterior} rate={Pct(Fraction(m.InteriorMarkerCount, m.RecordedInterior))}");
        Console.WriteLine($"interior Unk16 distribution ({m.InteriorUnk16Distribution.Count} distinct): {FormatDist(m.InteriorUnk16Distribution)}");
        Console.WriteLine($"mismatch={m.MismatchCount} (recorded edge, nearest edge != recorded ordinal)");
        Console.WriteLine($"mismatch nearest-distance buckets: {FormatBuckets(m.MismatchDistanceBuckets)}");
        Console.WriteLine($"mismatch Unk16 distribution ({m.MismatchUnk16Distribution.Count} distinct): {FormatDist(m.MismatchUnk16Distribution)}");
        Console.WriteLine($"control(i) shuffledEdgeOrdinal match={m.ShuffledEdgeMatchCount}/{m.RecordedEdge} rate={Pct(m.ShuffledEdgeMatchRate)}");
        Console.WriteLine($"control(iii) forcedInteriorEdgeLabel match={m.ForcedInteriorMatchCount}/{m.RecordedInterior} rate={Pct(m.ForcedInteriorMatchRate)}");
        Console.WriteLine($"control(ii) permutedRecordOrder edgeMatch={m.PermutedEdgeMatchCount}/{m.RecordedEdge} rate={Pct(m.PermutedEdgeMatchRate)} (geometry is order-invariant)");
        Console.WriteLine($"unified six-domain cross-tab (denominator={m.Denominator}): {FormatDomains(m.UnifiedDomains)}");
        Console.WriteLine($"permuted six-domain cross-tab: {FormatDomains(m.PermutedDomains)}");
        Console.WriteLine($"restricted-denominator counts (reference else-if logic): {FormatDomains(m.RestrictedDomains)}");
        Console.WriteLine();
    }

    private static string FormatDomains(DomainCounts d)
        => $"runIndex={d.RunIndex} nodeLevel={d.NodeLevel} groupSize={d.GroupSize} linkCount={d.LinkCount} runLength={d.RunLength} none={d.None} other={d.Other}";

    private static string FormatBuckets(IReadOnlyDictionary<string, long> buckets)
    {
        var parts = new List<string>();
        foreach (string key in new[] { "<=0.05", "0.05-0.2", "0.2-1.0", ">1.0" })
            parts.Add($"{key}={buckets.GetValueOrDefault(key)}");
        return string.Join(" ", parts);
    }

    private static string FormatDist(IReadOnlyDictionary<ushort, long> dist)
    {
        if (dist.Count == 0)
            return "(none)";
        var parts = dist.OrderBy(static kv => kv.Key).Take(16)
            .Select(static kv => $"0x{kv.Key:X4}={kv.Value}");
        string text = string.Join(" ", parts);
        return dist.Count > 16 ? text + " ..." : text;
    }

    private static string Pct(double value)
        => double.IsNaN(value) ? "n/a" : value.ToString("P2", CultureInfo.InvariantCulture);

    private static double Fraction(long numerator, long denominator)
        => denominator == 0 ? double.NaN : numerator / (double)denominator;

    private static void AddCount(Dictionary<ushort, long> counts, ushort key)
        => counts[key] = counts.GetValueOrDefault(key) + 1;

    private static void AddCount(Dictionary<string, long> counts, string key)
        => counts[key] = counts.GetValueOrDefault(key) + 1;

    private static void Merge<TKey>(Dictionary<TKey, long> target, IReadOnlyDictionary<TKey, long> source)
        where TKey : notnull
    {
        foreach (KeyValuePair<TKey, long> kv in source)
            target[kv.Key] = target.GetValueOrDefault(kv.Key) + kv.Value;
    }

    private static string TileOf(string path)
    {
        string name = Path.GetFileNameWithoutExtension(path);
        string[] parts = name.Split('_');
        return parts.Length >= 3 ? $"{parts[^2]}_{parts[^1]}" : name;
    }

    private static HashSet<string>? ParseTileFilter(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
            return null;
        return value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);
    }

    private static string? Option(string[] args, params string[] names)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            foreach (string name in names)
            {
                if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase))
                    return args[i + 1];
            }
        }
        return null;
    }

    private static void WriteJson(string output, IReadOnlyList<FileMetrics> perFile, FileMetrics aggregate, int skipped)
    {
        string full = Path.GetFullPath(output);
        string? dir = Path.GetDirectoryName(full);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);
        var payload = new
        {
            shuffleSeed = ShuffleSeed,
            edgeToleranceYd = EdgeTolerance,
            skippedFiles = skipped,
            files = perFile,
            aggregate,
        };
        File.WriteAllText(full, JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"JSON written: {output}");
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: inspect pm4 mprl-0x14 --input <file.pm4|directory> [--tiles <y_x[,y_x...]>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Rank 1 Q11 probe: MPRL._0x14 geometry, marker, mismatch, three controls and six-domain cross-tab.");
    }

    private readonly record struct DenormRecord(
        int Index,
        Pm4MprlEntry Point,
        IReadOnlyList<Vector3> Vertices,
        int NearestEdge,
        double NearestDistance,
        bool Inside);

    private readonly record struct MprrDomain(int RunIndex, int NodeLevel, int RunLength);

    private sealed record CoreResult(
        long RecordedInterior,
        long RecordedEdge,
        long GeometricInterior,
        long GeometricEdge,
        long PointInPolygon,
        long InteriorInside,
        long EdgeOnPolygon,
        long EdgeMatch,
        double EdgeMatchRate,
        long InteriorMarker,
        Dictionary<ushort, long> InteriorUnk16,
        long Mismatch,
        Dictionary<string, long> MismatchBuckets,
        Dictionary<ushort, long> MismatchUnk16,
        DomainCounts Domains);
}

internal sealed class DomainCounts
{
    public long RunIndex { get; set; }
    public long NodeLevel { get; set; }
    public long GroupSize { get; set; }
    public long LinkCount { get; set; }
    public long RunLength { get; set; }
    public long None { get; set; }
    public long Other { get; set; }

    public void Add(DomainCounts o)
    {
        RunIndex += o.RunIndex;
        NodeLevel += o.NodeLevel;
        GroupSize += o.GroupSize;
        LinkCount += o.LinkCount;
        RunLength += o.RunLength;
        None += o.None;
        Other += o.Other;
    }
}

internal sealed class FileMetrics
{
    public string File { get; set; } = "";
    public string Tile { get; set; } = "";
    public string Sha256 { get; set; } = "";
    public long Denominator { get; set; }
    public long InvalidPolygonRefs { get; set; }
    public long DegeneratePolygonRefs { get; set; }
    public long RecordedInterior { get; set; }
    public long RecordedEdge { get; set; }
    public long GeometricInterior { get; set; }
    public long GeometricEdge { get; set; }
    public long PointInPolygonTrue { get; set; }
    public long RecordedInteriorInsidePolygon { get; set; }
    public long RecordedEdgeOnPolygon { get; set; }
    public long EdgeMatchCount { get; set; }
    public double EdgeMatchRate { get; set; }
    public long InteriorMarkerCount { get; set; }
    public Dictionary<ushort, long> InteriorUnk16Distribution { get; set; } = new();
    public long MismatchCount { get; set; }
    public Dictionary<string, long> MismatchDistanceBuckets { get; set; } = new();
    public Dictionary<ushort, long> MismatchUnk16Distribution { get; set; } = new();
    public long ShuffledEdgeMatchCount { get; set; }
    public double ShuffledEdgeMatchRate { get; set; }
    public long ForcedInteriorMatchCount { get; set; }
    public double ForcedInteriorMatchRate { get; set; }
    public DomainCounts UnifiedDomains { get; set; } = new();
    public DomainCounts PermutedDomains { get; set; } = new();
    public long PermutedEdgeMatchCount { get; set; }
    public double PermutedEdgeMatchRate { get; set; }
    public DomainCounts RestrictedDomains { get; set; } = new();

    public void Add(FileMetrics o)
    {
        Denominator += o.Denominator;
        InvalidPolygonRefs += o.InvalidPolygonRefs;
        DegeneratePolygonRefs += o.DegeneratePolygonRefs;
        RecordedInterior += o.RecordedInterior;
        RecordedEdge += o.RecordedEdge;
        GeometricInterior += o.GeometricInterior;
        GeometricEdge += o.GeometricEdge;
        PointInPolygonTrue += o.PointInPolygonTrue;
        RecordedInteriorInsidePolygon += o.RecordedInteriorInsidePolygon;
        RecordedEdgeOnPolygon += o.RecordedEdgeOnPolygon;
        EdgeMatchCount += o.EdgeMatchCount;
        InteriorMarkerCount += o.InteriorMarkerCount;
        MismatchCount += o.MismatchCount;
        ShuffledEdgeMatchCount += o.ShuffledEdgeMatchCount;
        ForcedInteriorMatchCount += o.ForcedInteriorMatchCount;
        PermutedEdgeMatchCount += o.PermutedEdgeMatchCount;
        Merge(InteriorUnk16Distribution, o.InteriorUnk16Distribution);
        Merge(MismatchDistanceBuckets, o.MismatchDistanceBuckets);
        Merge(MismatchUnk16Distribution, o.MismatchUnk16Distribution);
        UnifiedDomains.Add(o.UnifiedDomains);
        PermutedDomains.Add(o.PermutedDomains);
        RestrictedDomains.Add(o.RestrictedDomains);
    }

    public void RecomputeRates()
    {
        EdgeMatchRate = Fraction(EdgeMatchCount, RecordedEdge);
        ShuffledEdgeMatchRate = Fraction(ShuffledEdgeMatchCount, RecordedEdge);
        ForcedInteriorMatchRate = Fraction(ForcedInteriorMatchCount, RecordedInterior);
        PermutedEdgeMatchRate = Fraction(PermutedEdgeMatchCount, RecordedEdge);
    }

    private static double Fraction(long numerator, long denominator)
        => denominator == 0 ? double.NaN : numerator / (double)denominator;

    private static void Merge<TKey>(Dictionary<TKey, long> target, IReadOnlyDictionary<TKey, long> source)
        where TKey : notnull
    {
        foreach (KeyValuePair<TKey, long> kv in source)
            target[kv.Key] = target.GetValueOrDefault(kv.Key) + kv.Value;
    }
}
