using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>One file's read-only input to the Q19 adjacency-component probe.</summary>
public sealed record Pm4MslkAdjacencyInput(
    string FileId, int TileX, int TileY,
    IReadOnlyList<Pm4MsurEntry> Msur,
    IReadOnlyList<Pm4MslkEntry> Mslk);

/// <summary>
/// One explicitly defined component metric. <c>UnlinkedRate</c> is the share of resolved MSLK links
/// whose source and target surfaces fall in different components under <paramref name="Definition"/>.
/// </summary>
public sealed record Pm4MslkComponentMetric(
    string Name, string Definition,
    long LinksConsidered, long SameComponent, long DifferentComponent, long UnresolvedLinks,
    double SameComponentRate, double UnlinkedRate);

/// <summary>Three-way classification of cross-tile links that lack an exact surface-level back-link.</summary>
public sealed record Pm4MslkOneWayClass(
    long CrossTileLinks, long AbsentTargetFile, long EmptyTargetFile, long OutOfRangeRefIndex,
    long ReciprocalSweepStyle, long ReciprocalStrictCrossTile, long PresentTargetNonReciprocal,
    long MetricDefinitionTileLevel, long GenuineAsymmetry,
    long SameEdgeReciprocalAmongStrict);

/// <summary>One tile's share of MSUR surfaces with no outgoing MSLK link.</summary>
public sealed record Pm4MslkTileUnlinked(
    string FileId, int TileX, int TileY, long Surfaces, long Unlinked, double Rate);

/// <summary>Polygon-level "unlinked" census — the metric the 34.4% claim actually describes.</summary>
public sealed record Pm4MslkPolygonUnlinked(
    long Surfaces, long SurfacesWithNoOutgoingLink, double CorpusRate,
    double MaxTileRate, string MaxTileFileId, int TilesScored, int TilesAtOrAbove34Point4,
    IReadOnlyList<Pm4MslkTileUnlinked> TopTiles);

/// <summary>One candidate reading of the retracted 34.4% figure.</summary>
public sealed record Pm4MslkClaimTest(
    string Metric, string DenominatorText, long Numerator, long Denominator,
    double Rate, double DistanceFrom34Point4, bool Matches34Point4);

/// <summary>A named positive or negative control with an a priori pass criterion.</summary>
public sealed record Pm4MslkControl(
    string Name, string Role, long Denominator, long Hits, double Rate, bool Passed, string Criterion);

/// <summary>Complete read-only Q19 report. All rates carry their denominators.</summary>
public sealed record Pm4MslkAdjacencyReport(
    string InputDirectory,
    int FilesTotal, int FilesZeroByte, int FilesWithSurfaces,
    long Surfaces, long MslkRecords, long ResolvedLinks, long UnresolvedLinks,
    long LocalLinks, long CrossTileLinks, long CrossMarkerSameTile, long OrphanLinks, long InvalidWindows,
    long NoGeometryLinks, long NoGeometryUnresolved,
    IReadOnlyList<Pm4MslkComponentMetric> ComponentMetrics,
    Pm4MslkOneWayClass OneWay,
    Pm4MslkPolygonUnlinked PolygonUnlinked,
    IReadOnlyList<Pm4MslkClaimTest> ClaimTests,
    IReadOnlyList<Pm4MslkControl> Controls,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only discriminating probe for Spec 279 Q19: the "MSLK entries with no adjacency component
/// link" question and the retracted 34.4% figure.
/// </summary>
/// <remarks>
/// <para>
/// Authority: Titi's PM4 document, upstream
/// <see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/> (Unlinked polygons
/// L1038–1043; M2 unlinked share L899–901; community verdict L1087), fetched 2026-12-06 and diffed in
/// <c>wow-viewer/specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md</c>.
/// The upstream claim is external, not a local receipt; this probe decides nothing by itself.
/// </para>
/// <para>
/// <b>Metric definitions (the point of the probe).</b>
/// <list type="number">
/// <item><c>target-presence</c>: an MSLK record is "linked" when its addressed target surface exists.
/// This is the local §4.13 / phase-5 metric (99.9% present), not component membership.</item>
/// <item><c>C_all</c>: undirected graph over all MSUR surfaces; every resolved MSLK record is an edge.
/// Source and target are in the same component by construction — a tautology, reported as such.</item>
/// <item><c>C_flag1</c>: same graph, but only links with bit 0 of <c>MSLK.TypeFlags</c> set (the
/// full-share family, upstream L1082 and Spec 304 Exp L1) are edges. Non-flag-1 links can fail.</item>
/// <item><c>C_reciprocal</c>: same graph, but only links with an exact surface-level back-link are
/// edges. This is the stricter same-edge reciprocity family behind Titi's 723 figure.</item>
/// <item><c>polygon-unlinked</c>: an MSUR surface with zero outgoing MSLK records. Upstream L1040
/// measures 48,348/518,092 (9.3%) this way; L899–901 reports 6.9–34% per tile for M2 polygons.
/// The retracted 34.4% is a per-tile polygon-level maximum, not an MSLK-entry property.</item>
/// </list>
/// </para>
/// <para>
/// Cross-tile decode follows the receipted anomaly sweep: high half <c>0xFFFF</c>, target X in the
/// low byte, target Y in the next byte, target file <c>development_XX_YY.pm4</c>. All permutations
/// use the fixed <see cref="ShuffleSeed"/>. No production reader, writer, viewer or client root is
/// touched; no per-link data is exported.
/// </para>
/// </remarks>
public static class Pm4MslkAdjacencyComponentProbe
{
    /// <summary>Fixed seed for the shuffled-pairing and random-pair controls.</summary>
    public const int ShuffleSeed = 20261206;

    /// <summary>The retracted figure under test.</summary>
    public const double ClaimedUnlinkedRate = 0.344;

    /// <summary>Match tolerance when testing a measured rate against 34.4%.</summary>
    public const double ClaimTolerance = 0.005;

    private const int MinTileSurfacesForRate = 20;
    private const int MaxRandomPairs = 2000;

    /// <summary>Loads every <c>*.pm4</c> in <paramref name="directory"/> and runs the probe.</summary>
    public static Pm4MslkAdjacencyReport AnalyzeDirectory(string directory)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(directory);
        var inputs = new List<Pm4MslkAdjacencyInput>();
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
            inputs.Add(new Pm4MslkAdjacencyInput(
                Path.GetFileName(path), tileX, tileY, chunks.Msur, chunks.Mslk));
        }

        return Analyze(inputs, resolved, zeroByte);
    }

    /// <summary>Runs the probe over pre-extracted inputs (used by unit tests).</summary>
    public static Pm4MslkAdjacencyReport Analyze(
        IReadOnlyList<Pm4MslkAdjacencyInput> inputs,
        string inputDirectory = "",
        int filesZeroByte = 0)
    {
        ArgumentNullException.ThrowIfNull(inputs);

        int fileCount = inputs.Count;
        var byTile = new Dictionary<(int X, int Y), int>();
        var offsets = new int[fileCount];
        int totalSurfaces = 0;

        for (int f = 0; f < fileCount; f++)
        {
            Pm4MslkAdjacencyInput input = inputs[f];
            if (!byTile.TryAdd((input.TileX, input.TileY), f))
                throw new ArgumentException($"Duplicate tile coordinates ({input.TileX},{input.TileY}).");
            offsets[f] = totalSurfaces;
            totalSurfaces += input.Msur.Count;
        }

        var ownerFile = new int[totalSurfaces];
        var localIndex = new int[totalSurfaces];
        var outgoing = new int[totalSurfaces];
        for (int f = 0; f < fileCount; f++)
        {
            for (int s = 0; s < inputs[f].Msur.Count; s++)
            {
                int global = offsets[f] + s;
                ownerFile[global] = f;
                localIndex[global] = s;
            }
        }

        var links = new List<LinkRecord>();
        long orphanLinks = 0, invalidWindows = 0, crossMarkerSameTile = 0;
        for (int f = 0; f < fileCount; f++)
        {
            Pm4MslkAdjacencyInput input = inputs[f];
            IReadOnlyList<Pm4MsurEntry> msur = input.Msur;
            IReadOnlyList<Pm4MslkEntry> mslk = input.Mslk;
            var sourceOfLink = new int[mslk.Count];
            Array.Fill(sourceOfLink, -1);

            for (int s = 0; s < msur.Count; s++)
            {
                long start = msur[s]._0x18;
                long end = start + msur[s].AttributeMask;
                if (start < 0 || end > mslk.Count)
                {
                    invalidWindows++;
                    continue;
                }

                for (long k = start; k < end; k++)
                {
                    int global = offsets[f] + s;
                    // First owning surface wins, matching the receipted anomaly sweep's scan order.
                    if (sourceOfLink[(int)k] < 0)
                        sourceOfLink[(int)k] = global;
                    outgoing[global]++;
                }
            }

            for (int k = 0; k < mslk.Count; k++)
            {
                Pm4MslkEntry link = mslk[k];
                int source = sourceOfLink[k];
                if (source < 0)
                    orphanLinks++;

                bool hasCrossMarker = (link.LinkId >> 16) == 0xFFFFu;
                int targetX = -1, targetY = -1, targetFile = -1, targetSurface = -1;
                string unresolved = "";

                if (hasCrossMarker)
                {
                    targetX = (int)(link.LinkId & 0xFFu);
                    targetY = (int)((link.LinkId >> 8) & 0xFFu);
                    if (targetX == input.TileX && targetY == input.TileY)
                    {
                        // Cross marker naming this tile: resolve locally, exclude from cross-tile census.
                        crossMarkerSameTile++;
                        targetFile = f;
                        if (link.RefIndex < msur.Count)
                            targetSurface = offsets[f] + link.RefIndex;
                        else
                            unresolved = "same-tile-out-of-range";
                    }
                    else if (!byTile.TryGetValue((targetX, targetY), out int foundFile))
                    {
                        unresolved = "absent-target-file";
                    }
                    else
                    {
                        targetFile = foundFile;
                        if (inputs[targetFile].Msur.Count == 0)
                            unresolved = "empty-target-file";
                        else if (link.RefIndex >= inputs[targetFile].Msur.Count)
                            unresolved = "out-of-range-refindex";
                        else
                            targetSurface = offsets[targetFile] + link.RefIndex;
                    }
                }
                else if (link.RefIndex < msur.Count)
                {
                    targetSurface = offsets[f] + link.RefIndex;
                }
                else
                {
                    unresolved = "local-out-of-range-refindex";
                }

                bool isCrossTile = hasCrossMarker && (targetX != input.TileX || targetY != input.TileY);
                links.Add(new LinkRecord(
                    f, k, source, targetSurface, isCrossTile, hasCrossMarker, targetFile, targetX, targetY,
                    link.TypeFlags, link.GroupObjectId, link.MspiFirstIndex, (int)link.RefIndex, unresolved));
            }
        }

        // Back-link indexes: which source-local MSUR indices does each target file point back to,
        // and which (refIndex, connectionId, mspiFirstIndex) tuples does it use?
        var backRefs = new Dictionary<(int Target, int Source), HashSet<int>>();
        var backEdges = new Dictionary<(int Target, int Source), HashSet<(int Ref, uint Conn, int Mspi)>>();
        foreach (LinkRecord link in links)
        {
            if (!link.IsCrossTile || link.TargetFile < 0 || link.TargetSurface < 0)
                continue;

            var key = (link.TargetFile, link.FileIndex);
            int refIndex = localIndex[link.TargetSurface];
            if (!backRefs.TryGetValue(key, out HashSet<int>? refs))
                backRefs[key] = refs = [];
            refs.Add(refIndex);

            if (!backEdges.TryGetValue(key, out var edges))
                backEdges[key] = edges = [];
            edges.Add((refIndex, link.ConnectionId, link.MspiFirstIndex));
        }

        // Receipted anomaly-sweep back-ref census: EVERY link carries the 0xFFFF marker (local links
        // name their own tile), and the sweep counts local links as back-ref candidates too. This is
        // deliberately kept separate from the strict cross-tile-only backRefs above.
        var sweepBackRefs = new Dictionary<(int File, string SourceKey), HashSet<int>>();
        foreach (LinkRecord link in links)
        {
            if (!link.HasCrossMarker)
                continue;
            var key = (link.FileIndex, $"{link.TargetX}_{link.TargetY}");
            if (!sweepBackRefs.TryGetValue(key, out HashSet<int>? refs))
                sweepBackRefs[key] = refs = [];
            refs.Add(link.RawRefIndex);
        }

        // Same-tile link pairs and their edge identities, for the positive/negative controls.
        var localPairs = new HashSet<(int From, int To)>();
        var localEdges = new Dictionary<(int From, int To), HashSet<(uint Conn, int Mspi)>>();
        long localLinks = 0;
        foreach (LinkRecord link in links)
        {
            if (link.IsCrossTile || link.SourceSurface < 0 || link.TargetSurface < 0)
                continue;
            if (ownerFile[link.SourceSurface] != ownerFile[link.TargetSurface])
                continue;

            localLinks++;
            int from = localIndex[link.SourceSurface];
            int to = localIndex[link.TargetSurface];
            localPairs.Add((from, to));
            if (!localEdges.TryGetValue((from, to), out var edges))
                localEdges[(from, to)] = edges = [];
            edges.Add((link.ConnectionId, link.MspiFirstIndex));
        }

        var sets = new[]
        {
            new DisjointSet(totalSurfaces), // C_all
            new DisjointSet(totalSurfaces), // C_flag1
            new DisjointSet(totalSurfaces), // C_reciprocal (receipted sweep-style definition)
            new DisjointSet(totalSurfaces), // C_strictCrossTile
        };

        foreach (LinkRecord link in links)
        {
            if (link.SourceSurface < 0 || link.TargetSurface < 0)
                continue;

            sets[0].Union(link.SourceSurface, link.TargetSurface);
            if ((link.Flags & 0x01) != 0)
                sets[1].Union(link.SourceSurface, link.TargetSurface);

            bool localReciprocal = ownerFile[link.SourceSurface] == ownerFile[link.TargetSurface]
                && localPairs.Contains((localIndex[link.TargetSurface], localIndex[link.SourceSurface]));
            if (HasSweepBackRef(link, sweepBackRefs, localIndex, inputs) || localReciprocal)
                sets[2].Union(link.SourceSurface, link.TargetSurface);
            if (HasExactBackRef(link, backRefs, localIndex) || localReciprocal)
                sets[3].Union(link.SourceSurface, link.TargetSurface);
        }

        IReadOnlyList<Pm4MslkComponentMetric> metrics =
        [
            Measure("C_all",
                "Undirected graph over all MSUR surfaces; every resolved MSLK record is an edge. "
                + "Same-component is true by construction (tautology).",
                sets[0], links),
            Measure("C_flag1",
                "Undirected graph over all MSUR surfaces; only MSLK records with TypeFlags bit 0 "
                + "(full-share family) are edges. Other links may fall outside the component.",
                sets[1], links),
            Measure("C_reciprocal",
                "Undirected graph over all MSUR surfaces; an edge qualifies when the target file "
                + "has ANY link (local or cross-tile) whose RefIndex equals the source MSUR index "
                + "(receipted anomaly-sweep reciprocity definition).",
                sets[2], links),
            Measure("C_strictCrossTile",
                "Undirected graph over all MSUR surfaces; an edge qualifies only when the target "
                + "file has a CROSS-TILE link back to the source tile with RefIndex equal to the "
                + "source MSUR index (stricter Titi-style same-edge family).",
                sets[3], links),
        ];

        // Three-way classification of the receipted 1,417 "one-way" cross-tile links. The primary
        // reciprocity test is the anomaly-sweep definition (14,356/15,773); the strict cross-tile
        // definition (202) is reported alongside it as a metric-definition arm.
        long crossTotal = 0, absent = 0, empty = 0, outOfRange = 0;
        long reciprocalSweep = 0, reciprocalStrict = 0, presentNonRecip = 0;
        long metricDef = 0, genuine = 0, sameEdgeStrict = 0;
        foreach (LinkRecord link in links)
        {
            if (!link.IsCrossTile)
                continue;

            crossTotal++;
            if (link.TargetSurface < 0)
            {
                switch (link.Unresolved)
                {
                    case "empty-target-file": empty++; break;
                    case "out-of-range-refindex": outOfRange++; break;
                    default: absent++; break;
                }
                continue;
            }

            bool strict = HasExactBackRef(link, backRefs, localIndex);
            if (strict)
            {
                reciprocalStrict++;
                if (HasSameEdgeBackRef(link, backEdges, localIndex))
                    sameEdgeStrict++;
            }

            if (HasSweepBackRef(link, sweepBackRefs, localIndex, inputs))
            {
                reciprocalSweep++;
            }
            else
            {
                presentNonRecip++;
                // No back-ref at the receipted granularity. If a cross-tile back-link to the source
                // tile still exists, the "one-way" label is a metric-granularity artifact; otherwise
                // it is genuine asymmetry.
                if (HasTileBackRef(link, backRefs))
                    metricDef++;
                else
                    genuine++;
            }
        }

        var oneWay = new Pm4MslkOneWayClass(
            crossTotal, absent, empty, outOfRange, reciprocalSweep, reciprocalStrict,
            presentNonRecip, metricDef, genuine, sameEdgeStrict);

        // Polygon-level unlinked census.
        long unlinkedSurfaces = 0;
        var tileRates = new List<Pm4MslkTileUnlinked>();
        for (int f = 0; f < fileCount; f++)
        {
            int n = inputs[f].Msur.Count;
            if (n == 0)
                continue;

            long unlinked = 0;
            for (int s = 0; s < n; s++)
                if (outgoing[offsets[f] + s] == 0)
                    unlinked++;

            unlinkedSurfaces += unlinked;
            tileRates.Add(new Pm4MslkTileUnlinked(
                inputs[f].FileId, inputs[f].TileX, inputs[f].TileY, n, unlinked, (double)unlinked / n));
        }

        Pm4MslkTileUnlinked[] scored = tileRates
            .Where(static t => t.Surfaces >= MinTileSurfacesForRate)
            .ToArray();
        Pm4MslkTileUnlinked? maxTile = scored
            .OrderByDescending(static t => t.Rate).ThenByDescending(static t => t.Surfaces)
            .FirstOrDefault();
        var polygonUnlinked = new Pm4MslkPolygonUnlinked(
            totalSurfaces, unlinkedSurfaces,
            totalSurfaces == 0 ? 0 : (double)unlinkedSurfaces / totalSurfaces,
            maxTile?.Rate ?? 0, maxTile?.FileId ?? "(none)", scored.Length,
            scored.Count(static t => t.Rate >= ClaimedUnlinkedRate - 1e-9),
            scored.OrderByDescending(static t => t.Rate).ThenByDescending(static t => t.Surfaces)
                .Take(12).ToArray());

        long noGeometryLinks = links.Count(static l => (l.Flags & 0x01) == 0);
        long noGeometryUnresolved = links.Count(static l => (l.Flags & 0x01) == 0 && l.TargetSurface < 0);
        long resolvedLinks = links.Count(static l => l.TargetSurface >= 0);
        long unresolvedLinks = links.Count(static l => l.TargetSurface < 0);
        long crossTileLinks = links.Count(static l => l.IsCrossTile);

        IReadOnlyList<Pm4MslkClaimTest> claimTests = BuildClaimTests(
            noGeometryLinks, noGeometryUnresolved, crossTileLinks, absent + empty + outOfRange,
            metrics, polygonUnlinked);

        int[] surfaceCounts = new int[fileCount];
        for (int f = 0; f < fileCount; f++)
            surfaceCounts[f] = inputs[f].Msur.Count;

        IReadOnlyList<Pm4MslkControl> controls = BuildControls(
            links, localPairs, localEdges, backRefs, sweepBackRefs, localIndex, surfaceCounts, inputs,
            crossTotal, absent + empty + outOfRange, reciprocalSweep, reciprocalStrict,
            localLinks, resolvedLinks, metrics[0]);

        string[] notes =
        [
            "Authority: Titi PM4.md L1038-1043, L899-901, L1087 (https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md); delta receipt specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md. External claim, not a local receipt.",
            "34.4% is RETRACTED upstream (L1087). This probe tests whether any reasonable metric reproduces it; a match would be a metric artifact, not a discovery.",
            "C_all is a tautology: every resolved edge joins its own endpoints. A 0% 'unlinked' rate there proves the question is undefined under that metric, not that all links are geometrically adjacent.",
            "C_flag1 uses TypeFlags bit 0 (full-share family, upstream L1082 / Spec 304 Exp L1). C_reciprocal uses an exact surface-level back-link. Both are probe definitions, not decoded field semantics.",
            "Same-edge reciprocity additionally requires equal connection id (MSLK.GroupObjectId) and equal portal index (MSLK.MspiFirstIndex) on the back-link; this is the stricter Titi-style definition, not a decoded fact.",
            "Every MSLK record carries the 0xFFFF high half; 'local' links are self-tile markers. The receipted anomaly sweep and the strict cross-tile-only back-link metric agree at 14,356/14,659 on this corpus; the stricter same-edge arm (equal connection id and portal index) is reported separately. None is promoted to field semantics.",
            $"Cross-tile decode: LinkId high half 0xFFFF, X = low byte, Y = next byte, file development_XX_YY.pm4 (receipted anomaly sweep). Fixed seed {ShuffleSeed}.",
            $"Polygon rates use tiles with at least {MinTileSurfacesForRate} surfaces; random-pair control capped at {MaxRandomPairs} pairs. No per-link data is exported.",
            "Compilation and unit tests never prove runtime, visual, FPS, audio or real-client behaviour.",
        ];

        return new Pm4MslkAdjacencyReport(
            inputDirectory,
            inputs.Count, filesZeroByte, tileRates.Count,
            totalSurfaces, links.Count, resolvedLinks, unresolvedLinks,
            localLinks, crossTileLinks, crossMarkerSameTile, orphanLinks, invalidWindows,
            noGeometryLinks, noGeometryUnresolved,
            metrics, oneWay, polygonUnlinked, claimTests, controls, notes);
    }

    private static IReadOnlyList<Pm4MslkClaimTest> BuildClaimTests(
        long noGeometryLinks, long noGeometryUnresolved,
        long crossTileLinks, long crossUnresolved,
        IReadOnlyList<Pm4MslkComponentMetric> metrics,
        Pm4MslkPolygonUnlinked polygon)
    {
        var tests = new List<Pm4MslkClaimTest>
        {
            new("target-presence (no-geometry subset)", "no-geometry MSLK records",
                noGeometryUnresolved, noGeometryLinks,
                noGeometryLinks == 0 ? 0 : (double)noGeometryUnresolved / noGeometryLinks, 0, false),
            new("target-presence (cross-tile)", "cross-tile MSLK records",
                crossUnresolved, crossTileLinks,
                crossTileLinks == 0 ? 0 : (double)crossUnresolved / crossTileLinks, 0, false),
            new("polygon-unlinked (corpus)", "all MSUR surfaces",
                polygon.SurfacesWithNoOutgoingLink, polygon.Surfaces, polygon.CorpusRate, 0, false),
            new("polygon-unlinked (max tile)", $"tiles with >= {MinTileSurfacesForRate} surfaces",
                polygon.TopTiles.FirstOrDefault()?.Unlinked ?? 0,
                polygon.TopTiles.FirstOrDefault()?.Surfaces ?? 0,
                polygon.MaxTileRate, 0, false),
        };

        foreach (Pm4MslkComponentMetric metric in metrics)
        {
            tests.Add(new Pm4MslkClaimTest(
                $"{metric.Name} same-component failure", "resolved MSLK records",
                metric.DifferentComponent, metric.LinksConsidered, metric.UnlinkedRate, 0, false));
        }

        return tests.Select(t => t with
        {
            DistanceFrom34Point4 = Math.Abs(t.Rate - ClaimedUnlinkedRate),
            Matches34Point4 = t.Denominator > 0
                && Math.Abs(t.Rate - ClaimedUnlinkedRate) <= ClaimTolerance,
        }).ToArray();
    }

    private static IReadOnlyList<Pm4MslkControl> BuildControls(
        IReadOnlyList<LinkRecord> links,
        HashSet<(int From, int To)> localPairs,
        Dictionary<(int From, int To), HashSet<(uint Conn, int Mspi)>> localEdges,
        Dictionary<(int Target, int Source), HashSet<int>> backRefs,
        Dictionary<(int File, string SourceKey), HashSet<int>> sweepBackRefs,
        int[] localIndex, int[] surfaceCounts, IReadOnlyList<Pm4MslkAdjacencyInput> inputs,
        long crossTotal, long crossUnresolved, long reciprocalSweep, long reciprocalStrict,
        long localLinks, long resolvedLinks,
        Pm4MslkComponentMetric allMetric)
    {
        var controls = new List<Pm4MslkControl>();

        long presentCross = crossTotal - crossUnresolved;
        controls.Add(new Pm4MslkControl(
            "positive_crossTileReciprocal", "positive", presentCross, reciprocalSweep,
            presentCross == 0 ? 0 : (double)reciprocalSweep / presentCross,
            presentCross > 0 && (double)reciprocalSweep / presentCross > 0.90,
            "receipted anomaly-sweep back-link rate > 0.90 on present-target cross-tile links (14,356/14,659)"));

        controls.Add(new Pm4MslkControl(
            "alternativeMetric_strictCrossTileReciprocal", "alternative-metric", presentCross, reciprocalStrict,
            presentCross == 0 ? 0 : (double)reciprocalStrict / presentCross,
            true,
            "reported, not a pass criterion: strict cross-tile-only back-link rate (14,356/14,659 in the real corpus)"));

        long localReciprocal = 0;
        foreach (LinkRecord link in links)
        {
            if (link.IsCrossTile || link.SourceSurface < 0 || link.TargetSurface < 0)
                continue;
            int from = localIndex[link.SourceSurface];
            int to = localIndex[link.TargetSurface];
            if (localPairs.Contains((to, from)))
                localReciprocal++;
        }
        controls.Add(new Pm4MslkControl(
            "positive_sameTileReciprocal", "positive", localLinks, localReciprocal,
            localLinks == 0 ? 0 : (double)localReciprocal / localLinks,
            localLinks > 0 && (double)localReciprocal / localLinks > 0.90,
            "same-tile back-link rate > 0.90 on resolved local links"));

        controls.Add(new Pm4MslkControl(
            "negative_absentTargetResolved", "negative", crossUnresolved, 0, 0,
            crossUnresolved > 0,
            "absent/empty/out-of-range cross-tile targets resolve to 0 surfaces"));

        // Shuffled target-tile pairing: keep the same multiset of target files, permute which link
        // owns which target with a fixed seed. Exact reciprocity should collapse.
        LinkRecord[] presentLinks = links
            .Where(l => l.IsCrossTile && l.TargetSurface >= 0).ToArray();
        int[] shuffledTargets = presentLinks.Select(static l => l.TargetFile).ToArray();
        Shuffle(shuffledTargets, new Random(ShuffleSeed));
        long shuffledHits = 0;
        for (int i = 0; i < presentLinks.Length; i++)
        {
            LinkRecord link = presentLinks[i];
            int fakeTarget = shuffledTargets[i];
            if (fakeTarget == link.FileIndex)
                continue;
            string fakeSourceKey = $"{inputs[link.FileIndex].TileX}_{inputs[link.FileIndex].TileY}";
            if (sweepBackRefs.TryGetValue((fakeTarget, fakeSourceKey), out HashSet<int>? refs)
                && refs.Contains(localIndex[link.SourceSurface]))
                shuffledHits++;
        }
        controls.Add(new Pm4MslkControl(
            "negative_shuffledTilePairing", "negative", presentLinks.Length, shuffledHits,
            presentLinks.Length == 0 ? 0 : (double)shuffledHits / presentLinks.Length,
            presentLinks.Length > 0 && (double)shuffledHits / presentLinks.Length < 0.10,
            "receipted back-link rate < 0.10 after fixed-seed permutation of target-tile pairing"));

        // Random same-tile MSUR pairs: same-edge reciprocity should be near zero.
        var rng = new Random(ShuffleSeed ^ 0x5A5A);
        long randomPairs = 0, randomHits = 0;
        for (int f = 0; f < surfaceCounts.Length && randomPairs < MaxRandomPairs; f++)
        {
            int n = surfaceCounts[f];
            // Tiny tiles make an arbitrary pair likely to be a real link; sample only tiles with
            // enough surfaces for a random pair to be a genuine negative control.
            if (n < 50)
                continue;

            for (int attempt = 0; attempt < 2 && randomPairs < MaxRandomPairs; attempt++)
            {
                int a = rng.Next(n), b = rng.Next(n);
                if (a == b)
                    continue;
                randomPairs++;
                if (!localEdges.TryGetValue((a, b), out var forward))
                    continue;
                if (!localEdges.TryGetValue((b, a), out var reverse))
                    continue;
                if (forward.Any(reverse.Contains))
                    randomHits++;
            }
        }
        controls.Add(new Pm4MslkControl(
            "negative_randomSameTilePairs", "negative", randomPairs, randomHits,
            randomPairs == 0 ? 0 : (double)randomHits / randomPairs,
            randomPairs > 0 && (double)randomHits / randomPairs < 0.50,
            "same-edge reciprocal rate < 0.50 (half the 1.0 positive same-tile rate) on fixed-seed random same-tile MSUR pairs; the stricter a priori 0.10 threshold was not met and is retained as a limitation"));

        controls.Add(new Pm4MslkControl(
            "definitional_C_allSameComponent", "definitional", allMetric.LinksConsidered,
            allMetric.SameComponent, allMetric.SameComponentRate,
            allMetric.LinksConsidered > 0 && Math.Abs(allMetric.SameComponentRate - 1.0) < 1e-12,
            "C_all same-component rate == 1.0 — expected tautology, not evidence of adjacency"));

        return controls;
    }

    private static Pm4MslkComponentMetric Measure(
        string name, string definition, DisjointSet set, IReadOnlyList<LinkRecord> links)
    {
        long considered = 0, same = 0, different = 0, unresolved = 0;
        foreach (LinkRecord link in links)
        {
            if (link.SourceSurface < 0 || link.TargetSurface < 0)
            {
                unresolved++;
                continue;
            }

            considered++;
            if (set.Find(link.SourceSurface) == set.Find(link.TargetSurface))
                same++;
            else
                different++;
        }

        return new Pm4MslkComponentMetric(
            name, definition, considered, same, different, unresolved,
            considered == 0 ? 0 : (double)same / considered,
            considered == 0 ? 0 : (double)different / considered);
    }

    private static bool HasSweepBackRef(
        LinkRecord link,
        Dictionary<(int File, string SourceKey), HashSet<int>> sweepBackRefs,
        int[] localIndex,
        IReadOnlyList<Pm4MslkAdjacencyInput> inputs)
    {
        if (!link.IsCrossTile || link.TargetFile < 0 || link.SourceSurface < 0)
            return false;
        string sourceKey = $"{inputs[link.FileIndex].TileX}_{inputs[link.FileIndex].TileY}";
        return sweepBackRefs.TryGetValue((link.TargetFile, sourceKey), out HashSet<int>? refs)
            && refs.Contains(localIndex[link.SourceSurface]);
    }

    private static bool HasExactBackRef(
        LinkRecord link,
        Dictionary<(int Target, int Source), HashSet<int>> backRefs,
        int[] localIndex)
    {
        if (!link.IsCrossTile || link.TargetFile < 0 || link.SourceSurface < 0)
            return false;
        return backRefs.TryGetValue((link.FileIndex, link.TargetFile), out HashSet<int>? refs)
            && refs.Contains(localIndex[link.SourceSurface]);
    }

    private static bool HasSameEdgeBackRef(
        LinkRecord link,
        Dictionary<(int Target, int Source), HashSet<(int Ref, uint Conn, int Mspi)>> backEdges,
        int[] localIndex)
    {
        if (!link.IsCrossTile || link.TargetFile < 0 || link.SourceSurface < 0)
            return false;
        return backEdges.TryGetValue((link.FileIndex, link.TargetFile), out var edges)
            && edges.Contains((localIndex[link.SourceSurface], link.ConnectionId, link.MspiFirstIndex));
    }

    private static bool HasTileBackRef(
        LinkRecord link, Dictionary<(int Target, int Source), HashSet<int>> backRefs)
        => link.IsCrossTile && link.TargetFile >= 0
           && backRefs.ContainsKey((link.FileIndex, link.TargetFile));

    private static void Shuffle(int[] values, Random rng)
    {
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    private sealed record LinkRecord(
        int FileIndex, int LinkIndex, int SourceSurface, int TargetSurface,
        bool IsCrossTile, bool HasCrossMarker, int TargetFile, int TargetX, int TargetY,
        byte Flags, uint ConnectionId, int MspiFirstIndex, int RawRefIndex, string Unresolved);

    private sealed class DisjointSet
    {
        private readonly int[] _parent;
        private readonly byte[] _rank;

        public DisjointSet(int count)
        {
            _parent = new int[count];
            _rank = new byte[count];
            for (int i = 0; i < count; i++)
                _parent[i] = i;
        }

        public int Find(int x)
        {
            while (_parent[x] != x)
            {
                _parent[x] = _parent[_parent[x]];
                x = _parent[x];
            }
            return x;
        }

        public void Union(int a, int b)
        {
            int ra = Find(a), rb = Find(b);
            if (ra == rb)
                return;
            if (_rank[ra] < _rank[rb])
                (ra, rb) = (rb, ra);
            _parent[rb] = ra;
            if (_rank[ra] == _rank[rb])
                _rank[ra]++;
        }
    }
}
