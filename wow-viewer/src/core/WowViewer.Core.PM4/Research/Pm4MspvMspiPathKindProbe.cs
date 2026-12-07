using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>One file's read-only input to the Q09 MSPV/MSPI path-kind probe.</summary>
/// <remarks>
/// <see cref="Mspv"/>/<see cref="Mspi"/> are the portal geometry: an <c>MSLK</c> record with a
/// non-empty window owns <c>MSPI[MspiFirstIndex .. + MspiIndexCount)</c>, and each index addresses an
/// <c>MSPV</c> vertex. <see cref="Mscn"/> is needed only for the portal-centre reconstruction metric.
/// </remarks>
public sealed record Pm4MspvMspiInput(
    string FileId, int TileX, int TileY,
    IReadOnlyList<Pm4MsurEntry> Msur,
    IReadOnlyList<Pm4MslkEntry> Mslk,
    IReadOnlyList<Vector3> Mspv,
    IReadOnlyList<uint> Mspi,
    IReadOnlyList<Vector3> Msvt,
    IReadOnlyList<uint> Msvi,
    IReadOnlyList<Vector3> Mscn);

/// <summary>Census of the optional companion-ADT fixture. No ADT bytes are read.</summary>
public sealed record Pm4MspvMspiAdtCensus(bool Present, int FilesTotal, int FilesZeroByte);

/// <summary>
/// One MSPI-window-length kind's four metrics. Every rate carries its denominator; a kind below the
/// minimum denominator is marked <see cref="Inconclusive"/> rather than reported as a result.
/// </summary>
public sealed record Pm4MspvMspiKindGroup(
    string Label,
    int IndexCount,
    string Kind,
    long Links,
    long ValidGeometry,
    long Vertical,
    double VerticalRate,
    double MeanAbsNormalZ,
    long ContactDenominator,
    long Contact,
    double ContactRate,
    long SourceEdgeAny,
    double SourceEdgeAnyRate,
    long TargetEdgeAny,
    double TargetEdgeAnyRate,
    long BridgedAny,
    double BridgedAnyRate,
    long Planar,
    double PlanarRate,
    long PortalCentreDenominator,
    long PortalCentreHits,
    double PortalCentreRate,
    bool Inconclusive,
    string Note);

/// <summary>
/// The phase-0 portal-centre reconstruction, reproduced exactly: group <c>MSLK</c> records by
/// <c>GroupObjectId</c>, deduplicate the <c>MSPV</c> vertices across every link sharing that id, and
/// compare the resulting centre with <c>MSCN[len(MSUR) + id]</c>. <see cref="ConnectionIds"/> is the
/// receipted denominator (824,318) and <see cref="PerLinkSamples"/> is the per-link view used by the
/// per-kind groups.
/// </summary>
public sealed record Pm4MspvMspiPortalCentre(
    long ConnectionIds,
    long Matches,
    double Rate,
    double Complement,
    long PerLinkSamples,
    long PerLinkMatches,
    double PerLinkRate);

/// <summary>
/// A named positive, negative or fixture control with an a priori pass criterion.
/// <see cref="Delta"/> carries the separation from the positive arm where one is defined.
/// </summary>
public sealed record Pm4MspvMspiControl(
    string Name, string Role, long Denominator, long Hits, double Rate, bool Passed, string Criterion,
    double Delta = 0);

/// <summary>Complete read-only Q09 report. All rates carry their denominators.</summary>
public sealed record Pm4MspvMspiReport(
    string InputDirectory,
    string AdtDirectory,
    bool AdtDirectoryPresent,
    int AdtFilesTotal,
    int AdtFilesZeroByte,
    int FilesTotal,
    int FilesZeroByte,
    int FilesWithPortalGeometry,
    long MslkRecords,
    long PathBearingRecords,
    long ValidPortalWindows,
    long InvalidPortalWindows,
    long ResolvedTargets,
    long UnresolvedTargets,
    long InvalidSourceOrdinal,
    double ToleranceYards,
    double PlaneToleranceYards,
    double PortalCentreToleranceYards,
    int MinGroupDenominator,
    Pm4MspvMspiPortalCentre PortalCentre,
    IReadOnlyList<Pm4MspvMspiKindGroup> KindGroups,
    IReadOnlyList<Pm4MspvMspiControl> Controls,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only discriminating probe for Spec 279 Q09: the <c>MSPV</c>/<c>MSPI</c> path kinds.
/// </summary>
/// <remarks>
/// <para>
/// <b>Field layout (verified against <see cref="Pm4ResearchReader"/>, 2026-12-07).</b>
/// <c>MSPV</c> is a <c>C3Vector</c> vertex stream (12-byte stride); <c>MSPI</c> is a <c>uint32</c>
/// index list into <c>MSPV</c>; <c>MSLK</c> is a 20-byte record whose <c>0x08</c> i24
/// <see cref="Pm4MslkEntry.MspiFirstIndex"/> and <c>0x0B</c> u8
/// <see cref="Pm4MslkEntry.MspiIndexCount"/> select the window. A record with a non-empty window owns
/// the portal geometry; <c>MspiFirstIndex == -1</c> with count 0 is an open passage.
/// </para>
/// <para>
/// <b>Kind.</b> The kind is the MSPI window length, matching the register's populations: 4-index
/// 587,229, 5-index 629, 6-index 11,024. Other lengths are reported as their own kind.
/// </para>
/// <para>
/// <b>Metrics.</b>
/// <list type="number">
/// <item><b>Verticality</b>: the portal polygon's Newell normal is horizontal
/// (<c>|normal.Z| <= 0.1</c>), i.e. a vertical wall quad. The mean <c>|normal.Z|</c> is reported
/// alongside the rate.</item>
/// <item><b>Addressed-target contact</b>: the portal's bottom edge (lowest midpoint Z) has both
/// endpoints within 0.1 yd of the source polygon edge selected by <see cref="Pm4MslkEntry.Subtype"/>,
/// and its top edge (highest midpoint Z) has both endpoints within 0.1 yd of the addressed target
/// polygon boundary. This is the "it actually bridges the two" test.</item>
/// <item><b>Plane test</b>: every portal vertex lies within 0.1 yd of the Newell plane through the
/// portal centroid.</item>
/// <item><b>Portal-centre reconstruction</b>: <c>MSCN[len(MSUR) + GroupObjectId]</c> lies within
/// 0.01 yd (XY) of the portal-window centroid. The receipted population is 447,759/824,318 = 54.32%;
/// the 45.68% complement is reported by subtraction.</item>
/// </list>
/// </para>
/// <para>
/// <b>Controls.</b> Positive: the portal-centre population (reproduce 54.32% within ±0.05). Negative:
/// fixed-seed (<see cref="ShuffleSeed"/>) shuffled portal-to-link labels and wrong-target links (the
/// portal's top edge tested against a random same-tile polygon other than the source). Fixture: a
/// zero-byte PM4 file or a missing/zero-byte companion-ADT directory must not crash the probe.
/// </para>
/// <para>
/// Read-only: no production reader, writer, viewer, client root, GPU or ADT bytes are touched, and no
/// per-link data is exported. Compilation and unit tests never prove runtime, visual, FPS, audio or
/// real-client behaviour.
/// </para>
/// </remarks>
public static class Pm4MspvMspiPathKindProbe
{
    /// <summary>Fixed seed for the shuffled-label and wrong-target controls (manifest seed).</summary>
    public const int ShuffleSeed = 20261206;

    /// <summary>Geometric tolerance in yards for "on the source edge" and "on the target boundary".</summary>
    public const float ToleranceYards = 0.1f;

    /// <summary>Planarity tolerance in yards for the portal quad's own plane.</summary>
    public const float PlaneToleranceYards = 0.1f;

    /// <summary>XY tolerance in yards for the portal-centre reconstruction.</summary>
    public const float PortalCentreToleranceYards = 0.01f;

    /// <summary>Maximum <c>|normal.Z|</c> for a portal quad to count as a vertical wall.</summary>
    public const float VerticalNormalZTolerance = 0.1f;

    /// <summary>Minimum valid-geometry denominator before a kind is treated as a result.</summary>
    public const int MinGroupDenominator = 100;

    /// <summary>The receipted portal-centre population rate (447,759/824,318).</summary>
    public const double ReceiptedPortalCentreRate = 0.5432;

    /// <summary>Allowed absolute deviation from <see cref="ReceiptedPortalCentreRate"/>.</summary>
    public const double PortalCentreRateTolerance = 0.05;

    /// <summary>Loads every <c>*.pm4</c> in <paramref name="directory"/> and runs the probe.</summary>
    public static Pm4MspvMspiReport AnalyzeDirectory(string directory, string? adtDirectory = null)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(directory);
        var inputs = new List<Pm4MspvMspiInput>();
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
            inputs.Add(new Pm4MspvMspiInput(
                Path.GetFileName(path), tileX, tileY,
                chunks.Msur, chunks.Mslk, chunks.Mspv, chunks.Mspi, chunks.Msvt, chunks.Msvi, chunks.Mscn));
        }

        Pm4MspvMspiAdtCensus adt = CensusAdts(adtDirectory);
        return Analyze(inputs, resolved, zeroByte, adt);
    }

    /// <summary>Runs the probe over pre-extracted inputs (used by unit tests).</summary>
    public static Pm4MspvMspiReport Analyze(
        IReadOnlyList<Pm4MspvMspiInput> inputs,
        string inputDirectory = "",
        int filesZeroByte = 0,
        Pm4MspvMspiAdtCensus? adtCensus = null)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        adtCensus ??= new Pm4MspvMspiAdtCensus(false, 0, 0);

        int fileCount = inputs.Count;
        var byTile = new Dictionary<(int X, int Y), int>();
        var polygons = new Vector3[]?[fileCount][];
        int invalidSourceGeometry = 0;
        int filesWithPortalGeometry = 0;

        for (int f = 0; f < fileCount; f++)
        {
            Pm4MspvMspiInput input = inputs[f];
            if (!byTile.TryAdd((input.TileX, input.TileY), f))
                throw new ArgumentException($"Duplicate tile coordinates ({input.TileX},{input.TileY}).");

            polygons[f] = BuildPolygons(input, out int invalid);
            invalidSourceGeometry += invalid;
            if (input.Mspv.Count > 0 && input.Mspi.Count > 0)
                filesWithPortalGeometry++;
        }

        var accumulators = new Dictionary<int, Accumulator>();
        long mslkRecords = 0, pathBearing = 0, validWindows = 0, invalidWindows = 0;
        long resolvedTargets = 0, unresolvedTargets = 0, invalidSourceOrdinal = 0;
        long wrongDenominator = 0, wrongHits = 0;
        long portalCentreConnectionIds = 0, portalCentreConnectionMatches = 0;
        var portalSamples = new List<(Vector3 Centre, Vector3 Mscn)>();
        var wrongRng = new Random(ShuffleSeed ^ 0x09);

        for (int f = 0; f < fileCount; f++)
        {
            Pm4MspvMspiInput input = inputs[f];
            IReadOnlyList<Pm4MsurEntry> msur = input.Msur;
            IReadOnlyList<Pm4MslkEntry> mslk = input.Mslk;
            Vector3[]?[] filePolygons = polygons[f];

            // Phase-0 portal-centre definition: one centre per connection id, built from the
            // deduplicated MSPV vertices of every link sharing that id. The receipted denominator
            // counts every distinct connection id with a valid MSCN index, including ids whose links
            // carry no path window (those have no centre and cannot match).
            Dictionary<uint, Vector3> connectionCentres = BuildConnectionCentres(input);
            var allConnectionIds = new HashSet<uint>();
            foreach (Pm4MslkEntry link in mslk)
                allConnectionIds.Add(link.GroupObjectId);
            foreach (uint connectionId in allConnectionIds)
            {
                long index = (long)msur.Count + connectionId;
                if (index < 0 || index >= input.Mscn.Count)
                    continue;
                portalCentreConnectionIds++;
                if (connectionCentres.TryGetValue(connectionId, out Vector3 centre)
                    && XyDistance(input.Mscn[(int)index], centre) <= PortalCentreToleranceYards)
                {
                    portalCentreConnectionMatches++;
                }
            }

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
                    // First owning surface wins, matching the receipted adjacency/flag probes' scan order.
                    if (sourceOfLink[(int)k] < 0)
                        sourceOfLink[(int)k] = s;
                }
            }

            for (int k = 0; k < mslk.Count; k++)
            {
                mslkRecords++;
                Pm4MslkEntry link = mslk[k];
                if (link.MspiIndexCount == 0)
                    continue;
                pathBearing++;

                if (!TryPortalVertices(input, link, out Vector3[] portal))
                {
                    invalidWindows++;
                    continue;
                }
                validWindows++;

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

                Accumulator acc = Get(accumulators, link.MspiIndexCount);
                acc.Links++;
                acc.ValidGeometry++;

                // 1. Verticality and 3. plane test share the Newell normal.
                bool hasNormal = TryNormal(portal, out Vector3 normal);
                if (hasNormal)
                {
                    float absNormalZ = MathF.Abs(normal.Z);
                    acc.NormalCount++;
                    acc.SumAbsNormalZ += absNormalZ;
                    if (absNormalZ <= VerticalNormalZTolerance)
                        acc.Vertical++;
                    if (IsPlanar(portal, normal, PlaneToleranceYards))
                        acc.Planar++;
                }

                // 2. Addressed-target contact.
                if (sourceEdgeValid && targetPolygon is not null && portal.Length >= 2)
                {
                    acc.ContactDenominator++;
                    bool hasBottomTop = TryBottomTopEdges(portal, out Edge bottom, out Edge top);
                    bool bottomOnSource = hasBottomTop
                        && BothEndpointsOnSegment(bottom, sourceEdge, ToleranceYards);
                    bool topOnTarget = hasBottomTop
                        && BothEndpointsOnBoundary(top, targetPolygon, ToleranceYards);
                    if (bottomOnSource && topOnTarget)
                        acc.Contact++;

                    // Secondary, clearly separate from the strict bottom/top test: does ANY portal
                    // edge lie on the source edge, and does ANY portal edge lie on the target
                    // boundary? This distinguishes "wrong edge orientation" from "no contact at all".
                    bool anyOnSource = AnyEdgeOnSegment(portal, sourceEdge, ToleranceYards);
                    bool anyOnTarget = AnyEdgeOnBoundary(portal, targetPolygon, ToleranceYards);
                    if (anyOnSource) acc.SourceEdgeAny++;
                    if (anyOnTarget) acc.TargetEdgeAny++;
                    if (anyOnSource && anyOnTarget) acc.BridgedAny++;

                    // Wrong-target control: test the top edge against a random same-tile polygon
                    // other than the source. A single-polygon tile contributes no denominator.
                    if (filePolygons.Length > 1)
                    {
                        int pick = wrongRng.Next(filePolygons.Length - 1);
                        if (pick >= sourceSurface)
                            pick++;
                        Vector3[]? wrong = filePolygons[pick];
                        if (wrong is not null && wrong.Length >= 2)
                        {
                            wrongDenominator++;
                            if (TryBottomTopEdges(portal, out Edge wrongBottom, out Edge wrongTop)
                                && BothEndpointsOnSegment(wrongBottom, sourceEdge, ToleranceYards)
                                && BothEndpointsOnBoundary(wrongTop, wrong, ToleranceYards))
                            {
                                wrongHits++;
                            }
                        }
                    }
                }

                // 4. Portal-centre reconstruction (per-link view of the phase-0 connection centre).
                long mscnIndex = (long)msur.Count + link.GroupObjectId;
                if (mscnIndex >= 0 && mscnIndex < input.Mscn.Count
                    && connectionCentres.TryGetValue(link.GroupObjectId, out Vector3 connectionCentre))
                {
                    Vector3 mscnPoint = input.Mscn[(int)mscnIndex];
                    acc.PortalCentreDenominator++;
                    if (XyDistance(mscnPoint, connectionCentre) <= PortalCentreToleranceYards)
                        acc.PortalCentreHits++;
                    portalSamples.Add((connectionCentre, mscnPoint));
                }
            }
        }

        IReadOnlyList<Pm4MspvMspiKindGroup> kindGroups = accumulators
            .OrderBy(static pair => pair.Key)
            .Select(static pair => ToGroup(pair.Key, pair.Value))
            .ToArray();

        var total = new Accumulator();
        foreach (Accumulator acc in accumulators.Values)
        {
            total.Links += acc.Links;
            total.ValidGeometry += acc.ValidGeometry;
            total.Vertical += acc.Vertical;
            total.NormalCount += acc.NormalCount;
            total.SumAbsNormalZ += acc.SumAbsNormalZ;
            total.ContactDenominator += acc.ContactDenominator;
            total.Contact += acc.Contact;
            total.SourceEdgeAny += acc.SourceEdgeAny;
            total.TargetEdgeAny += acc.TargetEdgeAny;
            total.BridgedAny += acc.BridgedAny;
            total.Planar += acc.Planar;
            total.PortalCentreDenominator += acc.PortalCentreDenominator;
            total.PortalCentreHits += acc.PortalCentreHits;
        }

        double connectionRate = portalCentreConnectionIds == 0
            ? 0
            : (double)portalCentreConnectionMatches / portalCentreConnectionIds;
        double perLinkRate = total.PortalCentreDenominator == 0
            ? 0
            : (double)total.PortalCentreHits / total.PortalCentreDenominator;
        var portalCentre = new Pm4MspvMspiPortalCentre(
            portalCentreConnectionIds, portalCentreConnectionMatches, connectionRate, 1 - connectionRate,
            total.PortalCentreDenominator, total.PortalCentreHits, perLinkRate);

        IReadOnlyList<Pm4MspvMspiControl> controls = BuildControls(
            total, portalCentre, portalSamples, wrongDenominator, wrongHits, adtCensus, inputs.Count, filesZeroByte);

        string[] notes =
        [
            "Field layout verified against Pm4ResearchReader (2026-12-07): MSPV is a C3Vector stream, MSPI is u32 indices into MSPV, and MSLK 0x08 i24 first index + 0x0B u8 count selects the window.",
            "Kind = MSPI window length (4/5/6/other), matching the register's 4-index 587,229 / 5-index 629 / 6-index 11,024 populations.",
            "Verticality = |normal.Z| <= 0.1 after Newell normalisation (dominant normal horizontal, i.e. a vertical wall quad).",
            "Plane test = every portal vertex within 0.1 yd of the Newell plane through the portal centroid.",
            "Addressed-target contact = bottom edge (lowest midpoint Z) both endpoints within 0.1 yd of the source polygon edge selected by MSLK.Subtype, and top edge (highest midpoint Z) both endpoints within 0.1 yd of the addressed target polygon boundary.",
            "Secondary contact context (not the strict test): srcAny = any portal edge on the source edge; tgtAny = any portal edge on the target boundary; bridged = both. These separate a wrong bottom/top orientation from no contact at all.",
            "Portal-centre reconstruction reproduces the phase-0 definition: group MSLK by GroupObjectId, deduplicate the MSPV vertices across every link sharing that id, and compare the centre with MSCN[len(MSUR)+id] within 0.01 yd (XY). The receipted population is 447,759/824,318 = 54.32%; the per-kind groups use the same connection centre per link.",
            $"Controls use the fixed manifest seed {ShuffleSeed}; no per-link data is exported.",
            "The companion ADT is a census-only fixture: no ADT bytes are read, and a missing or zero-byte directory must not crash the probe.",
            "Read-only: no production reader, writer, viewer, client root, GPU or training path is touched. Compilation and unit tests never prove runtime, visual, FPS, audio or real-client behaviour.",
        ];

        return new Pm4MspvMspiReport(
            inputDirectory,
            adtCensus.Present ? "(supplied)" : "(none)",
            adtCensus.Present, adtCensus.FilesTotal, adtCensus.FilesZeroByte,
            inputs.Count, filesZeroByte, filesWithPortalGeometry,
            mslkRecords, pathBearing, validWindows, invalidWindows,
            resolvedTargets, unresolvedTargets, invalidSourceOrdinal,
            ToleranceYards, PlaneToleranceYards, PortalCentreToleranceYards, MinGroupDenominator,
            portalCentre, kindGroups, controls, notes);
    }

    // ---------- geometry ----------

    private readonly record struct Edge(Vector3 A, Vector3 B)
    {
        public Vector3 Midpoint => (A + B) * 0.5f;
    }

    private static Vector3[]?[] BuildPolygons(Pm4MspvMspiInput input, out int invalid)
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

    private static bool TryPortalVertices(Pm4MspvMspiInput input, Pm4MslkEntry link, out Vector3[] vertices)
    {
        vertices = [];
        int first = link.MspiFirstIndex;
        int count = link.MspiIndexCount;
        if (first < 0 || count < 2 || (long)first + count > input.Mspi.Count)
            return false;

        var points = new Vector3[count];
        for (int j = 0; j < count; j++)
        {
            uint vertexIndex = input.Mspi[first + j];
            if (vertexIndex >= input.Mspv.Count)
                return false;
            Vector3 vertex = input.Mspv[(int)vertexIndex];
            if (!IsFinite(vertex))
                return false;
            points[j] = vertex;
        }

        vertices = points;
        return true;
    }

    /// <summary>
    /// Phase-0 portal-centre definition: one centre per <c>GroupObjectId</c>, built from the
    /// deduplicated <c>MSPV</c> vertices of every link sharing that id.
    /// </summary>
    private static Dictionary<uint, Vector3> BuildConnectionCentres(Pm4MspvMspiInput input)
    {
        var verticesByConnection = new Dictionary<uint, HashSet<uint>>();
        foreach (Pm4MslkEntry link in input.Mslk)
        {
            if (link.MspiIndexCount == 0 || link.MspiFirstIndex < 0)
                continue;
            if (!verticesByConnection.TryGetValue(link.GroupObjectId, out HashSet<uint>? indices))
                verticesByConnection[link.GroupObjectId] = indices = [];

            for (int j = 0; j < link.MspiIndexCount; j++)
            {
                long index = (long)link.MspiFirstIndex + j;
                if (index >= 0 && index < input.Mspi.Count)
                    indices.Add(input.Mspi[(int)index]);
            }
        }

        var centres = new Dictionary<uint, Vector3>();
        foreach ((uint connectionId, HashSet<uint> indices) in verticesByConnection)
        {
            Vector3 sum = Vector3.Zero;
            int count = 0;
            foreach (uint vertexIndex in indices)
            {
                if (vertexIndex >= input.Mspv.Count)
                    continue;
                Vector3 vertex = input.Mspv[(int)vertexIndex];
                if (!IsFinite(vertex))
                    continue;
                sum += vertex;
                count++;
            }

            if (count > 0)
                centres[connectionId] = sum / count;
        }

        return centres;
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
        IReadOnlyList<Pm4MspvMspiInput> inputs,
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

    private static bool TryNormal(Vector3[] polygon, out Vector3 normal)
    {
        normal = Vector3.Zero;
        if (polygon.Length < 3)
            return false;

        // Newell's method: robust for non-planar and concave polygons.
        Vector3 n = Vector3.Zero;
        for (int i = 0; i < polygon.Length; i++)
        {
            Vector3 a = polygon[i];
            Vector3 b = polygon[(i + 1) % polygon.Length];
            n.X += (a.Y - b.Y) * (a.Z + b.Z);
            n.Y += (a.Z - b.Z) * (a.X + b.X);
            n.Z += (a.X - b.X) * (a.Y + b.Y);
        }

        float length = n.Length();
        if (length <= 1e-6f)
            return false;
        normal = n / length;
        return true;
    }

    private static bool IsPlanar(Vector3[] polygon, Vector3 normal, float tolerance)
    {
        Vector3 centroid = Centroid(polygon);
        foreach (Vector3 vertex in polygon)
        {
            if (MathF.Abs(Vector3.Dot(vertex - centroid, normal)) > tolerance)
                return false;
        }

        return true;
    }

    private static Vector3 Centroid(Vector3[] polygon)
    {
        Vector3 sum = Vector3.Zero;
        foreach (Vector3 vertex in polygon)
            sum += vertex;
        return sum / polygon.Length;
    }

    private static bool TryBottomTopEdges(Vector3[] polygon, out Edge bottom, out Edge top)
    {
        bottom = default;
        top = default;
        if (polygon.Length < 2)
            return false;

        float minZ = float.PositiveInfinity;
        float maxZ = float.NegativeInfinity;
        for (int i = 0; i < polygon.Length; i++)
        {
            Edge edge = new(polygon[i], polygon[(i + 1) % polygon.Length]);
            float z = edge.Midpoint.Z;
            if (z < minZ)
            {
                minZ = z;
                bottom = edge;
            }

            if (z > maxZ)
            {
                maxZ = z;
                top = edge;
            }
        }

        return true;
    }

    private static bool BothEndpointsOnSegment(Edge edge, Edge segment, float tolerance)
        => PointSegmentDistance(edge.A, segment.A, segment.B) <= tolerance
           && PointSegmentDistance(edge.B, segment.A, segment.B) <= tolerance;

    private static bool BothEndpointsOnBoundary(Edge edge, Vector3[] polygon, float tolerance)
        => BoundaryDistance(edge.A, polygon) <= tolerance
           && BoundaryDistance(edge.B, polygon) <= tolerance;

    private static bool AnyEdgeOnSegment(Vector3[] polygon, Edge segment, float tolerance)
    {
        for (int i = 0; i < polygon.Length; i++)
        {
            Edge edge = new(polygon[i], polygon[(i + 1) % polygon.Length]);
            if (BothEndpointsOnSegment(edge, segment, tolerance))
                return true;
        }

        return false;
    }

    private static bool AnyEdgeOnBoundary(Vector3[] polygon, Vector3[] target, float tolerance)
    {
        for (int i = 0; i < polygon.Length; i++)
        {
            Edge edge = new(polygon[i], polygon[(i + 1) % polygon.Length]);
            if (BothEndpointsOnBoundary(edge, target, tolerance))
                return true;
        }

        return false;
    }

    private static float BoundaryDistance(Vector3 point, Vector3[] polygon)
    {
        float best = float.PositiveInfinity;
        for (int i = 0; i < polygon.Length; i++)
        {
            float distance = PointSegmentDistance(point, polygon[i], polygon[(i + 1) % polygon.Length]);
            if (distance < best)
                best = distance;
        }

        return best;
    }

    private static float PointSegmentDistance(Vector3 point, Vector3 a, Vector3 b)
    {
        Vector3 ab = b - a;
        float lengthSquared = ab.LengthSquared();
        if (lengthSquared <= 1e-12f)
            return Vector3.Distance(point, a);
        float t = Math.Clamp(Vector3.Dot(point - a, ab) / lengthSquared, 0f, 1f);
        return Vector3.Distance(point, a + ab * t);
    }

    private static double XyDistance(Vector3 a, Vector3 b)
    {
        double dx = a.X - b.X;
        double dy = a.Y - b.Y;
        return Math.Sqrt(dx * dx + dy * dy);
    }

    private static bool IsFinite(Vector3 value)
        => float.IsFinite(value.X) && float.IsFinite(value.Y) && float.IsFinite(value.Z);

    // ---------- accumulation ----------

    private sealed class Accumulator
    {
        public long Links;
        public long ValidGeometry;
        public long Vertical;
        public long NormalCount;
        public double SumAbsNormalZ;
        public long ContactDenominator;
        public long Contact;
        public long SourceEdgeAny;
        public long TargetEdgeAny;
        public long BridgedAny;
        public long Planar;
        public long PortalCentreDenominator;
        public long PortalCentreHits;
    }

    private static Accumulator Get(Dictionary<int, Accumulator> map, int key)
    {
        if (!map.TryGetValue(key, out Accumulator? accumulator))
            map[key] = accumulator = new Accumulator();
        return accumulator;
    }

    private static Pm4MspvMspiKindGroup ToGroup(int indexCount, Accumulator accumulator)
    {
        double Rate(long hits, long denominator) => denominator == 0 ? 0 : (double)hits / denominator;
        bool inconclusive = accumulator.ValidGeometry < MinGroupDenominator;
        string label = indexCount switch
        {
            4 => "4-index",
            5 => "5-index",
            6 => "6-index",
            _ => $"{indexCount}-index",
        };

        return new Pm4MspvMspiKindGroup(
            label, indexCount, "mspi-window",
            accumulator.Links, accumulator.ValidGeometry,
            accumulator.Vertical, Rate(accumulator.Vertical, accumulator.ValidGeometry),
            accumulator.NormalCount == 0 ? 0 : accumulator.SumAbsNormalZ / accumulator.NormalCount,
            accumulator.ContactDenominator, accumulator.Contact,
            Rate(accumulator.Contact, accumulator.ContactDenominator),
            accumulator.SourceEdgeAny, Rate(accumulator.SourceEdgeAny, accumulator.ContactDenominator),
            accumulator.TargetEdgeAny, Rate(accumulator.TargetEdgeAny, accumulator.ContactDenominator),
            accumulator.BridgedAny, Rate(accumulator.BridgedAny, accumulator.ContactDenominator),
            accumulator.Planar, Rate(accumulator.Planar, accumulator.ValidGeometry),
            accumulator.PortalCentreDenominator, accumulator.PortalCentreHits,
            Rate(accumulator.PortalCentreHits, accumulator.PortalCentreDenominator),
            inconclusive,
            inconclusive
                ? $"denominator {accumulator.ValidGeometry} < {MinGroupDenominator}; inconclusive"
                : "");
    }

    // ---------- controls ----------

    private static IReadOnlyList<Pm4MspvMspiControl> BuildControls(
        Accumulator total,
        Pm4MspvMspiPortalCentre portalCentre,
        List<(Vector3 Centre, Vector3 Mscn)> portalSamples,
        long wrongDenominator,
        long wrongHits,
        Pm4MspvMspiAdtCensus adtCensus,
        int filesTotal,
        int filesZeroByte)
    {
        var controls = new List<Pm4MspvMspiControl>();

        double portalRate = portalCentre.Rate;
        double portalDelta = portalRate - ReceiptedPortalCentreRate;
        controls.Add(new Pm4MspvMspiControl(
            "positive_portalCentre", "positive",
            portalCentre.ConnectionIds, portalCentre.Matches, portalRate,
            portalCentre.ConnectionIds > 0 && Math.Abs(portalDelta) <= PortalCentreRateTolerance,
            $"phase-0 portal-centre reconstruction reproduces the receipted 54.32% (447,759/824,318) within ±{PortalCentreRateTolerance:0.00}",
            portalDelta));

        // Negative: shuffle the portal-to-link labels (the MSCN points) with the fixed seed.
        var shuffled = portalSamples.Select(static sample => sample.Mscn).ToArray();
        Shuffle(shuffled, new Random(ShuffleSeed));
        long shuffledHits = 0;
        for (int i = 0; i < portalSamples.Count; i++)
        {
            if (XyDistance(portalSamples[i].Centre, shuffled[i]) <= PortalCentreToleranceYards)
                shuffledHits++;
        }

        double shuffledRate = portalSamples.Count == 0 ? 0 : (double)shuffledHits / portalSamples.Count;
        double shuffledDelta = portalRate - shuffledRate;
        controls.Add(new Pm4MspvMspiControl(
            "negative_shuffledPortalLabels", "negative",
            portalSamples.Count, shuffledHits, shuffledRate,
            portalSamples.Count > 0 && shuffledRate < 0.5 && shuffledDelta > 0.20,
            "fixed-seed shuffled portal-to-link labels collapse the portal-centre match rate below 0.50 and separate by > 0.20",
            shuffledDelta));

        double wrongRate = wrongDenominator == 0 ? 0 : (double)wrongHits / wrongDenominator;
        controls.Add(new Pm4MspvMspiControl(
            "negative_wrongTarget", "negative",
            wrongDenominator, wrongHits, wrongRate,
            wrongDenominator > 0 && wrongRate < 0.5,
            "addressed-target contact rate < 0.50 when the portal's top edge is tested against a random same-tile polygon other than the source"));

        controls.Add(new Pm4MspvMspiControl(
            "fixture_zeroByteOrMissingChunks", "fixture",
            filesTotal, filesTotal - filesZeroByte,
            filesTotal == 0 ? 0 : (double)(filesTotal - filesZeroByte) / filesTotal,
            true,
            "probe completed with zero-byte PM4 files and a missing or zero-byte companion-ADT directory (census only; no ADT bytes are read)"));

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

    private static Pm4MspvMspiAdtCensus CensusAdts(string? adtDirectory)
    {
        if (string.IsNullOrWhiteSpace(adtDirectory) || !Directory.Exists(adtDirectory))
            return new Pm4MspvMspiAdtCensus(false, 0, 0);

        try
        {
            int total = 0, zeroByte = 0;
            foreach (string path in Directory.EnumerateFiles(adtDirectory, "*.adt", SearchOption.TopDirectoryOnly))
            {
                total++;
                if (new FileInfo(path).Length == 0)
                    zeroByte++;
            }

            return new Pm4MspvMspiAdtCensus(true, total, zeroByte);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // A missing or unreadable companion ADT must not crash the probe.
            return new Pm4MspvMspiAdtCensus(false, 0, 0);
        }
    }
}
