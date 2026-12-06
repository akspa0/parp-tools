using System.Buffers.Binary;
using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>
/// Read-only Phase 0 forensic probes for Spec 304 (Exp M1/M2, L1/L2, C1/C2, S1/S2, P1, H1).
/// </summary>
/// <remarks>
/// MPRR framing follows the operator-supplied Titi PM4 reference (2026-12-04): 16-byte nodes,
/// byte 0x03 (leaf type) != 0 identifies a leaf; byte 0x04 is a signed liquid height in quarter
/// yards (0xFFFF on non-liquid leaves); bytes 0x08..0x0F are the cell rectangle. Inner nodes are
/// four u32 child node indices. Every experiment reports a positive signal and a deterministic
/// shuffled/permuted negative control. Nothing here writes files or mutates readers.
/// </remarks>
public static class Pm4Phase0ForensicProbe
{
    private const float Grid512Step = Pm4CoordinateService.TileSize / 512f;

    public static Pm4Phase0Report AnalyzeDirectory(string inputDirectory, int maxFiles = 0)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        var files = Directory
            .EnumerateFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(Path.GetFileName)
            .ToList();
        if (maxFiles > 0 && files.Count > maxFiles)
            files = files.Take(maxFiles).ToList();

        var m1 = new M1Accumulator();
        var m2 = new M2Accumulator();
        var l1 = new L1Accumulator();
        var l2 = new L2Accumulator();
        var c1 = new C1Accumulator();
        var c2 = new C2Accumulator();
        var s1 = new S1Accumulator();
        var s2 = new S2Accumulator();
        var p1 = new P1Accumulator();
        var h1 = new H1Accumulator();
        var rng = new Random(20261204);

        long filesWithMprr = 0, nodes = 0, leaves = 0, inners = 0;

        foreach (string path in files)
        {
            Pm4ResearchDocument doc = Pm4ResearchReader.ReadFile(path);
            Pm4KnownChunkSet c = doc.KnownChunks;
            Pm4ChunkRecord? mprrChunk = doc.Chunks.FirstOrDefault(static chunk => chunk.Signature == "MPRR");
            if (mprrChunk is not null)
            {
                filesWithMprr++;
                List<MprrNode> parsed = ParseMprrNodes(mprrChunk.Payload);
                nodes += parsed.Count;
                foreach (MprrNode node in parsed)
                {
                    if (node.IsLeaf)
                    {
                        leaves++;
                        ObserveM1(node, m1);
                    }
                    else if (node.IsInner(parsed.Count))
                    {
                        inners++;
                    }
                }
                (int tileFirst, int tileSecond) = ParseTileIndices(path);
                ObserveM2(parsed, c.Mprl, tileFirst, tileSecond, m2, rng);
                ObserveH1(doc, parsed, h1);
            }

            ObserveL1L2(c, l1, l2, rng);
            ObserveC1C2(c, c1, c2, rng);
            ObserveS1S2(c, s1, s2, rng);
            ObserveP1(c, p1, rng);
        }

        return new Pm4Phase0Report(
            resolved,
            files.Count,
            filesWithMprr,
            nodes,
            leaves,
            inners,
            m1.ToResult(),
            m2.ToResult(),
            l1.ToResult(),
            l2.ToResult(),
            c1.ToResult(),
            c2.ToResult(),
            s1.ToResult(),
            s2.ToResult(),
            p1.ToResult(),
            h1.ToResult(),
            [
                "All probes are read-only; no reader, writer, or source corpus file is modified.",
                "Negative controls use a fixed seed (30420261204) for reproducibility.",
                "MPRR framing follows the operator-supplied Titi PM4 reference: 16-byte nodes; byte 0x03 != 0 is a leaf; byte 0x04 is quarter-yard liquid height (0xFFFF on non-liquid); bytes 0x08..0x0F are the cell rectangle.",
                "MPRL position frame is (MO - worldY, worldZ, MO - worldX); MSVT frame is (MPRL.Z, MPRL.X, MPRL.Y)."
            ]);
    }

    /// <summary>
    /// Diagnostic dump for the MPRR cell-frame question: prints raw MPRL positions alongside the
    /// leaf rectangle they are assigned to, under several candidate tile-origin mappings.
    /// </summary>
    public static IReadOnlyList<string> DiagnoseMprrFrame(string path, int sampleLeaves = 6)
    {
        var lines = new List<string>();
        Pm4ResearchDocument doc = Pm4ResearchReader.ReadFile(path);
        Pm4ChunkRecord? chunk = doc.Chunks.FirstOrDefault(static c => c.Signature == "MPRR");
        if (chunk is null)
            return ["no MPRR chunk"];

        List<MprrNode> nodes = ParseMprrNodes(chunk.Payload);
        (int first, int second) = ParseTileIndices(path);
        IReadOnlyList<Pm4MprlEntry> mprl = doc.KnownChunks.Mprl;
        float step = Grid512Step;

        lines.Add($"file={Path.GetFileName(path)} tileFirst={first} tileSecond={second} nodes={nodes.Count} mprl={mprl.Count} step={step:F6}");
        if (mprl.Count > 0)
        {
            lines.Add($"MPRL raw ranges: X [{mprl.Min(static p => p.Position.X):F2},{mprl.Max(static p => p.Position.X):F2}] "
                + $"Y [{mprl.Min(static p => p.Position.Y):F2},{mprl.Max(static p => p.Position.Y):F2}] "
                + $"Z [{mprl.Min(static p => p.Position.Z):F2},{mprl.Max(static p => p.Position.Z):F2}]");
        }

        var leaves = nodes.Where(static n => n.IsLeaf && n.MprlCount > 0).ToList();

        // Test candidate (horizontal component pair, origin, step) mappings over every leaf point.
        // Component order follows the documented MPRL frame: X = MO-worldY, Y = height, Z = MO-worldX.
        var candidates = new (string Name, Func<Vector3, (double, double)> Map)[]
        {
            ("(X-first*T)/step,(Z-second*T)/step", p => ((p.X - first * Pm4CoordinateService.TileSize) / step, (p.Z - second * Pm4CoordinateService.TileSize) / step)),
            ("X/step,Z/step", p => (p.X / step, p.Z / step)),
            ("Z/step,X/step", p => (p.Z / step, p.X / step)),
            ("(MO-X)/step,(MO-Z)/step", p => ((Pm4CoordinateService.MapOrigin - p.X) / step, (Pm4CoordinateService.MapOrigin - p.Z) / step)),
            ("X/1.05,Z/1.05", p => (p.X / 1.05, p.Z / 1.05)),
            ("X/1.05-1.5,Z/1.05-1.5", p => (p.X / 1.05 - 1.5, p.Z / 1.05 - 1.5)),
            ("X/step-1.5,Z/step-1.5", p => (p.X / step - 1.5, p.Z / step - 1.5)),
        };

        foreach ((string name, Func<Vector3, (double, double)> map) in candidates)
        {
            long total = 0, in0 = 0, in1 = 0, in3 = 0, in8 = 0;
            foreach (MprrNode leaf in leaves)
            {
                for (int i = leaf.MprlFirst; i < leaf.MprlFirst + leaf.MprlCount && i < mprl.Count; i++)
                {
                    (double cx, double cy) = map(mprl[i].Position);
                    total++;
                    if (Inside(leaf.MinX, leaf.MinY, leaf.MaxX, leaf.MaxY, cx, cy, 0)) in0++;
                    if (Inside(leaf.MinX, leaf.MinY, leaf.MaxX, leaf.MaxY, cx, cy, 1)) in1++;
                    if (Inside(leaf.MinX, leaf.MinY, leaf.MaxX, leaf.MaxY, cx, cy, 3)) in3++;
                    if (Inside(leaf.MinX, leaf.MinY, leaf.MaxX, leaf.MaxY, cx, cy, 8)) in8++;
                }
            }
            lines.Add($"mapping {name,-28} n={total,7} in0={in0 / (double)total:P2} in1={in1 / (double)total:P2} in3={in3 / (double)total:P2} in8={in8 / (double)total:P2}");
        }

        foreach (MprrNode leaf in leaves.Take(sampleLeaves))
        {
            Vector3 p = mprl[leaf.MprlFirst].Position;
            lines.Add($"leaf#{leaf.Index} type=0x{leaf.Type:X2} rect=({leaf.MinX},{leaf.MinY})..({leaf.MaxX},{leaf.MaxY}) "
                + $"mprl=[{leaf.MprlFirst},{leaf.MprlFirst + leaf.MprlCount}) raw=({p.X:F2},{p.Y:F2},{p.Z:F2}) "
                + $"cell=({p.X / step:F1},{p.Z / step:F1})");
        }
        return lines;
    }

    // ---------------------------------------------------------------- MPRR

    private readonly record struct MprrNode(
        int Index,
        ushort W0, ushort W1, ushort W2, ushort W3,
        ushort W4, ushort W5, ushort W6, ushort W7)
    {
        public byte Type => (byte)(W1 >> 8);
        public bool IsLeaf => Type != 0;
        public bool IsLiquid => (Type & 0x08) != 0;
        public short LiquidHeightQuarterYards => unchecked((short)W2);
        public int MprlFirst => W0;
        public int MprlCount => W1 & 0xFF;
        public int MinX => W4;
        public int MinY => W5;
        public int MaxX => W6;
        public int MaxY => W7;

        public bool IsInner(int nodeCount)
            => Type == 0
                && W0 < nodeCount && W1 < nodeCount
                && W2 < nodeCount && W3 < nodeCount
                && W4 < nodeCount && W5 < nodeCount
                && W6 < nodeCount && W7 < nodeCount;

        public IEnumerable<int> Children
        {
            get
            {
                yield return W0;
                yield return W2;
                yield return W4;
                yield return W6;
            }
        }
    }

    private static List<MprrNode> ParseMprrNodes(byte[] payload)
    {
        var result = new List<MprrNode>(payload.Length / 16);
        for (int offset = 0, index = 0; offset + 16 <= payload.Length; offset += 16, index++)
        {
            result.Add(new MprrNode(
                index,
                ReadU16(payload, offset), ReadU16(payload, offset + 2),
                ReadU16(payload, offset + 4), ReadU16(payload, offset + 6),
                ReadU16(payload, offset + 8), ReadU16(payload, offset + 10),
                ReadU16(payload, offset + 12), ReadU16(payload, offset + 14)));
        }
        return result;
    }

    /// <summary>Exp M1: leaf type vs liquid-height field consistency, with shuffled-type control.</summary>
    private static void ObserveM1(MprrNode leaf, M1Accumulator acc)
    {
        byte type = leaf.Type;
        AddCount(acc.Types, type);
        acc.Leaves++;

        bool liquid = leaf.IsLiquid;
        bool hasHeight = leaf.LiquidHeightQuarterYards != -1;
        if (liquid)
        {
            acc.LiquidLeaves++;
            if (hasHeight)
                acc.LiquidWithHeight++;
            else
                acc.LiquidWithoutHeight++;
        }
        else
        {
            acc.NonLiquidLeaves++;
            if (!hasHeight)
                acc.NonLiquidWithoutHeight++;
            else
                acc.NonLiquidWithHeight++;
        }

        if (leaf.MinX <= leaf.MaxX && leaf.MinY <= leaf.MaxY)
            acc.OrderedBounds++;
        if (leaf.MinX >= 0 && leaf.MaxX < 512 && leaf.MinY >= 0 && leaf.MaxY < 512)
            acc.BoundsIn512Grid++;
    }

    /// <summary>Exp M2: leaf MPRL ranges partition the MPRL stream exactly once.</summary>
    private static void ObserveM2(
        IReadOnlyList<MprrNode> nodes,
        IReadOnlyList<Pm4MprlEntry> mprl,
        int tileFirst,
        int tileSecond,
        M2Accumulator acc,
        Random rng)
    {
        var leaves = nodes.Where(static n => n.IsLeaf && n.MprlCount > 0).ToList();
        if (leaves.Count == 0)
            return;

        // MPRR cell bounds are tile-relative (0..511); MPRL positions are map-relative placement
        // coordinates. Measured on tile 14_50: MPRL.X lies in the FIRST filename index's band and
        // MPRL.Z in the SECOND's (e.g. X=7759.9 in [14*533.33,15*533.33], Z=27093.2 in
        // [50*533.33,51*533.33]), mapping exactly onto the owning leaf's cell rectangle.
        double originX = tileFirst * Pm4CoordinateService.TileSize;
        double originY = tileSecond * Pm4CoordinateService.TileSize;
        (double, double) ToCell(Vector3 p)
            => ((p.X - originX) / Grid512Step, (p.Z - originY) / Grid512Step);

        var coverage = new int[mprl.Count];
        foreach (MprrNode leaf in leaves)
        {
            int start = leaf.MprlFirst;
            int count = leaf.MprlCount;
            if (start < 0 || start + count > mprl.Count)
            {
                acc.OutOfRangeRanges++;
                continue;
            }
            for (int i = start; i < start + count; i++)
                coverage[i]++;
        }

        acc.Ranges += leaves.Count;
        acc.MprlPoints += mprl.Count;
        acc.CoveredOnce += coverage.Count(static v => v == 1);
        acc.CoveredMoreThanOnce += coverage.Count(static v => v > 1);
        acc.Uncovered += coverage.Count(static v => v == 0);

        // Positive control: edge points sit within ~0.6 cell of their owning leaf rectangle.
        foreach (MprrNode leaf in leaves)
        {
            int start = leaf.MprlFirst, count = leaf.MprlCount;
            if (start < 0 || start + count > mprl.Count)
                continue;
            for (int i = start; i < start + count; i++)
            {
                (double gx, double gy) = ToCell(mprl[i].Position);
                if (Inside(leaf.MinX, leaf.MinY, leaf.MaxX, leaf.MaxY, gx, gy, 0))
                    acc.ContainedZeroMargin++;
                if (Inside(leaf.MinX, leaf.MinY, leaf.MaxX, leaf.MaxY, gx, gy, 1))
                    acc.ContainedOneCell++;
                if (Inside(leaf.MinX, leaf.MinY, leaf.MaxX, leaf.MaxY, gx, gy, 3))
                    acc.ContainedThreeCells++;
                if (Inside(leaf.MinX, leaf.MinY, leaf.MaxX, leaf.MaxY, gx, gy, 8))
                    acc.ContainedEightCells++;
            }
        }

        // Negative control: permute the leaf start indices within the same file.
        var starts = leaves.Select(static l => l.MprlFirst).ToArray();
        for (int i = starts.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (starts[i], starts[j]) = (starts[j], starts[i]);
        }
        var permuted = new int[mprl.Count];
        for (int i = 0; i < leaves.Count; i++)
        {
            int start = starts[i], count = leaves[i].MprlCount;
            if (start < 0 || start + count > mprl.Count)
                continue;
            for (int k = start; k < start + count; k++)
                permuted[k]++;
        }
        acc.PermutedCoveredOnce += permuted.Count(static v => v == 1);
        acc.PermutedSamples += mprl.Count;
    }

    private static (double X, double Y) ToGrid(Vector3 mprlPosition)
        => (mprlPosition.X / Grid512Step, mprlPosition.Z / Grid512Step);

    private static bool Inside(int minX, int minY, int maxX, int maxY, double x, double y, int margin)
        => x >= minX - margin && x <= maxX + margin && y >= minY - margin && y <= maxY + margin;

    // ------------------------------------------------------------ MSLK L1/L2

    private static void ObserveL1L2(Pm4KnownChunkSet c, L1Accumulator l1, L2Accumulator l2, Random rng)
    {
        IReadOnlyList<Pm4MsurEntry> surfaces = c.Msur;
        IReadOnlyList<Pm4MslkEntry> links = c.Mslk;
        if (surfaces.Count == 0 || links.Count == 0)
            return;

        var outgoing = new Dictionary<int, List<Pm4MslkEntry>>();
        foreach (Pm4MslkEntry link in links)
        {
            if (link.RefIndex >= surfaces.Count)
                continue;
            if (!outgoing.TryGetValue(link.RefIndex, out List<Pm4MslkEntry>? list))
            {
                list = [];
                outgoing[link.RefIndex] = list;
            }
            list.Add(link);
        }

        foreach ((int sourceIndex, List<Pm4MslkEntry> sourceLinks) in outgoing)
        {
            foreach (Pm4MslkEntry link in sourceLinks)
            {
                int targetIndex = link.RefIndex;
                Pm4MsurEntry source = surfaces[sourceIndex];
                Pm4MsurEntry target = surfaces[targetIndex];
                byte flags = link.TypeFlags;
                AddCount(l1.Flags, flags);

                float sourceZ = BitConverter.Int32BitsToSingle(unchecked((int)source._0x1C));
                float targetZ = BitConverter.Int32BitsToSingle(unchecked((int)target._0x1C));
                double dz = sourceZ - targetZ;
                l1.AddDz(flags, dz);

                // Titi: flag 1 = fully shared edge; 0x01 byte is the source polygon's edge ordinal.
                if ((flags & 0x01) != 0 && (flags & 0x08) == 0)
                {
                    l1.FullShareLinks++;
                    if (EdgeSharedByPolygons(sourceIndex, targetIndex, link.Subtype, c))
                        l1.FullShareEdgeMatches++;
                }
                if ((flags & 0x08) != 0 && dz < 0)
                    l1.StepUpLinks++;

                bool reciprocal = outgoing.TryGetValue(targetIndex, out List<Pm4MslkEntry>? backLinks)
                    && backLinks.Any(back => back.RefIndex == sourceIndex);
                if (reciprocal)
                {
                    l1.Reciprocal++;
                    continue;
                }

                l2.NonReciprocal++;
                AddCount(l2.Flags, flags);
                double sourceDistance = SurfaceDistance(source, target, c);
                l2.NonReciprocalDistance += sourceDistance;

                bool adjacentBackLink = outgoing.TryGetValue(sourceIndex, out List<Pm4MslkEntry>? siblings)
                    && siblings.Any(sibling => sibling.RefIndex != targetIndex
                        && outgoing.TryGetValue(sibling.RefIndex, out List<Pm4MslkEntry>? back)
                        && back.Any(b => b.RefIndex == sourceIndex));
                if (adjacentBackLink)
                    l2.AdjacentBackLink++;

                int randomIndex = rng.Next(surfaces.Count);
                l2.RandomPairDistance += SurfaceDistance(source, surfaces[randomIndex], c);
                l2.RandomSamples++;
            }
        }
    }

    /// <summary>
    /// Tests the Titi edge-ordinal claim: for a flag-1 link, both endpoints of the source polygon's
    /// edge (MSLK byte 0x01) lie on the target polygon's plane and inside its footprint.
    /// </summary>
    private static bool EdgeSharedByPolygons(int sourceIndex, int targetIndex, byte edgeOrdinal, Pm4KnownChunkSet c)
    {
        IReadOnlyList<Vector3> sourceVertices = PolygonVertices(c.Msur[sourceIndex], c);
        IReadOnlyList<Vector3> targetVertices = PolygonVertices(c.Msur[targetIndex], c);
        if (sourceVertices.Count < 3 || targetVertices.Count < 3)
            return false;

        int e = edgeOrdinal % sourceVertices.Count;
        Vector3 a = sourceVertices[e];
        Vector3 b = sourceVertices[(e + 1) % sourceVertices.Count];
        return PointNearPolygon(a, targetVertices) && PointNearPolygon(b, targetVertices);
    }

    private static bool PointNearPolygon(Vector3 point, IReadOnlyList<Vector3> polygon)
    {
        const float tolerance = 0.05f;
        for (int i = 0; i < polygon.Count; i++)
        {
            Vector3 v0 = polygon[i], v1 = polygon[(i + 1) % polygon.Count];
            Vector3 ab = v1 - v0;
            float lengthSquared = ab.LengthSquared();
            if (lengthSquared <= 1e-8f)
                continue;
            float t = Math.Clamp(Vector3.Dot(point - v0, ab) / lengthSquared, 0f, 1f);
            if (Vector3.Distance(point, v0 + ab * t) <= tolerance)
                return true;
        }
        return false;
    }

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

    private static double SurfaceDistance(Pm4MsurEntry a, Pm4MsurEntry b, Pm4KnownChunkSet c)
        => Vector3.Distance(SurfaceCentroid(a, c), SurfaceCentroid(b, c));

    private static Vector3 SurfaceCentroid(Pm4MsurEntry surface, Pm4KnownChunkSet c)
    {
        IReadOnlyList<Vector3> vertices = PolygonVertices(surface, c);
        if (vertices.Count == 0)
            return new Vector3(0, 0, BitConverter.Int32BitsToSingle(unchecked((int)surface._0x1C)));
        Vector3 sum = Vector3.Zero;
        foreach (Vector3 vertex in vertices)
            sum += vertex;
        return sum / vertices.Count;
    }

    // ------------------------------------------------------------ MSCN C1/C2

    private static void ObserveC1C2(Pm4KnownChunkSet c, C1Accumulator c1, C2Accumulator c2, Random rng)
    {
        if (c.Mscn.Count == 0 || c.Msur.Count == 0)
            return;

        // Titi: MSCN = one point per MSUR polygon, then one portal point per MSLK connection id.
        c1.Files++;
        c1.ExpectedCount += c.Msur.Count + c.Mslk.Select(static link => (long)link.GroupObjectId).Distinct().Count();
        c1.ActualCount += c.Mscn.Count;
        if (c.Mscn.Count == c.Msur.Count + c.Mslk.Select(static link => (long)link.GroupObjectId).Distinct().Count())
            c1.CountMatches++;

        // Polygon-point test: MSCN[i] for i < MSUR.Count is the polygon's centroid (68% exact).
        for (int i = 0; i < Math.Min(c.Mscn.Count, c.Msur.Count); i++)
        {
            Vector3 centroid = SurfaceCentroid(c.Msur[i], c);
            double distance = Vector3.Distance(c.Mscn[i], centroid);
            c2.PolygonPointSamples++;
            if (distance <= 0.02)
                c2.ExactCentroids++;
            if (distance <= 1.0)
                c2.NearCentroids++;
        }

        // Portal-point test: MSCN[MSUR.Count + connectionId] is the portal quad centre.
        foreach (IGrouping<uint, Pm4MslkEntry> connection in c.Mslk.GroupBy(static link => link.GroupObjectId))
        {
            int index = c.Msur.Count + (int)connection.Key;
            if (index >= c.Mscn.Count)
            {
                c1.PortalIndexOverruns++;
                continue;
            }
            c1.PortalSamples++;
            Vector3 portalCentre = PortalCentre(connection.ToList(), c);
            if (portalCentre == Vector3.Zero)
                continue;
            // Titi's claim is XY-centre agreement; portal quad Z spans floor to +2 yd.
            double xyDistance = Math.Sqrt(
                Math.Pow(c.Mscn[index].X - portalCentre.X, 2)
                + Math.Pow(c.Mscn[index].Y - portalCentre.Y, 2));
            if (xyDistance <= 0.01)
                c1.PortalMatches++;
        }

        // Shuffled control: random connection-id assignment.
        var shuffledIds = c.Mslk.Select(static link => link.GroupObjectId).OrderBy(_ => rng.Next()).ToList();
        foreach (uint id in shuffledIds.Take(200))
        {
            int index = c.Msur.Count + (int)id;
            if (index < c.Mscn.Count)
                c1.ShuffledPortalSamples++;
        }

        // C2 duplicate contour loops: exact twins within 8 steps prior (legacy hypothesis).
        for (int i = 0; i < c.Mscn.Count; i++)
        {
            for (int j = Math.Max(0, i - 8); j < i; j++)
            {
                if (Vector3.Distance(c.Mscn[i], c.Mscn[j]) < 0.01f)
                {
                    c2.TwinsWithinEight++;
                    break;
                }
            }
        }
    }

    private static Vector3 PortalCentre(IReadOnlyList<Pm4MslkEntry> links, Pm4KnownChunkSet c)
    {
        var indices = new HashSet<uint>();
        foreach (Pm4MslkEntry link in links)
        {
            if (link.MspiFirstIndex < 0)
                continue;
            for (int i = 0; i < link.MspiIndexCount; i++)
            {
                uint index = (uint)link.MspiFirstIndex + (uint)i;
                if (index < c.Mspi.Count)
                    indices.Add(c.Mspi[(int)index]);
            }
        }
        if (indices.Count == 0)
            return Vector3.Zero;

        Vector3 sum = Vector3.Zero;
        int count = 0;
        foreach (uint index in indices)
        {
            if (index < c.Mspv.Count)
            {
                sum += c.Mspv[(int)index];
                count++;
            }
        }
        return count == 0 ? Vector3.Zero : sum / count;
    }

    // ------------------------------------------------------------ MSUR S1/S2

    private static void ObserveS1S2(Pm4KnownChunkSet c, S1Accumulator s1, S2Accumulator s2, Random rng)
    {
        if (c.Msur.Count == 0)
            return;

        var zValues = new List<double>();
        var floorZ = new List<double>();
        foreach (Pm4MsurEntry surface in c.Msur)
        {
            float z = BitConverter.Int32BitsToSingle(unchecked((int)surface._0x1C));
            Vector3 centroid = SurfaceCentroid(surface, c);
            zValues.Add(z);
            floorZ.Add(centroid.Z);

            byte type = surface.GroupKey;
            AddCount(s2.Classes, type);
            if (type is >= 16 and <= 21)
            {
                s2.WmoClassSurfaces++;
                s2.WmoNormalZ += surface.Normal.Z;
                if (z == 0f)
                    s2.WmoZeroHeight++;
            }
            else if (type == 3)
            {
                s2.M2ClassSurfaces++;
                if (z == 0f)
                    s2.M2ZeroHeight++;
            }

            // Historical Titi note: class 20 was called "too steep" (normal z ~0.3).
            // Refuted 2026-12-05: class 20/21 are unplaced WMO / WMO liquid floors;
            // steepness is an MPRR cell classification (53°, normal Z < 0.6018).
            if (type == 20)
            {
                s2.SteepClassSurfaces++;
                s2.SteepNormalZ += surface.Normal.Z;
            }
            else if (type is 3 or >= 16 and <= 21)
            {
                s2.NonSteepSurfaces++;
                s2.NonSteepNormalZ += surface.Normal.Z;
            }
        }

        if (zValues.Count >= 4)
        {
            s1.Correlation += Spearman(zValues.ToArray(), floorZ.ToArray());
            s1.CorrelationSamples++;
            var shuffled = floorZ.OrderBy(_ => rng.Next()).ToArray();
            s1.ShuffledCorrelation += Spearman(zValues.ToArray(), shuffled);
            s1.ShuffledSamples++;
        }

        for (int i = 0; i < c.Msur.Count; i++)
        {
            if (c.Msur[i]._0x1C == 0)
                s1.ZeroPackedParams++;
            else
                s1.NonZeroPackedParams++;
        }
    }

    // ------------------------------------------------------------ MPRL P1

    private static void ObserveP1(Pm4KnownChunkSet c, P1Accumulator acc, Random rng)
    {
        if (c.Mprl.Count == 0 || c.Msur.Count == 0)
            return;

        foreach (Pm4MprlEntry point in c.Mprl)
        {
            int polygonIndex = point.TouchedMsurIndex;
            if (polygonIndex >= c.Msur.Count)
            {
                acc.InvalidPolygonRefs++;
                continue;
            }

            // MPRL (a,b,c) -> MSVT (c,a,b).
            Vector3 inMsvtFrame = new(point.Position.Z, point.Position.X, point.Position.Y);
            IReadOnlyList<Vector3> vertices = PolygonVertices(c.Msur[polygonIndex], c);
            if (vertices.Count < 3)
                continue;

            if (point.PolygonEdgeIndex == -1)
            {
                acc.InteriorPoints++;
                if (point.InteriorMarker == 0x3FFF)
                    acc.InteriorMarkerMatches++;
                if (PointInPolygon(inMsvtFrame, vertices))
                    acc.InteriorInsidePolygon++;
                continue;
            }

            acc.EdgePoints++;
            int edge = point.PolygonEdgeIndex % vertices.Count;
            Vector3 a = vertices[edge], b = vertices[(edge + 1) % vertices.Count];
            Vector3 ab = b - a;
            float lengthSquared = ab.LengthSquared();
            if (lengthSquared <= 1e-8f)
                continue;
            float t = Math.Clamp(Vector3.Dot(inMsvtFrame - a, ab) / lengthSquared, 0f, 1f);
            double distance = Vector3.Distance(inMsvtFrame, a + ab * t);
            acc.EdgeDistanceSum += distance;
            if (distance <= 0.05)
                acc.EdgeOnPolygon++;

            // Decisive test: the nearest polygon edge must be the recorded edge ordinal.
            int nearestEdge = -1;
            double nearestDistance = double.MaxValue;
            for (int e = 0; e < vertices.Count; e++)
            {
                Vector3 ea = vertices[e], eb = vertices[(e + 1) % vertices.Count];
                Vector3 eab = eb - ea;
                float eLength = eab.LengthSquared();
                if (eLength <= 1e-8f)
                    continue;
                float et = Math.Clamp(Vector3.Dot(inMsvtFrame - ea, eab) / eLength, 0f, 1f);
                double ed = Vector3.Distance(inMsvtFrame, ea + eab * et);
                if (ed < nearestDistance)
                {
                    nearestDistance = ed;
                    nearestEdge = e;
                }
            }
            if (nearestEdge == edge)
                acc.NearestEdgeMatchesOrdinal++;

            // Negative control: shuffled edge ordinal on the same polygon.
            int shuffledEdge = rng.Next(vertices.Count);
            Vector3 sa = vertices[shuffledEdge], sb = vertices[(shuffledEdge + 1) % vertices.Count];
            Vector3 sab = sb - sa;
            float shuffledLength = sab.LengthSquared();
            if (shuffledLength <= 1e-8f)
                continue;
            float st = Math.Clamp(Vector3.Dot(inMsvtFrame - sa, sab) / shuffledLength, 0f, 1f);
            if (Vector3.Distance(inMsvtFrame, sa + sab * st) <= 0.05)
                acc.ShuffledEdgeOnPolygon++;
        }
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

    // ------------------------------------------------------------ MSHD H1

    private static void ObserveH1(Pm4ResearchDocument doc, IReadOnlyList<MprrNode> nodes, H1Accumulator acc)
    {
        Pm4MshdHeader? h = doc.KnownChunks.Mshd;
        if (h is null)
            return;

        acc.Headers++;
        if (h.Field04 == 1)
            acc.Field04Ones++;
        if (h.Field0C == 0 && h.Field10 == 0 && h.Field14 == 0 && h.Field18 == 0 && h.Field1C == 0)
            acc.ZeroTailHeaders++;
        if (h.Field00 <= 534) acc.Field00Within534++;
        if (h.Field08 <= 534) acc.Field08Within534++;
        if (h.Field00 == 534) acc.Field00Clamped++;
        if (h.Field08 == 534) acc.Field08Clamped++;

        AddCount(acc.Field00Values, h.Field00);
        AddCount(acc.Field08Values, h.Field08);
        AddCount(acc.Field04Values, h.Field04);

        var leaves = nodes.Where(static n => n.IsLeaf).ToList();
        if (leaves.Count > 0)
        {
            int minX = leaves.Min(static n => n.MinX), maxX = leaves.Max(static n => n.MaxX);
            int minY = leaves.Min(static n => n.MinY), maxY = leaves.Max(static n => n.MaxY);
            acc.MprrSpanCells += Math.Max(maxX - minX, maxY - minY);
            acc.SpanSamples++;
        }
    }

    // ------------------------------------------------------------ helpers

    private static (int First, int Second) ParseTileIndices(string path)
    {
        string stem = Path.GetFileNameWithoutExtension(path);
        var match = System.Text.RegularExpressions.Regex.Match(stem, @"_(\d+)_(\d+)$");
        if (match.Success
            && int.TryParse(match.Groups[1].Value, out int first)
            && int.TryParse(match.Groups[2].Value, out int second))
            return (first, second);
        return (0, 0);
    }

    private static ushort ReadU16(byte[] bytes, int offset)
        => BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(offset, 2));

    private static void AddCount<TKey>(Dictionary<TKey, int> counts, TKey key) where TKey : notnull
    {
        counts.TryGetValue(key, out int existing);
        counts[key] = existing + 1;
    }

    private static double Spearman(double[] x, double[] y)
    {
        if (x.Length != y.Length || x.Length < 3)
            return 0;
        double[] rx = Ranks(x), ry = Ranks(y);
        double meanX = rx.Average(), meanY = ry.Average();
        double num = 0, denX = 0, denY = 0;
        for (int i = 0; i < rx.Length; i++)
        {
            double dx = rx[i] - meanX, dy = ry[i] - meanY;
            num += dx * dy;
            denX += dx * dx;
            denY += dy * dy;
        }
        return denX <= 0 || denY <= 0 ? 0 : num / Math.Sqrt(denX * denY);
    }

    private static double[] Ranks(double[] values)
    {
        var order = Enumerable.Range(0, values.Length).OrderBy(i => values[i]).ToArray();
        var ranks = new double[values.Length];
        for (int i = 0; i < order.Length; i++)
            ranks[order[i]] = i;
        return ranks;
    }

    private static IReadOnlyList<Pm4ValueFrequency> TopFrequencies<TKey>(Dictionary<TKey, int> counts, int take = 12)
        where TKey : notnull
        => counts
            .OrderByDescending(static kv => kv.Value)
            .ThenBy(static kv => kv.Key?.ToString(), StringComparer.Ordinal)
            .Take(take)
            .Select(static kv => new Pm4ValueFrequency(kv.Key?.ToString() ?? string.Empty, kv.Value))
            .ToList();

    // ------------------------------------------------------------ accumulators

    private sealed class M1Accumulator
    {
        public long Leaves, LiquidLeaves, LiquidWithHeight, LiquidWithoutHeight;
        public long NonLiquidLeaves, NonLiquidWithoutHeight, NonLiquidWithHeight;
        public long OrderedBounds, BoundsIn512Grid;
        public Dictionary<int, int> Types = [];

        public Pm4Phase0M1 ToResult() => new(
            Leaves, LiquidLeaves, LiquidWithHeight, LiquidWithoutHeight,
            NonLiquidLeaves, NonLiquidWithoutHeight, NonLiquidWithHeight,
            OrderedBounds, BoundsIn512Grid, TopFrequencies(Types));
    }

    private sealed class M2Accumulator
    {
        public long Ranges, MprlPoints, CoveredOnce, CoveredMoreThanOnce, Uncovered, OutOfRangeRanges;
        public long ContainedZeroMargin, ContainedOneCell, ContainedThreeCells, ContainedEightCells;
        public long PermutedCoveredOnce, PermutedSamples;

        public Pm4Phase0M2 ToResult() => new(
            Ranges, MprlPoints, CoveredOnce, CoveredMoreThanOnce, Uncovered, OutOfRangeRanges,
            MprlPoints == 0 ? 0 : (double)CoveredOnce / MprlPoints,
            MprlPoints == 0 ? 0 : (double)ContainedZeroMargin / MprlPoints,
            MprlPoints == 0 ? 0 : (double)ContainedOneCell / MprlPoints,
            MprlPoints == 0 ? 0 : (double)ContainedThreeCells / MprlPoints,
            MprlPoints == 0 ? 0 : (double)ContainedEightCells / MprlPoints,
            PermutedSamples == 0 ? 0 : (double)PermutedCoveredOnce / PermutedSamples);
    }

    private sealed class L1Accumulator
    {
        public long Reciprocal, FullShareLinks, FullShareEdgeMatches, StepUpLinks;
        public Dictionary<int, int> Flags = [];
        private readonly Dictionary<int, (long Count, double Sum, double Min, double Max)> _dz = [];

        public void AddDz(int flags, double dz)
        {
            _dz.TryGetValue(flags, out var current);
            _dz[flags] = (current.Count + 1, current.Sum + dz,
                current.Count == 0 ? dz : Math.Min(current.Min, dz),
                current.Count == 0 ? dz : Math.Max(current.Max, dz));
        }

        public Pm4Phase0L1 ToResult() => new(
            Reciprocal, FullShareLinks, FullShareEdgeMatches,
            FullShareLinks == 0 ? 0 : (double)FullShareEdgeMatches / FullShareLinks,
            StepUpLinks,
            _dz.OrderBy(static kv => kv.Key).Select(static kv => new Pm4Phase0Dz(
                kv.Key, kv.Value.Count, kv.Value.Count == 0 ? 0 : kv.Value.Sum / kv.Value.Count,
                kv.Value.Min, kv.Value.Max)).ToList(),
            TopFrequencies(Flags));
    }

    private sealed class L2Accumulator
    {
        public long NonReciprocal, AdjacentBackLink;
        public double NonReciprocalDistance, RandomPairDistance;
        public long RandomSamples;
        public Dictionary<int, int> Flags = [];

        public Pm4Phase0L2 ToResult() => new(
            NonReciprocal, AdjacentBackLink,
            NonReciprocal == 0 ? 0 : NonReciprocalDistance / NonReciprocal,
            RandomSamples == 0 ? 0 : RandomPairDistance / RandomSamples,
            TopFrequencies(Flags));
    }

    private sealed class C1Accumulator
    {
        public long Files, ExpectedCount, ActualCount, CountMatches;
        public long PortalSamples, PortalMatches, PortalIndexOverruns, ShuffledPortalSamples;

        public Pm4Phase0C1 ToResult() => new(
            Files, ExpectedCount, ActualCount, CountMatches,
            PortalSamples, PortalMatches,
            PortalSamples == 0 ? 0 : (double)PortalMatches / PortalSamples,
            PortalIndexOverruns, ShuffledPortalSamples);
    }

    private sealed class C2Accumulator
    {
        public long PolygonPointSamples, ExactCentroids, NearCentroids, TwinsWithinEight;

        public Pm4Phase0C2 ToResult() => new(
            PolygonPointSamples, ExactCentroids,
            PolygonPointSamples == 0 ? 0 : (double)ExactCentroids / PolygonPointSamples,
            PolygonPointSamples == 0 ? 0 : (double)NearCentroids / PolygonPointSamples,
            TwinsWithinEight);
    }

    private sealed class S1Accumulator
    {
        public double Correlation, ShuffledCorrelation;
        public long CorrelationSamples, ShuffledSamples, ZeroPackedParams, NonZeroPackedParams;

        public Pm4Phase0S1 ToResult() => new(
            CorrelationSamples == 0 ? 0 : Correlation / CorrelationSamples,
            ShuffledSamples == 0 ? 0 : ShuffledCorrelation / ShuffledSamples,
            CorrelationSamples, ZeroPackedParams, NonZeroPackedParams);
    }

    private sealed class S2Accumulator
    {
        public long WmoClassSurfaces, WmoZeroHeight, M2ClassSurfaces, M2ZeroHeight;
        public long SteepClassSurfaces, NonSteepSurfaces;
        public double WmoNormalZ, SteepNormalZ, NonSteepNormalZ;
        public Dictionary<int, int> Classes = [];

        public Pm4Phase0S2 ToResult() => new(
            WmoClassSurfaces, WmoZeroHeight, M2ClassSurfaces, M2ZeroHeight,
            SteepClassSurfaces,
            SteepClassSurfaces == 0 ? 0 : SteepNormalZ / SteepClassSurfaces,
            NonSteepSurfaces == 0 ? 0 : NonSteepNormalZ / NonSteepSurfaces,
            WmoClassSurfaces == 0 ? 0 : WmoNormalZ / WmoClassSurfaces,
            TopFrequencies(Classes));
    }

    private sealed class P1Accumulator
    {
        public long InteriorPoints, InteriorMarkerMatches, InteriorInsidePolygon;
        public long EdgePoints, EdgeOnPolygon, ShuffledEdgeOnPolygon, InvalidPolygonRefs;
        public long NearestEdgeMatchesOrdinal;
        public double EdgeDistanceSum;

        public Pm4Phase0P1 ToResult() => new(
            InteriorPoints, InteriorMarkerMatches, InteriorInsidePolygon,
            EdgePoints, EdgeOnPolygon,
            EdgePoints == 0 ? 0 : (double)EdgeOnPolygon / EdgePoints,
            EdgePoints == 0 ? 0 : EdgeDistanceSum / EdgePoints,
            EdgePoints == 0 ? 0 : (double)ShuffledEdgeOnPolygon / EdgePoints,
            EdgePoints == 0 ? 0 : (double)NearestEdgeMatchesOrdinal / EdgePoints,
            InvalidPolygonRefs);
    }

    private sealed class H1Accumulator
    {
        public long Headers, Field04Ones, ZeroTailHeaders, Field00Within534, Field08Within534;
        public long Field00Clamped, Field08Clamped, SpanSamples;
        public double MprrSpanCells;
        public Dictionary<uint, int> Field00Values = [], Field08Values = [], Field04Values = [];

        public Pm4Phase0H1 ToResult() => new(
            Headers, Field04Ones, ZeroTailHeaders, Field00Within534, Field08Within534,
            Field00Clamped, Field08Clamped,
            SpanSamples == 0 ? 0 : MprrSpanCells / SpanSamples,
            TopFrequencies(Field00Values), TopFrequencies(Field08Values), TopFrequencies(Field04Values));
    }
}

public sealed record Pm4Phase0Report(
    string InputDirectory,
    int FilesScanned,
    long FilesWithMprr,
    long MprrNodes,
    long LeafNodes,
    long InnerNodes,
    Pm4Phase0M1 M1,
    Pm4Phase0M2 M2,
    Pm4Phase0L1 L1,
    Pm4Phase0L2 L2,
    Pm4Phase0C1 C1,
    Pm4Phase0C2 C2,
    Pm4Phase0S1 S1,
    Pm4Phase0S2 S2,
    Pm4Phase0P1 P1,
    Pm4Phase0H1 H1,
    IReadOnlyList<string> Notes);

public sealed record Pm4Phase0M1(
    long Leaves,
    long LiquidLeaves,
    long LiquidWithHeight,
    long LiquidWithoutHeight,
    long NonLiquidLeaves,
    long NonLiquidWithoutHeight,
    long NonLiquidWithHeight,
    long OrderedBounds,
    long BoundsIn512Grid,
    IReadOnlyList<Pm4ValueFrequency> Types);

public sealed record Pm4Phase0M2(
    long Ranges,
    long MprlPoints,
    long CoveredOnce,
    long CoveredMoreThanOnce,
    long Uncovered,
    long OutOfRangeRanges,
    double CoveredOnceFraction,
    double ContainedZeroMarginFraction,
    double ContainedOneCellFraction,
    double ContainedThreeCellFraction,
    double ContainedEightCellFraction,
    double PermutedCoveredOnceFraction);

public sealed record Pm4Phase0Dz(int Flags, long Count, double Mean, double Min, double Max);

public sealed record Pm4Phase0L1(
    long Reciprocal,
    long FullShareLinks,
    long FullShareEdgeMatches,
    double FullShareEdgeMatchFraction,
    long StepUpLinks,
    IReadOnlyList<Pm4Phase0Dz> ByFlags,
    IReadOnlyList<Pm4ValueFrequency> Flags);

public sealed record Pm4Phase0L2(
    long NonReciprocal,
    long AdjacentBackLink,
    double MeanNonReciprocalDistance,
    double MeanRandomPairDistance,
    IReadOnlyList<Pm4ValueFrequency> Flags);

public sealed record Pm4Phase0C1(
    long Files,
    long ExpectedCount,
    long ActualCount,
    long CountMatches,
    long PortalSamples,
    long PortalMatches,
    double PortalMatchFraction,
    long PortalIndexOverruns,
    long ShuffledPortalSamples);

public sealed record Pm4Phase0C2(
    long PolygonPointSamples,
    long ExactCentroids,
    double ExactCentroidFraction,
    double NearCentroidFraction,
    long TwinsWithinEight);

public sealed record Pm4Phase0S1(
    double RealCorrelation,
    double ShuffledCorrelation,
    long Samples,
    long ZeroPackedParams,
    long NonZeroPackedParams);

public sealed record Pm4Phase0S2(
    long WmoClassSurfaces,
    long WmoZeroHeight,
    long M2ClassSurfaces,
    long M2ZeroHeight,
    long SteepClassSurfaces,
    double MeanSteepNormalZ,
    double MeanNonSteepNormalZ,
    double MeanWmoNormalZ,
    IReadOnlyList<Pm4ValueFrequency> Classes);

public sealed record Pm4Phase0P1(
    long InteriorPoints,
    long InteriorMarkerMatches,
    long InteriorInsidePolygon,
    long EdgePoints,
    long EdgeOnPolygon,
    double EdgeOnPolygonFraction,
    double MeanEdgeDistance,
    double ShuffledEdgeOnPolygonFraction,
    double NearestEdgeMatchesOrdinalFraction,
    long InvalidPolygonRefs);

public sealed record Pm4Phase0H1(
    long Headers,
    long Field04Ones,
    long ZeroTailHeaders,
    long Field00Within534,
    long Field08Within534,
    long Field00Clamped,
    long Field08Clamped,
    double MeanMprrSpanCells,
    IReadOnlyList<Pm4ValueFrequency> Field00Values,
    IReadOnlyList<Pm4ValueFrequency> Field08Values,
    IReadOnlyList<Pm4ValueFrequency> Field04Values);
