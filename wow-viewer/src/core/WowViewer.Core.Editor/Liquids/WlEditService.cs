using System.Numerics;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Editor.Liquids;

/// <summary>Edge selector for WL* weld operations. Axial edges are slots 12..15 (Exp W1).</summary>
[Flags]
public enum WlEdgeMask
{
    None = 0,
    South = 1 << 0,
    East = 1 << 1,
    North = 1 << 2,
    West = 1 << 3,
    All = South | East | North | West
}

/// <summary>Options for a Weld operation.</summary>
/// <param name="SnapTolerance">Maximum XY/Z distance at which two edge vertices are treated as shared.</param>
/// <param name="Edges">Axial edges eligible for welding.</param>
public sealed record WlWeldOptions(float SnapTolerance = 0.1f, WlEdgeMask Edges = WlEdgeMask.All);

/// <summary>A reversible change to one WL* block: vertices and weld links before/after an edit.</summary>
public sealed class WlEditDelta
{
    public WlEditDelta(int blockIndex, WlBlockRecord block)
    {
        BlockIndex = blockIndex;
        BeforeVertices = (Vector3[])block.Vertices.Clone();
        BeforeLinks = (WlWeldLink[])block.WeldLinks.Clone();
    }

    public int BlockIndex { get; }
    public Vector3[] BeforeVertices { get; }
    public WlWeldLink[] BeforeLinks { get; }
    public Vector3[] AfterVertices { get; } = new Vector3[16];
    public WlWeldLink[] AfterLinks { get; } = new WlWeldLink[16];

    public void CaptureAfter(WlBlockRecord block)
    {
        Array.Copy(block.Vertices, AfterVertices, Math.Min(block.Vertices.Length, AfterVertices.Length));
        Array.Copy(block.WeldLinks, AfterLinks, Math.Min(block.WeldLinks.Length, AfterLinks.Length));
    }

    public void Apply(WlFileDocument document, bool after)
    {
        WlBlockRecord block = document.Blocks[BlockIndex];
        Vector3[] vertices = after ? AfterVertices : BeforeVertices;
        WlWeldLink[] links = after ? AfterLinks : BeforeLinks;
        Array.Copy(vertices, block.Vertices, Math.Min(vertices.Length, block.Vertices.Length));
        Array.Copy(links, block.WeldLinks, Math.Min(links.Length, block.WeldLinks.Length));
    }
}

/// <summary>One welded seam, exposed for overlay visualization in the workbench.</summary>
public sealed record WlWeldSeam(
    int BlockIndex,
    int Slot,
    int NeighborBlockIndex,
    uint SubIndex,
    Vector3 Midpoint);

/// <summary>
/// Pure domain logic for WoWEdit-style WL* welding, height editing and undo/redo.
/// No GL, ImGui or viewer types are referenced; binary write-back uses <see cref="WlFileWriter"/>.
/// </summary>
public sealed class WlEditService
{
    private readonly Stack<List<WlEditDelta>> _undo = new();
    private readonly Stack<List<WlEditDelta>> _redo = new();

    public WlFileDocument? Document { get; private set; }
    public string? SourcePath { get; private set; }
    public bool CanUndo => _undo.Count > 0;
    public bool CanRedo => _redo.Count > 0;
    public int UndoDepth => _undo.Count;
    public int RedoDepth => _redo.Count;

    public void Load(WlFileDocument document, string? sourcePath = null)
    {
        ArgumentNullException.ThrowIfNull(document);
        Document = document;
        SourcePath = sourcePath;
        _undo.Clear();
        _redo.Clear();
    }

    /// <summary>
    /// Snaps coincident axial-edge vertices of the selected blocks together and writes reciprocal
    /// weld links into <c>Data[0..63]</c>. Slot mapping follows Exp W1: 12=S, 13=E, 14=N, 15=W.
    /// </summary>
    /// <returns>Number of welded block pairs.</returns>
    public int WeldBlocks(WlFileDocument doc, IReadOnlyList<int> blockIndices, WlWeldOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(doc);
        ArgumentNullException.ThrowIfNull(blockIndices);
        WlWeldOptions effective = options ?? new WlWeldOptions();
        if (effective.SnapTolerance < 0f || !float.IsFinite(effective.SnapTolerance))
            throw new ArgumentOutOfRangeException(nameof(options), "SnapTolerance must be finite and non-negative.");

        var selected = blockIndices
            .Where(i => i >= 0 && i < doc.Blocks.Count)
            .Distinct()
            .OrderBy(i => i)
            .ToList();
        if (selected.Count < 2)
            return 0;

        var deltas = new Dictionary<int, WlEditDelta>();
        int welds = 0;

        for (int a = 0; a < selected.Count; a++)
        {
            for (int b = a + 1; b < selected.Count; b++)
            {
                int leftIndex = selected[a];
                int rightIndex = selected[b];
                WlBlockRecord left = doc.Blocks[leftIndex];
                WlBlockRecord right = doc.Blocks[rightIndex];

                for (int edge = 0; edge < 4; edge++)
                {
                    WlEdgeMask mask = EdgeMask(edge);
                    if ((effective.Edges & mask) == 0)
                        continue;

                    int opposite = (edge + 2) % 4;
                    var matched = new List<(int position, Vector3 midpoint)>();
                    for (int position = 0; position < 4; position++)
                    {
                        Vector3 leftVertex = left.Vertices[VertexIndex(edge, position)];
                        Vector3 rightVertex = right.Vertices[VertexIndex(opposite, position)];
                        float distance = Vector3.Distance(leftVertex, rightVertex);
                        if (distance > effective.SnapTolerance)
                            continue;

                        matched.Add((position, (leftVertex + rightVertex) * 0.5f));
                    }

                    // Require at least two coincident edge vertices so a single shared corner
                    // cannot be mistaken for a full axial weld.
                    if (matched.Count < 2)
                        continue;

                    WlEditDelta leftDelta = GetOrCreateDelta(deltas, doc, leftIndex);
                    WlEditDelta rightDelta = GetOrCreateDelta(deltas, doc, rightIndex);
                    foreach ((int position, Vector3 midpoint) in matched)
                    {
                        left.Vertices[VertexIndex(edge, position)] = midpoint;
                        right.Vertices[VertexIndex(opposite, position)] = midpoint;
                    }

                    uint subIndex = (uint)matched[0].position;
                    left.WeldLinks[12 + edge] = new WlWeldLink(rightIndex, subIndex);
                    right.WeldLinks[12 + opposite] = new WlWeldLink(leftIndex, subIndex);
                    welds++;
                }
            }
        }

        Commit(doc, deltas);
        return welds;
    }

    /// <summary>
    /// Clears weld links for the selected blocks and their reciprocal neighbours. A null
    /// <paramref name="edges"/> clears all 16 slots; otherwise only the selected axial edges.
    /// </summary>
    public int UnweldBlocks(WlFileDocument doc, IReadOnlyList<int> blockIndices, WlEdgeMask? edges = null)
    {
        ArgumentNullException.ThrowIfNull(doc);
        ArgumentNullException.ThrowIfNull(blockIndices);

        var deltas = new Dictionary<int, WlEditDelta>();
        int cleared = 0;

        foreach (int blockIndex in blockIndices)
        {
            if (blockIndex < 0 || blockIndex >= doc.Blocks.Count)
                continue;

            WlBlockRecord block = doc.Blocks[blockIndex];
            for (int slot = 0; slot < 16; slot++)
            {
                if (edges is not null && slot >= 12 && (edges.Value & EdgeMask(slot - 12)) == 0)
                    continue;

                WlWeldLink link = block.WeldLinks[slot];
                if (link.IsUnwelded)
                    continue;

                GetOrCreateDelta(deltas, doc, blockIndex);
                block.WeldLinks[slot] = WlWeldLink.Unwelded;
                cleared++;

                int neighborIndex = link.NeighborBlockIndex;
                if (neighborIndex < 0 || neighborIndex >= doc.Blocks.Count)
                    continue;

                WlBlockRecord neighbor = doc.Blocks[neighborIndex];
                int reciprocalSlot = FindReciprocalSlot(neighbor, blockIndex, slot, link.SubIndex);
                if (reciprocalSlot < 0)
                    continue;

                GetOrCreateDelta(deltas, doc, neighborIndex);
                neighbor.WeldLinks[reciprocalSlot] = WlWeldLink.Unwelded;
                cleared++;
            }
        }

        Commit(doc, deltas);
        return cleared;
    }

    /// <summary>
    /// Sets a block's mean Z to <paramref name="newZ"/>. When <paramref name="propagateWelded"/>
    /// is true the same delta is applied recursively across welded neighbours.
    /// </summary>
    public int SetBlockHeight(WlFileDocument doc, int blockIndex, float newZ, bool propagateWelded = true)
    {
        ArgumentNullException.ThrowIfNull(doc);
        if (blockIndex < 0 || blockIndex >= doc.Blocks.Count)
            throw new ArgumentOutOfRangeException(nameof(blockIndex));
        if (!float.IsFinite(newZ))
            throw new ArgumentOutOfRangeException(nameof(newZ));

        WlBlockRecord origin = doc.Blocks[blockIndex];
        float current = origin.Vertices.Average(static v => v.Z);
        float delta = newZ - current;
        if (MathF.Abs(delta) <= 1e-6f)
            return 0;

        var deltas = new Dictionary<int, WlEditDelta>();
        var visited = new HashSet<int>();
        var queue = new Queue<int>();
        queue.Enqueue(blockIndex);
        visited.Add(blockIndex);

        while (queue.Count > 0)
        {
            int index = queue.Dequeue();
            WlBlockRecord block = doc.Blocks[index];
            WlEditDelta edit = GetOrCreateDelta(deltas, doc, index);
            for (int v = 0; v < block.Vertices.Length; v++)
            {
                Vector3 vertex = block.Vertices[v];
                block.Vertices[v] = new Vector3(vertex.X, vertex.Y, vertex.Z + delta);
            }

            if (!propagateWelded)
                continue;

            for (int slot = 12; slot < 16; slot++)
            {
                int neighborIndex = block.WeldLinks[slot].NeighborBlockIndex;
                if (neighborIndex < 0 || neighborIndex >= doc.Blocks.Count || !visited.Add(neighborIndex))
                    continue;
                queue.Enqueue(neighborIndex);
            }
        }

        Commit(doc, deltas);
        return deltas.Count;
    }

    /// <summary>Returns all non-unwelded weld links for overlay seam visualization.</summary>
    public IReadOnlyList<WlWeldSeam> GetWeldSeams(WlFileDocument doc)
    {
        ArgumentNullException.ThrowIfNull(doc);
        var seams = new List<WlWeldSeam>();
        for (int index = 0; index < doc.Blocks.Count; index++)
        {
            WlBlockRecord block = doc.Blocks[index];
            for (int slot = 0; slot < 16; slot++)
            {
                WlWeldLink link = block.WeldLinks[slot];
                if (link.IsUnwelded || link.NeighborBlockIndex < 0 || link.NeighborBlockIndex >= doc.Blocks.Count)
                    continue;

                Vector3 midpoint = slot >= 12 && link.SubIndex < 4
                    ? (block.Vertices[VertexIndex(slot - 12, (int)link.SubIndex)]
                       + doc.Blocks[link.NeighborBlockIndex].Vertices[VertexIndex((slot - 12 + 2) % 4, (int)link.SubIndex)]) * 0.5f
                    : block.WorldPosition;
                seams.Add(new WlWeldSeam(index, slot, link.NeighborBlockIndex, link.SubIndex, midpoint));
            }
        }

        return seams;
    }

    public bool Undo()
    {
        if (_undo.Count == 0 || Document is null)
            return false;

        List<WlEditDelta> batch = _undo.Pop();
        for (int i = batch.Count - 1; i >= 0; i--)
            batch[i].Apply(Document, after: false);
        _redo.Push(batch);
        return true;
    }

    public bool Redo()
    {
        if (_redo.Count == 0 || Document is null)
            return false;

        List<WlEditDelta> batch = _redo.Pop();
        foreach (WlEditDelta delta in batch)
            delta.Apply(Document, after: true);
        _undo.Push(batch);
        return true;
    }

    /// <summary>Writes the current document back to <paramref name="path"/> byte-accurately.</summary>
    public void Save(string path)
    {
        if (Document is null)
            throw new InvalidOperationException("No WL* document is loaded.");
        WlFileWriter.Write(path, Document);
        SourcePath = path;
    }

    private static WlEditDelta GetOrCreateDelta(Dictionary<int, WlEditDelta> deltas, WlFileDocument doc, int index)
    {
        if (!deltas.TryGetValue(index, out WlEditDelta? delta))
        {
            delta = new WlEditDelta(index, doc.Blocks[index]);
            deltas.Add(index, delta);
        }

        return delta;
    }

    private void Commit(WlFileDocument doc, Dictionary<int, WlEditDelta> deltas)
    {
        if (deltas.Count == 0)
            return;

        var batch = new List<WlEditDelta>(deltas.Count);
        foreach (WlEditDelta delta in deltas.Values.OrderBy(static d => d.BlockIndex))
        {
            delta.CaptureAfter(doc.Blocks[delta.BlockIndex]);
            batch.Add(delta);
        }

        _undo.Push(batch);
        _redo.Clear();
    }

    private static int FindReciprocalSlot(WlBlockRecord neighbor, int sourceIndex, int sourceSlot, uint subIndex)
    {
        if (sourceSlot >= 12)
        {
            int opposite = (sourceSlot - 12 + 2) % 4;
            int slot = 12 + opposite;
            WlWeldLink link = neighbor.WeldLinks[slot];
            return link.NeighborBlockIndex == sourceIndex && link.SubIndex == subIndex ? slot : -1;
        }

        for (int slot = 0; slot < 16; slot++)
        {
            WlWeldLink link = neighbor.WeldLinks[slot];
            if (link.NeighborBlockIndex == sourceIndex && link.SubIndex == subIndex)
                return slot;
        }

        return -1;
    }

    /// <summary>Vertex index for an edge (0=S,1=E,2=N,3=W) and position 0..3 (Exp W1 convention).</summary>
    private static int VertexIndex(int edge, int position) => edge switch
    {
        0 => position,
        1 => (position * 4) + 3,
        2 => 12 + position,
        _ => position * 4
    };

    private static WlEdgeMask EdgeMask(int edge) => edge switch
    {
        0 => WlEdgeMask.South,
        1 => WlEdgeMask.East,
        2 => WlEdgeMask.North,
        3 => WlEdgeMask.West,
        _ => WlEdgeMask.None
    };
}
