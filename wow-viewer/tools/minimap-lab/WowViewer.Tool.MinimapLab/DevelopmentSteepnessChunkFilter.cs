using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.MinimapLab;

/// <summary>
/// Per-chunk steepness agreement between a target PM4's <c>MPRR</c> classification and donor ADT
/// <c>MCNR</c> normals. Steepness is the primary signal for Tier 2 donor patching: a whole-tile
/// donor that matches on average can still paste flat chunks onto steep target chunks (or vice
/// versa), producing visible seams. This filter selects each of the 256 ADT chunks independently
/// from the best steepness-matching era-ranked donor.
/// </summary>
public static class DevelopmentSteepnessChunkFilter
{
    public const int ChunksPerAxis = 16;
    public const int CellsPerChunk = MprrTerrainGrid.CellsPerChunk; // 32
    public const int CellsPerChunkSquared = CellsPerChunk * CellsPerChunk; // 1024
    public const int McnrNormalCount = 145;
    public const int McnrBytesPerNormal = 3;

    /// <summary>Agreement of one chunk's steep fraction between target and donor.</summary>
    /// <param name="Score">Similarity in [0, 1]: 1 - |target - donor|.</param>
    /// <param name="Delta">Absolute steep-fraction difference in [0, 1].</param>
    public readonly record struct ChunkSteepnessScore(float Score, float Delta)
    {
        /// <summary>True when the steep-fraction difference is within <paramref name="tolerance"/>.</summary>
        public bool Passes(float tolerance) => Delta <= tolerance + 1e-6f;
    }

    /// <summary>Deterministic per-chunk donor selection result.</summary>
    public sealed record ChunkSteepnessSelection(
        int[,] DonorIndex,
        float[,] Agreement,
        bool[,] Unmatched,
        int Agreed,
        int Swapped,
        int UnmatchedCount,
        float MeanAgreement)
    {
        public int TotalChunks => ChunksPerAxis * ChunksPerAxis;
    }

    /// <summary>
    /// Builds the 16x16 per-chunk steep fraction from a target PM4's <c>MPRR</c> quadtree, indexed
    /// by ADT chunk <c>(IndexX, IndexY)</c>. MPRR cell <c>(x, y)</c> maps to the ADT grid as
    /// <c>(511 - x, 511 - y)</c>, so MPRR chunk <c>(mx, my)</c> maps to ADT chunk
    /// <c>(15 - mx, 15 - my)</c>. Steep cells are <c>MprrTerrainCell.IsSteep</c>
    /// (<c>(TypeFlags & 0x05) == 0x05</c>); liquid leaves (<c>MprrBlock16.IsLiquid</c>, bit
    /// <c>0x08</c>) take precedence over steep in <c>Pm4MprrQuadtreeBuilder</c> and are therefore
    /// not counted as steep, matching the MPRR classification exactly.
    /// </summary>
    public static float[,] BuildTargetChunkSteepness(string pm4Path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pm4Path);
        IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseFile(pm4Path);
        MprrTerrainGrid grid = MprrTerrainGrid.Build(blocks);
        var steepByChunk = new float[ChunksPerAxis, ChunksPerAxis];

        for (int cy = 0; cy < ChunksPerAxis; cy++)
        {
            for (int cx = 0; cx < ChunksPerAxis; cx++)
            {
                int mprrChunkX = (ChunksPerAxis - 1) - cx;
                int mprrChunkY = (ChunksPerAxis - 1) - cy;
                int baseX = mprrChunkX * CellsPerChunk;
                int baseY = mprrChunkY * CellsPerChunk;
                int steep = 0;
                for (int y = 0; y < CellsPerChunk; y++)
                {
                    for (int x = 0; x < CellsPerChunk; x++)
                    {
                        if (grid[baseX + x, baseY + y].IsSteep)
                            steep++;
                    }
                }

                steepByChunk[cx, cy] = steep / (float)CellsPerChunkSquared;
            }
        }

        return steepByChunk;
    }

    /// <summary>
    /// Builds the 16x16 per-chunk steep fraction from a donor ADT's <c>MCNR</c> normals (145
    /// signed-byte triples per chunk, X/Y/Z; steep when <c>normal.Z < 0.601815f</c>, Titi's
    /// 53-degree limit used by <c>Pm4MprrQuadtreeBuilder</c>).
    /// </summary>
    public static float[,] BuildDonorChunkSteepness(LkAdtData donorAdt)
    {
        ArgumentNullException.ThrowIfNull(donorAdt);
        var steepByChunk = new float[ChunksPerAxis, ChunksPerAxis];
        foreach (LkMcnkData chunk in donorAdt.Chunks)
        {
            if ((uint)chunk.IndexX >= ChunksPerAxis || (uint)chunk.IndexY >= ChunksPerAxis)
                continue;

            byte[] normals = chunk.Normals;
            int count = Math.Min(McnrNormalCount, normals.Length / McnrBytesPerNormal);
            if (count == 0)
                continue;

            int steep = 0;
            for (int i = 0; i < count; i++)
            {
                float nz = unchecked((sbyte)normals[(i * McnrBytesPerNormal) + 2]) / 127f;
                if (MprrTerrainGrid.IsSteepNormalZ(nz))
                    steep++;
            }

            steepByChunk[chunk.IndexX, chunk.IndexY] = steep / (float)count;
        }

        return steepByChunk;
    }

    /// <summary>Computes steepness agreement in [0, 1] and a tolerance test for one chunk.</summary>
    public static ChunkSteepnessScore ChunkSteepnessAgreement(float target, float donor)
    {
        float delta = MathF.Abs(target - donor);
        return new ChunkSteepnessScore(Math.Clamp(1f - delta, 0f, 1f), delta);
    }

    /// <summary>
    /// Selects the best steepness-matching donor for each of the 256 chunks. Donors are supplied in
    /// era-ranked order (best first); ties are broken deterministically by donor rank (strictly
    /// greater agreement is required to replace an earlier donor). When no donor passes
    /// <paramref name="tolerance"/> for a chunk, donor 0 (the top-ranked donor) is kept and the
    /// chunk is recorded as <c>Unmatched</c> — no heights are invented.
    /// </summary>
    public static ChunkSteepnessSelection SelectChunksBySteepness(
        float[,] targetSteep,
        IReadOnlyList<float[,]> rankedDonorChunkFields,
        float tolerance)
    {
        ArgumentNullException.ThrowIfNull(targetSteep);
        ArgumentNullException.ThrowIfNull(rankedDonorChunkFields);
        if (rankedDonorChunkFields.Count == 0)
            throw new ArgumentException("At least one donor chunk field is required.", nameof(rankedDonorChunkFields));
        if (targetSteep.GetLength(0) != ChunksPerAxis || targetSteep.GetLength(1) != ChunksPerAxis)
            throw new ArgumentException($"Target steepness must be {ChunksPerAxis}x{ChunksPerAxis}.", nameof(targetSteep));
        foreach (float[,] field in rankedDonorChunkFields)
        {
            if (field.GetLength(0) != ChunksPerAxis || field.GetLength(1) != ChunksPerAxis)
                throw new ArgumentException($"Donor steepness must be {ChunksPerAxis}x{ChunksPerAxis}.", nameof(rankedDonorChunkFields));
        }

        var donorIndex = new int[ChunksPerAxis, ChunksPerAxis];
        var agreement = new float[ChunksPerAxis, ChunksPerAxis];
        var unmatched = new bool[ChunksPerAxis, ChunksPerAxis];
        int agreed = 0, swapped = 0, unmatchedCount = 0;
        double agreementSum = 0;

        for (int cy = 0; cy < ChunksPerAxis; cy++)
        {
            for (int cx = 0; cx < ChunksPerAxis; cx++)
            {
                float target = targetSteep[cx, cy];
                int bestDonor = 0;
                float bestScore = -1f;
                for (int d = 0; d < rankedDonorChunkFields.Count; d++)
                {
                    ChunkSteepnessScore score = ChunkSteepnessAgreement(target, rankedDonorChunkFields[d][cx, cy]);
                    if (score.Passes(tolerance) && score.Score > bestScore)
                    {
                        bestScore = score.Score;
                        bestDonor = d;
                    }
                }

                donorIndex[cx, cy] = bestDonor;
                if (bestScore < 0f)
                {
                    unmatched[cx, cy] = true;
                    unmatchedCount++;
                    agreement[cx, cy] = ChunkSteepnessAgreement(target, rankedDonorChunkFields[0][cx, cy]).Score;
                }
                else
                {
                    agreement[cx, cy] = bestScore;
                    if (bestDonor == 0)
                        agreed++;
                    else
                        swapped++;
                }

                agreementSum += agreement[cx, cy];
            }
        }

        return new ChunkSteepnessSelection(
            donorIndex,
            agreement,
            unmatched,
            agreed,
            swapped,
            unmatchedCount,
            (float)(agreementSum / (ChunksPerAxis * ChunksPerAxis)));
    }
}
