using System.Buffers.Binary;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// Regression for the "spike terrain" defect (fixed 2026-12-12): the ghost-tile Coons field
/// (<see cref="MuseumPm4MapMerger.BuildNeighbourField"/>) sampled neighbour edge arrays at
/// mixed-parity dense cells that <c>BuildCoarseField</c> never writes (MCVT vertices exist only at
/// even/even and odd/odd). Those samples read the array default 0, so every odd/odd interior cell —
/// exactly where the inner-layer MCVT vertices are sampled — blended four zeros and the ghost
/// writer stored <c>0 − baseHeight</c> into all 64 inner MCVT vertices of every chunk. The rendered
/// mesh was a curtain of vertical spikes. The fix marks unwritten cells NaN and interpolates
/// mixed-parity edge samples from their same-parity neighbours.
/// </summary>
public sealed class GhostCoonsMixedParityTests
{
    [Fact]
    public void NeighbourField_OddOddCells_UseInterpolatedEdgeValues_NotZeros()
    {
        string dir = Path.Combine(Path.GetTempPath(), "ghost-coons-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            // Neighbour directly north of the ghost tile (5,5): supplies the ghost's row-0 edge.
            string neighbourPath = Path.Combine(dir, "development_5_4.adt");
            File.WriteAllBytes(neighbourPath, MakeNeighbourAdt(neighbourPath));

            var tiles = new Dictionary<(int X, int Y), string> { [(5, 4)] = neighbourPath };
            float[,] field = MuseumPm4MapMerger.BuildNeighbourField(tiles, 5, 5);

            // The neighbour's real outer-vertex heights on its row 256: 228 + x (even x).
            // Mixed-parity edge samples (odd x) must be the average of their even neighbours.
            Assert.Equal(229f, field[0, 1], 3f);   // was 0 before the fix
            Assert.Equal(233f, field[0, 5], 3f);

            // Odd/odd interior cells inherit the (only) edge value; they must never be 0.
            Assert.Equal(229f, field[1, 1], 3f);   // was 0 before the fix — the spike source
            Assert.Equal(231f, field[128, 3], 3f); // (north[2] + north[4]) / 2

            // Even/even interior cells keep the real neighbour value.
            Assert.Equal(230f, field[64, 2], 3f);

            // Edges with no neighbour stay UNKNOWN (NaN), never a silent 0.
            Assert.True(float.IsNaN(field[256, 128]));
            Assert.True(float.IsNaN(field[128, 256]));
            Assert.True(float.IsNaN(field[64, 0])); // west boundary, no west neighbour
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void NeighbourField_MissingNeighbourInterior_IsNaN_AndGhostWriterFallsBack()
    {
        // With no neighbours at all the interior is NaN, which WriteGhostTile converts to the
        // liquid/IDW fallback instead of writing 0-height inner vertices.
        float[,] field = MuseumPm4MapMerger.BuildNeighbourField(
            new Dictionary<(int X, int Y), string>(), 5, 5);

        Assert.True(float.IsNaN(field[0, 0]));
        Assert.True(float.IsNaN(field[128, 128]));
    }

    /// <summary>
    /// Builds a real LK ADT via <see cref="LkAdtWriter"/> whose absolute heights are
    /// <c>100 + x + 0.5y</c> — non-zero everywhere, so any 0 in the Coons field is a defect.
    /// </summary>
    private static byte[] MakeNeighbourAdt(string path)
    {
        var heights = new float[257 * 257];
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                heights[(y * 257) + x] = 100f + x + (y * 0.5f);

        byte[] adt = LkAdtWriter.Build(BlankAdtFactory.CreateBlank("development", 5, 4));
        return AdtTerrainWriter.ApplyHeightmap(adt, path, heights);
    }
}
