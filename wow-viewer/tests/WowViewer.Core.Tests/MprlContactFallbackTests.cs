using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.Tests;

/// <summary>Spec 305 A3: MPRL contacts are step-height samples, not arbitrary ground samples.</summary>
public sealed class MprlContactFallbackTests
{
    [Fact]
    public void FallbackResidualIsBoundedToStepHeight()
    {
        // One extreme contact at tile centre must not drag the dense field more than ±1.6 yd.
        var contacts = new[] { new System.Numerics.Vector3(50f * 533.33333f / 256f, 0f, 500f) };
        var resolver = HybridTerrainHeightResolver.FromFallback(null, contacts, 0, 0);

        for (int y = 0; y < 257; y++)
        {
            for (int x = 0; x < 257; x++)
            {
                float z = resolver.SampleDense(x, y);
                Assert.True(float.IsFinite(z));
                // Base is the mean contact Z (500); the step residual is bounded around it.
                Assert.InRange(z, 500f - 1.6f, 500f + 1.5f);
            }
        }
    }

    [Fact]
    public void FallbackWithoutContactsIsFlat()
    {
        var resolver = HybridTerrainHeightResolver.FromFallback(null, [], 0, 0);
        for (int y = 0; y < 257; y++)
            for (int x = 0; x < 257; x++)
                Assert.Equal(0f, resolver.SampleDense(x, y), 4);
    }
}
