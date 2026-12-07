using System.Numerics;
using WowViewer.Core.IO.Dbc;
using WowViewer.Core.Runtime.DetailDoodads;

namespace WowViewer.Core.Tests.DetailDoodads;

/// <summary>
/// Spec 259 ground-effects performance fix. These tests lock in the pure decisions that
/// <c>GroundEffectSceneService.Render()</c> now delegates to: loaded-only path selection,
/// squared-distance rejection, the 25-unit fade band, and instance matrix composition.
/// They are headless by design — no GL, no asset manager, no client run.
/// </summary>
public sealed class GroundEffectRenderPolicyTests
{
    // ---- SelectRenderPath -------------------------------------------------------------

    [Fact]
    public void SelectRenderPath_NotLoaded_DefersLoad_EvenWhenGpuIsSupported()
    {
        Assert.Equal(
            GroundEffectRenderPath.DeferredLoad,
            GroundEffectRenderPolicy.SelectRenderPath(modelLoaded: false, supportsGpuInstancedOpaque: true));
    }

    [Fact]
    public void SelectRenderPath_NotLoaded_DefersLoad_WhenGpuIsUnsupported()
    {
        Assert.Equal(
            GroundEffectRenderPath.DeferredLoad,
            GroundEffectRenderPolicy.SelectRenderPath(modelLoaded: false, supportsGpuInstancedOpaque: false));
    }

    [Fact]
    public void SelectRenderPath_LoadedWithGpuSupport_UsesGpuInstanced()
    {
        Assert.Equal(
            GroundEffectRenderPath.GpuInstanced,
            GroundEffectRenderPolicy.SelectRenderPath(modelLoaded: true, supportsGpuInstancedOpaque: true));
    }

    [Fact]
    public void SelectRenderPath_LoadedWithoutGpuSupport_UsesPerInstanceFallback()
    {
        Assert.Equal(
            GroundEffectRenderPath.PerInstanceFallback,
            GroundEffectRenderPolicy.SelectRenderPath(modelLoaded: true, supportsGpuInstancedOpaque: false));
    }

    // ---- IsWithinDistance -------------------------------------------------------------

    [Fact]
    public void IsWithinDistance_AdmitsInsideAndBoundary_RejectsOutside()
    {
        Vector3 camera = Vector3.Zero;
        const float maxDistance = 10.0f;

        Assert.True(GroundEffectRenderPolicy.IsWithinDistance(camera, new Vector3(0, 0, 5), maxDistance));
        Assert.True(GroundEffectRenderPolicy.IsWithinDistance(camera, new Vector3(10, 0, 0), maxDistance));
        Assert.False(GroundEffectRenderPolicy.IsWithinDistance(camera, new Vector3(10.01f, 0, 0), maxDistance));
    }

    [Fact]
    public void IsWithinDistance_UsesSquaredDistance_NotPerAxisOrManhattan()
    {
        Vector3 camera = Vector3.Zero;
        const float maxDistance = 10.0f;

        // (6, 8, 0) has squared distance 100 exactly: admitted at the boundary even though
        // each axis is inside. (6.1, 8, 0) has squared distance 100.61: rejected.
        Assert.True(GroundEffectRenderPolicy.IsWithinDistance(camera, new Vector3(6, 8, 0), maxDistance));
        Assert.False(GroundEffectRenderPolicy.IsWithinDistance(camera, new Vector3(6.1f, 8, 0), maxDistance));

        // Manhattan distance 12 > 10 but Euclidean distance ~8.49 < 10: Euclidean wins.
        Assert.True(GroundEffectRenderPolicy.IsWithinDistance(camera, new Vector3(6, 6, 0), maxDistance));
    }

    // ---- ComputeFade ------------------------------------------------------------------

    [Fact]
    public void ComputeFade_InsideFadeStart_AndAtFadeStart_IsOne()
    {
        const float fadeStart = 95.0f;
        const float maxDistance = 120.0f;

        Assert.Equal(1.0f, GroundEffectRenderPolicy.ComputeFade(50.0f, fadeStart, maxDistance), 5);
        Assert.Equal(1.0f, GroundEffectRenderPolicy.ComputeFade(fadeStart, fadeStart, maxDistance), 5);
    }

    [Fact]
    public void ComputeFade_MidwayThroughFadeBand_IsOneHalf()
    {
        // Real viewer defaults: distance 120, fadeStart = Max(10, 120 - 25) = 95, span 25.
        float fade = GroundEffectRenderPolicy.ComputeFade(107.5f, 95.0f, 120.0f);
        Assert.Equal(0.5f, fade, 5);
    }

    [Fact]
    public void ComputeFade_AtAndBeyondMaxDistance_IsZeroAndClamped()
    {
        const float fadeStart = 95.0f;
        const float maxDistance = 120.0f;

        Assert.Equal(0.0f, GroundEffectRenderPolicy.ComputeFade(maxDistance, fadeStart, maxDistance), 5);
        Assert.Equal(0.0f, GroundEffectRenderPolicy.ComputeFade(500.0f, fadeStart, maxDistance), 5);
    }

    [Fact]
    public void ComputeFade_DegenerateSpans_StayFiniteAndInRange()
    {
        // The viewer's UI clamps distance to 30–300, so these are unreachable in normal use.
        // They must still not produce NaN/Infinity if a caller sets the value directly.
        float zeroSpan = GroundEffectRenderPolicy.ComputeFade(130.0f, 120.0f, 120.0f);
        float negativeSpan = GroundEffectRenderPolicy.ComputeFade(20.0f, 10.0f, -5.0f);

        Assert.True(float.IsFinite(zeroSpan));
        Assert.True(float.IsFinite(negativeSpan));
        Assert.InRange(zeroSpan, 0.0f, 1.0f);
        Assert.InRange(negativeSpan, 0.0f, 1.0f);
    }

    // ---- AdmitInstances ----------------------------------------------------------------

    [Fact]
    public void AdmitInstances_MixedList_AdmitsOnlyInside_WithCorrectFadeAndMatrix()
    {
        Vector3 camera = Vector3.Zero;
        const float maxDistance = 10.0f;
        const float fadeStart = 5.0f;

        Quaternion quarterTurnZ = Quaternion.CreateFromAxisAngle(Vector3.UnitZ, MathF.PI / 2.0f);
        var instances = new[]
        {
            MakeInstance(new Vector3(0, 0, 0), scale: 2.0f),                       // fade 1, scale 2
            MakeInstance(new Vector3(0, 0, 7.5f), orientation: quarterTurnZ),      // fade 0.5, rotated
            MakeInstance(new Vector3(0, 0, 11)),                                   // outside: rejected
            MakeInstance(new Vector3(0, 0, 10)),                                   // boundary: fade 0
        };

        var output = new List<(Matrix4x4 Matrix, float Fade)>();
        int admitted = GroundEffectRenderPolicy.AdmitInstances(
            instances, camera, maxDistance, fadeStart, output);

        Assert.Equal(3, admitted);
        Assert.Equal(3, output.Count);

        // First instance: scale 2, no translation, fully opaque.
        Assert.Equal(1.0f, output[0].Fade, 5);
        Assert.Equal(2.0f, output[0].Matrix.M11, 5);
        Assert.Equal(0.0f, output[0].Matrix.M43, 5);

        // Second instance: 90-degree Z rotation, translation 7.5, halfway through fade band.
        Assert.Equal(0.5f, output[1].Fade, 5);
        Assert.Equal(7.5f, output[1].Matrix.M43, 5);
        Assert.Equal(0.0f, output[1].Matrix.M11, 4); // cos(90deg)
        Assert.Equal(1.0f, output[1].Matrix.M12, 4); // sin(90deg)

        // Fourth instance: exactly at max distance, fully faded but still admitted.
        Assert.Equal(0.0f, output[2].Fade, 5);
        Assert.Equal(10.0f, output[2].Matrix.M43, 5);
    }

    [Fact]
    public void AdmitInstances_EmptyList_ReturnsZeroAndLeavesOutputUntouched()
    {
        var output = new List<(Matrix4x4 Matrix, float Fade)>();

        int admitted = GroundEffectRenderPolicy.AdmitInstances(
            Array.Empty<DetailDoodadInstance>(), Vector3.Zero, 120.0f, 95.0f, output);

        Assert.Equal(0, admitted);
        Assert.Empty(output);
    }

    [Fact]
    public void AdmitInstances_AllOutside_ReturnsZero()
    {
        var instances = new[]
        {
            MakeInstance(new Vector3(0, 0, 121)),
            MakeInstance(new Vector3(200, 0, 0)),
        };
        var output = new List<(Matrix4x4 Matrix, float Fade)>();

        int admitted = GroundEffectRenderPolicy.AdmitInstances(
            instances, Vector3.Zero, 120.0f, 95.0f, output);

        Assert.Equal(0, admitted);
        Assert.Empty(output);
    }

    // ---- Static regression guard ------------------------------------------------------

    /// <summary>
    /// The viewer is a net10.0-windows WinExe with no test project, and Core tests target
    /// net10.0, so the viewer cannot be referenced from here. This text-level guard is the
    /// cheapest way to catch a silent revert of the perf fix: it fails if the synchronous
    /// GetMdx call returns or if the loaded-only query, deferred queue, GPU batch or policy
    /// wiring disappears. It proves source shape only — never runtime, visual or FPS.
    /// </summary>
    [Fact]
    public void GroundEffectSceneService_SourceGuard_RetainsPerfFixAndPolicyWiring()
    {
        string sourcePath = Path.Combine(
            FindWowViewerRoot(),
            "src", "viewer", "WoWViewer", "Workbench", "Services", "GroundEffects",
            "GroundEffectSceneService.cs");

        Assert.True(File.Exists(sourcePath), $"Missing viewer source: {sourcePath}");
        string source = File.ReadAllText(sourcePath);

        // The regression itself must stay gone.
        Assert.DoesNotContain("assetManager.GetMdx(", source);

        // All three parts of the fix must remain.
        Assert.Contains("TryGetLoadedMdx", source);
        Assert.Contains("QueueMdxLoad", source);
        Assert.Contains("BeginGpuInstanceBatch", source);

        // The pure policy must remain the authority for path, distance and fade decisions.
        Assert.Contains("GroundEffectRenderPolicy.SelectRenderPath", source);
        Assert.Contains("GroundEffectRenderPolicy.IsWithinDistance", source);
        Assert.Contains("GroundEffectRenderPolicy.ComputeFade", source);
    }

    private static DetailDoodadInstance MakeInstance(
        Vector3 position,
        float scale = 1.0f,
        Quaternion? orientation = null,
        string? modelPath = "test.mdx") =>
        new(
            position,
            orientation ?? Quaternion.Identity,
            scale,
            ColorBgra: 0,
            DoodadId: 0,
            FileDataId: null,
            ModelPath: modelPath,
            Flags: GroundEffectDoodadFlags.None);

    private static string FindWowViewerRoot()
    {
        string? current = AppContext.BaseDirectory;
        while (!string.IsNullOrWhiteSpace(current))
        {
            if (File.Exists(Path.Combine(current, "WowViewer.slnx")))
                return current;

            current = Directory.GetParent(current)?.FullName;
        }

        throw new DirectoryNotFoundException(
            "Could not locate the wow-viewer workspace root from the test context.");
    }
}
