using System.Numerics;

namespace WowViewer.Core.Runtime.DetailDoodads;

/// <summary>
/// The three mutually exclusive render paths available to a ground-effect model batch.
/// </summary>
public enum GroundEffectRenderPath
{
    /// <summary>Model is resident and supports the opaque GPU-instancing contract.</summary>
    GpuInstanced,

    /// <summary>Model is resident but must keep the original per-instance submission path.</summary>
    PerInstanceFallback,

    /// <summary>Model is not resident; queue it and skip this frame.</summary>
    DeferredLoad,
}

/// <summary>
/// Pure, framework-independent decisions mirrored from
/// <c>GroundEffectSceneService.Render()</c> (spec 259 ground-effects performance fix).
/// <para>
/// This policy exists so the render-path selection, distance rejection, fade band and
/// instance-matrix construction can be exercised by <c>WowViewer.Core.Tests</c>, which
/// targets <c>net10.0</c> and cannot reference the <c>net10.0-windows</c> viewer project.
/// </para>
/// <para>
/// <b>Maintenance contract:</b> every method here mirrors a specific block of
/// <c>GroundEffectSceneService.Render()</c>. Any change to that method's path selection,
/// distance rejection, fade formula or matrix composition MUST update this policy and
/// <c>GroundEffectRenderPolicyTests</c> in the same pass. The static source guard in those
/// tests catches a silent revert of the load/instancing calls, but it cannot detect a
/// changed fade or distance formula — only this paired update can.
/// </para>
/// </summary>
public static class GroundEffectRenderPolicy
{
    /// <summary>
    /// Mirrors the loaded-only query and GPU-instancing guard in
    /// <c>GroundEffectSceneService.Render()</c>: a missing model is deferred, a resident
    /// model with <c>SupportsGpuInstancedOpaque</c> uses the batched path, and every other
    /// resident model keeps the original per-instance path.
    /// </summary>
    public static GroundEffectRenderPath SelectRenderPath(
        bool modelLoaded,
        bool supportsGpuInstancedOpaque)
    {
        if (!modelLoaded)
            return GroundEffectRenderPath.DeferredLoad;

        return supportsGpuInstancedOpaque
            ? GroundEffectRenderPath.GpuInstanced
            : GroundEffectRenderPath.PerInstanceFallback;
    }

    /// <summary>
    /// Squared-distance rejection used before any model-key or matrix work. Mirrors
    /// <c>DistanceSquared(camera, position) <= maxDistance * maxDistance</c> in
    /// <c>GroundEffectSceneService.Render()</c>. The boundary is inclusive.
    /// </summary>
    public static bool IsWithinDistance(Vector3 camera, Vector3 position, float maxDistance)
    {
        float maxDistSq = maxDistance * maxDistance;
        return Vector3.DistanceSquared(camera, position) <= maxDistSq;
    }

    /// <summary>
    /// Fade factor for an instance at <paramref name="distance"/>. Mirrors the viewer's
    /// <c>dist > fadeStartDist ? Clamp(1 - (dist - fadeStartDist) / (maxDistance - fadeStartDist), 0, 1) : 1</c>.
    /// Inside the fade-start radius the result is exactly 1; at max distance and beyond it is 0.
    /// <para>
    /// The zero-span guard reproduces the viewer expression's <c>Clamp(-Infinity, 0, 1) == 0</c>
    /// without emitting an infinity. Normal viewer values (distance 30–300 yd,
    /// <c>fadeStart = Max(10, distance - 25)</c>) always give a span of 25, so the guard is
    /// unreachable in practice.
    /// </para>
    /// </summary>
    public static float ComputeFade(float distance, float fadeStartDistance, float maxDistance)
    {
        if (distance <= fadeStartDistance)
            return 1.0f;

        float span = maxDistance - fadeStartDistance;
        if (span == 0.0f)
            return 0.0f;

        return Math.Clamp(1.0f - (distance - fadeStartDistance) / span, 0.0f, 1.0f);
    }

    /// <summary>
    /// Pure admission + matrix construction for a flat instance list. Mirrors the
    /// per-instance body of <c>GroundEffectSceneService.Render()</c>: reject by squared
    /// distance, compute the fade from the true distance, then compose
    /// <c>Scale * Orientation * Translation</c>. Appends admitted entries to
    /// <paramref name="output"/> and returns the number admitted.
    /// <para>
    /// Model-path resolution and batching stay in the viewer; this method deliberately
    /// covers only the deterministic math so it can be tested without GL or asset-manager
    /// dependencies.
    /// </para>
    /// </summary>
    public static int AdmitInstances(
        IReadOnlyList<DetailDoodadInstance> instances,
        Vector3 camera,
        float maxDistance,
        float fadeStartDistance,
        List<(Matrix4x4 Matrix, float Fade)> output)
    {
        int admitted = 0;
        for (int i = 0; i < instances.Count; i++)
        {
            DetailDoodadInstance inst = instances[i];
            if (!IsWithinDistance(camera, inst.Position, maxDistance))
                continue;

            float distance = MathF.Sqrt(Vector3.DistanceSquared(camera, inst.Position));
            float fade = ComputeFade(distance, fadeStartDistance, maxDistance);

            Matrix4x4 matrix = Matrix4x4.CreateScale(inst.Scale)
                * Matrix4x4.CreateFromQuaternion(inst.Orientation)
                * Matrix4x4.CreateTranslation(inst.Position);

            output.Add((matrix, fade));
            admitted++;
        }

        return admitted;
    }
}
