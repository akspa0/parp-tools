namespace WowViewer.Core.Runtime.World;

/// <summary>
/// A stable, serializable summary of production WorldScene frame timing samples.
/// The report deliberately carries CPU stage measurements and workload counts separately:
/// a frame can be slow because it is doing too much work, not merely because one stage is slow.
/// </summary>
public sealed record WorldRenderDiagnosticReport(
    string Schema,
    string Renderer,
    int WarmupFrameCount,
    IReadOnlyList<WorldRenderDiagnosticFrame> Frames,
    WorldRenderDiagnosticWorkload Workload,
    IReadOnlyList<WorldRenderDiagnosticStageSummary> Stages,
    IReadOnlyList<WorldRenderDiagnosticOverlayOwnerSummary> OverlayOwners,
    IReadOnlyList<WorldRenderDiagnosticFinding> Findings);

public readonly record struct WorldRenderDiagnosticFrame(int FrameIndex, WorldRenderFrameStats Stats);

public readonly record struct WorldRenderDiagnosticWorkload(
    double SceneInitializationMs,
    int PendingAssetLoadCount,
    int PendingTerrainLoadCount,
    int PendingDeferredWmoDoodadLoadCount,
    int LoadedMdxModelCount,
    int LoadedWmoModelCount,
    int MdxInstanceCount,
    int WmoInstanceCount,
    bool HierarchicalSceneTraversalActive,
    int? TargetTileX,
    int? TargetTileY,
    long DataSourceReadRequestCount,
    long DataSourceReadCacheHitCount,
    long DataSourceReadCacheMissCount,
    double AverageUncachedReadMs);

public readonly record struct WorldRenderDiagnosticStageSummary(
    string Name,
    int SampleCount,
    double AverageDurationMs,
    double P95DurationMs,
    double MaxDurationMs,
    int MaxVisibleCount,
    int MaxSubmittedCount);

public readonly record struct WorldRenderDiagnosticOverlayOwnerSummary(
    string OwnerId,
    int SampleCount,
    int EnabledSampleCount,
    double AverageDurationMs,
    double P95DurationMs,
    double MaxDurationMs,
    int MaxPreparedPrimitiveCount,
    int MaxSubmittedPrimitiveCount,
    int MaxDeferredCount,
    IReadOnlyList<string> CacheStatuses);

public readonly record struct WorldRenderDiagnosticFinding(
    string Code,
    string Severity,
    string Detail);

public static class WorldRenderDiagnostics
{
    public const string Schema = "world-render-diagnostic-v1";

    /// <summary>
    /// Frame-0 Lighting sub-probe peak (ms) above which the cold-start finding names a dominant
    /// sub-step and assigns the <c>lighting_coldstart_owner</c> id. Documented in docs/CLI-TOOLS.md.
    /// </summary>
    public const double ColdStartLightingDominantThresholdMs = 50.0;

    public static WorldRenderDiagnosticReport Build(
        string renderer,
        int warmupFrameCount,
        IReadOnlyList<WorldRenderDiagnosticFrame> frames,
        WorldRenderDiagnosticWorkload workload,
        bool includeColdStartLightingFinding = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(renderer);
        ArgumentOutOfRangeException.ThrowIfNegative(warmupFrameCount);
        ArgumentNullException.ThrowIfNull(frames);

        WorldRenderDiagnosticStageSummary[] stages = StageDefinitions
            .Select(definition => Summarize(definition.Name, frames, definition.Select))
            .ToArray();
        WorldRenderDiagnosticOverlayOwnerSummary[] overlayOwners = WorldOverlayOwners.All
            .Select(ownerId => SummarizeOverlayOwner(ownerId, frames))
            .ToArray();
        WorldRenderDiagnosticFinding[] findings = BuildFindings(frames, workload, stages, overlayOwners, includeColdStartLightingFinding).ToArray();
        return new WorldRenderDiagnosticReport(
            Schema,
            renderer,
            warmupFrameCount,
            frames,
            workload,
            stages,
            overlayOwners,
            findings);
    }

    private static IEnumerable<WorldRenderDiagnosticFinding> BuildFindings(
        IReadOnlyList<WorldRenderDiagnosticFrame> frames,
        WorldRenderDiagnosticWorkload workload,
        IReadOnlyList<WorldRenderDiagnosticStageSummary> stages,
        IReadOnlyList<WorldRenderDiagnosticOverlayOwnerSummary> overlayOwners,
        bool includeColdStartLightingFinding)
    {
        if (frames.Count == 0)
        {
            yield return new("no-measured-frames", "error", "The renderer produced no measured frames.");
            yield break;
        }

        if (includeColdStartLightingFinding)
        {
            WorldRenderDiagnosticFinding? coldStartFinding = BuildColdStartLightingFinding(frames);
            if (coldStartFinding.HasValue)
                yield return coldStartFinding.Value;
        }

        double p95FrameMs = Percentile(frames.Select(static frame => frame.Stats.TotalCpuMs).ToArray(), 0.95);
        if (p95FrameMs >= 1000.0)
            yield return new("cpu-frame-stall", "error", $"P95 production render CPU time is {p95FrameMs:F1} ms.");
        else if (p95FrameMs >= 33.0)
            yield return new("cpu-frame-budget-exceeded", "warning", $"P95 production render CPU time is {p95FrameMs:F1} ms (over the 30 FPS budget).");

        if (workload.SceneInitializationMs >= 1000.0)
            yield return new("scene-initialization-stall", "warning", $"Production WorldScene initialization took {workload.SceneInitializationMs:F1} ms before frame sampling.");

        if (workload.DataSourceReadCacheMissCount > workload.DataSourceReadCacheHitCount
            && workload.AverageUncachedReadMs >= 10.0)
        {
            yield return new(
                "client-read-pressure",
                "warning",
                $"Client reads had {workload.DataSourceReadCacheMissCount} cache misses versus {workload.DataSourceReadCacheHitCount} hits at {workload.AverageUncachedReadMs:F1} ms average uncached latency.");
        }

        if (workload.PendingTerrainLoadCount > 0 || workload.PendingAssetLoadCount > 0 || workload.PendingDeferredWmoDoodadLoadCount > 0)
        {
            yield return new(
                "scene-not-settled",
                "warning",
                $"The final sample still has terrain={workload.PendingTerrainLoadCount}, asset={workload.PendingAssetLoadCount}, and WMO-doodad={workload.PendingDeferredWmoDoodadLoadCount} pending loads.");
        }

        if (workload.WmoInstanceCount > 0 && frames.All(static frame => frame.Stats.VisibleWmoCount == 0))
            yield return new("wmo-path-not-covered", "warning", "The scene owns WMO placements, but no measured camera frame admitted a WMO.");
        if (workload.MdxInstanceCount > 0 && frames.All(static frame => frame.Stats.VisibleMdxCount == 0))
            yield return new("mdx-path-not-covered", "warning", "The scene owns MDX placements, but no measured camera frame admitted an MDX instance.");

        WorldRenderDiagnosticStageSummary? dominant = stages
            .Where(static stage => stage.Name is not "deferred_asset_loads")
            .OrderByDescending(static stage => stage.P95DurationMs)
            .FirstOrDefault();
        if (dominant is { P95DurationMs: > 1.0 })
            yield return new("dominant-cpu-stage", "info", $"P95 dominant CPU stage is {dominant.Value.Name} at {dominant.Value.P95DurationMs:F1} ms.");

        WorldRenderDiagnosticOverlayOwnerSummary? dominantOverlayOwner = overlayOwners
            .Where(static owner => owner.EnabledSampleCount > 0)
            .OrderByDescending(static owner => owner.P95DurationMs)
            .FirstOrDefault();
        if (dominantOverlayOwner is { P95DurationMs: > 1.0 })
        {
            yield return new(
                "dominant-overlay-owner",
                "info",
                $"P95 dominant overlay owner is {dominantOverlayOwner.Value.OwnerId} at {dominantOverlayOwner.Value.P95DurationMs:F1} ms.");
        }

        yield return new(
            "gpu-timing-not-yet-attributed",
            "info",
            "This report executes the production OpenGL path and attributes every existing CPU frame stage; GPU timer-query attribution remains a separate proof gap.");
    }

    /// <summary>
    /// Names the frame-0 Lighting sub-step that owns a cold-start stall. Uses the persisted peak
    /// values (on frame 0 they equal the current values) so a transient hitch is not lost.
    /// </summary>
    private static WorldRenderDiagnosticFinding BuildColdStartLightingFinding(
        IReadOnlyList<WorldRenderDiagnosticFrame> frames)
    {
        WorldRenderFrameStats firstFrame = frames[0].Stats;
        (string Id, double PeakMs, double CurrentMs) dominant = ColdStartLightingSubProbes
            .Select(probe => (
                Id: probe.Id,
                PeakMs: probe.SelectPeak(firstFrame),
                CurrentMs: probe.SelectCurrent(firstFrame)))
            .OrderByDescending(static probe => probe.PeakMs)
            .First();

        if (dominant.PeakMs > ColdStartLightingDominantThresholdMs)
        {
            return new(
                "lighting_coldstart_owner",
                "warning",
                $"Frame 0 dominant Lighting sub-step is {dominant.Id} at {dominant.PeakMs:F2} ms peak ({dominant.CurrentMs:F2} ms current), above the {ColdStartLightingDominantThresholdMs:F1} ms threshold. Owner id: lighting_coldstart_owner.");
        }

        return new(
            "lighting_coldstart_no_dominant_substep",
            "info",
            $"No Lighting sub-step on frame 0 exceeded {ColdStartLightingDominantThresholdMs:F1} ms (largest: {dominant.Id} at {dominant.PeakMs:F2} ms peak); no cold-start owner named.");
    }

    private sealed record ColdStartLightingSubProbe(
        string Id,
        Func<WorldRenderFrameStats, double> SelectPeak,
        Func<WorldRenderFrameStats, double> SelectCurrent);

    /// <summary>
    /// Ids mirror the Perf-panel labels recorded in the 2026-12-06 cold-start receipt.
    /// </summary>
    private static readonly ColdStartLightingSubProbe[] ColdStartLightingSubProbes =
    [
        new("lighting_time_of_day", static stats => stats.LightingSubTimeOfDayPeakMs, static stats => stats.LightingSubTimeOfDayMs),
        new("lighting_light_service", static stats => stats.LightingSubLightServicePeakMs, static stats => stats.LightingSubLightServiceMs),
        new("lighting_skybox_resolve", static stats => stats.LightingSubSkyboxPeakMs, static stats => stats.LightingSubSkyboxMs),
        new("lighting_lit_evaluate", static stats => stats.LightingSubLitEvalPeakMs, static stats => stats.LightingSubLitEvalMs),
        new("lighting_global_skydome", static stats => stats.LightingSubGlobalUpdatePeakMs, static stats => stats.LightingSubGlobalUpdateMs),
        new("lighting_overlay_fog", static stats => stats.LightingSubOverlayFogPeakMs, static stats => stats.LightingSubOverlayFogMs),
    ];

    private static WorldRenderDiagnosticStageSummary Summarize(
        string name,
        IReadOnlyList<WorldRenderDiagnosticFrame> frames,
        Func<WorldRenderFrameStats, WorldRenderStageStats> select)
    {
        if (frames.Count == 0)
            return new(name, 0, 0, 0, 0, 0, 0);

        WorldRenderStageStats[] samples = frames.Select(frame => select(frame.Stats)).ToArray();
        double[] durations = samples.Select(static sample => sample.DurationMs).ToArray();
        return new WorldRenderDiagnosticStageSummary(
            name,
            samples.Length,
            durations.Average(),
            Percentile(durations, 0.95),
            durations.Max(),
            samples.Max(static sample => sample.VisibleCount),
            samples.Max(static sample => sample.SubmittedCount));
    }

    private static WorldRenderDiagnosticOverlayOwnerSummary SummarizeOverlayOwner(
        string ownerId,
        IReadOnlyList<WorldRenderDiagnosticFrame> frames)
    {
        WorldOverlayOwnerFrameStats[] samples = frames
            .SelectMany(static frame => frame.Stats.OverlayOwners)
            .Where(sample => string.Equals(sample.OwnerId, ownerId, StringComparison.Ordinal))
            .ToArray();

        if (samples.Length == 0)
        {
            return new(
                ownerId,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                Array.Empty<string>());
        }

        double[] durations = samples.Select(static sample => sample.DurationMs).ToArray();
        return new(
            ownerId,
            samples.Length,
            samples.Count(static sample => sample.Enabled),
            durations.Average(),
            Percentile(durations, 0.95),
            durations.Max(),
            samples.Max(static sample => sample.PreparedPrimitiveCount),
            samples.Max(static sample => sample.SubmittedPrimitiveCount),
            samples.Max(static sample => sample.DeferredCount),
            samples.Select(static sample => sample.CacheStatus)
                .Where(static status => !string.IsNullOrWhiteSpace(status))
                .Distinct(StringComparer.Ordinal)
                .OrderBy(static status => status, StringComparer.Ordinal)
                .ToArray());
    }

    private static double Percentile(double[] values, double percentile)
    {
        if (values.Length == 0)
            return 0;

        Array.Sort(values);
        int index = (int)Math.Ceiling((values.Length - 1) * percentile);
        return values[index];
    }

    private sealed record StageDefinition(string Name, Func<WorldRenderFrameStats, WorldRenderStageStats> Select);

    private static readonly StageDefinition[] StageDefinitions =
    [
        new("deferred_asset_loads", static stats => stats.DeferredAssetLoads),
        new("taxi_actor_update", static stats => stats.TaxiActorUpdate),
        new("lighting", static stats => stats.Lighting),
        new("sky", static stats => stats.Sky),
        new("skybox_backdrop", static stats => stats.SkyboxBackdrop),
        new("wdl", static stats => stats.Wdl),
        new("terrain", static stats => stats.Terrain),
        new("wmo_visibility", static stats => stats.WmoVisibility),
        new("wmo_submission", static stats => stats.WmoSubmission),
        new("wmo_transparent_submission", static stats => stats.WmoTransparentSubmission),
        new("mdx_animation", static stats => stats.MdxAnimation),
        new("mdx_visibility", static stats => stats.MdxVisibility),
        new("mdx_opaque_submission", static stats => stats.MdxOpaqueSubmission),
        new("liquid", static stats => stats.Liquid),
        new("mdx_transparent_sort", static stats => stats.MdxTransparentSort),
        new("mdx_transparent_submission", static stats => stats.MdxTransparentSubmission),
        new("overlay", static stats => stats.Overlay),
        new("scene_maintenance", static stats => stats.SceneMaintenance),
    ];
}
