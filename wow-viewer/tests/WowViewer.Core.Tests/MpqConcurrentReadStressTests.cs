using System.Collections.Concurrent;
using WowViewer.Core.IO.Files;

namespace WowViewer.Core.Tests;

/// <summary>
/// Stress probe for intermittent WMO/M2 load failures: many concurrent reads through the single
/// shared MpqArchiveCatalog must return the same bytes as sequential reads. Client root is runtime
/// configuration via WOWVIEWER_CLIENT_ROOT; when unset the test returns without failing.
/// </summary>
public sealed class MpqConcurrentReadStressTests
{
    private const int MaxPaths = 64;
    private const int WorkerCount = 16;
    private const int RoundsPerWorker = 8;

    [Fact]
    public void ConcurrentReads_OfKnownModelPaths_ReturnIdenticalBytes()
    {
        string? clientRoot = Environment.GetEnvironmentVariable("WOWVIEWER_CLIENT_ROOT");
        if (string.IsNullOrWhiteSpace(clientRoot) || !Directory.Exists(clientRoot))
            return;

        using MpqArchiveCatalog catalog = new();
        catalog.LoadArchives([clientRoot]);
        string listfilePath = AdtRealDataTestCatalog.ListfilePath;
        if (File.Exists(listfilePath))
            catalog.LoadListfile(listfilePath);

        string[] candidates = catalog.GetAllKnownFiles()
            .Where(p => p.EndsWith(".m2", StringComparison.OrdinalIgnoreCase)
                     || p.EndsWith(".wmo", StringComparison.OrdinalIgnoreCase))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Take(MaxPaths * 4)
            .ToArray();

        var baseline = new Dictionary<string, byte[]>(StringComparer.OrdinalIgnoreCase);
        foreach (string path in candidates)
        {
            if (baseline.Count >= MaxPaths)
                break;
            byte[]? bytes = catalog.ReadFile(path);
            if (bytes is { Length: > 0 })
                baseline[path] = bytes;
        }

        Assert.True(
            baseline.Count >= 8,
            $"Need >=8 resolvable model paths, got {baseline.Count}; known={catalog.GetAllKnownFiles().Count}; candidates={candidates.Length}; listfile={File.Exists(listfilePath)}; wdt={catalog.FileExists("World\\Maps\\Northrend\\Northrend.wdt")}; root={clientRoot}");

        string[] paths = baseline.Keys.ToArray();
        var failures = new ConcurrentQueue<string>();
        Parallel.For(0, WorkerCount, worker =>
        {
            for (int round = 0; round < RoundsPerWorker; round++)
            {
                foreach (string path in paths)
                {
                    byte[]? actual = catalog.ReadFile(path);
                    if (actual is null || !actual.AsSpan().SequenceEqual(baseline[path]))
                        failures.Enqueue($"{path} worker={worker} round={round} actual={(actual is null ? "null" : actual.Length.ToString())} expected={baseline[path].Length}");
                }
            }
        });

        Assert.True(failures.IsEmpty, $"Concurrent MPQ read mismatches ({failures.Count}): {string.Join(" | ", failures.Take(5))}");
    }
}
