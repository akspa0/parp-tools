using System.Collections;
using System.Diagnostics;
using System.Numerics;
using System.Reflection;
using WoWViewer.Terrain;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.Tests;

public sealed class Pm4ObjectOverlaySetTests
{
    [Fact]
    public async Task Pm4ObjectWindows_PreserveRealHullOwnershipAcrossOverlappingLoads()
    {
        IList? first = ReadHulls(14, 50);
        IList? second = ReadHulls(14, 51);
        IList? third = ReadHulls(15, 50);
        if (first is null || second is null || third is null)
            return;

        Assert.NotEmpty(first);
        Assert.NotEmpty(second);
        Assert.NotEmpty(third);
        object firstWindow = BuildCache((50, 14, first), (51, 14, second));
        object secondWindow = BuildCache((51, 14, second), (50, 15, third));
        object initial = await Task.Run(() => Prepare(Empty(), firstWindow));
        var stopwatch = Stopwatch.StartNew();
        object expanded = await Task.Run(() => Prepare(initial, secondWindow));
        stopwatch.Stop();

        Assert.Equal(2, Read<IDictionary>(initial, "TileObjects").Count);
        Assert.Equal(3, Read<IDictionary>(expanded, "TileObjects").Count);
        IReadOnlyList<object> compounds = AssertHullOwnership(expanded, first.Count + second.Count + third.Count);
        object revisited = await Task.Run(() => Prepare(expanded, firstWindow));
        AssertHullOwnership(revisited, first.Count + second.Count + third.Count);
        Console.WriteLine($"PM4_OBJECT_WINDOWS tiles=3 hulls={first.Count + second.Count + third.Count} "
            + $"compounds={compounds.Count} prepareMs={stopwatch.Elapsed.TotalMilliseconds:F2}");

        Pm4OverlayScene scene = (Pm4OverlayScene)Activator.CreateInstance(typeof(Pm4OverlayScene),
            BindingFlags.Instance | BindingFlags.NonPublic, binder: null, args: [null, null], culture: null)!;
        MethodInfo finalize = typeof(Pm4OverlayScene).GetMethod("TryFinalizePm4OverlayLoad", BindingFlags.Instance | BindingFlags.NonPublic)!;
        FieldInfo request = SceneField("_pm4LoadRequestId");
        FieldInfo published = SceneField("_pm4ObjectSet");
        request.SetValue(scene, 2);
        SetCompletedWindow(scene, 1, initial);
        finalize.Invoke(scene, null);
        Assert.Same(Empty(), published.GetValue(scene));

        SetCompletedWindow(scene, 2, expanded);
        stopwatch.Restart();
        finalize.Invoke(scene, null);
        stopwatch.Stop();
        Assert.Same(expanded, published.GetValue(scene));
        Assert.Equal(first.Count + second.Count + third.Count, scene.Pm4ObjectCount);
        Console.WriteLine($"PM4_OBJECT_PUBLISH readySnapshotReused=true staleRequestDiscarded=true ms={stopwatch.Elapsed.TotalMilliseconds:F2}");
    }

    [Fact]
    public void Pm4ObjectWindows_DoNotRestitchAlreadyUnifiedHulls()
    {
        IList? realHulls = ReadHulls(14, 50);
        if (realHulls is null)
            return;

        // The same real geometry at two adjacent tile keys makes a controlled seam match.
        var seamHull = (IList)Activator.CreateInstance(realHulls.GetType())!;
        seamHull.Add(realHulls[0]);
        object initial = Prepare(Empty(), BuildCache((50, 14, seamHull), (51, 14, seamHull)));
        object seam = Assert.Single(AssertHullOwnership(initial, 2));
        Assert.True(Read<bool>(seam, "IsCrossTile"));
        Assert.Equal(2, Read<IEnumerable>(seam, "ConstituentHulls").Cast<object>().Count());

        object distantTile = BuildCache((20, 20, seamHull));
        object expanded = Prepare(initial, distantTile);
        object repeated = Prepare(expanded, distantTile);
        object retainedSeam = Assert.Single(AssertHullOwnership(repeated, 3), c => Read<bool>(c, "IsCrossTile"));
        Assert.Equal(2, Read<IEnumerable>(retainedSeam, "ConstituentHulls").Cast<object>().Count());

        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        var failure = Assert.Throws<TargetInvocationException>(() => Prepare(repeated, distantTile, cancelled.Token));
        Assert.IsAssignableFrom<OperationCanceledException>(failure.InnerException);
        AssertHullOwnership(repeated, 3);
        Console.WriteLine("PM4_OBJECT_SEAM initialHulls=2 retainedHulls=2 distantHulls=1 repeatedWindow=stable");
    }

    private static IReadOnlyList<object> AssertHullOwnership(object state, int expectedCount)
    {
        var objects = Read<IDictionary>(state, "ObjectLookup");
        var hulls = Read<IDictionary>(state, "HullToCompound");
        Assert.Equal(expectedCount, objects.Count);
        Assert.Equal(expectedCount, hulls.Count);

        var sourceKeys = objects.Keys.Cast<object>().ToDictionary(key => objects[key]!, key => key);
        var seen = new HashSet<object>();
        object[] compounds = Read<IDictionary>(state, "TileCompounds").Values
            .Cast<IEnumerable>().SelectMany(tile => tile.Cast<object>()).Distinct().ToArray();
        foreach (object compound in compounds)
        {
            foreach (object hull in Read<IEnumerable>(compound, "ConstituentHulls"))
            {
                Assert.True(seen.Add(hull), "A source hull belongs to multiple published compounds.");
                Assert.Same(compound, hulls[sourceKeys[hull]]);
            }
        }
        Assert.Equal(expectedCount, seen.Count);
        return compounds;
    }

    private static IList? ReadHulls(int first, int second)
    {
        string directory = Pm4CoordinateService.ResolveMapDirectory(Pm4CoordinateService.DefaultDevelopmentMapDirectory);
        string path = Path.Combine(directory, $"development_{first:00}_{second:00}.pm4");
        if (!File.Exists(path))
            return null;

        var geometry = ViewerType("Pm4OverlayGeometry");
        MethodInfo build = geometry.GetMethod("BuildPm4TileObjects", BindingFlags.Static | BindingFlags.NonPublic)!;
        return (IList)build.Invoke(null,
            [Pm4ResearchReader.ReadFile(path), path, second, first, false, false, false, int.MaxValue, int.MaxValue, 0, null])!;
    }

    private static object BuildCache(params (int X, int Y, IList Objects)[] input)
    {
        MethodInfo buildCache = typeof(Pm4OverlayScene).GetMethod(
            "BuildPm4OverlayCacheData", BindingFlags.Static | BindingFlags.NonPublic)!;
        Type tilesType = buildCache.GetParameters().Single(parameter => parameter.Name == "tileObjects").ParameterType;
        var tiles = (IDictionary)Activator.CreateInstance(tilesType)!;
        foreach (var tile in input)
            tiles.Add((tile.X, tile.Y), tile.Objects);

        return buildCache.Invoke(null,
            ["development", "test-window", input.Length, input.Length, input.Sum(tile => tile.Objects.Count),
             0, 0, 0, 0, 0f, 1f, tiles, new Dictionary<(int, int), List<Vector3>>()])!;
    }

    private static object Empty() => ViewerType("Pm4.Pm4ObjectOverlaySet").GetProperty("Empty")!.GetValue(null)!;

    private static object Prepare(object state, object cache, CancellationToken token = default)
    {
        var nodes = new Dictionary<(int, int), List<Vector3>>();
        return state.GetType().GetMethod("WithCachedWindow")!.Invoke(state, [cache, nodes, nodes, token])!;
    }

    private static void SetCompletedWindow(Pm4OverlayScene scene, int request, object prepared)
    {
        Type resultType = typeof(Pm4OverlayScene).GetNestedType("Pm4OverlayAsyncLoadResult", BindingFlags.NonPublic)!;
        (int, int)[] tiles = [(50, 14), (51, 14), (50, 15)];
        object result = Activator.CreateInstance(resultType,
            [request, prepared, (50, 14, 51, 15), tiles, tiles, 0.0, "PM4 fixture ready", false])!;
        MethodInfo fromResult = typeof(Task).GetMethod(nameof(Task.FromResult))!.MakeGenericMethod(resultType);
        SceneField("_pm4LoadTask").SetValue(scene, fromResult.Invoke(null, [result]));
    }

    private static FieldInfo SceneField(string name) => typeof(Pm4OverlayScene).GetField(
        name, BindingFlags.Instance | BindingFlags.NonPublic)!;

    private static Type ViewerType(string name) => typeof(WorldScene).Assembly.GetType(
        "WoWViewer.Terrain." + name, throwOnError: true)!;

    private static T Read<T>(object target, string property) => (T)target.GetType().GetProperty(property)!.GetValue(target)!;
}
