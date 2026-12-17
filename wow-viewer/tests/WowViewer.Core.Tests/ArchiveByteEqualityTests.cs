using WowViewer.Core.IO.Files;

namespace WowViewer.Core.Tests;

/// <summary>
/// Epic 320 T002: byte-equality regression scaffold. Reads a bounded real client set through the
/// old path (<see cref="NativeMpqService"/>) and the new path (<see cref="MpqArchiveCatalog"/>)
/// and asserts the same virtual paths resolve to identical bytes. The client root is a runtime
/// input; when no client root is present the test returns early (skip) without failing.
/// </summary>
public sealed class ArchiveByteEqualityTests
{
    private const int MaxFilesPerExtension = 8;

    private static readonly string[] TargetExtensions =
    [
        ".adt",
        ".wdt",
        ".wdl",
        ".blp",
        ".dbc",
        ".m2",
        ".mdx",
        ".wmo",
        ".pm4",
    ];

    [Fact]
    public void RealClientBoundedSet_OldAndNewPathsReturnIdenticalBytes()
    {
        string? clientRoot = ResolveClientRoot();
        if (clientRoot is null)
        {
            return;
        }

        using MpqArchiveCatalog newCatalog = new();
        newCatalog.LoadArchives([clientRoot]);
        using NativeMpqService oldService = new();
        oldService.LoadArchives([clientRoot]);

        string listfilePath = AdtRealDataTestCatalog.ListfilePath;
        if (File.Exists(listfilePath))
        {
            newCatalog.LoadListfile(listfilePath);
            oldService.LoadListfile(listfilePath);
        }

        IReadOnlyList<string> selected = SelectBoundedPaths(newCatalog.GetAllKnownFiles());
        if (selected.Count == 0)
        {
            return;
        }

        foreach (string virtualPath in selected)
        {
            Assert.Equal(oldService.FileExists(virtualPath), newCatalog.FileExists(virtualPath));

            byte[]? oldBytes = oldService.ReadFile(virtualPath);
            byte[]? newBytes = newCatalog.ReadFile(virtualPath);
            if (oldBytes is null)
            {
                Assert.Null(newBytes);
            }
            else
            {
                Assert.NotNull(newBytes);
                Assert.Equal(oldBytes, newBytes);
            }

            byte[]?[] oldCopies = oldService.ReadFileCopiesLowestFirst(virtualPath).ToArray();
            byte[]?[] newCopies = newCatalog.ReadFileCopiesLowestFirst(virtualPath).ToArray();
            Assert.Equal(oldCopies.Length, newCopies.Length);
            for (int index = 0; index < oldCopies.Length; index++)
            {
                Assert.Equal(oldCopies[index], newCopies[index]);
            }
        }
    }

    private static IReadOnlyList<string> SelectBoundedPaths(IReadOnlyList<string> allFiles)
    {
        List<string> selected = [];
        foreach (string extension in TargetExtensions)
        {
            selected.AddRange(allFiles
                .Where(path => string.Equals(Path.GetExtension(path), extension, StringComparison.OrdinalIgnoreCase))
                .OrderBy(static path => path, StringComparer.OrdinalIgnoreCase)
                .Take(MaxFilesPerExtension));
        }

        return selected;
    }

    private static string? ResolveClientRoot()
    {
        string? environmentRoot = Environment.GetEnvironmentVariable("WOWVIEWER_CLIENT_ROOT");
        if (!string.IsNullOrWhiteSpace(environmentRoot))
        {
            string? normalized = NormalizeClientRoot(environmentRoot);
            if (normalized is not null)
            {
                return normalized;
            }
        }

        foreach (StagedClientSurface client in AdtRealDataTestCatalog.GetStagedClients())
        {
            string? normalized = NormalizeClientRoot(client.DataPath);
            if (normalized is not null)
            {
                return normalized;
            }
        }

        return NormalizeClientRoot(BlpTestPaths.Standard060DataPath);
    }

    private static string? NormalizeClientRoot(string path)
    {
        if (string.IsNullOrWhiteSpace(path) || !Directory.Exists(path))
        {
            return null;
        }

        string trimmed = path.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        if (string.Equals(Path.GetFileName(trimmed), "Data", StringComparison.OrdinalIgnoreCase))
        {
            string? parent = Path.GetDirectoryName(trimmed);
            if (!string.IsNullOrEmpty(parent) && Directory.Exists(parent))
            {
                return parent;
            }
        }

        return trimmed;
    }
}
