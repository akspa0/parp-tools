using System.Text.Json;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Spec 316 T037 C# side: audit a stored tile for A2 completeness using the
/// plain-file Zarr v3 reader (no TensorStore binding).
/// </summary>
internal static class DonorArchiveCompleteTileSupport
{
    private static readonly (string Group, string[] Kinds)[] Groups =
    [
        ("terrain", ["mcvt", "height_257"]),
        ("mccv", ["mccv_rgb"]),
        ("textures", ["mcly_texture_ids", "alpha_256"]),
        ("placements", ["mddf", "modf"]),
    ];

    public static int Run(string[] args)
    {
        string? archive = null, revId = null, map = null, tile = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--archive": archive = Next(args, ref i); break;
                case "--rev-id": revId = Next(args, ref i); break;
                case "--map": map = Next(args, ref i); break;
                case "--tile": tile = Next(args, ref i); break;
                default:
                    Console.Error.WriteLine($"donor-archive-complete-tile: unknown option {args[i]}");
                    return 2;
            }
        }
        if (string.IsNullOrWhiteSpace(archive) || string.IsNullOrWhiteSpace(revId) ||
            string.IsNullOrWhiteSpace(map) || string.IsNullOrWhiteSpace(tile))
        {
            Console.Error.WriteLine(
                "donor-archive-complete-tile --archive <root> --rev-id <rev> --map <map> --tile x_y");
            return 2;
        }
        string[] parts = tile.Split('_');
        if (parts.Length != 2 || !int.TryParse(parts[0], out int tileX) || !int.TryParse(parts[1], out int tileY))
        {
            Console.Error.WriteLine("donor-archive-complete-tile: --tile must be x_y");
            return 2;
        }

        var fields = new Dictionary<string, Dictionary<string, string>>();
        var missing = new List<string>();
        foreach ((string group, string[] kinds) in Groups)
        {
            var groupFields = new Dictionary<string, string>();
            bool any = false;
            foreach (string kind in kinds)
            {
                bool present = DonorArchiveReader.HasSignal(archive, revId, map, kind, tileX, tileY, 0);
                groupFields[kind] = present ? "present" : "missing";
                any |= present;
            }
            fields[group] = groupFields;
            if (!any) missing.Add(group);
        }

        var report = new
        {
            rev_id = revId,
            map,
            tile,
            fields,
            missing_groups = missing,
            complete = missing.Count == 0,
            schema_version = "donor-archive-v1",
        };
        Console.WriteLine(JsonSerializer.Serialize(report));
        return 0;
    }

    private static string? Next(string[] args, ref int index) =>
        index + 1 < args.Length ? args[++index] : null;
}
