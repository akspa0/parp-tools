using System.Text.Json;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Tool.Converter;

/// <summary>
/// Spec 314 S5 CLI: applies a T012 <c>height_257.npy</c> to a real LK ADT through
/// <see cref="WdlDonorAdtPatchSupport"/>, which reuses the unchanged byte-level
/// <see cref="MuseumPm4MapMerger.PatchTileTerrainFromHeight257"/> writer.
///
/// <para><c>--propose</c> writes only the review JSON (zero ADTs). <c>--apply</c> writes the patched
/// ADT only when the review decision is <c>accept</c> (or <c>--accept</c> is passed).</para>
/// </summary>
internal static class WdlDonorPatchCommand
{
    public static void Run(string[] args)
    {
        bool propose = HasFlag(args, "--propose");
        bool apply = HasFlag(args, "--apply");
        bool accept = HasFlag(args, "--accept");

        string? height = GetOption(args, "--height");
        string? adt = GetOption(args, "--adt");
        string? output = GetOption(args, "--out");
        string? map = GetOption(args, "--map");
        string? tile = GetOption(args, "--tile");
        string? donorDescriptor = GetOption(args, "--donor-descriptor");
        string? targetDescriptor = GetOption(args, "--target-descriptor");
        string? matchJson = GetOption(args, "--match-json");
        string? review = GetOption(args, "--review");

        if (propose == apply)
        {
            Console.Error.WriteLine("Error: wdl-donor-patch requires exactly one of --propose or --apply.");
            Environment.ExitCode = 1;
            return;
        }

        if (string.IsNullOrWhiteSpace(height) || string.IsNullOrWhiteSpace(adt) || string.IsNullOrWhiteSpace(output))
        {
            Console.Error.WriteLine("Error: wdl-donor-patch requires --height <height_257.npy>, --adt <target.adt> and --out <dir>.");
            Environment.ExitCode = 1;
            return;
        }

        if (!File.Exists(height))
        {
            Console.Error.WriteLine($"Error: height field not found: {height}");
            Environment.ExitCode = 1;
            return;
        }

        if (!File.Exists(adt))
        {
            Console.Error.WriteLine($"Error: target ADT not found: {adt}");
            Environment.ExitCode = 1;
            return;
        }

        string resolvedMap = string.IsNullOrWhiteSpace(map) ? "development" : map;
        string resolvedTile = string.IsNullOrWhiteSpace(tile) ? DeriveTileName(adt) : tile;

        float[,] lattice;
        try
        {
            float[] values = NpyFloatArrayReader.ReadMatrix(height, out int rows, out int cols);
            if (rows != DonorHeight257Sampler.DenseSize || cols != DonorHeight257Sampler.DenseSize)
                throw new InvalidDataException(
                    $"Expected a {DonorHeight257Sampler.DenseSize}x{DonorHeight257Sampler.DenseSize} height field, found {rows}x{cols}.");

            lattice = new float[rows, cols];
            for (int y = 0; y < rows; y++)
            {
                for (int x = 0; x < cols; x++)
                    lattice[y, x] = values[(y * cols) + x];
            }
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error: height field read failed: {ex.Message}");
            Environment.ExitCode = 1;
            return;
        }

        MatchMetrics metrics = MatchMetrics.None;
        if (!string.IsNullOrWhiteSpace(matchJson))
        {
            if (!File.Exists(matchJson))
            {
                Console.Error.WriteLine($"Error: match JSON not found: {matchJson}");
                Environment.ExitCode = 1;
                return;
            }

            try
            {
                metrics = MatchMetrics.Read(matchJson);
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"Error: match JSON read failed: {ex.Message}");
                Environment.ExitCode = 1;
                return;
            }
        }

        var options = new WdlDonorAdtPatchSupport.WdlDonorPatchOptions
        {
            Height257Path = Path.GetFullPath(height),
            TargetAdtPath = Path.GetFullPath(adt),
            OutputDirectory = Path.GetFullPath(output),
            Map = resolvedMap,
            Tile = resolvedTile,
            DonorDescriptor = donorDescriptor ?? metrics.DonorDescriptor,
            TargetDescriptor = targetDescriptor ?? metrics.TargetDescriptor,
            MatchCenteredMaeYd = metrics.CenteredMaeYd,
            MatchAbsoluteMaeYd = metrics.AbsoluteMaeYd,
            MatchOffsetYd = metrics.OffsetYd,
            MatchTransform = metrics.Transform,
            MatchOffsetCellX = metrics.OffsetCellX,
            MatchOffsetCellY = metrics.OffsetCellY,
            ReviewPath = string.IsNullOrWhiteSpace(review) ? null : Path.GetFullPath(review),
            Accept = accept,
        };

        try
        {
            WdlDonorAdtPatchSupport.WdlDonorPatchReview result = propose
                ? WdlDonorAdtPatchSupport.Propose(options, lattice)
                : WdlDonorAdtPatchSupport.Apply(options, lattice);

            Console.WriteLine(
                $"wdl-donor-patch: mode={result.Mode} decision={result.Decision} "
                + $"chunks-changed={result.ChunksChanged} chunks-kept={result.ChunksKept} "
                + $"mcvt-changed={result.McvtChangedTotal} mcnr-changed={result.McnrChangedTotal} "
                + $"non-mesh-identity={result.NonMeshIdentity}");
            Console.WriteLine($"  review: {WdlDonorAdtPatchSupport.ResolveReviewPath(options)}");
            if (!string.IsNullOrWhiteSpace(result.OutputAdtPath))
                Console.WriteLine($"  output: {result.OutputAdtPath} sha256={result.OutputAdtSha256}");
            foreach (string warning in result.Warnings)
                Console.WriteLine($"  warning: {warning}");
            foreach (string violation in result.NonMeshViolations)
                Console.WriteLine($"  non-mesh violation: {violation}");

            Environment.ExitCode = result.NonMeshIdentity ? 0 : 1;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error: wdl-donor-patch failed: {ex.Message}");
            Environment.ExitCode = 1;
        }
    }

    private static string DeriveTileName(string adtPath)
    {
        string name = Path.GetFileNameWithoutExtension(adtPath);
        int underscore = name.LastIndexOf('_');
        if (underscore > 0)
        {
            int second = name.LastIndexOf('_', underscore - 1);
            if (second >= 0 && second + 1 < name.Length)
                return name[(second + 1)..];
        }
        return name;
    }

    private static bool HasFlag(string[] args, string flag)
        => args.Any(a => string.Equals(a, flag, StringComparison.OrdinalIgnoreCase));

    private static string? GetOption(string[] args, string name)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase))
                return args[i + 1];
        }
        return null;
    }

    /// <summary>Optional T012 <c>transfer.json</c> match metrics and descriptor identities.</summary>
    private readonly record struct MatchMetrics(
        double? CenteredMaeYd,
        double? AbsoluteMaeYd,
        double? OffsetYd,
        string? Transform,
        int? OffsetCellX,
        int? OffsetCellY,
        string? DonorDescriptor,
        string? TargetDescriptor)
    {
        public static MatchMetrics None => new(null, null, null, null, null, null, null, null);

        public static MatchMetrics Read(string path)
        {
            using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
            JsonElement root = document.RootElement;

            double? centered = null, absolute = null, offset = null;
            if (root.TryGetProperty("match", out JsonElement match) && match.ValueKind == JsonValueKind.Object)
            {
                centered = ReadDouble(match, "centered_mae_yd");
                absolute = ReadDouble(match, "absolute_mae_yd");
                offset = ReadDouble(match, "offset_yd");
            }

            string? transform = root.TryGetProperty("transform", out JsonElement t) && t.ValueKind == JsonValueKind.String
                ? t.GetString()
                : null;

            int? cellX = null, cellY = null;
            if (root.TryGetProperty("offset_cells", out JsonElement cells)
                && cells.ValueKind == JsonValueKind.Array
                && cells.GetArrayLength() >= 2)
            {
                cellX = cells[0].GetInt32();
                cellY = cells[1].GetInt32();
            }

            string? donorDescriptor = ReadDescriptor(root, "donor");
            string? targetDescriptor = ReadDescriptor(root, "target");

            return new MatchMetrics(centered, absolute, offset, transform, cellX, cellY, donorDescriptor, targetDescriptor);
        }

        private static double? ReadDouble(JsonElement parent, string name)
            => parent.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.Number
                ? value.GetDouble()
                : null;

        private static string? ReadDescriptor(JsonElement root, string section)
            => root.TryGetProperty(section, out JsonElement element)
               && element.ValueKind == JsonValueKind.Object
               && element.TryGetProperty("descriptor_key", out JsonElement key)
               && key.ValueKind == JsonValueKind.String
                ? key.GetString()
                : null;
    }
}
