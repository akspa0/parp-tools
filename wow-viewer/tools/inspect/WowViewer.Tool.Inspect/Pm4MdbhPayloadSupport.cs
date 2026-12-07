using System.Globalization;
using System.Text.Json;
using WowViewer.Core.PM4.Research;

namespace WowViewer.Tool.Inspect;

/// <summary>
/// Thin read-only CLI for the Spec 279 Q13 MDBH/MDBI/MDBF payload probe.
/// </summary>
/// <remarks>
/// Delegates all measurement to <see cref="Pm4MdbhPayloadProbe"/>. The probe decodes the full raw
/// MDBI/MDBF payloads, cross-checks them against companion <c>_obj0.adt</c> MODF uniqueIds and WMO
/// paths, and runs shuffled, wrong-tile and zero-byte/missing-companion controls. No client roots,
/// GPU, viewer runtime or production code is touched.
/// </remarks>
internal static class Pm4MdbhPayloadSupport
{
    public static void Run(string[] args)
    {
        if (args.Length == 0 || args.Contains("--help", StringComparer.OrdinalIgnoreCase))
        {
            PrintUsage();
            return;
        }

        string? input = Option(args, "--input", "-i") ?? args.FirstOrDefault(static a => !a.StartsWith('-'));
        if (string.IsNullOrWhiteSpace(input))
        {
            Console.Error.WriteLine("Error: --input <directory> is required.");
            Environment.ExitCode = 1;
            return;
        }

        string? adtDirectory = Option(args, "--adt-dir", "--companion-dir");
        string? output = Option(args, "--output", "-o");
        Pm4MdbhPayloadReport report = Pm4MdbhPayloadProbe.AnalyzeDirectory(input, adtDirectory);

        Console.WriteLine("MDBH/MDBI/MDBF payload probe (read-only; Spec 279 Q13)");
        Console.WriteLine($"input: {report.InputDirectory}");
        Console.WriteLine($"adt:   {report.AdtDirectory}");
        Console.WriteLine($"seed: {Pm4MdbhPayloadProbe.ShuffleSeed}; max hex bytes: {Pm4MdbhPayloadProbe.MaxHexBytes}");
        Console.WriteLine(Invariant($"files: {report.FilesTotal} (zero-byte {report.FilesZeroByte}, tiles with MDBH>0 {report.TilesWithMdbh})"));
        Console.WriteLine(Invariant($"MDBH total: {report.MdbhCountTotal}; MDBI records: {report.MdbiRecords}; MDBF records: {report.MdbfRecords} (non-empty {report.MdbfNonEmpty})"));
        Console.WriteLine(Invariant($"companion: files={report.Companion.FilesTotal}, zero-byte={report.Companion.FilesZeroByte}, missing={report.Companion.FilesMissing}, with MODF={report.Companion.TilesWithModf}"));
        Console.WriteLine();

        Console.WriteLine("=== RAW MDBI / MDBF PAYLOADS (bounded hex)");
        foreach (Pm4MdbhTileInput tile in report.Tiles)
        {
            Console.WriteLine(Invariant($"tile {tile.FileId} ({tile.TileX},{tile.TileY}) MDBH={tile.MdbhCount}"));
            foreach (Pm4MdbiRawWord word in tile.MdbiWords)
                Console.WriteLine(Invariant($"  MDBI[{word.Index,2}] hex={word.Hex,-8} word={word.Word,10} 0x{word.Word:X8}"));
            foreach (Pm4MdbfRawRecord record in tile.MdbfRecords)
                Console.WriteLine(Invariant($"  MDBF[{record.Index,2}] len={record.RawLength,3} hex={record.Hex} path={record.Path}{(record.TrailingHex.Length > 0 ? " trailing=" + record.TrailingHex : "")}"));
        }
        Console.WriteLine();

        Console.WriteLine("=== GROUPS (hits / denominator = rate)");
        PrintGroup(report.MdbiSameTile);
        PrintGroup(report.MdbiNineTile);
        PrintGroup(report.MdbfSameTile);
        PrintGroup(report.MdbfNineTile);
        Console.WriteLine(Invariant($"MDOS.word0 -> MDBI: {report.MdosCrossCheck.MatchedMdbi}/{report.MdosCrossCheck.MdosNonEmpty} = {report.MdosCrossCheck.Rate:0.0000} (raw records {report.MdosCrossCheck.MdosWords})"));
        Console.WriteLine($"  note: {report.MdosCrossCheck.Note}");
        Console.WriteLine();

        Console.WriteLine("=== CONTROLS");
        foreach (Pm4MdbhControl control in report.Controls)
        {
            Console.WriteLine(Invariant(
                $"{control.Name,-34} {control.Role,-12} {control.Hits,6:N0}/{control.Denominator,6:N0} = {control.Rate:0.0000} delta={control.Delta:0.0000} pass={control.Passed} :: {control.Criterion}"));
        }

        if (!string.IsNullOrWhiteSpace(output))
        {
            string outputPath = Path.GetFullPath(output);
            string? directory = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrWhiteSpace(directory))
                Directory.CreateDirectory(directory);

            File.WriteAllText(outputPath, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine();
            Console.WriteLine($"Wrote {outputPath}");
        }
    }

    private static void PrintGroup(Pm4MdbhMatchGroup group)
        => Console.WriteLine(Invariant($"  {group.Label,-48} {group.Hits,6:N0}/{group.Denominator,6:N0} = {group.Rate:0.0000}"));

    private static string Invariant(FormattableString value) => value.ToString(CultureInfo.InvariantCulture);

    private static string? Option(string[] args, params string[] names)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (names.Any(n => string.Equals(args[i], n, StringComparison.OrdinalIgnoreCase)))
                return args[i + 1];
        }
        return null;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: wowviewer-inspect pm4 q13-mdbh-mdbi-mdbf-payloads --input <directory> [--adt-dir <dir>] [--output <repo-relative.json>]");
        Console.WriteLine("  Read-only Spec 279 Q13 probe: full raw MDBI/MDBF payloads vs companion-ADT MODF uniqueIds and WMO paths.");
        Console.WriteLine("  Groups: same-tile and 3x3-tile MDBI/MDBF matches; MDOS.word0 -> MDBI cross-check.");
        Console.WriteLine("  Controls: positive, shuffled uniqueIds (seed 20261206), wrong-tile companion, zero-byte/missing companion fixture.");
    }
}
