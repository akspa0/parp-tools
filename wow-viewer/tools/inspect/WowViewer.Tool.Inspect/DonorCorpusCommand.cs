namespace WowViewer.Tool.Inspect;

internal static class DonorCorpusCommand
{
    public static int RunOriginal(string[] args)
    {
        if (args.Length != 8 || args[0] != "--original-root" || args[2] != "--inventory" ||
            args[4] != "--ghost-root" || args[6] != "--out")
        {
            Console.Error.WriteLine("inspect original-wdl-donors --original-root <original_development> --inventory <inventory.json> --ghost-root <T012> --out <fresh directory>");
            return 1;
        }
        try
        {
            WowViewer.Core.IO.Maps.OriginalWdlDonors.Run(args[1], args[3], args[5], args[7]);
            return 0;
        }
        catch (Exception e)
        {
            Console.Error.WriteLine($"original-wdl-donors: {e.Message}");
            return 2;
        }
    }

    public static int Run(string[] args)
    {
        if (args.Length is not (8 or 10) || (args.Length == 10 && args[8] != "--listfile-cache") ||
            args[0] != "--client-root" || args[2] != "--build" ||
            args[4] != "--development-wdl" || args[6] != "--out")
        {
            Console.Error.WriteLine("inspect donor-corpus --client-root <root> --build <build> --development-wdl <file> --out <directory> [--listfile-cache <file>]");
            return 1;
        }
        try
        {
            WowViewer.Core.IO.Maps.ClientDonorCorpus.Build(args[1], args[3], args[5], args[7],
                args.Length == 10 ? args[9] : null);
            return 0;
        }
        catch (Exception e)
        {
            Console.Error.WriteLine($"donor-corpus: {e.Message}");
            return 2;
        }
    }
}
