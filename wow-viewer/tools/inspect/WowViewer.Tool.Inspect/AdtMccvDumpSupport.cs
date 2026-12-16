using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

/// <summary>
/// <c>inspect adt mccv-dump</c>: writes a tile's 257x257 MCCV RGB grid as raw bytes
/// for the Spec 318 albedo-division inversion. C# owns ADT parsing; Python never
/// reads ADT binaries.
/// </summary>
internal static class AdtMccvDumpSupport
{
    public static int Run(string[] args)
    {
        string? input = null, output = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--input": input = args[++i]; break;
                case "--output": output = args[++i]; break;
            }
        }
        if (string.IsNullOrWhiteSpace(input) || string.IsNullOrWhiteSpace(output) || !File.Exists(input))
        {
            Console.Error.WriteLine("usage: adt mccv-dump --input <file.adt> --output <mccv.rgb>");
            return 2;
        }
        string? tex0 = Probe(input, "_tex0");
        string? obj0 = Probe(input, "_obj0");
        LkAdtData adt = LkAdtReader.Read(
            File.ReadAllBytes(input),
            tex0 is null ? null : File.ReadAllBytes(tex0),
            obj0 is null ? null : File.ReadAllBytes(obj0), 0, 0);
        var grid = new byte[257 * 257 * 3];
        bool any = false;
        foreach (LkMcnkData chunk in adt.Chunks)
        {
            if (chunk.MccvColors is not { Length: >= 580 }) continue;
            any = true;
            int row = chunk.IndexY / 16, col = chunk.IndexX / 16;
            int v = 0;
            for (int r = 0; r < 9; r++)
            {
                for (int c = 0; c < 9; c++)
                    Write(grid, ((row * 16) + (r * 2)) * 257 + (col * 16) + (c * 2), chunk.MccvColors, v++);
                if (r < 8)
                    for (int c = 0; c < 8; c++)
                        Write(grid, ((row * 16) + (r * 2) + 1) * 257 + (col * 16) + (c * 2) + 1, chunk.MccvColors, v++);
            }
        }
        if (!any)
        {
            Console.Error.WriteLine("no MCCV payloads in ADT");
            return 1;
        }
        File.WriteAllBytes(output!, grid);
        Console.WriteLine($"mccv-dump: {output} ({grid.Length} bytes)");
        return 0;
    }

    private static void Write(byte[] grid, int pixel, byte[] mccv, int vertex)
    {
        int src = vertex * 4, dst = pixel * 3;
        grid[dst] = mccv[src + 2];
        grid[dst + 1] = mccv[src + 1];
        grid[dst + 2] = mccv[src];
    }

    private static string? Probe(string root, string suffix)
    {
        string dir = Path.GetDirectoryName(root) ?? "";
        string stem = Path.GetFileNameWithoutExtension(root);
        string path = Path.Combine(dir, stem + suffix + ".adt");
        return File.Exists(path) ? path : null;
    }
}
