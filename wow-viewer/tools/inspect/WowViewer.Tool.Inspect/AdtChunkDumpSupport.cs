using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

/// <summary>
/// <c>inspect adt chunk-dump</c>: writes one compact binary per root ADT carrying every chunk's
/// base height (MCNK header 0x70) plus its 145 MCVT relative heights as little-endian float32 —
/// 256 chunks in chunkY*16+chunkX order, 146 floats per chunk. Spec 319 T003a dev source for the
/// chunk ledger: C# owns ADT parsing (via <see cref="LkAdtReader"/>, the same reader
/// <see cref="AdtMcvtDumpSupport"/> uses); Python reads only these dumps, never ADT binaries.
/// </summary>
internal static class AdtChunkDumpSupport
{
    private const int ChunksPerTile = 256;
    private const int McvtValues = 145;
    private const int FloatsPerChunk = McvtValues + 1;

    public static int Run(string[] args)
    {
        string? inputDir = null, outputDir = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--input-dir": inputDir = args[++i]; break;
                case "--output-dir": outputDir = args[++i]; break;
            }
        }
        if (string.IsNullOrWhiteSpace(inputDir) || string.IsNullOrWhiteSpace(outputDir))
        {
            Console.Error.WriteLine("usage: adt chunk-dump --input-dir <map-dir> --output-dir <out-dir>");
            return 2;
        }
        if (!Directory.Exists(inputDir))
        {
            Console.Error.WriteLine($"input directory not found: {inputDir}");
            return 2;
        }
        Directory.CreateDirectory(outputDir);

        int written = 0, skippedChunks = 0;
        foreach (string path in Directory
            .EnumerateFiles(inputDir, "*.adt")
            .OrderBy(static p => p, StringComparer.Ordinal))
        {
            string stem = Path.GetFileNameWithoutExtension(path);
            // Root ADTs only: skip the Cataclysm split siblings (_tex0 carries MCAL, _obj0 MODF).
            if (stem.EndsWith("_tex0", StringComparison.Ordinal)
                || stem.EndsWith("_obj0", StringComparison.Ordinal))
            {
                continue;
            }

            string outPath = Path.Combine(outputDir, stem + "_chunkdump.bin");
            if (DumpOne(path, outPath, out int emptyChunks))
            {
                written++;
                skippedChunks += emptyChunks;
            }
        }

        Console.WriteLine($"chunk-dump: dir={inputDir} written={written} skipped={skippedChunks} out={outputDir}");
        return written > 0 ? 0 : 1;
    }

    /// <summary>Dumps one root ADT; returns false when the file cannot be read. <paramref name="emptyChunks"/> counts chunks with no MCVT payload (written as 146 zeros).</summary>
    private static bool DumpOne(string input, string output, out int emptyChunks)
    {
        emptyChunks = 0;
        string stem = Path.GetFileNameWithoutExtension(input);
        string[] parts = stem.Split('_');
        int tx = 0, ty = 0;
        if (parts.Length >= 3)
        {
            _ = int.TryParse(parts[^2], out tx);
            _ = int.TryParse(parts[^1], out ty);
        }

        LkAdtData adt;
        try
        {
            adt = LkAdtReader.Read(File.ReadAllBytes(input), null, null, tx, ty);
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"{stem}: READ FAILED: {ex.Message}");
            return false;
        }

        var grid = new float[ChunksPerTile * FloatsPerChunk];
        foreach (LkMcnkData chunk in adt.Chunks)
        {
            int index = (chunk.IndexY * 16) + chunk.IndexX;
            if ((uint)index >= ChunksPerTile)
                continue;

            if (chunk.Heights.Length == 0)
            {
                emptyChunks++;
                continue; // grid is already zero-initialised: 146 zeros
            }

            int offset = index * FloatsPerChunk;
            grid[offset] = chunk.BaseHeight;
            int count = Math.Min(chunk.Heights.Length, McvtValues);
            for (int i = 0; i < count; i++)
                grid[offset + 1 + i] = chunk.Heights[i];
        }

        byte[] bytes = new byte[grid.Length * sizeof(float)];
        Buffer.BlockCopy(grid, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(output, bytes);
        return true;
    }
}
