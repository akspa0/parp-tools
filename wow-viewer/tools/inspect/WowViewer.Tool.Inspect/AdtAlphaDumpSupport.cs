using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

/// <summary>
/// <c>inspect adt alpha-dump</c>: writes a tile's 256x256x4 alpha-mask grid as raw
/// little-endian float32 bytes for the Spec 318 alpha-mask paste query. C# owns ADT
/// parsing; Python never reads ADT binaries.
/// </summary>
internal static class AdtAlphaDumpSupport
{
    private const int TileChunks = 16;
    private const int ChunkAlphaSize = 64;
    private const int TileAlphaSize = 256;

    public static int Run(string[] args)
    {
        string? input = null, output = null, inputDir = null, outputDir = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--input": input = args[++i]; break;
                case "--output": output = args[++i]; break;
                case "--input-dir": inputDir = args[++i]; break;
                case "--output-dir": outputDir = args[++i]; break;
            }
        }
        if (!string.IsNullOrWhiteSpace(inputDir) && !string.IsNullOrWhiteSpace(outputDir))
            return RunDirectory(inputDir, outputDir);
        if (string.IsNullOrWhiteSpace(input) || string.IsNullOrWhiteSpace(output) || !File.Exists(input))
        {
            Console.Error.WriteLine(
                "usage: adt alpha-dump --input <file.adt|_tex0.adt> --output <alpha.bin>\n" +
                "       adt alpha-dump --input-dir <map-dir> --output-dir <out-dir>");
            return 2;
        }
        return DumpOne(input, output);
    }

    private static int RunDirectory(string inputDir, string outputDir)
    {
        if (!Directory.Exists(inputDir))
        {
            Console.Error.WriteLine($"input directory not found: {inputDir}");
            return 2;
        }
        Directory.CreateDirectory(outputDir);
        int written = 0, skipped = 0;
        foreach (string path in Directory.EnumerateFiles(inputDir, "*_tex0.adt").OrderBy(static p => p))
        {
            string stem = Path.GetFileNameWithoutExtension(path);
            string outPath = Path.Combine(outputDir, stem + "_alpha.bin");
            int code = DumpOne(path, outPath, quiet: true);
            if (code == 0) written++;
            else skipped++;
        }
        Console.WriteLine($"alpha-dump: dir={inputDir} written={written} skipped={skipped} out={outputDir}");
        return written > 0 ? 0 : 1;
    }

    private static int DumpOne(string input, string output, bool quiet = false)
    {
        AdtTextureFile textureFile = AdtTextureReader.Read(input, AdtMcalDecodeProfile.Cataclysm400);
        var grid = new float[TileAlphaSize * TileAlphaSize * 4];
        bool any = false;
        int chunksWithAlpha = 0;
        foreach (AdtTextureChunk chunk in textureFile.Chunks)
        {
            if (chunk.Layers.Count <= 1)
                continue;
            int chunkX = chunk.ChunkX;
            int chunkY = chunk.ChunkY;
            if ((uint)chunkX >= TileChunks || (uint)chunkY >= TileChunks)
                continue;

            bool chunkAny = false;
            for (int layer = 1; layer < chunk.Layers.Count && layer < 4; layer++)
            {
                byte[]? alphaMap = chunk.Layers[layer].DecodedAlpha?.AlphaMap;
                if (alphaMap is null || alphaMap.Length < ChunkAlphaSize * ChunkAlphaSize)
                    continue;
                chunkAny = true;
                any = true;
                // The tile grid is 256x256 (16x16 pixels per chunk); the native MCAL
                // block is 64x64, so downsample 4x into the tile grid.
                for (int y = 0; y < 16; y++)
                {
                    int rowBase = ((chunkY * 16) + y) * TileAlphaSize;
                    for (int x = 0; x < 16; x++)
                    {
                        int sum = 0;
                        for (int sy = 0; sy < 4; sy++)
                            for (int sx = 0; sx < 4; sx++)
                                sum += alphaMap[(((y * 4) + sy) * ChunkAlphaSize) + ((x * 4) + sx)];
                        int target = ((rowBase + (chunkX * 16) + x) * 4) + layer;
                        grid[target] = (sum / 16f) / 255f;
                    }
                }
            }
            if (chunkAny)
                chunksWithAlpha++;
        }

        if (!any)
        {
            if (!quiet)
                Console.Error.WriteLine("no MCAL overlay alpha in ADT");
            return 1;
        }

        byte[] bytes = new byte[grid.Length * sizeof(float)];
        Buffer.BlockCopy(grid, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(output, bytes);
        if (!quiet)
            Console.WriteLine(
                $"alpha-dump: {output} ({bytes.Length} bytes) chunks={textureFile.Chunks.Count} " +
                $"chunksWithAlpha={chunksWithAlpha} layers={textureFile.TextureNames.Count}");
        return 0;
    }
}
