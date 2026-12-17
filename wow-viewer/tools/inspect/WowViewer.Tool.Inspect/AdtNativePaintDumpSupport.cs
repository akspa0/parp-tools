using System.Globalization;
using System.Text;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

/// <summary>
/// <c>inspect adt native-paint-dump</c>: writes the native 64x64 MCAL alpha maps and the
/// full MCLY layer stack (texture IDs, flags, alpha offsets, effect IDs) for all 256
/// chunks of a tile as a deterministic little-endian PAINT1 binary. No downsampling,
/// no quantisation, no single-hash collapse and no minimap gate. C# owns ADT parsing;
/// Python never reads ADT binaries.
/// </summary>
internal static class AdtNativePaintDumpSupport
{
	private const int TileChunks = 16;
	private const int ChunkAlphaSize = 64;
	private const int AlphaMapBytes = ChunkAlphaSize * ChunkAlphaSize; // 4096
	private const int ChunkCount = TileChunks * TileChunks; // 256
	private const int MaxLayers = 4;

	private static readonly byte[] Magic = "PAINT1"u8.ToArray();
	private static readonly byte[] EmptyAlpha = new byte[AlphaMapBytes];

	public static int Run(string[] args)
	{
		string? input = null, output = null, inputDir = null, outputDir = null;
		string? client = null, map = null, tiles = null;
		for (int i = 0; i < args.Length; i++)
		{
			switch (args[i])
			{
				case "--input": input = args[++i]; break;
				case "--output": output = args[++i]; break;
				case "--input-dir": inputDir = args[++i]; break;
				case "--output-dir": outputDir = args[++i]; break;
				case "--client": client = args[++i]; break;
				case "--map": map = args[++i]; break;
				case "--tiles": tiles = args[++i]; break;
			}
		}
		if (!string.IsNullOrWhiteSpace(client) && !string.IsNullOrWhiteSpace(map) &&
			!string.IsNullOrWhiteSpace(outputDir))
			return RunClient(client, map, tiles, outputDir);
		if (!string.IsNullOrWhiteSpace(inputDir) && !string.IsNullOrWhiteSpace(outputDir))
			return RunDirectory(inputDir, outputDir);
		if (string.IsNullOrWhiteSpace(input) || string.IsNullOrWhiteSpace(output) || !File.Exists(input))
		{
			Console.Error.WriteLine(
				"usage: adt native-paint-dump --input <file.adt> --output <paint.bin>\n" +
				"       adt native-paint-dump --input-dir <map-dir> --output-dir <out-dir>\n" +
				"       adt native-paint-dump --client <client-root> --map <name[,name...]> [--tiles <x_y,x_y>] --output-dir <out-dir>");
			return 2;
		}
		return DumpOne(input, output, quiet: false);
	}

	/// <summary>
	/// Donor mode: read ADTs straight from a client's MPQ archives through the proven
	/// <see cref="MpqArchiveCatalog"/> and write the same native PAINT1 binary. No extraction
	/// scripts and no downsampled zarr fallback — the donor paint stays native 64x64 MCAL.
	/// <c>--map</c> accepts a comma-separated list; <c>--tiles</c> is optional and, when absent,
	/// the whole map is enumerated from its WDT (or by probing all 64x64 slots when no WDT exists).
	/// </summary>
	private static int RunClient(string clientRoot, string mapList, string? tiles, string outputDir)
	{
		if (!Directory.Exists(clientRoot))
		{
			Console.Error.WriteLine($"client root not found: {clientRoot}");
			return 2;
		}
		string[] maps = mapList.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
		if (maps.Length == 0)
		{
			Console.Error.WriteLine("native-paint-dump: --map requires at least one map name");
			return 2;
		}
		Directory.CreateDirectory(outputDir);
		int written = 0, skipped = 0;
		int missingAdt = 0, badTileToken = 0, parseError = 0;
		using var catalog = new MpqArchiveCatalog();
		catalog.LoadArchives([clientRoot]);

		foreach (string map in maps)
		{
			IReadOnlyList<(int X, int Y)> tileList;
			if (!string.IsNullOrWhiteSpace(tiles))
			{
				var parsed = new List<(int X, int Y)>();
				foreach (string token in tiles.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
				{
					string[] parts = token.Split('_');
					if (parts.Length != 2 ||
						!int.TryParse(parts[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out int tileX) ||
						!int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int tileY))
					{
						Console.Error.WriteLine($"native-paint-dump: bad --tiles token '{token}'; expected x_y");
						badTileToken++;
						skipped++;
						continue;
					}
					parsed.Add((tileX, tileY));
				}
				tileList = parsed;
			}
			else
			{
				tileList = EnumerateMapTiles(catalog, map);
			}

			foreach ((int tileX, int tileY) in tileList)
			{
				string virtualPath = $"World\\Maps\\{map}\\{map}_{tileX}_{tileY}.adt";
				byte[]? adtBytes = catalog.ReadFile(virtualPath);
				if (adtBytes is null || adtBytes.Length == 0)
				{
					Console.Error.WriteLine($"native-paint-dump: missing-adt {virtualPath}");
					missingAdt++;
					skipped++;
					continue;
				}
				string stem = $"{map}_{tileX}_{tileY}";
				string outPath = Path.Combine(outputDir, stem + "_paint.bin");
				int code = DumpOne(virtualPath, outPath, quiet: true, tileName: stem, adtBytes: adtBytes);
				if (code == 0)
				{
					written++;
				}
				else
				{
					Console.Error.WriteLine($"native-paint-dump: parse-error {virtualPath}");
					parseError++;
					skipped++;
				}
			}
		}

		Console.WriteLine(
			$"native-paint-dump: written={written} skipped={skipped} " +
			$"(missing-adt={missingAdt} bad-tile-token={badTileToken} parse-error={parseError}) out={outputDir}");
		return written > 0 ? 0 : 1;
	}

	/// <summary>
	/// Whole-map tile enumeration: prefer the map WDT's MAIN occupancy table; when the WDT is
	/// absent or unreadable, probe all 64x64 tile slots and keep the ones whose ADT resolves.
	/// Absent slots in the probe are empty map space, not skips.
	/// </summary>
	private static IReadOnlyList<(int X, int Y)> EnumerateMapTiles(MpqArchiveCatalog catalog, string map)
	{
		string wdtPath = $"World\\Maps\\{map}\\{map}.wdt";
		byte[]? wdtBytes = catalog.ReadFile(wdtPath);
		if (wdtBytes is { Length: > 0 })
		{
			try
			{
				using var stream = new MemoryStream(wdtBytes, writable: false);
				MapFileSummary summary = MapFileSummaryReader.Read(stream, wdtPath);
				IReadOnlyList<WdtTileCoordinate> occupied = WdtTileIndexReader.ReadOccupiedTiles(stream, summary);
				return occupied.Select(static tile => (tile.TileX, tile.TileY)).ToList();
			}
			catch (Exception ex) when (ex is IOException or InvalidDataException or ArgumentException)
			{
				Console.Error.WriteLine($"native-paint-dump: wdt-parse-error {wdtPath}: {ex.Message}; probing 64x64 slots");
			}
		}

		var tiles = new List<(int X, int Y)>();
		for (int y = 0; y < 64; y++)
		{
			for (int x = 0; x < 64; x++)
			{
				string virtualPath = $"World\\Maps\\{map}\\{map}_{x}_{y}.adt";
				byte[]? adtBytes = catalog.ReadFile(virtualPath);
				if (adtBytes is { Length: > 0 })
					tiles.Add((x, y));
			}
		}
		return tiles;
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
		foreach (string path in Directory.EnumerateFiles(inputDir, "*.adt").OrderBy(static p => p, StringComparer.Ordinal))
		{
			string fileName = Path.GetFileName(path);
			if (fileName.EndsWith("_tex0.adt", StringComparison.OrdinalIgnoreCase) ||
				fileName.EndsWith("_obj0.adt", StringComparison.OrdinalIgnoreCase))
				continue;

			string stem = Path.GetFileNameWithoutExtension(path);
			// The texture reader does not auto-resolve the _tex0 companion; the dev alpha
			// lives there, so prefer it when present and fall back to the root ADT itself.
			string companion = Path.Combine(inputDir, stem + "_tex0.adt");
			string texturePath = File.Exists(companion) ? companion : path;
			string outPath = Path.Combine(outputDir, stem + "_paint.bin");
			int code = DumpOne(texturePath, outPath, quiet: true, tileName: stem);
			if (code == 0) written++;
			else skipped++;
		}
		Console.WriteLine($"native-paint-dump: written={written} skipped={skipped} out={outputDir}");
		return written > 0 ? 0 : 1;
	}

	private static int DumpOne(
		string texturePath,
		string output,
		bool quiet,
		string? tileName = null,
		byte[]? adtBytes = null)
	{
		try
		{
			AdtTextureFile textureFile = adtBytes is not null
				? ReadFromBytes(adtBytes, texturePath)
				: AdtTextureReader.Read(texturePath, AdtMcalDecodeProfile.Cataclysm400);

			// Tile coordinates come from the root stem (directory mode) or the input filename
			// (single-file mode). If they cannot be parsed, fall back to 0,0.
			ParseTileCoordinates(tileName ?? Path.GetFileNameWithoutExtension(texturePath), out int tileX, out int tileY);

			// Do not rely on Chunks ordering: index by row-major slot and emit all 256 slots.
			var bySlot = new Dictionary<int, AdtTextureChunk>(textureFile.Chunks.Count);
			foreach (AdtTextureChunk chunk in textureFile.Chunks)
			{
				if ((uint)chunk.ChunkX < TileChunks && (uint)chunk.ChunkY < TileChunks)
					bySlot[(chunk.ChunkY * TileChunks) + chunk.ChunkX] = chunk;
			}

			using var buffer = new MemoryStream();
			using (var writer = new BinaryWriter(buffer, Encoding.UTF8, leaveOpen: true))
			{
				writer.Write(Magic); // 6 ASCII bytes: PAINT1
				writer.Write(tileX);
				writer.Write(tileY);
				writer.Write(ChunkCount);

				for (int slot = 0; slot < ChunkCount; slot++)
				{
					if (!bySlot.TryGetValue(slot, out AdtTextureChunk? chunk))
					{
						writer.Write(0); // missing chunk: layer count 0
						continue;
					}

					int layerCount = Math.Clamp(chunk.Layers.Count, 0, MaxLayers);
					writer.Write(layerCount);
					for (int i = 0; i < layerCount; i++)
					{
						AdtTextureChunkLayer layer = chunk.Layers[i];
						writer.Write((int)layer.TextureId);
						writer.Write((int)layer.Flags);
						writer.Write((int)layer.AlphaOffset);
						writer.Write((int)layer.EffectId);

						// Native 64x64 MCAL, verbatim: no downsampling, no quantisation, no hash.
						byte[]? alphaMap = layer.DecodedAlpha?.AlphaMap;
						if (alphaMap is not null && alphaMap.Length >= AlphaMapBytes)
							writer.Write(alphaMap, 0, AlphaMapBytes);
						else
							writer.Write(EmptyAlpha, 0, AlphaMapBytes);
					}
				}
			}

			byte[] bytes = buffer.ToArray();
			File.WriteAllBytes(output, bytes);
			if (!quiet)
				Console.WriteLine(
					$"native-paint-dump: {output} ({bytes.Length} bytes) chunks={textureFile.Chunks.Count} " +
					$"layers={textureFile.TextureNames.Count}");
			return 0;
		}
		catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException or ArgumentException)
		{
			if (!quiet)
				Console.Error.WriteLine($"native-paint-dump: failed for {texturePath}: {ex.Message}");
			return 1;
		}
	}

	private static AdtTextureFile ReadFromBytes(byte[] adtBytes, string virtualPath)
	{
		using var stream = new MemoryStream(adtBytes, writable: false);
		MapFileSummary summary = MapFileSummaryReader.Read(stream, virtualPath);
		return AdtTextureReader.Read(stream, summary, AdtMcalDecodeProfile.Cataclysm400);
	}

	private static void ParseTileCoordinates(string name, out int tileX, out int tileY)
	{
		tileX = 0;
		tileY = 0;
		string[] parts = name.Split('_');
		if (parts.Length < 3)
			return;
		int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out tileX);
		int.TryParse(parts[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out tileY);
	}
}
