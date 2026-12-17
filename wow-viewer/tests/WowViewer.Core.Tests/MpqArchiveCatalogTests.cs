using System.IO.Compression;
using System.Text;
using ICSharpCode.SharpZipLib.BZip2;
using WowViewer.Core.IO.Files;

namespace WowViewer.Core.Tests;

public sealed partial class MpqArchiveCatalogTests
{
    [Fact]
    public void LoadArchives_PrefersHigherPriorityPatchData()
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            CreateMpqArchive(
                Path.Combine(tempDirectory, "common.mpq"),
                new MpqEntry("World\\Maps\\Azeroth\\Azeroth.wdt", Encoding.UTF8.GetBytes("base")),
                new MpqEntry("(listfile)", Encoding.UTF8.GetBytes("World\\Maps\\Azeroth\\Azeroth.wdt\n")));

            CreateMpqArchive(
                Path.Combine(tempDirectory, "patch-2.mpq"),
                new MpqEntry("World\\Maps\\Azeroth\\Azeroth.wdt", Encoding.UTF8.GetBytes("patch")));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);

            byte[]? bytes = catalog.ReadFile("World/Maps/Azeroth/Azeroth.wdt");

            Assert.NotNull(bytes);
            Assert.Equal("patch", Encoding.UTF8.GetString(bytes));
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void ReadFile_FallsBackToBaseArchiveWhenPatchDeletesFile()
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            CreateMpqArchive(
                Path.Combine(tempDirectory, "common.mpq"),
                new MpqEntry("Interface\\GlueXML\\GlueXML.toc", Encoding.UTF8.GetBytes("base")));

            CreateMpqArchive(
                Path.Combine(tempDirectory, "patch.mpq"),
                new MpqEntry("Interface\\GlueXML\\GlueXML.toc", Data: null, Deleted: true));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);

            byte[]? bytes = catalog.ReadFile("Interface\\GlueXML\\GlueXML.toc");

            Assert.NotNull(bytes);
            Assert.Equal("base", Encoding.UTF8.GetString(bytes));
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void ExtractInternalListfiles_ReadsListfileEntriesFromArchive()
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            CreateMpqArchive(
                Path.Combine(tempDirectory, "common.mpq"),
                new MpqEntry("(listfile)", Encoding.UTF8.GetBytes("World/Maps/Azeroth/Azeroth.wdt\nCreature/Wolf/Wolf.mdx\n")));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);

            IReadOnlyList<string> files = catalog.ExtractInternalListfiles();

            Assert.Equal(
            [
                "Creature\\Wolf\\Wolf.mdx",
                "World\\Maps\\Azeroth\\Azeroth.wdt",
            ], files.OrderBy(static value => value, StringComparer.OrdinalIgnoreCase).ToArray());
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void ReadFile0FromPath_ReadsFirstStoredEntry()
    {
        string tempDirectory = CreateTempDirectory();
        string archivePath = Path.Combine(tempDirectory, "single.mpq");
        try
        {
            CreateMpqArchive(
                archivePath,
                new MpqEntry("World\\Maps\\Azeroth\\Azeroth.wdt", Encoding.UTF8.GetBytes("root")));

            using MpqArchiveCatalog catalog = new();

            byte[]? bytes = catalog.ReadFile0FromPath(archivePath);

            Assert.NotNull(bytes);
            Assert.Equal("root", Encoding.UTF8.GetString(bytes));
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void ReadFile_ReadsVersion1ArchiveWithHiBlockTableExtension()
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            CreateMpqArchive(
                Path.Combine(tempDirectory, "Patch-Y.mpq"),
                formatVersion: 1,
                new MpqEntry("World\\Maps\\Azeroth\\Azeroth.wdt", Encoding.UTF8.GetBytes("extended")));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);

            byte[]? bytes = catalog.ReadFile("World\\Maps\\Azeroth\\Azeroth.wdt");

            Assert.NotNull(bytes);
            Assert.Equal("extended", Encoding.UTF8.GetString(bytes));
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void LoadArchives_IndexesNestedPerAssetMapMpqsWithoutLoadingThemAsBaseArchives()
    {
        string tempDirectory = CreateTempDirectory();
        string nestedDirectory = Path.Combine(tempDirectory, "Data", "World", "Maps", "Azeroth");
        Directory.CreateDirectory(nestedDirectory);

        try
        {
            CreateMpqArchive(
                Path.Combine(nestedDirectory, "Azeroth.wdt.MPQ"),
                new MpqEntry("World\\Maps\\Azeroth\\Azeroth.wdt", Encoding.UTF8.GetBytes("nested")));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);

            byte[]? bytes = catalog.ReadFile("World\\Maps\\Azeroth\\Azeroth.wdt");

            Assert.NotNull(bytes);
            Assert.Equal("nested", Encoding.UTF8.GetString(bytes));
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void ReadFile_DecompressesZlibSingleUnitEntry()
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            byte[] payload = CreateCompressiblePayload(64);
            CreateMpqArchive(
                Path.Combine(tempDirectory, "common.mpq"),
                new MpqEntry("World\\Maps\\Azeroth\\Azeroth.adt", payload, Compression: MpqCompression.Zlib));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);

            byte[]? bytes = catalog.ReadFile("World\\Maps\\Azeroth\\Azeroth.adt");

            Assert.NotNull(bytes);
            Assert.Equal(payload, bytes);
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void ReadFile_DecompressesBzip2SingleUnitEntry()
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            byte[] payload = CreateCompressiblePayload(64);
            CreateMpqArchive(
                Path.Combine(tempDirectory, "common.mpq"),
                new MpqEntry("World\\Maps\\Azeroth\\Azeroth.adt", payload, Compression: MpqCompression.Bzip2));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);

            byte[]? bytes = catalog.ReadFile("World\\Maps\\Azeroth\\Azeroth.adt");

            Assert.NotNull(bytes);
            Assert.Equal(payload, bytes);
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Theory]
    [InlineData(MpqCompression.None, false)]
    [InlineData(MpqCompression.Zlib, false)]
    [InlineData(MpqCompression.Bzip2, false)]
    [InlineData(MpqCompression.None, true)]
    [InlineData(MpqCompression.Zlib, true)]
    public void ReadFile_DecryptsEncryptedSingleUnitEntry(MpqCompression compression, bool fixKey)
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            byte[] payload = CreateCompressiblePayload(64);
            CreateMpqArchive(
                Path.Combine(tempDirectory, "common.mpq"),
                new MpqEntry(
                    "World\\Maps\\Azeroth\\Azeroth.adt",
                    payload,
                    Compression: compression,
                    Encrypted: true,
                    FixKey: fixKey));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);

            byte[]? bytes = catalog.ReadFile("World\\Maps\\Azeroth\\Azeroth.adt");

            Assert.NotNull(bytes);
            Assert.Equal(payload, bytes);
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void ReadFile_ReadsSectorBasedEntryAcrossMultipleSectors()
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            byte[] payload = CreateCompressiblePayload(256);
            CreateMpqArchive(
                Path.Combine(tempDirectory, "common.mpq"),
                new MpqEntry("World\\Maps\\Azeroth\\Azeroth.adt", payload, SectorBased: true));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);

            byte[]? bytes = catalog.ReadFile("World\\Maps\\Azeroth\\Azeroth.adt");

            Assert.NotNull(bytes);
            Assert.Equal(payload, bytes);
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Theory]
    [InlineData(MpqCompression.Zlib, false)]
    [InlineData(MpqCompression.Bzip2, false)]
    [InlineData(MpqCompression.Zlib, true)]
    [InlineData(MpqCompression.Bzip2, true)]
    public void ReadFile_ReadsSectorBasedCompressedEntry(MpqCompression compression, bool encrypted)
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            byte[] payload = CreateCompressiblePayload(256);
            CreateMpqArchive(
                Path.Combine(tempDirectory, "common.mpq"),
                new MpqEntry(
                    "World\\Maps\\Azeroth\\Azeroth.adt",
                    payload,
                    Compression: compression,
                    Encrypted: encrypted,
                    SectorBased: true));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);

            byte[]? bytes = catalog.ReadFile("World\\Maps\\Azeroth\\Azeroth.adt");

            Assert.NotNull(bytes);
            Assert.Equal(payload, bytes);
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void ReadFile_ResolvesHashTableProbeCollisions()
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            const uint hashTableEntries = 8;
            const string first = "World\\Maps\\Azeroth\\Azeroth.wdt";
            uint firstSlot = HashString(first, 0) % hashTableEntries;
            string? second = null;
            for (int i = 0; i < 10000 && second is null; i++)
            {
                string candidate = $"World\\Maps\\Azeroth\\Probe{i}.wdt";
                if (HashString(candidate, 0) % hashTableEntries == firstSlot)
                {
                    second = candidate;
                }
            }

            Assert.NotNull(second);
            CreateMpqArchive(
                Path.Combine(tempDirectory, "common.mpq"),
                new MpqEntry(first, Encoding.UTF8.GetBytes("first")),
                new MpqEntry(second, Encoding.UTF8.GetBytes("second")));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);

            Assert.Equal("first", Encoding.UTF8.GetString(catalog.ReadFile(first)!));
            Assert.Equal("second", Encoding.UTF8.GetString(catalog.ReadFile(second)!));
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void LoadArchives_DiscoversLocaleDirectoriesAndIgnoresNonLocaleDirectories()
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            string dataDirectory = Path.Combine(tempDirectory, "Data");
            string localeDirectory = Path.Combine(dataDirectory, "enUS");
            string nonLocaleDirectory = Path.Combine(dataDirectory, "misc");
            Directory.CreateDirectory(localeDirectory);
            Directory.CreateDirectory(nonLocaleDirectory);

            const string virtualPath = "World\\Maps\\Azeroth\\Azeroth.wdt";
            CreateMpqArchive(
                Path.Combine(dataDirectory, "common.mpq"),
                new MpqEntry(virtualPath, Encoding.UTF8.GetBytes("base")));
            CreateMpqArchive(
                Path.Combine(localeDirectory, "locale-enUS.mpq"),
                new MpqEntry(virtualPath, Encoding.UTF8.GetBytes("locale")));
            CreateMpqArchive(
                Path.Combine(nonLocaleDirectory, "locale-misc.mpq"),
                new MpqEntry(virtualPath, Encoding.UTF8.GetBytes("ignored")));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);

            byte[]? bytes = catalog.ReadFile(virtualPath);

            Assert.NotNull(bytes);
            Assert.Equal("locale", Encoding.UTF8.GetString(bytes));
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void ReadFileCopiesLowestFirst_ReturnsCopiesInAscendingPriorityOrder()
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            string dataDirectory = Path.Combine(tempDirectory, "Data");
            string localeDirectory = Path.Combine(dataDirectory, "enUS");
            Directory.CreateDirectory(localeDirectory);

            const string virtualPath = "World\\Maps\\Azeroth\\Azeroth.wdt";
            CreateMpqArchive(
                Path.Combine(dataDirectory, "common.mpq"),
                new MpqEntry(virtualPath, Encoding.UTF8.GetBytes("common")));
            CreateMpqArchive(
                Path.Combine(dataDirectory, "expansion.mpq"),
                new MpqEntry(virtualPath, Encoding.UTF8.GetBytes("expansion")));
            CreateMpqArchive(
                Path.Combine(dataDirectory, "locale-enUS.mpq"),
                new MpqEntry(virtualPath, Encoding.UTF8.GetBytes("locale")));
            CreateMpqArchive(
                Path.Combine(dataDirectory, "patch-2.mpq"),
                new MpqEntry(virtualPath, Encoding.UTF8.GetBytes("patch-2")));
            CreateMpqArchive(
                Path.Combine(localeDirectory, "patch-enUS-2.mpq"),
                new MpqEntry(virtualPath, Encoding.UTF8.GetBytes("patch-enUS-2")));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);

            string[] copies = catalog.ReadFileCopiesLowestFirst(virtualPath)
                .Select(static bytes => Encoding.UTF8.GetString(bytes!))
                .ToArray();

            Assert.Equal(["common", "expansion", "locale", "patch-2", "patch-enUS-2"], copies);
            Assert.Equal("patch-enUS-2", Encoding.UTF8.GetString(catalog.ReadFile(virtualPath)!));
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void LoadListfileEntries_AddsOnlyEntriesPresentInLoadedArchives()
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            CreateMpqArchive(
                Path.Combine(tempDirectory, "common.mpq"),
                new MpqEntry("World\\Maps\\Azeroth\\Azeroth.wdt", Encoding.UTF8.GetBytes("wdt")),
                new MpqEntry("DBFilesClient\\Map.dbc", Encoding.UTF8.GetBytes("dbc")));

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);
            catalog.LoadListfileEntries(
            [
                "World/Maps/Azeroth/Azeroth.wdt",
                "DBFilesClient/Map.dbc",
                "World/Maps/Missing/Missing.wdt",
                "ignored;Creature/Wolf/Wolf.mdx",
            ]);

            IReadOnlyList<string> known = catalog.GetAllKnownFiles();

            Assert.Contains("World\\Maps\\Azeroth\\Azeroth.wdt", known);
            Assert.Contains("DBFilesClient\\Map.dbc", known);
            Assert.DoesNotContain("World\\Maps\\Missing\\Missing.wdt", known);
            Assert.DoesNotContain("Creature\\Wolf\\Wolf.mdx", known);
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    [Fact]
    public void LoadListfile_ReadsEntriesFromDiskFileAndFiltersToArchiveContents()
    {
        string tempDirectory = CreateTempDirectory();
        try
        {
            CreateMpqArchive(
                Path.Combine(tempDirectory, "common.mpq"),
                new MpqEntry("World\\Maps\\Azeroth\\Azeroth.wdt", Encoding.UTF8.GetBytes("wdt")));
            string listfilePath = Path.Combine(tempDirectory, "listfile.txt");
            File.WriteAllText(
                listfilePath,
                "World/Maps/Azeroth/Azeroth.wdt\nWorld/Maps/Missing/Missing.wdt\n");

            using MpqArchiveCatalog catalog = new();
            catalog.LoadArchives([tempDirectory]);
            catalog.LoadListfile(listfilePath);

            IReadOnlyList<string> known = catalog.GetAllKnownFiles();

            Assert.Contains("World\\Maps\\Azeroth\\Azeroth.wdt", known);
            Assert.DoesNotContain("World\\Maps\\Missing\\Missing.wdt", known);
        }
        finally
        {
            Directory.Delete(tempDirectory, recursive: true);
        }
    }

    internal static string CreateTempDirectory()
    {
        string directory = Path.Combine(Path.GetTempPath(), $"wowviewer-mpq-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        return directory;
    }

    internal static void CreateMpqArchive(string archivePath, params MpqEntry[] entries)
    {
        CreateMpqArchive(archivePath, formatVersion: 0, entries);
    }

    internal static void CreateMpqArchive(string archivePath, ushort formatVersion, params MpqEntry[] entries)
    {
        const uint flagExists = 0x80000000;
        const uint flagSingleUnit = 0x01000000;
        const uint hashEntryEmpty = 0xFFFFFFFF;
        const uint hashNameA = 1;
        const uint hashNameB = 2;
        const uint hashTableIndex = 0;
        const uint hashFileKey = 3;
        const uint sectorSize = 512u << 3;

        int hashTableEntries = NextPowerOfTwo(Math.Max(8, entries.Length * 2));
        int blockTableEntries = entries.Length;
        int headerSize = formatVersion >= 1 ? 44 : 32;
        int hashTableSize = hashTableEntries * 16;
        int blockTableSize = blockTableEntries * 16;
        int hiBlockTableSize = formatVersion >= 1 ? blockTableEntries * sizeof(ushort) : 0;
        int currentOffset = headerSize + hashTableSize + blockTableSize + hiBlockTableSize;

        List<byte[]> filePayloads = [];
        uint[] blockTable = new uint[blockTableEntries * 4];
        ushort[] hiBlockTable = new ushort[blockTableEntries];
        for (int i = 0; i < entries.Length; i++)
        {
            MpqEntry entry = entries[i];
            byte[] payload = entry.Data ?? [];
            uint blockOffset = (uint)currentOffset;
            uint blockSize;
            uint fileSize;
            uint flags = flagExists;

            if (entry.Deleted)
            {
                blockSize = 0;
                fileSize = 0;
                flags |= flagSingleUnit;
            }
            else
            {
                fileSize = (uint)payload.Length;
                byte[] stored;
                uint entryFlags;
                if (entry.SectorBased)
                {
                    stored = BuildSectorBlock(payload, entry, blockOffset, fileSize, sectorSize, out entryFlags);
                }
                else
                {
                    stored = BuildSingleUnitPayload(payload, entry, blockOffset, fileSize, out entryFlags);
                    entryFlags |= flagSingleUnit;
                }

                flags |= entryFlags;
                blockSize = (uint)stored.Length;
                payload = stored;
            }

            blockTable[i * 4] = blockOffset;
            blockTable[i * 4 + 1] = blockSize;
            blockTable[i * 4 + 2] = fileSize;
            blockTable[i * 4 + 3] = flags;

            filePayloads.Add(payload);
            currentOffset += payload.Length;
        }

        uint[] hashTable = new uint[hashTableEntries * 4];
        for (int i = 0; i < hashTableEntries; i++)
        {
            hashTable[i * 4 + 3] = hashEntryEmpty;
        }

        for (int blockIndex = 0; blockIndex < entries.Length; blockIndex++)
        {
            string normalizedName = NormalizeVirtualPath(entries[blockIndex].Name);
            uint slot = HashString(normalizedName, hashTableIndex) % (uint)hashTableEntries;
            while (hashTable[slot * 4 + 3] != hashEntryEmpty)
            {
                slot = (slot + 1) % (uint)hashTableEntries;
            }

            hashTable[slot * 4] = HashString(normalizedName, hashNameA);
            hashTable[slot * 4 + 1] = HashString(normalizedName, hashNameB);
            hashTable[slot * 4 + 2] = 0;
            hashTable[slot * 4 + 3] = (uint)blockIndex;
        }

        EncryptBlock(hashTable, HashString("(hash table)", hashFileKey));
        EncryptBlock(blockTable, HashString("(block table)", hashFileKey));

        using FileStream stream = new(archivePath, FileMode.Create, FileAccess.Write, FileShare.None);
        using BinaryWriter writer = new(stream);
        writer.Write(0x1A51504D);
        writer.Write((uint)headerSize);
        writer.Write((uint)currentOffset);
        writer.Write(formatVersion);
        writer.Write((ushort)3);
        writer.Write((uint)headerSize);
        writer.Write((uint)(headerSize + hashTableSize));
        writer.Write((uint)hashTableEntries);
        writer.Write((uint)blockTableEntries);

        if (formatVersion >= 1)
        {
            writer.Write((ulong)(headerSize + hashTableSize + blockTableSize));
            writer.Write((ushort)0);
            writer.Write((ushort)0);
        }

        foreach (uint value in hashTable)
        {
            writer.Write(value);
        }

        foreach (uint value in blockTable)
        {
            writer.Write(value);
        }

        if (formatVersion >= 1)
        {
            foreach (ushort value in hiBlockTable)
            {
                writer.Write(value);
            }
        }

        foreach (byte[] payload in filePayloads)
        {
            writer.Write(payload);
        }
    }

    private static int NextPowerOfTwo(int value)
    {
        int result = 1;
        while (result < value)
        {
            result <<= 1;
        }

        return result;
    }

    private static string NormalizeVirtualPath(string value)
    {
        return value.Replace('/', '\\');
    }

    private static uint HashString(string value, uint hashType)
    {
        uint seed1 = 0x7FED7FED;
        uint seed2 = 0xEEEEEEEE;

        foreach (char character in value.ToUpperInvariant())
        {
            uint ch = (byte)character;
            seed1 = CryptTable[hashType * 0x100 + ch] ^ (seed1 + seed2);
            seed2 = ch + seed1 + seed2 + (seed2 << 5) + 3;
        }

        return seed1;
    }

    private static void EncryptBlock(uint[] data, uint key)
    {
        uint seed = 0xEEEEEEEE;
        for (int i = 0; i < data.Length; i++)
        {
            uint plain = data[i];
            seed += CryptTable[0x400 + (key & 0xFF)];
            data[i] = plain ^ (key + seed);
            key = ((~key << 0x15) + 0x11111111) | (key >> 0x0B);
            seed = plain + seed + (seed << 5) + 3;
        }
    }

    private static readonly uint[] CryptTable = BuildCryptTable();

    private static uint[] BuildCryptTable()
    {
        uint[] table = new uint[0x500];
        uint seed = 0x00100001;
        for (uint i = 0; i < 0x100; i++)
        {
            uint index = i;
            for (int j = 0; j < 5; j++, index += 0x100)
            {
                seed = (seed * 125 + 3) % 0x2AAAAB;
                uint temp1 = (seed & 0xFFFF) << 16;
                seed = (seed * 125 + 3) % 0x2AAAAB;
                uint temp2 = seed & 0xFFFF;
                table[index] = temp1 | temp2;
            }
        }

        return table;
    }

    private static byte[] CreateCompressiblePayload(int repeatCount)
    {
        return Encoding.UTF8.GetBytes(string.Concat(Enumerable.Repeat("World of Warcraft MPQ parity payload. ", repeatCount)));
    }

    private static byte[] BuildSingleUnitPayload(byte[] payload, MpqEntry entry, uint blockOffset, uint fileSize, out uint flags)
    {
        const uint flagCompressed = 0x00000200;
        const uint flagEncrypted = 0x00010000;
        const uint flagFixKey = 0x00020000;
        const uint hashFileKey = 3;

        flags = 0;
        byte[] stored = payload;
        if (entry.Compression != MpqCompression.None)
        {
            stored = CompressPayload(payload, entry.Compression);
            flags |= flagCompressed;
        }

        if (entry.Encrypted)
        {
            uint key = HashString(NormalizeVirtualPath(entry.Name), hashFileKey);
            if (entry.FixKey)
            {
                key = (key + blockOffset) ^ fileSize;
                flags |= flagFixKey;
            }

            stored = (byte[])stored.Clone();
            EncryptData(stored, key);
            flags |= flagEncrypted;
        }

        return stored;
    }

    private static byte[] BuildSectorBlock(byte[] payload, MpqEntry entry, uint blockOffset, uint fileSize, uint sectorSize, out uint flags)
    {
        const uint flagCompressed = 0x00000200;
        const uint flagEncrypted = 0x00010000;
        const uint flagFixKey = 0x00020000;
        const uint hashFileKey = 3;

        flags = 0;
        uint key = 0;
        if (entry.Encrypted)
        {
            key = HashString(NormalizeVirtualPath(entry.Name), hashFileKey);
            if (entry.FixKey)
            {
                key = (key + blockOffset) ^ fileSize;
                flags |= flagFixKey;
            }

            flags |= flagEncrypted;
        }

        int sectorCount = payload.Length == 0 ? 0 : (int)((payload.Length + sectorSize - 1) / sectorSize);
        List<byte[]> sectors = [];
        for (int sectorIndex = 0; sectorIndex < sectorCount; sectorIndex++)
        {
            int start = (int)(sectorIndex * sectorSize);
            int length = Math.Min((int)sectorSize, payload.Length - start);
            byte[] sector = new byte[length];
            Array.Copy(payload, start, sector, 0, length);
            if (entry.Compression != MpqCompression.None)
            {
                byte[] compressed = CompressPayload(sector, entry.Compression);
                if (compressed.Length < length)
                {
                    sector = compressed;
                    flags |= flagCompressed;
                }
            }

            if (entry.Encrypted)
            {
                EncryptData(sector, key + (uint)sectorIndex);
            }

            sectors.Add(sector);
        }

        int tableSize = 4 * (sectorCount + 1);
        uint[] offsets = new uint[sectorCount + 1];
        uint running = (uint)tableSize;
        for (int i = 0; i < sectorCount; i++)
        {
            offsets[i] = running;
            running += (uint)sectors[i].Length;
        }

        offsets[sectorCount] = running;

        byte[] offsetBytes = new byte[tableSize];
        Buffer.BlockCopy(offsets, 0, offsetBytes, 0, tableSize);
        if (entry.Encrypted)
        {
            EncryptData(offsetBytes, key - 1);
        }

        using MemoryStream output = new();
        output.Write(offsetBytes, 0, offsetBytes.Length);
        foreach (byte[] sector in sectors)
        {
            output.Write(sector, 0, sector.Length);
        }

        return output.ToArray();
    }

    private static byte[] CompressPayload(byte[] payload, MpqCompression compression)
    {
        using MemoryStream output = new();
        switch (compression)
        {
            case MpqCompression.Zlib:
                output.WriteByte(0x02);
                output.WriteByte(0x78);
                output.WriteByte(0x9C);
                using (DeflateStream deflate = new(output, CompressionLevel.Optimal, leaveOpen: true))
                {
                    deflate.Write(payload, 0, payload.Length);
                }

                break;
            case MpqCompression.Bzip2:
                output.WriteByte(0x10);
                using (BZip2OutputStream bzip = new(output, 1))
                {
                    bzip.Write(payload, 0, payload.Length);
                }

                break;
            default:
                throw new InvalidOperationException($"Unsupported compression: {compression}");
        }

        return output.ToArray();
    }

    private static void EncryptData(byte[] data, uint key)
    {
        uint seed = 0xEEEEEEEE;
        int numBlocks = data.Length / 4;
        for (int i = 0; i < numBlocks; i++)
        {
            int offset = i * 4;
            uint plain = (uint)(data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16) | (data[offset + 3] << 24));
            seed += CryptTable[0x400 + (key & 0xFF)];
            uint cipher = plain ^ (key + seed);
            key = ((~key << 0x15) + 0x11111111) | (key >> 0x0B);
            seed = plain + seed + (seed << 5) + 3;
            data[offset] = (byte)(cipher & 0xFF);
            data[offset + 1] = (byte)((cipher >> 8) & 0xFF);
            data[offset + 2] = (byte)((cipher >> 16) & 0xFF);
            data[offset + 3] = (byte)((cipher >> 24) & 0xFF);
        }
    }

    public enum MpqCompression
    {
        None,
        Zlib,
        Bzip2,
    }

    internal sealed record MpqEntry(
        string Name,
        byte[]? Data,
        bool Deleted = false,
        MpqCompression Compression = MpqCompression.None,
        bool Encrypted = false,
        bool FixKey = false,
        bool SectorBased = false);
}