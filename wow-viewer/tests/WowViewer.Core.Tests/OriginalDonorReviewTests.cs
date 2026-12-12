using System.Security.Cryptography;
using System.Text;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.IO.PM4Terrain;

namespace WowViewer.Core.Tests;

/// <summary>
/// T018: <see cref="OriginalDonorReview.Resolve(CellCandidate)"/> applies the D4 transform and the
/// per-match <c>zScale * donor + zOffset</c> map. A synthetic donor ADT is served from a synthetic MPQ
/// so the full read path (digest check, LK parse, transform, scale) is exercised.
/// </summary>
public sealed class OriginalDonorReviewTests
{
    [Fact]
    public void ResolveCandidateAppliesTransformAndZScale()
    {
        string work = DonorBrushTransferTests.NewWorkDirectory();
        try
        {
            const string virtualPath = @"World\Maps\Donor\Donor_0_0.adt";
            byte[] donor = DonorBrushTransferTests.BuildAdtFromMcvt(static (_, v) => v);
            CreateMpqArchive(Path.Combine(work, "donor.mpq"), new MpqEntry(virtualPath, donor));

            string sha = Convert.ToHexString(SHA256.HashData(donor));
            using var catalog = new MpqArchiveCatalog();
            catalog.LoadArchives([work]);
            var review = new OriginalDonorReview(catalog,
                new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { [virtualPath] = sha });

            float[] scaled = review.Resolve(
                new CellCandidate("Donor", 0, 0, DonorDihedralTransform.Identity, 0f, 2f, 5f));
            for (int i = 0; i < 145; i++)
                Assert.Equal((2f * i) + 5f, scaled[i]);

            // Rot90 maps target vertex 0 to source vertex 8 (see WdlCellMatcherTests).
            float[] rotated = review.Resolve(
                new CellCandidate("Donor", 0, 0, DonorDihedralTransform.Rot90, 0f, 1f, 0f));
            Assert.Equal(8f, rotated[0]);
        }
        finally
        {
            DonorBrushTransferTests.DeleteWorkDirectory(work);
        }
    }

    [Fact]
    public void ApplyScaleRejectsNonFiniteResult()
    {
        float[] mesh = new float[145];
        mesh[3] = float.NaN;
        Assert.Throws<InvalidDataException>(() => OriginalDonorReview.ApplyScale(mesh, 1f, 0f));
    }

    private static void CreateMpqArchive(string archivePath, params MpqEntry[] entries)
    {
        const uint flagExists = 0x80000000;
        const uint flagSingleUnit = 0x01000000;
        const uint hashEntryEmpty = 0xFFFFFFFF;
        const uint hashNameA = 1;
        const uint hashNameB = 2;
        const uint hashTableIndex = 0;
        const uint hashFileKey = 3;

        int hashTableEntries = NextPowerOfTwo(Math.Max(8, entries.Length * 2));
        int blockTableEntries = entries.Length;
        const int headerSize = 32;
        int hashTableSize = hashTableEntries * 16;
        int blockTableSize = blockTableEntries * 16;
        int currentOffset = headerSize + hashTableSize + blockTableSize;

        List<byte[]> filePayloads = [];
        uint[] blockTable = new uint[blockTableEntries * 4];
        for (int i = 0; i < entries.Length; i++)
        {
            byte[] payload = entries[i].Data ?? [];
            blockTable[i * 4] = (uint)currentOffset;
            blockTable[i * 4 + 1] = (uint)payload.Length;
            blockTable[i * 4 + 2] = (uint)payload.Length;
            blockTable[i * 4 + 3] = flagExists | flagSingleUnit;
            filePayloads.Add(payload);
            currentOffset += payload.Length;
        }

        uint[] hashTable = new uint[hashTableEntries * 4];
        for (int i = 0; i < hashTableEntries; i++)
            hashTable[i * 4 + 3] = hashEntryEmpty;

        for (int blockIndex = 0; blockIndex < entries.Length; blockIndex++)
        {
            string normalizedName = entries[blockIndex].Name.Replace('/', '\\');
            uint slot = HashString(normalizedName, hashTableIndex) % (uint)hashTableEntries;
            while (hashTable[slot * 4 + 3] != hashEntryEmpty)
                slot = (slot + 1) % (uint)hashTableEntries;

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
        writer.Write((ushort)0);
        writer.Write((ushort)3);
        writer.Write((uint)headerSize);
        writer.Write((uint)(headerSize + hashTableSize));
        writer.Write((uint)hashTableEntries);
        writer.Write((uint)blockTableEntries);
        foreach (uint value in hashTable) writer.Write(value);
        foreach (uint value in blockTable) writer.Write(value);
        foreach (byte[] payload in filePayloads) writer.Write(payload);
    }

    private static int NextPowerOfTwo(int value)
    {
        int result = 1;
        while (result < value) result <<= 1;
        return result;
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

    private sealed record MpqEntry(string Name, byte[]? Data);
}
