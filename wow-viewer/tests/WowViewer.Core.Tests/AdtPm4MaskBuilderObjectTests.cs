using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// Focused tests for the PM4 object-footprint mask added to <see cref="AdtPm4MaskBuilder"/>.
/// The fixture is a minimal synthetic PM4 written under the test output root; no ADT, PM4 or
/// terrain file under <c>test_data</c> is read or written.
/// </summary>
public sealed class AdtPm4MaskBuilderObjectTests
{
    [Fact]
    public void TryBuildWithObjects_ProducesDeterministicTileBoundedMask_AndPreservesExistingMasks()
    {
        string root = Path.Combine(AppContext.BaseDirectory, "pm4-object-mask-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            string bothDir = Path.Combine(root, "both");
            string inOnlyDir = Path.Combine(root, "in-only");
            Directory.CreateDirectory(bothDir);
            Directory.CreateDirectory(inOnlyDir);

            // The builder only parses the ADT filename; the file body is never read.
            File.WriteAllBytes(Path.Combine(bothDir, "development_1_0.adt"), []);
            File.WriteAllBytes(Path.Combine(bothDir, "in_tile.pm4"), InTilePm4());
            File.WriteAllBytes(Path.Combine(bothDir, "out_tile.pm4"), OutTilePm4());

            File.WriteAllBytes(Path.Combine(inOnlyDir, "development_1_0.adt"), []);
            File.WriteAllBytes(Path.Combine(inOnlyDir, "in_tile.pm4"), InTilePm4());

            string adt = Path.Combine(bothDir, "development_1_0.adt");
            string inOnlyAdt = Path.Combine(inOnlyDir, "development_1_0.adt");

            Assert.True(AdtPm4MaskBuilder.TryBuildWithObjects(
                adt, out float[,]? path, out float[,]? building, out float[,]? mprl, out float[,]? objects));
            Assert.True(AdtPm4MaskBuilder.TryBuildWithObjects(
                adt, out _, out _, out _, out float[,]? objectsAgain));
            Assert.True(AdtPm4MaskBuilder.TryBuildWithObjects(
                inOnlyAdt, out _, out _, out _, out float[,]? objectsInOnly));
            Assert.True(AdtPm4MaskBuilder.TryBuild(
                adt, out float[,]? legacyPath, out float[,]? legacyBuilding, out float[,]? legacyMprl));

            // Shape and non-vacuous rasterization.
            Assert.NotNull(objects);
            Assert.Equal(257, objects.GetLength(0));
            Assert.Equal(257, objects.GetLength(1));
            Assert.True(CountPainted(objects) > 0);

            // Determinism: two independent builds of the same directory agree exactly.
            AssertMaskEqual(objects, objectsAgain);

            // Tile-bounded: the out-of-tile PM4 contributes nothing to the target tile's mask.
            AssertMaskEqual(objectsInOnly, objects);

            // The object signal is the MSUR surface footprint, so it stays inside the building mask.
            Assert.NotNull(building);
            for (int y = 0; y < 257; y++)
            {
                for (int x = 0; x < 257; x++)
                {
                    if (objects[y, x] > 0f)
                        Assert.Equal(1f, building[y, x]);
                }
            }

            // Backward compatibility: the legacy overload returns the same three masks.
            AssertMaskEqual(legacyPath, path);
            AssertMaskEqual(legacyBuilding, building);
            AssertMaskEqual(legacyMprl, mprl);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static int CountPainted(float[,] mask)
    {
        int count = 0;
        for (int y = 0; y < mask.GetLength(0); y++)
        {
            for (int x = 0; x < mask.GetLength(1); x++)
            {
                if (mask[y, x] > 0f)
                    count++;
            }
        }

        return count;
    }

    private static void AssertMaskEqual(float[,]? expected, float[,]? actual)
    {
        Assert.Equal(expected is not null, actual is not null);
        if (expected is null)
            return;

        Assert.Equal(expected.GetLength(0), actual!.GetLength(0));
        Assert.Equal(expected.GetLength(1), actual.GetLength(1));
        for (int y = 0; y < expected.GetLength(0); y++)
        {
            for (int x = 0; x < expected.GetLength(1); x++)
                Assert.Equal(expected[y, x], actual[y, x]);
        }
    }

    /// <summary>
    /// Two object surfaces inside tile (1,0). MSVT X is a distance-from-origin value, so
    /// <c>MapOrigin - X</c> lands in the tile's corner-relative X band; MSVT Z is the second
    /// horizontal axis and lands in the tile's Z band directly.
    /// </summary>
    private static byte[] InTilePm4() => BuildPm4(
        ("MVER", new byte[] { 0, 0, 0, 0 }),
        ("MSHD", Mshd(3262)),
        ("MSVT", Msvt(
            new Vector3(16200f, 0f, 100f),
            new Vector3(16210f, 0f, 100f),
            new Vector3(16200f, 0f, 110f),
            new Vector3(16300f, 0f, 100f),
            new Vector3(16310f, 0f, 100f),
            new Vector3(16300f, 0f, 110f))),
        ("MSVI", Msvi(0, 1, 2, 3, 4, 5)),
        ("MSUR", Msur(
            (3, 0x10, 1f, 0u, 0x42ABCDu),
            (3, 0x10, 2f, 3u, 0x42ABCDu))),
        ("MSLK", Mslk((1779u, 0), (1779u, 1))));

    /// <summary>
    /// One object surface whose X band maps outside tile (1,0); it must not paint the mask.
    /// </summary>
    private static byte[] OutTilePm4() => BuildPm4(
        ("MVER", new byte[] { 0, 0, 0, 0 }),
        ("MSHD", Mshd(3262)),
        ("MSVT", Msvt(
            new Vector3(15000f, 0f, 100f),
            new Vector3(15010f, 0f, 100f),
            new Vector3(15000f, 0f, 110f))),
        ("MSVI", Msvi(0, 1, 2)),
        ("MSUR", Msur((3, 0x10, 1f, 0u, 0x99FFFFu))),
        ("MSLK", Mslk((2880u, 0))));

    private static byte[] BuildPm4(params (string Signature, byte[] Payload)[] chunks)
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        foreach ((string signature, byte[] payload) in chunks)
        {
            // Pm4ResearchReader.ReadSignature reverses the four bytes it reads.
            byte[] reversed = Encoding.ASCII.GetBytes(signature).Reverse().ToArray();
            writer.Write(reversed);
            writer.Write(payload.Length);
            writer.Write(payload);
        }

        writer.Flush();
        return stream.ToArray();
    }

    private static byte[] Mshd(uint field04)
    {
        byte[] payload = new byte[32];
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(4, 4), field04);
        return payload;
    }

    private static byte[] Msvt(params Vector3[] vertices)
    {
        byte[] payload = new byte[vertices.Length * 12];
        for (int i = 0; i < vertices.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(i * 12, 4), vertices[i].X);
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(i * 12 + 4, 4), vertices[i].Y);
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(i * 12 + 8, 4), vertices[i].Z);
        }

        return payload;
    }

    private static byte[] Msvi(params uint[] indices)
    {
        byte[] payload = new byte[indices.Length * 4];
        for (int i = 0; i < indices.Length; i++)
            BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(i * 4, 4), indices[i]);

        return payload;
    }

    private static byte[] Msur(params (byte GroupKey, byte AttributeMask, float Height, uint MsviFirstIndex, uint Ck24)[] surfaces)
    {
        byte[] payload = new byte[surfaces.Length * 32];
        for (int i = 0; i < surfaces.Length; i++)
        {
            int o = i * 32;
            (byte groupKey, byte attributeMask, float height, uint firstIndex, uint ck24) = surfaces[i];
            payload[o] = groupKey;
            payload[o + 1] = 3; // IndexCount
            payload[o + 2] = attributeMask;
            payload[o + 3] = 0; // Padding
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(o + 4, 4), 0f);  // Normal.X
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(o + 8, 4), 0f);  // Normal.Y
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(o + 12, 4), 1f); // Normal.Z
            BinaryPrimitives.WriteSingleLittleEndian(payload.AsSpan(o + 16, 4), height);
            BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(o + 20, 4), firstIndex);
            BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(o + 24, 4), 0u); // _0x18
            BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(o + 28, 4), ck24 << 8); // PackedParams
        }

        return payload;
    }

    private static byte[] Mslk(params (uint GroupObjectId, ushort RefIndex)[] links)
    {
        byte[] payload = new byte[links.Length * 20];
        for (int i = 0; i < links.Length; i++)
        {
            int o = i * 20;
            (uint groupObjectId, ushort refIndex) = links[i];
            payload[o] = 0x12; // TypeFlags
            payload[o + 1] = 0; // Subtype
            BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(o + 4, 4), groupObjectId);
            // MspiFirstIndex (o+8..o+10) and MspiIndexCount (o+11) stay zero.
            BinaryPrimitives.WriteUInt16LittleEndian(payload.AsSpan(o + 16, 2), refIndex);
        }

        return payload;
    }
}
