using System.Buffers.Binary;
using System.Text;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using Xunit;

namespace WowViewer.Core.Tests;

/// <summary>
/// Regression guard for the MHDR offset table. Every offset is relative to the MHDR *data* start
/// (<c>mhdrStart + 8</c>), so a writer that subtracts only <c>mhdrStart</c> lands 8 bytes past the
/// chunk header and a reader that seeks by offset reads the payload as a tag/size pair.
/// <para>
/// This was a real defect: MH2O, MFBO and MTXF were all written 8 bytes too large. A blank ADT with
/// one texture produced <c>ofsMTXF = 314539</c> while the MTXF chunk header sat at 314551, so a
/// reader seeking there read size <c>1,296,257,861</c>.
/// </para>
/// </summary>
public sealed class LkAdtWriterMhdrOffsetTests
{
    private static readonly string[] Fields =
        ["MCIN", "MTEX", "MMDX", "MMID", "MWMO", "MWID", "MDDF", "MODF", "MFBO", "MH2O", "MTXF"];

    private static readonly int[] FieldOffsets = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44];

    [Fact]
    public void EveryNonZeroMhdrOffsetPointsAtItsChunkTag()
    {
        LkAdtData blank = BlankAdtFactory.CreateBlank("development", 36, 20);
        byte[] bytes = LkAdtWriter.Build(blank);

        int mhdr = FindChunk(bytes, FileTag("MHDR"));
        Assert.True(mhdr >= 0, "MHDR chunk not found");
        int dataStart = mhdr + 8;

        int checkedFields = 0;
        for (int i = 0; i < Fields.Length; i++)
        {
            int relative = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(dataStart + FieldOffsets[i]));
            if (relative == 0)
                continue;

            int absolute = dataStart + relative;
            Assert.InRange(absolute, 0, bytes.Length - 4);
            string actual = Encoding.ASCII.GetString(bytes, absolute, 4);
            Assert.Equal(FileTag(Fields[i]), actual);
            checkedFields++;
        }

        // MCIN, MTEX and MTXF are always present on a blank textured ADT; the rest are zero.
        Assert.True(checkedFields >= 3, $"expected at least 3 non-zero MHDR offsets, saw {checkedFields}");
    }

    [Fact]
    public void MtxfOffsetPointsAtTheMtxfChunkNotIntoItsPayload()
    {
        LkAdtData blank = BlankAdtFactory.CreateBlank("development", 36, 20);
        byte[] bytes = LkAdtWriter.Build(blank);

        int mhdr = FindChunk(bytes, FileTag("MHDR"));
        int dataStart = mhdr + 8;
        int relative = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(dataStart + 44));
        Assert.True(relative > 0, "MTXF offset should be non-zero for a textured ADT");

        int absolute = dataStart + relative;
        Assert.Equal(FileTag("MTXF"), Encoding.ASCII.GetString(bytes, absolute, 4));

        // The old defect pointed 8 bytes past the header, i.e. at the payload. Guard the exact
        // failure mode: the four bytes at the offset must be the tag, not zero payload bytes.
        Assert.NotEqual(0, BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(absolute)));
    }

    private static string FileTag(string tag) => new(tag.Reverse().ToArray());

    private static int FindChunk(byte[] bytes, string fileTag)
    {
        for (int i = 0; i + 8 <= bytes.Length;)
        {
            string current = Encoding.ASCII.GetString(bytes, i, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(i + 4));
            if (current == fileTag)
                return i;
            if (size < 0 || i + 8 + size > bytes.Length)
                return -1;
            i += 8 + size;
        }

        return -1;
    }
}
