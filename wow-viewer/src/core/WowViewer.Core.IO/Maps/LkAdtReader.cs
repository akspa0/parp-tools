using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

public static class LkAdtReader
{
    private const int LkMddfEntrySize = 36;
    private const int LkModfEntrySize = 64;
    private const float MapOrigin = 17066.666f;

    public static LkAdtData Read(byte[] adtBytes, byte[]? tex0Bytes, byte[]? obj0Bytes, int tileX, int tileY)
    {
        var rootChunks = new Dictionary<int, LkMcnkData>();
        var textureNames = new List<string>();
        var modelNames = new List<string>();
        var worldModelNames = new List<string>();
        var modelPlacements = new List<LkMddfEntry>();
        var worldModelPlacements = new List<LkModfEntry>();
        uint mhdrFlags = 0;
        int[,,]? mfboFlightBounds = null;

        ParseAdtStream(adtBytes, rootChunks, textureNames, modelNames, worldModelNames, modelPlacements, worldModelPlacements, ref mhdrFlags, ref mfboFlightBounds);

        if (tex0Bytes != null)
        {
            var texChunks = new Dictionary<int, LkMcnkData>();
            uint dummyFlags = 0;
            int[,,]? dummyMfbo = null;
            ParseAdtStream(tex0Bytes, texChunks, textureNames, modelNames, worldModelNames, modelPlacements, worldModelPlacements, ref dummyFlags, ref dummyMfbo);
            MergeChunks(rootChunks, texChunks);
        }

        if (obj0Bytes != null)
        {
            var objChunks = new Dictionary<int, LkMcnkData>();
            uint dummyFlags = 0;
            int[,,]? dummyMfbo = null;
            ParseAdtStream(obj0Bytes, objChunks, textureNames, modelNames, worldModelNames, modelPlacements, worldModelPlacements, ref dummyFlags, ref dummyMfbo);
            MergeChunks(rootChunks, objChunks);
        }

        var chunksList = new List<LkMcnkData>(256);
        for (int i = 0; i < 256; i++)
        {
            if (rootChunks.TryGetValue(i, out var chunk))
                chunksList.Add(chunk);
        }

        return new LkAdtData
        {
            MapName = "",
            TileX = tileX,
            TileY = tileY,
            TextureNames = textureNames,
            ModelNames = modelNames,
            WorldModelNames = worldModelNames,
            ModelPlacements = modelPlacements,
            WorldModelPlacements = worldModelPlacements,
            Chunks = AttachLiquidData(adtBytes, chunksList, tileX, tileY),
            MhdrFlags = mhdrFlags,
            MfboFlightBounds = mfboFlightBounds
        };
    }

    private static void MergeChunks(Dictionary<int, LkMcnkData> root, Dictionary<int, LkMcnkData> other)
    {
        foreach (var kvp in other)
        {
            if (root.TryGetValue(kvp.Key, out var rootChunk))
            {
                root[kvp.Key] = new LkMcnkData
                {
                    IndexX = rootChunk.IndexX,
                    IndexY = rootChunk.IndexY,
                    Flags = rootChunk.Flags,
                    AreaId = rootChunk.AreaId,
                    NLayers = rootChunk.NLayers,
                    HoleMask = rootChunk.HoleMask,
                    BaseHeight = rootChunk.BaseHeight,
                    Heights = rootChunk.Heights,
                    Normals = rootChunk.Normals,
                    ShadowMap = kvp.Value.ShadowMap ?? rootChunk.ShadowMap,
                    AlphaMapData = kvp.Value.AlphaMapData ?? rootChunk.AlphaMapData,
                    AlphaMapSize = kvp.Value.AlphaMapData != null ? kvp.Value.AlphaMapSize : rootChunk.AlphaMapSize,
                    Layers = (kvp.Value.Layers != null && kvp.Value.Layers.Count > 0) ? kvp.Value.Layers : rootChunk.Layers,
                    DoodadRefs = (kvp.Value.DoodadRefs != null && kvp.Value.DoodadRefs.Count > 0) ? kvp.Value.DoodadRefs : rootChunk.DoodadRefs,
                    WorldModelRefs = (kvp.Value.WorldModelRefs != null && kvp.Value.WorldModelRefs.Count > 0) ? kvp.Value.WorldModelRefs : rootChunk.WorldModelRefs,
                    LiquidData = rootChunk.LiquidData,
                    // MCCV is independent vertex data. A split texture/object
                    // source may be the only source carrying it, even when
                    // the root MCNK has no MCLY/MCAL payload.
                    MccvColors = kvp.Value.MccvColors ?? rootChunk.MccvColors,
                    MclvLighting = rootChunk.MclvLighting,
                    PosX = rootChunk.PosX,
                    PosY = rootChunk.PosY,
                    PosZ = rootChunk.PosZ
                };
            }
            else
            {
                root[kvp.Key] = kvp.Value;
            }
        }
    }

    private static void ParseAdtStream(byte[] bytes, Dictionary<int, LkMcnkData> chunks,
        List<string> textureNames, List<string> modelNames, List<string> worldModelNames,
        List<LkMddfEntry> modelPlacements, List<LkModfEntry> worldModelPlacements,
        ref uint mhdrFlags, ref int[,,]? mfboFlightBounds)
    {
        using var ms = new MemoryStream(bytes, writable: false);
        using var br = new BinaryReader(ms, Encoding.ASCII, leaveOpen: true);

        while (ms.Position + 8 <= ms.Length)
        {
            long headerOffset = ms.Position;
            byte[] tagBytes = br.ReadBytes(4);
            uint size = br.ReadUInt32();
            long chunkEnd = Math.Min(ms.Position + size, ms.Length);
            string tag = Encoding.ASCII.GetString(tagBytes);

            // In split ADTs, KNCM is the tag for MCNK chunks
            if (tag == "MCNK" || tag == "KNCM")
            {
                var chunk = ReadMcnkChunk(br, bytes, (int)size);
                int index = chunk.IndexY * 16 + chunk.IndexX;
                chunks[index] = chunk;
            }
            else if (tag == "MHDR" || tag == "RDHM")
            {
                mhdrFlags = br.ReadUInt32();
                ms.Position = chunkEnd;
            }
            else if (tag == "MTEX" || tag == "XETM")
            {
                if (textureNames.Count == 0)
                    textureNames.AddRange(ReadStringBlock(br, (int)size));
                else ms.Position = chunkEnd;
            }
            else if (tag == "MMDX" || tag == "XDMM")
            {
                if (modelNames.Count == 0)
                    modelNames.AddRange(ReadStringBlock(br, (int)size));
                else ms.Position = chunkEnd;
            }
            else if (tag == "MWMO" || tag == "OMWM")
            {
                if (worldModelNames.Count == 0)
                    worldModelNames.AddRange(ReadStringBlock(br, (int)size));
                else ms.Position = chunkEnd;
            }
            else if (tag == "MDDF" || tag == "FDDM")
            {
                if (modelPlacements.Count == 0)
                    modelPlacements.AddRange(ReadMddfEntries(br, (int)size));
                else ms.Position = chunkEnd;
            }
            else if (tag == "MODF" || tag == "FDOM")
            {
                if (worldModelPlacements.Count == 0)
                    worldModelPlacements.AddRange(ReadModfEntries(br, (int)size));
                else ms.Position = chunkEnd;
            }
            else if (tag == "MFBO")
            {
                if (size >= 36)
                {
                    mfboFlightBounds = new int[2, 3, 3];
                    for (int plane = 0; plane < 2; plane++)
                        for (int row = 0; row < 3; row++)
                            for (int col = 0; col < 3; col++)
                                mfboFlightBounds[plane, row, col] = br.ReadInt16();
                }
                else ms.Position = chunkEnd;
            }
            else
            {
                ms.Position = chunkEnd;
            }

            long nextOffset = AdvanceChunkPosition(bytes, (int)headerOffset, size);
            if (nextOffset <= headerOffset || nextOffset > ms.Length)
                break;

            ms.Position = nextOffset;
        }
    }

    private static int AdvanceChunkPosition(byte[] bytes, int headerOffset, uint size)
    {
        long unpadded = (long)headerOffset + 8 + size;
        if (unpadded <= headerOffset)
            return -1;

        if ((size & 1) == 0)
            return unpadded <= int.MaxValue ? (int)unpadded : -1;

        long padded = unpadded + 1;
        bool unpaddedLooksValid = LooksLikeChunkHeader(bytes, unpadded);
        bool paddedLooksValid = LooksLikeChunkHeader(bytes, padded);

        if (unpaddedLooksValid && !paddedLooksValid)
            return (int)unpadded;

        if (paddedLooksValid && !unpaddedLooksValid)
            return (int)padded;

        if (unpaddedLooksValid)
            return (int)unpadded;

        return padded <= bytes.Length && padded <= int.MaxValue
            ? (int)padded
            : (unpadded <= bytes.Length && unpadded <= int.MaxValue ? (int)unpadded : -1);
    }

    private static bool LooksLikeChunkHeader(byte[] bytes, long offset)
    {
        if (offset < 0 || offset + 8 > bytes.Length || offset > int.MaxValue)
            return false;

        int pos = (int)offset;
        for (int i = 0; i < 4; i++)
        {
            byte value = bytes[pos + i];
            bool isUppercase = value >= (byte)'A' && value <= (byte)'Z';
            bool isDigit = value >= (byte)'0' && value <= (byte)'9';
            if (!isUppercase && !isDigit && value != (byte)'_')
                return false;
        }

        uint size = BitConverter.ToUInt32(bytes, pos + 4);
        return offset + 8 + size <= bytes.Length;
    }

    private static IReadOnlyList<LkMcnkData> AttachLiquidData(byte[] adtBytes, List<LkMcnkData> chunks, int tileX, int tileY)
    {
        try
        {
            using var stream = new MemoryStream(adtBytes, writable: false);
            MapFileSummary summary = MapFileSummaryReader.Read(stream, $"tile_{tileX}_{tileY}.adt");
            AdtLiquidFile liquidFile = AdtLiquidReader.Read(stream, summary);
            if (liquidFile.Chunks.Count == 0)
                return chunks;

            var liquidByChunkIndex = liquidFile.Chunks
                .Where(static chunk => chunk.Layers.Count > 0)
                .ToDictionary(static chunk => chunk.ChunkIndex);

            var result = new List<LkMcnkData>(chunks.Count);
            for (int index = 0; index < chunks.Count; index++)
            {
                LkMcnkData chunk = chunks[index];
                liquidByChunkIndex.TryGetValue(index, out AdtLiquidChunk? liquidData);
                result.Add(new LkMcnkData
                {
                    IndexX = chunk.IndexX,
                    IndexY = chunk.IndexY,
                    Flags = chunk.Flags,
                    AreaId = chunk.AreaId,
                    NLayers = chunk.NLayers,
                    HoleMask = chunk.HoleMask,
                    BaseHeight = chunk.BaseHeight,
                    Heights = chunk.Heights,
                    Normals = chunk.Normals,
                    ShadowMap = chunk.ShadowMap,
                    AlphaMapData = chunk.AlphaMapData,
                    AlphaMapSize = chunk.AlphaMapSize,
                    Layers = chunk.Layers,
                    DoodadRefs = chunk.DoodadRefs,
                    WorldModelRefs = chunk.WorldModelRefs,
                    LiquidData = liquidData,
                    MccvColors = chunk.MccvColors,
                    MclvLighting = chunk.MclvLighting,
                    McseData = chunk.McseData,
                    PosX = chunk.PosX,
                    PosY = chunk.PosY,
                    PosZ = chunk.PosZ
                });
            }

            return result;
        }
        catch
        {
            return chunks;
        }
    }

    private static List<string> ReadStringBlock(BinaryReader br, int size)
    {
        var names = new List<string>();
        byte[] data = br.ReadBytes(size);
        int start = 0;
        for (int i = 0; i < data.Length; i++)
        {
            if (data[i] == 0)
            {
                if (i > start)
                    names.Add(Encoding.UTF8.GetString(data, start, i - start));
                start = i + 1;
            }
        }
        if (start < data.Length)
            names.Add(Encoding.UTF8.GetString(data, start, data.Length - start));
        return names;
    }

    private static List<LkMddfEntry> ReadMddfEntries(BinaryReader br, int size)
    {
        var entries = new List<LkMddfEntry>();
        int count = size / LkMddfEntrySize;
        for (int i = 0; i < count; i++)
        {
            int nameId = br.ReadInt32();
            int uniqueId = br.ReadInt32();
            float rawX = br.ReadSingle();
            float rawZ = br.ReadSingle();
            float rawY = br.ReadSingle();
            float rotX = br.ReadSingle();
            float rotZ = br.ReadSingle();
            float rotY = br.ReadSingle();
            ushort scale = br.ReadUInt16();
            br.ReadUInt16();
            entries.Add(new LkMddfEntry(nameId, uniqueId,
                new System.Numerics.Vector3(MapOrigin - rawY, MapOrigin - rawX, rawZ),
                new System.Numerics.Vector3(rotX, rotY, rotZ),
                scale / 1024f));
        }
        return entries;
    }

    private static List<LkModfEntry> ReadModfEntries(BinaryReader br, int size)
    {
        var entries = new List<LkModfEntry>();
        int count = size / LkModfEntrySize;
        for (int i = 0; i < count; i++)
        {
            int nameId = br.ReadInt32();
            int uniqueId = br.ReadInt32();
            float rawX = br.ReadSingle();
            float rawZ = br.ReadSingle();
            float rawY = br.ReadSingle();
            float rotX = br.ReadSingle();
            float rotZ = br.ReadSingle();
            float rotY = br.ReadSingle();
            float bbMinX = br.ReadSingle();
            float bbMinZ = br.ReadSingle();
            float bbMinY = br.ReadSingle();
            float bbMaxX = br.ReadSingle();
            float bbMaxZ = br.ReadSingle();
            float bbMaxY = br.ReadSingle();
            ushort modfFlags = br.ReadUInt16();
            ushort doodadSet = br.ReadUInt16();
            ushort nameSet = br.ReadUInt16();
            ushort modfScale = br.ReadUInt16();
            entries.Add(new LkModfEntry(nameId, uniqueId,
                new System.Numerics.Vector3(MapOrigin - rawY, MapOrigin - rawX, rawZ),
                new System.Numerics.Vector3(rotX, rotY, rotZ),
                new System.Numerics.Vector3(MapOrigin - bbMaxY, MapOrigin - bbMaxX, bbMinZ),
                new System.Numerics.Vector3(MapOrigin - bbMinY, MapOrigin - bbMinX, bbMaxZ),
                modfFlags, doodadSet, nameSet, modfScale / 1024f));
        }
        return entries;
    }

    private static LkMcnkData ReadMcnkChunk(BinaryReader br, byte[] adtBytes, int declaredSize)
    {
        long mcnkStart = br.BaseStream.Position - 8;
        int headerSize = 128;
        if (declaredSize < headerSize)
        {
            br.BaseStream.Position = mcnkStart + 8 + declaredSize;
            return new LkMcnkData { IndexX = 0, IndexY = 0, Heights = [], Normals = [], Layers = [] };
        }

        byte[] header = br.ReadBytes(headerSize);

        int mcnkFlags = BitConverter.ToInt32(header, 0x00);
        int indexX = BitConverter.ToInt32(header, 0x04);
        int indexY = BitConverter.ToInt32(header, 0x08);
        int nLayers = BitConverter.ToInt32(header, 0x0C);
        int ofsMcvt = BitConverter.ToInt32(header, 0x14);
        int ofsMcnr = BitConverter.ToInt32(header, 0x18);
        int ofsMcly = BitConverter.ToInt32(header, 0x1C);
        int ofsMcrf = BitConverter.ToInt32(header, 0x20);
        int ofsMcal = BitConverter.ToInt32(header, 0x24);
        int sizeMcal = BitConverter.ToInt32(header, 0x28);
        int ofsMcsh = BitConverter.ToInt32(header, 0x2C);
        int sizeMcsh = BitConverter.ToInt32(header, 0x30);
        int areaId = BitConverter.ToInt32(header, 0x34);
        int nDoodadRefs = BitConverter.ToInt32(header, 0x38);
        int holeMask = BitConverter.ToInt32(header, 0x3C);
        int nMapObjRefs = BitConverter.ToInt32(header, 0x38);
        // MCNK header tail layout, measured 2026-12-12 on Blizzard ground truth (3.3.5 retail
        // DeadminesInstance and 3.0.1 beta Azeroth donors): posX 0x68, posY 0x6C, baseHeight 0x70,
        // with size bookkeeping at 0x58/0x60. The brief "standard LK layout" rewrite (baseHeight
        // from 0x64) read the bookkeeping integer as a ~0 float, collapsed donor meshes and caused
        // the brush-transfer regression (written 18,469 -> 4,145, conflicts 5,584 -> 19,908).
        int ofsMcse = BitConverter.ToInt32(header, 0x58);
        int nSndEmitters = BitConverter.ToInt32(header, 0x5C);
        int ofsLiquid = BitConverter.ToInt32(header, 0x60);
        int sizeMclq = BitConverter.ToInt32(header, 0x64);
        float baseHeight = BitConverter.ToSingle(header, 0x70);
        float posX = BitConverter.ToSingle(header, 0x68);
        float posY = BitConverter.ToSingle(header, 0x6C);

        int mcnkPayloadOffset = (int)mcnkStart + 8;
        int mcnkPayloadEnd = mcnkPayloadOffset + declaredSize;
        if (mcnkPayloadEnd > adtBytes.Length)
            mcnkPayloadEnd = adtBytes.Length;

        byte[] heightData = [];
        byte[] normalData = [];
        byte[]? shadowData = null;
        var layers = new List<LkMclyEntry>();
        byte[]? alphaData = null;
        int alphaTotalSize = 0;
        var doodadRefs = new List<int>();
        var worldModelRefs = new List<int>();

        if (ofsMcvt >= headerSize && ofsMcvt + 145 * 4 <= declaredSize)
        {
            int srcOffset = mcnkPayloadOffset + ofsMcvt;
            if (srcOffset + 145 * 4 <= adtBytes.Length)
            {
                heightData = new byte[145 * 4];
                Buffer.BlockCopy(adtBytes, srcOffset, heightData, 0, 145 * 4);
            }
        }

        if (ofsMcnr >= headerSize && ofsMcnr + 448 <= declaredSize)
        {
            int srcOffset = mcnkPayloadOffset + ofsMcnr;
            if (srcOffset + 448 <= adtBytes.Length)
            {
                normalData = new byte[448];
                Buffer.BlockCopy(adtBytes, srcOffset, normalData, 0, 448);
            }
        }

        if (ofsMcly >= headerSize)
        {
            int srcOffset = mcnkPayloadOffset + ofsMcly;
            if (srcOffset + 8 <= adtBytes.Length)
            {
                int mclyReadEnd = Math.Min(srcOffset + declaredSize - ofsMcly, adtBytes.Length) - srcOffset;
                int mclyAvail = Math.Max(0, mclyReadEnd);
                int layerCount = Math.Min(Math.Max(nLayers, 0), mclyAvail / 16);
                for (int i = 0; i < layerCount; i++)
                {
                    int off = srcOffset + i * 16;
                    if (off + 16 > adtBytes.Length) break;
                    uint texId = BitConverter.ToUInt32(adtBytes, off);
                    uint layerMclyFlags = BitConverter.ToUInt32(adtBytes, off + 4);
                    uint alphaOff = BitConverter.ToUInt32(adtBytes, off + 8);
                    uint effectId = BitConverter.ToUInt32(adtBytes, off + 12);
                    layers.Add(new LkMclyEntry(texId, layerMclyFlags, alphaOff, effectId));
                }
            }
        }

        if (ofsMcrf >= headerSize)
        {
            int srcOffset = mcnkPayloadOffset + ofsMcrf;
            int available = Math.Min(declaredSize - ofsMcrf, adtBytes.Length - srcOffset);
            if (available > 8)
            {
                using var mcrfMs = new MemoryStream(adtBytes, srcOffset, available, writable: false);
                using var mcrfBr = new BinaryReader(mcrfMs, Encoding.ASCII, leaveOpen: true);
                int nRefs = mcrfBr.ReadInt32();
                for (int i = 0; i < nRefs && mcrfMs.Position + 4 <= mcrfMs.Length; i++)
                    doodadRefs.Add(mcrfBr.ReadInt32());
                if (mcrfMs.Position + 4 <= mcrfMs.Length)
                {
                    int nWmoRefs = mcrfBr.ReadInt32();
                    for (int i = 0; i < nWmoRefs && mcrfMs.Position + 4 <= mcrfMs.Length; i++)
                        worldModelRefs.Add(mcrfBr.ReadInt32());
                }
            }
        }

        const int SubchunkHeaderSize = 8;
        // MCNK header offsets point at the subchunk FourCC and are relative to the MCNK chunk
        // start (verified 2026-12-11: 'TVCM' sits at mcnk+ofsMcvt in both the alpha originals and
        // LkAdtWriter output). mcnkPayloadOffset already skips the MCNK tag+size, so the payload
        // is at mcnkPayloadOffset + ofs; the header sizes INCLUDE the 8-byte subchunk header
        // (output-16_33: hdrSize 12296 = 12288 payload + 8). The previous '+ SubchunkHeaderSize'
        // here double-compensated and read every MCAL/MCSH payload 8 bytes late, corrupting the
        // preserved alpha/shadow bytes through the rebuild round-trip.
        if (ofsMcal >= headerSize && sizeMcal > 0)
        {
            int srcOffset = mcnkPayloadOffset + ofsMcal;
            int payloadLength = sizeMcal - SubchunkHeaderSize;
            if (payloadLength > 0 && srcOffset + payloadLength <= adtBytes.Length)
            {
                alphaData = new byte[payloadLength];
                Buffer.BlockCopy(adtBytes, srcOffset, alphaData, 0, payloadLength);
                alphaTotalSize = payloadLength;
            }
        }

        if (ofsMcsh >= headerSize && sizeMcsh > 0)
        {
            int srcOffset = mcnkPayloadOffset + ofsMcsh;
            int payloadLength = sizeMcsh - SubchunkHeaderSize;
            if (payloadLength > 0 && srcOffset + payloadLength <= adtBytes.Length)
            {
                shadowData = new byte[payloadLength];
                Buffer.BlockCopy(adtBytes, srcOffset, shadowData, 0, payloadLength);
            }
        }

        byte[]? mccvData = null;
        byte[]? mclvData = null;
        byte[]? mcseData = null;
        int scanStart = mcnkPayloadOffset + headerSize;
        int scanEnd = mcnkPayloadEnd;
        int pos = scanStart;
        while (pos >= 0 && pos + 8 <= scanEnd)
        {
            if (pos + 4 <= adtBytes.Length)
            {
                string subTag = Encoding.ASCII.GetString(adtBytes, pos, 4);
                if (pos + 8 <= adtBytes.Length)
                {
                    int subSize = BitConverter.ToInt32(adtBytes, pos + 4);
                    if (subSize < 0 || pos + 8 + subSize > scanEnd)
                        break;

                    if ((subTag == "MCCV" || subTag == "VCCM") && subSize >= 580)
                    {
                        int dataOffset = pos + 8;
                        if (dataOffset + 580 <= adtBytes.Length)
                        {
                            mccvData = new byte[580];
                            Buffer.BlockCopy(adtBytes, dataOffset, mccvData, 0, 580);
                        }
                    }
                    else if ((subTag == "MCLV" || subTag == "VLCM") && subSize >= 580)
                    {
                        int dataOffset = pos + 8;
                        if (dataOffset + 580 <= adtBytes.Length)
                        {
                            mclvData = new byte[580];
                            Buffer.BlockCopy(adtBytes, dataOffset, mclvData, 0, 580);
                        }
                    }
                    else if ((subTag == "MCSE" || subTag == "ESCM") && subSize >= 0)
                    {
                        int dataOffset = pos + 8;
                        if (dataOffset + subSize <= adtBytes.Length)
                        {
                            mcseData = new byte[subSize];
                            Buffer.BlockCopy(adtBytes, dataOffset, mcseData, 0, subSize);
                        }
                    }

                    int skip = 8 + subSize;
                    pos += (skip + 3) & ~3;
                }
                else break;
            }
            else break;
        }

        // A sparse 3.x/4.x MCNK may place MCCV immediately after a short
        // MCNR payload. The regular scan preserves four-byte alignment, while
        // this recovery pass follows declared sizes so that valid vertex color
        // data is not lost when the MCNR padding is absent.
        if (mccvData == null)
            mccvData = TryRecoverMccvData(adtBytes, scanStart, scanEnd);

        // MCSE is located by the MCNK header offset (0x58), not by the sequential subchunk scan:
        // the scan's 4-byte alignment can skip a short MCSE that follows an odd-sized subchunk.
        // Read the payload byte-faithfully from the header offset so sound emitters survive the
        // LkAdtReader/LkAdtWriter round-trip. Standard LK MCSE entries are 0x1C bytes each.
        if (mcseData is null && ofsMcse >= headerSize && nSndEmitters > 0)
        {
            // In this corpus the MCNK header offsets point directly at the subchunk payload
            // (ofsMcse=1768 is the MCSE payload start, not its FourCC header). Guard the sum:
            // a donor ADT with a non-standard ofsSndEmitters overflows to a negative offset.
            int srcOffset = mcnkPayloadOffset + ofsMcse;
            int payloadLength = nSndEmitters * 0x1C;
            // Compare without adding: srcOffset + payloadLength can overflow for a donor ADT whose
            // ofsSndEmitters is not a real offset.
            if (srcOffset >= 0 && payloadLength > 0 && srcOffset <= adtBytes.Length - payloadLength)
            {
                mcseData = new byte[payloadLength];
                Buffer.BlockCopy(adtBytes, srcOffset, mcseData, 0, payloadLength);
            }
        }
        br.BaseStream.Position = mcnkStart + 8 + declaredSize;

        float[] heights = new float[145];
        for (int i = 0; i < 145 && i * 4 + 4 <= heightData.Length; i++)
            heights[i] = BitConverter.ToSingle(heightData, i * 4);

        return new LkMcnkData
        {
            IndexX = indexX,
            IndexY = indexY,
            Flags = mcnkFlags,
            AreaId = areaId,
            NLayers = nLayers,
            HoleMask = holeMask,
            BaseHeight = baseHeight,
            Heights = heights,
            Normals = normalData,
            ShadowMap = shadowData,
            AlphaMapData = alphaData,
            AlphaMapSize = alphaTotalSize,
            Layers = layers,
            DoodadRefs = doodadRefs,
            WorldModelRefs = worldModelRefs,
            MccvColors = mccvData,
            MclvLighting = mclvData,
            McseData = mcseData,
            PosX = posX,
            PosY = posY,
            PosZ = baseHeight
        };
    }

    private static byte[]? TryRecoverMccvData(byte[] data, int start, int end)
    {
        const int minimumPayloadSize = 145 * 4;

        for (int pos = Math.Max(start, 0); pos + 8 <= end;)
        {
            string tag = Encoding.ASCII.GetString(data, pos, 4);
            int size = BitConverter.ToInt32(data, pos + 4);
            if (size < 0 || pos + 8L + size > end)
                break;

            if ((tag == "MCCV" || tag == "VCCM") && size >= minimumPayloadSize)
            {
                byte[] payload = new byte[minimumPayloadSize];
                Buffer.BlockCopy(data, pos + 8, payload, 0, payload.Length);
                return payload;
            }

            int next = checked(pos + 8 + size);
            if (next <= pos)
                break;
            pos = next;
        }

        return null;
    }
}
