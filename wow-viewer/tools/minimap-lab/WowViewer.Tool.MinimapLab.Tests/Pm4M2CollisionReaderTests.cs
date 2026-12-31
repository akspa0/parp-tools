using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Mastering;

namespace WowViewer.Tool.MinimapLab.Tests;

public sealed class Pm4M2CollisionReaderTests
{
    private const uint Md20Magic = 0x3032444Du;
    private const uint Md21Magic = 0x3132444Du;

    private static readonly Vector3 ExpectedBoundsMin = new(-5.0f, -4.0f, -0.5f);
    private static readonly Vector3 ExpectedBoundsMax = new(5.0f, 4.0f, 8.25f);
    private static readonly Vector3 ExpectedColBoundsMin = new(-2.5f, -2.0f, 0.0f);
    private static readonly Vector3 ExpectedColBoundsMax = new(2.5f, 2.0f, 4.0f);
    private static readonly Vector3[] ExpectedVerts =
    [
        new(-2.0f, -2.0f, 0.0f),
        new(2.0f, -2.0f, 0.0f),
        new(0.0f, 2.0f, 0.0f),
    ];
    private static readonly ushort[] ExpectedIndices = [0, 1, 2];
    private static readonly Vector3[] ExpectedNormals = [Vector3.UnitZ];

    [Fact]
    public void ReadM2Collision_V264Delta00_ReadsBoundsAndCollision()
    {
        byte[] bytes = BuildSyntheticMd20(
            version: 0x108u,
            delta: 0x00,
            includeCollision: true,
            injectPre302Traps: false);

        Pm4RawM2Collision? parsed = Pm4AssetGeometryReaders.ReadM2Collision(bytes, "test_335.m2");

        Assert.NotNull(parsed);
        Assert.Equal(0x108u, parsed!.Version);
        Assert.Equal(0x00, parsed.HeaderDelta);
        Assert.Equal(ExpectedBoundsMin, parsed.BoundsMin);
        Assert.Equal(ExpectedBoundsMax, parsed.BoundsMax);
        Assert.Equal(ExpectedColBoundsMin, parsed.CollisionBoundsMin);
        Assert.Equal(ExpectedColBoundsMax, parsed.CollisionBoundsMax);
        Assert.Equal(ExpectedVerts, parsed.Vertices);
        Assert.Equal(ExpectedIndices, parsed.Indices);
    }

    [Fact]
    public void ReadM2Collision_V264Delta0C_301AlphaLayout_ParsesWithoutColorOrTexTransformTrap()
    {
        byte[] bytes = BuildSyntheticMd20(
            version: 0x108u,
            delta: 0x0C,
            includeCollision: true,
            injectPre302Traps: true);

        Pm4RawM2Collision? parsed = Pm4AssetGeometryReaders.ReadM2Collision(bytes, "wintergrasp_brokentree_03.m2");

        Assert.NotNull(parsed);
        Assert.Equal(0x108u, parsed!.Version);
        Assert.Equal(0x0C, parsed.HeaderDelta);
        Assert.Equal(ExpectedBoundsMin, parsed.BoundsMin);
        Assert.Equal(ExpectedBoundsMax, parsed.BoundsMax);
        Assert.Equal(ExpectedVerts, parsed.Vertices);
        Assert.Equal(ExpectedIndices, parsed.Indices);
    }

    [Fact]
    public void ReadM2Collision_V256Delta14_Era100Layout_ParsesBoundsAndCollision()
    {
        byte[] bytes = BuildSyntheticMd20(
            version: 0x100u,
            delta: 0x14,
            includeCollision: true,
            injectPre302Traps: false);

        Pm4RawM2Collision? parsed = Pm4AssetGeometryReaders.ReadM2Collision(bytes, "classic_100.m2");

        Assert.NotNull(parsed);
        Assert.Equal(0x100u, parsed!.Version);
        Assert.Equal(0x14, parsed.HeaderDelta);
        Assert.Equal(ExpectedBoundsMin, parsed.BoundsMin);
        Assert.Equal(ExpectedBoundsMax, parsed.BoundsMax);
        Assert.Equal(ExpectedVerts, parsed.Vertices);
        Assert.Equal(ExpectedIndices, parsed.Indices);
    }

    [Fact]
    public void ReadM2Collision_V264Delta0C_ZeroCollision_PreservesHeaderBounds()
    {
        byte[] bytes = BuildSyntheticMd20(
            version: 0x108u,
            delta: 0x0C,
            includeCollision: false,
            injectPre302Traps: true);

        Pm4RawM2Collision? parsed = Pm4AssetGeometryReaders.ReadM2Collision(bytes, "prop_nocollision.m2");

        Assert.NotNull(parsed);
        Assert.Equal(0x0C, parsed!.HeaderDelta);
        Assert.Equal(ExpectedBoundsMin, parsed.BoundsMin);
        Assert.Equal(ExpectedBoundsMax, parsed.BoundsMax);
        Assert.Empty(parsed.Vertices);
        Assert.Empty(parsed.Indices);
    }

    [Fact]
    public void ReadM2Collision_Md21Wrapper_UnwrapsInnerMd20()
    {
        byte[] inner = BuildSyntheticMd20(
            version: 0x108u,
            delta: 0x00,
            includeCollision: true,
            injectPre302Traps: false);

        byte[] wrapped = new byte[8 + inner.Length];
        BinaryPrimitives.WriteUInt32LittleEndian(wrapped.AsSpan(0, 4), Md21Magic);
        BinaryPrimitives.WriteUInt32LittleEndian(wrapped.AsSpan(4, 4), (uint)inner.Length);
        inner.CopyTo(wrapped.AsSpan(8));

        Pm4RawM2Collision? parsed = Pm4AssetGeometryReaders.ReadM2Collision(wrapped, "chunked_md21.m2");

        Assert.NotNull(parsed);
        Assert.Equal(0x108u, parsed!.Version);
        Assert.Equal(0x00, parsed.HeaderDelta);
        Assert.Equal(ExpectedBoundsMin, parsed.BoundsMin);
        Assert.Equal(ExpectedBoundsMax, parsed.BoundsMax);
        Assert.Equal(ExpectedVerts, parsed.Vertices);
        Assert.Equal(ExpectedIndices, parsed.Indices);
    }

    [Fact]
    public void ReadM2Collision_EmptyFltMaxCollisionBounds_ParsesAndSanitizesToZero()
    {
        byte[] bytes = BuildSyntheticMd20(
            version: 0x108u,
            delta: 0x0C,
            includeCollision: false,
            injectPre302Traps: true);

        WriteVector3(data: bytes, offset: 0xBC + 0x0C, new Vector3(float.MaxValue));
        WriteVector3(data: bytes, offset: 0xBC + 0x0C + 12, new Vector3(-float.MaxValue));
        BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(0xD4 + 0x0C, 4), -1.0f);

        Pm4RawM2Collision? parsed = Pm4AssetGeometryReaders.ReadM2Collision(bytes, "canopylesstree04.m2");

        Assert.NotNull(parsed);
        Assert.Equal(0x0C, parsed!.HeaderDelta);
        Assert.Equal(ExpectedBoundsMin, parsed.BoundsMin);
        Assert.Equal(ExpectedBoundsMax, parsed.BoundsMax);
        Assert.Equal(Vector3.Zero, parsed.CollisionBoundsMin);
        Assert.Equal(Vector3.Zero, parsed.CollisionBoundsMax);
    }

    [Fact]
    public void ReadM2Collision_DegenerateZeroCollisionNormal_StillParsesValidMesh()
    {
        byte[] bytes = BuildSyntheticMd20(
            version: 0x108u,
            delta: 0x0C,
            includeCollision: true,
            injectPre302Traps: true);

        WriteVector3(bytes, 0x3A0, Vector3.Zero);

        Pm4RawM2Collision? parsed = Pm4AssetGeometryReaders.ReadM2Collision(bytes, "felwoodtree01.m2");

        Assert.NotNull(parsed);
        Assert.Equal(0x0C, parsed!.HeaderDelta);
        Assert.Equal(ExpectedVerts, parsed.Vertices);
        Assert.Equal(ExpectedIndices, parsed.Indices);
    }

    [Fact]
    public void ReadM2Collision_V264Delta08_PlayableLookupWithoutEmbeddedViews_ParsesCleanly()
    {
        byte[] bytes = BuildSyntheticMd20(
            version: 0x108u,
            delta: 0x08,
            includeCollision: true,
            injectPre302Traps: false);

        Pm4RawM2Collision? parsed = Pm4AssetGeometryReaders.ReadM2Collision(bytes, "delta08.m2");

        Assert.NotNull(parsed);
        Assert.Equal(0x08, parsed!.HeaderDelta);
        Assert.Equal(ExpectedBoundsMin, parsed.BoundsMin);
        Assert.Equal(ExpectedBoundsMax, parsed.BoundsMax);
        Assert.Equal(ExpectedVerts, parsed.Vertices);
        Assert.Equal(ExpectedIndices, parsed.Indices);
    }

    [Fact]
    public void MasterTileFromAdt_SplitTex0WithLargeHeaderlessKncm_SucceedsWithoutNegativeSrcOffset()
    {
        string tempRoot = Path.Combine(AppContext.BaseDirectory, "spec329_split_tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempRoot);
        try
        {
            string rootAdt = Path.Combine(tempRoot, "synthetic_1_0.adt");
            string tex0Adt = Path.Combine(tempRoot, "synthetic_1_0_tex0.adt");
            string obj0Adt = Path.Combine(tempRoot, "synthetic_1_0_obj0.adt");
            string outPm4 = Path.Combine(tempRoot, "synthetic_01_00.pm4");

            // Minimal root ADT with MVER + empty KNCM
            File.WriteAllBytes(rootAdt, BuildChunk("REVM", BitConverter.GetBytes(18u)));

            // Split _tex0.adt with a 256-byte headerless KNCM whose offsets at 0x24/0x28 overflow signed int.
            byte[] evilKncm = new byte[256];
            BinaryPrimitives.WriteUInt32LittleEndian(evilKncm.AsSpan(0x24, 4), 0x80000C00u); // ofsMcal -> negative sum
            BinaryPrimitives.WriteUInt32LittleEndian(evilKncm.AsSpan(0x28, 4), 0x00001000u); // sizeMcal > 0
            byte[] tex0Bytes = ConcatBytes(
                BuildChunk("REVM", BitConverter.GetBytes(18u)),
                BuildChunk("KNCM", evilKncm));
            File.WriteAllBytes(tex0Adt, tex0Bytes);

            // Split _obj0.adt with both a large evil KNCM and valid top-level empty placement tables.
            byte[] obj0Bytes = ConcatBytes(
                BuildChunk("REVM", BitConverter.GetBytes(18u)),
                BuildChunk("KNCM", evilKncm),
                BuildChunk("XDMM", []),
                BuildChunk("DIMM", []),
                BuildChunk("OMWM", []),
                BuildChunk("DIWM", []),
                BuildChunk("FDDM", []),
                BuildChunk("FDOM", []));
            File.WriteAllBytes(obj0Adt, obj0Bytes);

            Pm4TileMasteringResult result = Pm4MapMasteringService.MasterTileFromAdt(
                rootAdt, 1, 0, Pm4MasteringOptions.MprrOnlyDefault, outPm4);

            Assert.True(File.Exists(outPm4));
            Assert.True(result.MprrNodeCount >= 256);
        }
        finally
        {
            if (Directory.Exists(tempRoot))
                Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public void BuildTerrainTileInputFromAdt_OriginalDevelopment_1_0_IfPresent_Succeeds()
    {
        string? repoRoot = FindRepoRoot();
        if (repoRoot is null)
            return;

        string adtPath = Path.Combine(
            repoRoot, "wow-viewer", "test_data", "original_development", "World", "Maps", "development", "development_1_0.adt");
        if (!File.Exists(adtPath))
            return;

        Pm4TerrainTileInput terrain = Pm4MapMasteringService.BuildTerrainTileInputFromAdt(adtPath, 1, 0);
        Assert.Equal(1, terrain.TileFileX);
        Assert.Equal(0, terrain.TileFileY);
    }

    [Fact]
    public void MasterMapFromArchive_ReadsAdtDirectlyFromArchiveCatalog()
    {
        string tempRoot = Path.Combine(AppContext.BaseDirectory, "spec329_archive_tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempRoot);
        try
        {
            byte[] rootAdtBytes = BuildChunk("REVM", BitConverter.GetBytes(18u));
            InMemoryArchiveCatalog catalog = new(new Dictionary<string, byte[]>(StringComparer.OrdinalIgnoreCase)
            {
                [@"World\Maps\Northrend\Northrend_28_28.adt"] = rootAdtBytes,
            });

            Pm4MapMasteringReport report = Pm4MapMasteringService.MasterMapFromArchive(
                catalog,
                "Northrend",
                tempRoot,
                Pm4MasteringOptions.MprrOnlyDefault,
                tileFilter: [(28, 28)],
                writeProvenanceJson: true);

            Assert.Equal(1, report.TilesMastered);
            Assert.Equal(0, report.TilesSkipped);
            Assert.Empty(report.Warnings);
            Assert.True(File.Exists(Path.Combine(tempRoot, "Northrend_28_28.pm4")));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
                Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public void MasterMapFromArchive_BoundedCacheAndProvenanceCount_DoNotRetainPerTileProvenance()
    {
        // Spec 330 OOM regression: the asset cache is bounded (0 = disabled here) and a map run
        // must not retain per-tile provenance in the report; only the count survives.
        Assert.Equal(512L * 1024 * 1024, Pm4MasteringOptions.DefaultAssetCacheBudgetBytes);

        string tempRoot = Path.Combine(AppContext.BaseDirectory, "spec330_cache_tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempRoot);
        try
        {
            byte[] rootAdtBytes = BuildChunk("REVM", BitConverter.GetBytes(18u));
            InMemoryArchiveCatalog catalog = new(new Dictionary<string, byte[]>(StringComparer.OrdinalIgnoreCase)
            {
                [@"World\Maps\Northrend\Northrend_28_28.adt"] = rootAdtBytes,
            });

            Pm4MasteringOptions options = Pm4MasteringOptions.MprrOnlyDefault with
            {
                AssetCacheBudgetBytes = 0,
            };

            Pm4MapMasteringReport report = Pm4MapMasteringService.MasterMapFromArchive(
                catalog,
                "Northrend",
                tempRoot,
                options,
                tileFilter: [(28, 28)],
                writeProvenanceJson: true);

            Assert.Equal(1, report.TilesMastered);
            Pm4TileMasteringResult tile = Assert.Single(report.Tiles);
            Assert.Empty(tile.Provenance);
            Assert.True(tile.ProvenanceCount >= 0);
            Assert.True(File.Exists(Path.Combine(tempRoot, "Northrend_28_28.pm4")));
            Assert.True(File.Exists(Path.Combine(tempRoot, "Northrend_28_28.pm4.provenance.json")));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
                Directory.Delete(tempRoot, recursive: true);
        }
    }

    private sealed class InMemoryArchiveCatalog(IReadOnlyDictionary<string, byte[]> files) : IArchiveCatalog
    {
        private readonly IReadOnlyDictionary<string, byte[]> _files = files;

        public void LoadArchives(IEnumerable<string> searchPaths) { }
        public void LoadListfile(string path) { }
        public void LoadListfileEntries(IEnumerable<string> entries) { }
        public IReadOnlyList<string> ExtractInternalListfiles() => [];
        public IReadOnlyList<string> GetAllKnownFiles() => _files.Keys.ToArray();
        public bool FileExists(string virtualPath) => _files.ContainsKey(virtualPath);
        public byte[]? ReadFile(string virtualPath) => _files.TryGetValue(virtualPath, out byte[]? data) ? data : null;
        public void Dispose() { }
    }

    private static string? FindRepoRoot()
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (Directory.Exists(Path.Combine(dir.FullName, "wow-viewer")))
                return dir.FullName;
            dir = dir.Parent;
        }
        return null;
    }

    private static byte[] BuildChunk(string fourCc, byte[] payload)
    {
        byte[] chunk = new byte[8 + payload.Length];
        Encoding.ASCII.GetBytes(fourCc).CopyTo(chunk, 0);
        BinaryPrimitives.WriteUInt32LittleEndian(chunk.AsSpan(4, 4), (uint)payload.Length);
        payload.CopyTo(chunk, 8);
        return chunk;
    }

    private static byte[] ConcatBytes(params byte[][] parts)
    {
        byte[] result = new byte[parts.Sum(static p => p.Length)];
        int offset = 0;
        foreach (byte[] p in parts)
        {
            p.CopyTo(result, offset);
            offset += p.Length;
        }
        return result;
    }

    private static byte[] BuildSyntheticMd20(uint version, int delta, bool includeCollision, bool injectPre302Traps)
    {
        const int vertsOff = 0x260;
        const int vertPayloadCount = 2;
        const int texOff = 0x300;
        const int texPayloadCount = 1;
        const int colTriOff = 0x340;
        const int colVertOff = 0x360;
        const int colNormOff = 0x3A0;
        const int totalSize = 0x400;

        byte[] data = new byte[totalSize];
        BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(0x00, 4), Md20Magic);
        BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(0x04, 4), version);

        if (delta == 0x00)
        {
            WriteArrayHeader(data, 0x3C, vertPayloadCount, vertsOff);
            BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(0x44, 4), 1); // num_skin_profiles
            WriteArrayHeader(data, 0x48, 0, 0); // colors
            WriteArrayHeader(data, 0x50, texPayloadCount, texOff);
            WriteArrayHeader(data, 0x58, 0, 0); // transparency
        }
        else if (delta == 0x0C)
        {
            // Mirrors the 3.0.1.8303 pre-3.0.2 layout that made frozen M2ModelReader read
            // 0x48 (ofsVertices=0x260=608) as ColorCount and 0x60 (ofsTextures) as TextureTransformCount.
            WriteArrayHeader(data, 0x44, vertPayloadCount, vertsOff);
            WriteArrayHeader(data, 0x4C, 4, injectPre302Traps ? 0x00000200u : 0x220u); // views
            WriteArrayHeader(data, 0x54, 0, 0); // colors
            WriteArrayHeader(data, 0x5C, texPayloadCount, texOff);
            WriteArrayHeader(data, 0x64, injectPre302Traps ? 1u : 0u, injectPre302Traps ? 0x00000320u : 0u); // transparency
        }
        else if (delta == 0x08)
        {
            WriteArrayHeader(data, 0x44, vertPayloadCount, vertsOff);
            BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(0x4C, 4), 1); // num_skin_profiles
            WriteArrayHeader(data, 0x50, 0, 0); // colors
            WriteArrayHeader(data, 0x58, texPayloadCount, texOff);
            WriteArrayHeader(data, 0x60, 0, 0); // transparency
        }
        else if (delta == 0x14)
        {
            WriteArrayHeader(data, 0x44, vertPayloadCount, vertsOff);
            WriteArrayHeader(data, 0x4C, 2, 0x220); // views
            WriteArrayHeader(data, 0x54, 0, 0); // colors
            WriteArrayHeader(data, 0x5C, texPayloadCount, texOff);
        }

        WriteVector3(data, 0xA0 + delta, ExpectedBoundsMin);
        WriteVector3(data, 0xA0 + delta + 12, ExpectedBoundsMax);
        BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(0xB8 + delta, 4), 9.5f);

        WriteVector3(data, 0xBC + delta, ExpectedColBoundsMin);
        WriteVector3(data, 0xBC + delta + 12, ExpectedColBoundsMax);
        BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(0xD4 + delta, 4), 5.0f);

        if (includeCollision)
        {
            WriteArrayHeader(data, 0xD8 + delta, (uint)ExpectedIndices.Length, colTriOff);
            WriteArrayHeader(data, 0xE0 + delta, (uint)ExpectedVerts.Length, colVertOff);
            WriteArrayHeader(data, 0xE8 + delta, (uint)ExpectedNormals.Length, colNormOff);

            for (int i = 0; i < ExpectedIndices.Length; i++)
                BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(colTriOff + (i * 2), 2), ExpectedIndices[i]);
            for (int i = 0; i < ExpectedVerts.Length; i++)
                WriteVector3(data, colVertOff + (i * 12), ExpectedVerts[i]);
            for (int i = 0; i < ExpectedNormals.Length; i++)
                WriteVector3(data, colNormOff + (i * 12), ExpectedNormals[i]);
        }

        return data;
    }

    private static void WriteArrayHeader(byte[] data, int offset, uint count, uint ptr)
    {
        BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(offset, 4), count);
        BinaryPrimitives.WriteUInt32LittleEndian(data.AsSpan(offset + 4, 4), ptr);
    }

    private static void WriteVector3(byte[] data, int offset, Vector3 v)
    {
        BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(offset, 4), v.X);
        BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(offset + 4, 4), v.Y);
        BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(offset + 8, 4), v.Z);
    }
}
