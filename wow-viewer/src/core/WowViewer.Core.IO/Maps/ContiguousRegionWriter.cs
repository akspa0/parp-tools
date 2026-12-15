using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>Supplies a donor tile's 257x257 height field for one donor assignment.</summary>
public delegate float[,]? DonorHeightProvider(ChunkAssignment assignment);

/// <summary>Writer inputs for one rebuild run.</summary>
public sealed record RebuildWriteOptions(
    string BaseDir,
    string MinimapDir,
    string OutDir,
    string? ManifestPath,
    string? HeightDir = null,
    DonorHeightProvider? DonorHeight = null,
    MuseumResidualContext? Residual = null);

/// <summary>Per-tile writer record (Spec 317 data-model section 8).</summary>
public sealed record TileWriteResult(
    int TileX,
    int TileY,
    string Action,
    int ChunksWritten,
    int MissingChunks,
    int DonorChunks,
    int EstimateChunks,
    int PriorChunks,
    float SeamMaxErrorYd,
    bool Mccv,
    bool Textures,
    string AdtSha256,
    string? BaseSha256);

/// <summary>
/// Spec 317 chunk writer. The output invariant is full chunk coverage: every one of the 256 chunks
/// in a rebuilt tile is written, pasted one chunk at a time from its assigned source, with the last
/// 8 cells of each chunk edge blended toward the neighbour (ADR 317 D12-D13, F4 option B).
///
/// The write path builds a single continuous 257x257 lattice: the target estimate is the base, each
/// donor chunk's 17x17 window is pasted over it (D4 transform + per-chunk Z fit), then the perimeter
/// blend smooths the interior toward the shared chunk edges. The proven
/// <see cref="MuseumPm4MapMerger.PatchTileTerrainFromHeight257"/> byte-level writer then writes MCVT
/// and recomputes MCNR from the continuous lattice.
/// </summary>
public static class ContiguousRegionWriter
{
    public const int ChunksPerTile = 256;
    public const int MinPatchExtentChunks = 4;
    public const int ChunkCells = 16;
    public const int PerimeterBlendCells = 8;

    /// <summary>
    /// Validate the plan against the coverage and patch rules. Returns named failures; an empty
    /// list means the plan is writable.
    /// </summary>
    public static IReadOnlyList<string> ValidatePlan(RegionPlan plan)
    {
        ArgumentNullException.ThrowIfNull(plan);
        var failures = new List<string>();
        var patches = plan.Patches.ToDictionary(patch => patch.PatchId, StringComparer.Ordinal);

        foreach (IGrouping<(int X, int Y), ChunkAssignment> tile in plan.Assignments.GroupBy(a => (a.TileX, a.TileY)))
        {
            string tileId = $"{tile.Key.X}_{tile.Key.Y}";
            var chunks = new HashSet<int>();
            foreach (ChunkAssignment assignment in tile)
            {
                if (assignment.Chunk is < 0 or >= ChunksPerTile)
                {
                    failures.Add($"bad_chunk:{tileId}:{assignment.Chunk}");
                    continue;
                }
                if (!chunks.Add(assignment.Chunk))
                    failures.Add($"duplicate_chunk:{tileId}:{assignment.Chunk}");
                if (assignment.DetailClass is < 0 or > 3)
                    failures.Add($"bad_detail_class:{tileId}:{assignment.Chunk}");
                if (assignment.Source != ChunkSource.Donor)
                    continue;
                if (string.IsNullOrWhiteSpace(assignment.DonorRef))
                    failures.Add($"donor_without_ref:{tileId}:{assignment.Chunk}");
                if (string.IsNullOrWhiteSpace(assignment.PatchId))
                {
                    failures.Add($"donor_without_patch:{tileId}:{assignment.Chunk}");
                    continue;
                }
                if (!patches.TryGetValue(assignment.PatchId!, out DonorPatch? patch))
                {
                    failures.Add($"unknown_patch:{tileId}:{assignment.Chunk}:{assignment.PatchId}");
                    continue;
                }
                if (patch.MinExtentChunks < MinPatchExtentChunks)
                    failures.Add($"patch_too_small:{patch.PatchId}:{patch.MinExtentChunks}");
                if (patch.DetailClass != assignment.DetailClass)
                    failures.Add($"detail_class_mismatch:{tileId}:{assignment.Chunk}");
            }

            if (chunks.Count != ChunksPerTile)
                failures.Add($"missing_chunks:{tileId}:{ChunksPerTile - chunks.Count}");
        }

        return failures;
    }

    /// <summary>
    /// Build the tile's 257x257 lattice: the target estimate is the base, and every donor chunk's
    /// 17x17 window is pasted over it with its D4 transform and per-chunk Z fit. Chunks are pasted
    /// one at a time in chunk order, so a shared edge is deterministic (the later chunk wins).
    /// </summary>
    public static float[,] BuildChunkLattice(
        RegionPlan plan,
        int tileX,
        int tileY,
        float[,] targetHeight257,
        DonorHeightProvider? donorProvider)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(targetHeight257);
        var lattice = (float[,])targetHeight257.Clone();
        if (donorProvider is null)
            return lattice;

        foreach (ChunkAssignment assignment in plan.Assignments
                     .Where(a => a.TileX == tileX && a.TileY == tileY && a.Source == ChunkSource.Donor)
                     .OrderBy(a => a.Chunk))
        {
            float[,]? donor = donorProvider(assignment);
            if (donor is null)
                continue;
            int cx = assignment.Chunk % ChunkCells;
            int cy = assignment.Chunk / ChunkCells;
            for (int ly = 0; ly <= ChunkCells; ly++)
            {
                for (int lx = 0; lx <= ChunkCells; lx++)
                {
                    lattice[(cy * ChunkCells) + ly, (cx * ChunkCells) + lx] =
                        SampleDonorChunk(donor, assignment, lx, ly);
                }
            }
        }

        return lattice;
    }

    /// <summary>
    /// Blend the last <paramref name="blendCells"/> cells of each chunk edge toward the neighbouring
    /// chunk's edge (F4 option B). The shared edge vertices are unchanged; only the interior cells
    /// ramp toward them, so a donor/estimate seam becomes a smooth transition instead of a cliff.
    /// </summary>
    public static void ApplyPerimeterBlend(float[,] lattice, int blendCells = PerimeterBlendCells)
    {
        ArgumentNullException.ThrowIfNull(lattice);
        if (blendCells <= 0)
            return;
        var source = (float[,])lattice.Clone();
        for (int cy = 0; cy < ChunkCells; cy++)
        {
            for (int cx = 0; cx < ChunkCells; cx++)
            {
                int x0 = cx * ChunkCells;
                int y0 = cy * ChunkCells;
                for (int ly = 1; ly < ChunkCells; ly++)
                {
                    for (int lx = 1; lx < ChunkCells; lx++)
                    {
                        float own = source[y0 + ly, x0 + lx];
                        float sum = 0f;
                        float weightSum = 0f;
                        if (lx <= blendCells)
                        {
                            float w = (blendCells - lx + 1f) / (blendCells + 1f);
                            sum += w * source[y0 + ly, x0];
                            weightSum += w;
                        }
                        if (ChunkCells - lx <= blendCells)
                        {
                            float w = (blendCells - (ChunkCells - lx) + 1f) / (blendCells + 1f);
                            sum += w * source[y0 + ly, x0 + ChunkCells];
                            weightSum += w;
                        }
                        if (ly <= blendCells)
                        {
                            float w = (blendCells - ly + 1f) / (blendCells + 1f);
                            sum += w * source[y0, x0 + lx];
                            weightSum += w;
                        }
                        if (ChunkCells - ly <= blendCells)
                        {
                            float w = (blendCells - (ChunkCells - ly) + 1f) / (blendCells + 1f);
                            sum += w * source[y0 + ChunkCells, x0 + lx];
                            weightSum += w;
                        }
                        if (weightSum > 0f)
                            lattice[y0 + ly, x0 + lx] = (own + sum) / (1f + weightSum);
                    }
                }
            }
        }
    }

    /// <summary>
    /// Write one tile. Every output is a monolithic LK v18 ADT: a Cataclysm split base (reversed
    /// fourCC root plus <c>_tex0</c>/<c>_obj0</c> siblings) is converted to LK before any terrain
    /// write, and no split siblings are ever emitted. A tile whose 256 assignments are all
    /// <see cref="ChunkSource.Preserved"/> is byte-copied from that LK base (FR-004). Otherwise the
    /// terrain field is the Museum-anchored smooth residual (Amendment A5, T045/T046) when a Museum
    /// ADT exists, else the target height field; the proven MCVT/MCNR writer writes all 256 chunks
    /// and MCCV is baked at <see cref="MccvBrightnessMode.Full"/>.
    /// </summary>
    public static TileWriteResult WriteTile(
        RegionPlan plan,
        int tileX,
        int tileY,
        RebuildWriteOptions options)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(options);

        List<ChunkAssignment> assignments = plan.Assignments
            .Where(a => a.TileX == tileX && a.TileY == tileY)
            .ToList();
        if (assignments.Count != ChunksPerTile)
        {
            throw new InvalidOperationException(
                $"tile {tileX}_{tileY}: expected {ChunksPerTile} assignments, got {assignments.Count}");
        }

        string basePath = Path.Combine(options.BaseDir, $"development_{tileX}_{tileY}.adt");
        Directory.CreateDirectory(options.OutDir);
        string outPath = Path.Combine(options.OutDir, $"development_{tileX}_{tileY}.adt");
        string? baseSha = null;
        string? blankBase = null;
        string? lkTempBase = null;
        try
        {
            if (File.Exists(basePath))
            {
                // Format normalisation: a split base is converted once to a monolithic LK v18 ADT,
                // and that LK tile is the base for both the preserve copy and the terrain patch.
                lkTempBase = Path.Combine(options.OutDir, $"development_{tileX}_{tileY}.lkbase.tmp");
                if (TryConvertSplitBaseToLk(basePath, lkTempBase, tileX, tileY))
                    basePath = lkTempBase;
                baseSha = FileSha256(basePath);
            }
            else
            {
                // No base ADT: rebuild from the minimap on a blank LK tile.
                blankBase = Path.Combine(options.OutDir, $"development_{tileX}_{tileY}.blank.tmp");
                File.WriteAllBytes(
                    blankBase,
                    LkAdtWriter.Build(BlankAdtFactory.CreateBlank("development", tileX, tileY)));
                basePath = blankBase;
            }

            DeleteSplitSiblings(outPath);

            if (assignments.All(a => a.Source == ChunkSource.Preserved))
            {
                File.Copy(basePath, outPath, overwrite: true);
                // A preserved tile is byte-identical to its LK-normalised base, so its MCCV state is
                // the base's.
                bool baseMccv = HasMccv(basePath);
                return new TileWriteResult(
                    tileX, tileY, "preserved", 0, 0, 0, 0, 0, 0f, baseMccv, false, baseSha, baseSha);
            }

            if (string.IsNullOrWhiteSpace(options.HeightDir))
                throw new InvalidOperationException("HeightDir is required to rebuild a tile");
            string heightPath = Path.Combine(options.HeightDir, $"{tileX}_{tileY}.npz");
            if (!File.Exists(heightPath))
                throw new FileNotFoundException($"height field not found: {heightPath}", heightPath);
            float[,] targetHeight257 = HeightNpzReader.ReadHeight257(heightPath);

            // Amendment A5: the Museum ADT is the base and the v317 field is a smooth residual with
            // cross-tile continuity; the per-chunk donor paste and 8-cell perimeter blend are no
            // longer on the output path. A tile without a Museum ADT keeps the target field.
            float[,] lattice = options.Residual is not null && options.Residual.HasMuseum(tileX, tileY)
                ? options.Residual.Build(tileX, tileY)
                : targetHeight257;

            var warnings = new List<string>();
            string staged = outPath + ".terrain.tmp";
            MuseumPm4MapMerger.PatchTileTerrainFromHeight257(basePath, lattice, staged, warnings);

            string minimapPath = Path.Combine(options.MinimapDir, $"development_{tileX}_{tileY}.png");
            MccvBakeTileResult bake = MccvMinimapBaker.BakeTileFile(
                staged, minimapPath, outPath, MccvBrightnessMode.Full, warnings);
            if (!bake.Baked)
                File.Copy(staged, outPath, overwrite: true);
            if (File.Exists(staged))
                File.Delete(staged);

            int donor = assignments.Count(a => a.Source == ChunkSource.Donor);
            int estimate = assignments.Count(a => a.Source == ChunkSource.Estimate);
            int prior = assignments.Count(a => a.Source == ChunkSource.Prior);
            string adtSha = FileSha256(outPath);
            return new TileWriteResult(
                tileX, tileY, "rebuilt", ChunksPerTile, 0, donor, estimate, prior, 0f,
                bake.Baked, false, adtSha, baseSha);
        }
        finally
        {
            if (blankBase is not null && File.Exists(blankBase))
                File.Delete(blankBase);
            if (lkTempBase is not null && File.Exists(lkTempBase))
                File.Delete(lkTempBase);
        }
    }

    /// <summary>
    /// Convert a Cataclysm split base tile (reversed-fourCC root plus optional <c>_tex0</c> and
    /// <c>_obj0</c> siblings) into a monolithic LK v18 ADT at <paramref name="lkPath"/> using the
    /// proven <see cref="CataclysmSplitToLkConverter"/>. Returns false when the base is already a
    /// monolithic LK ADT (first chunk <c>MVER</c>), writing nothing.
    /// </summary>
    public static bool TryConvertSplitBaseToLk(string basePath, string lkPath, int tileX, int tileY)
    {
        byte[] rootBytes = File.ReadAllBytes(basePath);
        if (IsMonolithicLk(rootBytes))
            return false;

        string directory = Path.GetDirectoryName(basePath) ?? "";
        string stem = Path.GetFileNameWithoutExtension(basePath);
        string tex0Path = Path.Combine(directory, stem + "_tex0.adt");
        string obj0Path = Path.Combine(directory, stem + "_obj0.adt");
        var family = new SplitFamilyPaths(
            RootPath: basePath,
            Tex0Path: File.Exists(tex0Path) ? tex0Path : null,
            Obj0Path: File.Exists(obj0Path) ? obj0Path : null,
            Tile: $"{tileX}_{tileY}",
            TileX: tileX,
            TileY: tileY);

        LkAdtData adtData = CataclysmSplitToLkConverter.Convert(family);
        File.WriteAllBytes(lkPath, LkAdtWriter.Build(adtData, MapConversionTargetFormat.LkAdtV18));
        return true;
    }

    /// <summary>
    /// True when the buffer is a monolithic LK ADT: it carries a top-level <c>MCIN</c> chunk offset
    /// table. A Cataclysm split root does not (its chunks are spread across <c>_tex0</c>/<c>_obj0</c>).
    /// Chunk FourCCs are stored reversed on disk (<c>NICM</c>), so both orders are accepted.
    /// </summary>
    public static bool IsMonolithicLk(byte[] data)
    {
        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            string tag = Encoding.ASCII.GetString(data, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > data.Length)
                return false;
            if (tag is "MCIN" or "NICM")
                return true;
            pos += 8 + size;
        }
        return false;
    }

    /// <summary>Sample one donor chunk vertex with its D4 transform and per-chunk Z fit.</summary>
    private static float SampleDonorChunk(
        float[,] donor, ChunkAssignment assignment, int lx, int ly)
    {
        int donorChunk = ParseDonorChunk(assignment.DonorRef);
        int dcx = donorChunk % ChunkCells;
        int dcy = donorChunk / ChunkCells;
        (int tx, int ty) = ApplyTransform(assignment.Transform, lx, ly);
        float value = donor[(dcy * ChunkCells) + ty, (dcx * ChunkCells) + tx];
        return (assignment.ZScale ?? 1f) * value + (assignment.ZOffset ?? 0f);
    }

    /// <summary>The donor chunk index is the last segment of <c><build>/<map>/<x>_<y>/<chunk></c>.</summary>
    private static int ParseDonorChunk(string? donorRef)
    {
        if (string.IsNullOrWhiteSpace(donorRef))
            return 0;
        int slash = donorRef.LastIndexOf('/');
        if (slash < 0 || slash == donorRef.Length - 1)
            return 0;
        return int.TryParse(donorRef.AsSpan(slash + 1), out int chunk) ? chunk : 0;
    }

    /// <summary>One of the 8 D4 transforms on a 17x17 chunk window.</summary>
    private static (int X, int Y) ApplyTransform(string? transform, int x, int y) => transform switch
    {
        "rot90" => (y, ChunkCells - x),
        "rot180" => (ChunkCells - x, ChunkCells - y),
        "rot270" => (ChunkCells - y, x),
        "flipx" => (ChunkCells - x, y),
        "flipy" => (x, ChunkCells - y),
        "transpose" => (y, x),
        "antitranspose" => (ChunkCells - y, ChunkCells - x),
        _ => (x, y),
    };

    private static readonly string[] SplitSuffixes = { "_tex0", "_tex1", "_obj0", "_obj1" };

    /// <summary>
    /// Remove stale split siblings (<c>_tex0</c>/<c>_tex1</c>/<c>_obj0</c>/<c>_obj1</c>) from the
    /// output directory. Every output tile is one monolithic LK file, so a leftover sibling would
    /// mix formats in the same map folder.
    /// </summary>
    private static void DeleteSplitSiblings(string outPath)
    {
        string? outDir = Path.GetDirectoryName(outPath);
        if (string.IsNullOrWhiteSpace(outDir))
            return;
        string stem = Path.GetFileNameWithoutExtension(outPath);
        foreach (string suffix in SplitSuffixes)
        {
            string sibling = Path.Combine(outDir, stem + suffix + ".adt");
            if (File.Exists(sibling))
                File.Delete(sibling);
        }
    }

    /// <summary>True when the ADT carries an MCCV chunk (either tag order).</summary>
    public static bool HasMccv(string path)
    {
        byte[] data = File.ReadAllBytes(path);
        int pos = 0;
        while (pos + 8 <= data.Length)
        {
            string tag = Encoding.ASCII.GetString(data, pos, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4, 4));
            if (size < 0 || pos + 8 + size > data.Length)
                break;
            if (tag is "MCCV" or "VCCM")
                return true;
            pos += 8 + size;
        }
        return false;
    }

    /// <summary>SHA-256 of a file, lowercase hex.</summary>
    public static string FileSha256(string path)
    {
        using FileStream stream = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
    }
}
