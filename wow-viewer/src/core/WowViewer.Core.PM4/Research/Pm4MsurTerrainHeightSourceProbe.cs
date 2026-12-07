using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>One PM4 file's read-only input to the Q20 terrain-height-source probe.</summary>
public sealed record Pm4TerrainHeightSourceInput(
    string FileId, int TileX, int TileY,
    IReadOnlyList<Pm4MsurEntry> Msur,
    IReadOnlyList<Vector3> Msvt,
    IReadOnlyList<uint> Msvi,
    IReadOnlyList<Pm4MprlEntry> Mprl);

/// <summary>One candidate terrain-height source with its denominator, coverage and residual summary.</summary>
public sealed record Pm4TerrainHeightSourceStats(
    string Name, string Source,
    int TotalSamples, int Denominator, int WithinTolerance,
    double? Coverage, double? Rate,
    double? MedianAbsResidual, double? MeanAbsResidual,
    string Detail, string Verdict);

/// <summary>A named control with an a-priori pass criterion and its separation from the true arm.</summary>
public sealed record Pm4TerrainHeightSourceControl(
    string Name, string Role,
    int Denominator, int WithinTolerance, double? Rate,
    double? MedianAbsResidual, double Delta, bool Passed, string Criterion);

/// <summary>Complete read-only Q20 report. Every rate carries its denominator.</summary>
public sealed record Pm4TerrainHeightSourceReport(
    string InputDirectory, string AdtDirectory,
    int FilesTotal, int FilesZeroByte, int FilesWithMsur,
    int TilesWithCompanionAdt,
    int FloorSurfaces, int FloorVertices, int MprlContacts,
    double ToleranceYards,
    IReadOnlyList<Pm4TerrainHeightSourceStats> Sources,
    IReadOnlyList<Pm4TerrainHeightSourceControl> Controls,
    string BetterSource, string BetterSourceDetail,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only Spec 279 Q20 probe: are <c>MSUR</c> floor surfaces a further terrain-height source,
/// compared with <c>MPRL</c> ground contacts and the <c>MPRR</c> quadtree?
/// </summary>
/// <remarks>
/// <para>
/// <b>Question.</b> The register's Q20 row records 1,930,146 <c>MSUR</c> vertices, 180,588 (9.4%)
/// within 1.0 yd of an <c>MPRL</c> sample, median height error 1.08; <c>MPRL</c> is the
/// better-supported terrain-height source (median 0.202 yd vs terrain, 80.8% within 1 yd) and
/// <c>MPRR</c> carries no terrain Z. The named next test is to compare <c>MSUR</c> floor vertices to
/// companion ADT/MCVT heights and to <c>MPRL</c> samples on the same tiles, with a shuffled-vertex
/// control, and report coverage and median error for all three sources.
/// </para>
/// <para>
/// <b>Measurement.</b> For every class-<c>0x03</c> <c>MSUR</c> floor polygon on a tile with a
/// companion root ADT, each distinct <c>MSVT</c> vertex is converted to ADT placement space and the
/// companion MCVT ground height is sampled bilinearly at its XY. Every <c>MPRL</c> contact on the
/// same tile is converted with <see cref="Pm4CoordinateService.MprlToAdtPlacement"/> and sampled the
/// same way. The report gives each source's total samples, companion-ADT denominator, coverage,
/// median/mean absolute residual and the fraction within <see cref="ToleranceYards"/>, and names the
/// source with the lower median. <c>MPRR</c> is reported as structurally inapplicable (no terrain Z).
/// </para>
/// <para>
/// <b>Controls.</b> Shuffled-vertex pairing (fixed seed <see cref="ShuffleSeed"/>), wrong-tile
/// companion ADT (the same local position in a deterministically different tile), and a
/// missing/zero-byte companion file (no samples, no crash). A source with too few entries is reported
/// with its denominator and marked inconclusive rather than promoted.
/// </para>
/// <para>
/// Read-only: no production reader, writer, viewer, client root, GPU or training path is touched.
/// Compilation and synthetic unit tests prove arithmetic and wiring only; the real-file numbers come
/// from the CLI run, not from tests. No runtime, visual, FPS, audio or client behaviour is claimed.
/// </para>
/// </remarks>
public static class Pm4MsurTerrainHeightSourceProbe
{
    /// <summary>Fixed seed for the shuffled-vertex control (manifest seed).</summary>
    public const int ShuffleSeed = 20261206;

    /// <summary>Residual tolerance for "the source explains this sample" in yards.</summary>
    public const double ToleranceYards = 0.1;

    /// <summary>The <c>MSUR._0x00</c> class treated as an M2-doodad / ordinary floor.</summary>
    public const byte FloorGroupKey = 0x03;

    private const float TileSize = 533.33333f;

    /// <summary>Loads the PM4 corpus and companion root ADTs, then runs the probe.</summary>
    public static Pm4TerrainHeightSourceReport AnalyzeDirectory(string inputDirectory, string? adtDirectory = null)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        string resolvedAdt = string.IsNullOrWhiteSpace(adtDirectory)
            ? resolved
            : Pm4CoordinateService.ResolveMapDirectory(adtDirectory!);

        string[] files = Directory.GetFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase)
            .ToArray();

        var inputs = new List<Pm4TerrainHeightSourceInput>();
        var terrains = new Dictionary<(int TileX, int TileY), Pm4CompanionAdtTerrain>();
        int zeroByte = 0, withMsur = 0;

        foreach (string path in files)
        {
            byte[] bytes = File.ReadAllBytes(path);
            if (bytes.Length == 0)
            {
                zeroByte++;
                continue;
            }

            string fileId = Path.GetFileName(path);
            if (!Pm4CoordinateService.TryParseTileCoordinates(fileId, out int tileX, out int tileY))
                continue;

            Pm4KnownChunkSet chunks;
            try
            {
                chunks = Pm4ResearchReader.Read(bytes, path).KnownChunks;
            }
            catch (Exception ex) when (ex is ArgumentException or IndexOutOfRangeException or OverflowException)
            {
                continue;
            }

            if (chunks.Msur.Count == 0)
                continue;
            withMsur++;

            inputs.Add(new Pm4TerrainHeightSourceInput(
                fileId, tileX, tileY, chunks.Msur, chunks.Msvt, chunks.Msvi, chunks.Mprl));

            if (terrains.ContainsKey((tileX, tileY)))
                continue;

            string? adtPath = ResolveRootAdtPath(resolvedAdt, tileX, tileY, fileId);
            if (adtPath is null)
                continue;

            byte[] adtBytes = File.ReadAllBytes(adtPath);
            Pm4CompanionAdtTerrain? terrain = Pm4CompanionAdtTerrain.Read(adtBytes, tileX, tileY);
            if (terrain is not null)
                terrains[(tileX, tileY)] = terrain;
        }

        return Analyze(inputs, terrains, resolved, resolvedAdt, files.Length, zeroByte, withMsur);
    }

    /// <summary>Runs the probe over pre-extracted inputs and companion terrains (used by unit tests).</summary>
    public static Pm4TerrainHeightSourceReport Analyze(
        IReadOnlyList<Pm4TerrainHeightSourceInput> inputs,
        IReadOnlyDictionary<(int TileX, int TileY), Pm4CompanionAdtTerrain> terrains,
        string inputDirectory = "", string adtDirectory = "",
        int filesTotal = -1, int filesZeroByte = 0, int filesWithMsur = -1)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(terrains);

        var vertexSamples = new List<Sample>();
        var seenVertices = new HashSet<(string FileId, uint VertexIndex)>();
        int floorSurfaces = 0;

        foreach (Pm4TerrainHeightSourceInput input in inputs)
        {
            foreach (Pm4MsurEntry surface in input.Msur)
            {
                if (surface.GroupKey != FloorGroupKey)
                    continue;
                if (surface.IndexCount < 3)
                    continue;

                long start = surface.MsviFirstIndex;
                long end = start + surface.IndexCount;
                if (start < 0 || end > input.Msvi.Count)
                    continue;
                floorSurfaces++;

                for (long k = start; k < end; k++)
                {
                    uint vertexIndex = input.Msvi[(int)k];
                    if (vertexIndex >= input.Msvt.Count)
                        continue;
                    if (!seenVertices.Add((input.FileId, vertexIndex)))
                        continue;

                    Vector3 placement = Pm4CoordinateService.Pm4LocalToAdtPlacement(input.Msvt[(int)vertexIndex]);
                    if (!float.IsFinite(placement.X) || !float.IsFinite(placement.Y) || !float.IsFinite(placement.Z))
                        continue;
                    vertexSamples.Add(new Sample(input.TileX, input.TileY, placement.X, placement.Y, placement.Z));
                }
            }
        }

        var mprlSamples = new List<Sample>();
        foreach (Pm4TerrainHeightSourceInput input in inputs)
        {
            foreach (Pm4MprlEntry contact in input.Mprl)
            {
                Vector3 placement = Pm4CoordinateService.MprlToAdtPlacement(contact.Position);
                if (!float.IsFinite(placement.X) || !float.IsFinite(placement.Y) || !float.IsFinite(placement.Z))
                    continue;
                mprlSamples.Add(new Sample(input.TileX, input.TileY, placement.X, placement.Y, placement.Z));
            }
        }

        var msurResiduals = new List<double>();
        foreach (Sample sample in vertexSamples)
        {
            if (terrains.TryGetValue((sample.TileX, sample.TileY), out Pm4CompanionAdtTerrain? terrain)
                && terrain.TrySampleGround(sample.X, sample.Y, out float groundZ))
            {
                msurResiduals.Add(Math.Abs(sample.Z - groundZ));
            }
        }

        var mprlResiduals = new List<double>();
        foreach (Sample sample in mprlSamples)
        {
            if (terrains.TryGetValue((sample.TileX, sample.TileY), out Pm4CompanionAdtTerrain? terrain)
                && terrain.TrySampleGround(sample.X, sample.Y, out float groundZ))
            {
                mprlResiduals.Add(Math.Abs(sample.Z - groundZ));
            }
        }

        Stats msur = Summarize(msurResiduals);
        Stats mprl = Summarize(mprlResiduals);

        // Negative control: shuffle the Z values among the same XY samples (fixed seed).
        float[] shuffledMsurZ = vertexSamples.Select(static s => s.Z).ToArray();
        Shuffle(shuffledMsurZ, ShuffleSeed);
        var shuffledMsurResiduals = new List<double>();
        for (int i = 0; i < vertexSamples.Count; i++)
        {
            Sample sample = vertexSamples[i];
            if (terrains.TryGetValue((sample.TileX, sample.TileY), out Pm4CompanionAdtTerrain? terrain)
                && terrain.TrySampleGround(sample.X, sample.Y, out float groundZ))
            {
                shuffledMsurResiduals.Add(Math.Abs(shuffledMsurZ[i] - groundZ));
            }
        }

        float[] shuffledMprlZ = mprlSamples.Select(static s => s.Z).ToArray();
        Shuffle(shuffledMprlZ, ShuffleSeed);
        var shuffledMprlResiduals = new List<double>();
        for (int i = 0; i < mprlSamples.Count; i++)
        {
            Sample sample = mprlSamples[i];
            if (terrains.TryGetValue((sample.TileX, sample.TileY), out Pm4CompanionAdtTerrain? terrain)
                && terrain.TrySampleGround(sample.X, sample.Y, out float groundZ))
            {
                shuffledMprlResiduals.Add(Math.Abs(shuffledMprlZ[i] - groundZ));
            }
        }

        Stats shuffledMsur = Summarize(shuffledMsurResiduals);
        Stats shuffledMprl = Summarize(shuffledMprlResiduals);

        // Wrong-tile control: the same local position in a deterministically different tile.
        var wrongMsurResiduals = new List<double>();
        var wrongMprlResiduals = new List<double>();
        (int TileX, int TileY)[] tileKeys = terrains.Keys
            .OrderBy(static k => k.TileX)
            .ThenBy(static k => k.TileY)
            .ToArray();
        if (tileKeys.Length >= 2)
        {
            var nextTile = new Dictionary<(int TileX, int TileY), (int TileX, int TileY)>();
            for (int i = 0; i < tileKeys.Length; i++)
                nextTile[tileKeys[i]] = tileKeys[(i + 1) % tileKeys.Length];

            foreach (Sample sample in vertexSamples)
            {
                if (!nextTile.TryGetValue((sample.TileX, sample.TileY), out (int TileX, int TileY) wrongTile))
                    continue;
                if (!terrains.TryGetValue(wrongTile, out Pm4CompanionAdtTerrain? terrain))
                    continue;

                float wrongX = sample.X - (wrongTile.TileY - sample.TileY) * TileSize;
                float wrongY = sample.Y - (wrongTile.TileX - sample.TileX) * TileSize;
                if (terrain.TrySampleGround(wrongX, wrongY, out float groundZ))
                    wrongMsurResiduals.Add(Math.Abs(sample.Z - groundZ));
            }

            foreach (Sample sample in mprlSamples)
            {
                if (!nextTile.TryGetValue((sample.TileX, sample.TileY), out (int TileX, int TileY) wrongTile))
                    continue;
                if (!terrains.TryGetValue(wrongTile, out Pm4CompanionAdtTerrain? terrain))
                    continue;

                float wrongX = sample.X - (wrongTile.TileY - sample.TileY) * TileSize;
                float wrongY = sample.Y - (wrongTile.TileX - sample.TileX) * TileSize;
                if (terrain.TrySampleGround(wrongX, wrongY, out float groundZ))
                    wrongMprlResiduals.Add(Math.Abs(sample.Z - groundZ));
            }
        }

        Stats wrongMsur = Summarize(wrongMsurResiduals);
        Stats wrongMprl = Summarize(wrongMprlResiduals);

        var sources = new List<Pm4TerrainHeightSourceStats>
        {
            new(
                "msur-floor-vertices", "MSUR floor vertices (class 0x03) as terrain-height samples",
                vertexSamples.Count, msur.Denominator, msur.WithinTolerance,
                Coverage(msur.Denominator, vertexSamples.Count), msur.Rate, msur.Median, msur.Mean,
                $"bilinear MCVT ground at each distinct floor-vertex XY; within +/-{ToleranceYards} yd = {msur.WithinTolerance}/{msur.Denominator}; coverage = {msur.Denominator}/{vertexSamples.Count}",
                Verdict(msur, "msur-floor-vertices")),
            new(
                "mprl-contacts", "MPRL ground-contact samples as terrain-height source",
                mprlSamples.Count, mprl.Denominator, mprl.WithinTolerance,
                Coverage(mprl.Denominator, mprlSamples.Count), mprl.Rate, mprl.Median, mprl.Mean,
                $"bilinear MCVT ground at each MPRL contact XY; within +/-{ToleranceYards} yd = {mprl.WithinTolerance}/{mprl.Denominator}; coverage = {mprl.Denominator}/{mprlSamples.Count}",
                Verdict(mprl, "mprl-contacts")),
            new(
                "mprr-quadtree", "MPRR terrain quadtree (no terrain Z)",
                0, 0, 0, null, null, null, null,
                "MPRR is a 16-byte adaptive quadtree; it carries classification and a quarter-yard liquid height, not a terrain Z. Structurally not a terrain-height source.",
                "not-applicable (no terrain Z)"),
        };

        (string better, string betterDetail) = Compare(msur, mprl, vertexSamples.Count, mprlSamples.Count);

        var controls = new List<Pm4TerrainHeightSourceControl>
        {
            Control("control-shuffled-vertex-msur", "shuffled MSUR vertex Z (seed 20261206)", shuffledMsur, msur),
            Control("control-shuffled-vertex-mprl", "shuffled MPRL contact Z (seed 20261206)", shuffledMprl, mprl),
            Control("control-wrong-tile-msur", "wrong-tile companion ADT (MSUR)", wrongMsur, msur),
            Control("control-wrong-tile-mprl", "wrong-tile companion ADT (MPRL)", wrongMprl, mprl),
            new(
                "control-missing-companion", "missing/zero-byte companion ADT",
                0, 0, null, null, 0, true,
                "a missing or zero-byte companion file must not crash the probe; tiles without a companion contribute no samples"),
        };

        string[] notes =
        [
            "Authority: Titi PM4.md (https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md), the phase-2j MSUR placement-Z receipt and the phase-2v stretched-surface receipt; external/earlier claims, not local receipts.",
            $"Floor population = MSUR._0x00 == 0x{FloorGroupKey:X2} (M2 doodad / ordinary floor) with >= 3 indices; residual tolerance = +/-{ToleranceYards} yd; shuffle seed = {ShuffleSeed}.",
            "MSUR floor vertices are distinct (file, MSVT index) pairs across the floor polygons; MPRL contacts are every MPRL record on the same tile. Both are converted to ADT placement space before sampling.",
            "Companion ADT ground is bilinear from the 9x9 MCVT outer grid; the development corpus's ADTs are an older reversed-fourCC format with absolute, non-interleaved MCVT heights.",
            "Coordinate mapping: MSVT placement = (MapOrigin - X, MapOrigin - Y, Z); MPRL placement = (MapOrigin - Z, MapOrigin - X, Y).",
            "MPRR is reported as structurally inapplicable: it is a 16-byte adaptive quadtree with classification and a quarter-yard liquid height, not a terrain Z.",
            "Wrong-tile control samples the same local position in a deterministically different tile; shuffled control permutes Z values with the fixed seed while keeping XY fixed.",
            "A source with denominator 0 is reported as inconclusive, not as a result. No status is changed by this probe.",
            "Read-only: no production reader, writer, viewer, client root, GPU or training path is touched. Compilation and synthetic unit tests never prove runtime, visual, FPS, audio or real-client behaviour.",
        ];

        return new Pm4TerrainHeightSourceReport(
            inputDirectory, adtDirectory,
            filesTotal < 0 ? inputs.Count : filesTotal,
            filesZeroByte,
            filesWithMsur < 0 ? inputs.Count : filesWithMsur,
            terrains.Count,
            floorSurfaces, vertexSamples.Count, mprlSamples.Count,
            ToleranceYards,
            sources, controls, better, betterDetail, notes);
    }

    // ---------- helpers ----------

    private readonly record struct Sample(int TileX, int TileY, float X, float Y, float Z);

    private readonly record struct Stats(
        int Denominator, int WithinTolerance, double? Rate, double? Median, double? Mean);

    private static Stats Summarize(List<double> residuals)
    {
        if (residuals.Count == 0)
            return new Stats(0, 0, null, null, null);

        double[] sorted = residuals.OrderBy(static value => value).ToArray();
        int within = sorted.Count(value => value <= ToleranceYards);
        double median = sorted.Length % 2 == 1
            ? sorted[sorted.Length / 2]
            : (sorted[(sorted.Length / 2) - 1] + sorted[sorted.Length / 2]) / 2.0;
        return new Stats(sorted.Length, within, within / (double)sorted.Length, median, sorted.Average());
    }

    private static double? Coverage(int denominator, int total)
        => total == 0 ? null : denominator / (double)total;

    private static string Verdict(Stats stats, string name)
        => stats.Denominator == 0
            ? $"inconclusive (no {name} samples)"
            : stats.Median <= ToleranceYards
                ? $"supports-{name}-as-terrain-height"
                : $"does-not-support-{name}-as-terrain-height";

    private static (string Better, string Detail) Compare(Stats msur, Stats mprl, int msurTotal, int mprlTotal)
    {
        if (msur.Denominator == 0 && mprl.Denominator == 0)
            return ("inconclusive", "neither source has a companion-ADT sample");
        if (msur.Denominator == 0)
            return ("inconclusive", $"MSUR floor vertices have no samples; MPRL denominator={mprl.Denominator}");
        if (mprl.Denominator == 0)
            return ("inconclusive", $"MPRL has no samples; MSUR denominator={msur.Denominator}");

        if (msur.Median < mprl.Median)
            return ("MSUR floor vertices",
                $"MSUR median {msur.Median:F4} < MPRL median {mprl.Median:F4} (den {msur.Denominator}/{msurTotal} vs {mprl.Denominator}/{mprlTotal})");
        if (mprl.Median < msur.Median)
            return ("MPRL contacts",
                $"MPRL median {mprl.Median:F4} < MSUR median {msur.Median:F4} (den {mprl.Denominator}/{mprlTotal} vs {msur.Denominator}/{msurTotal})");
        return ("tie", $"both medians {msur.Median:F4}");
    }

    private static Pm4TerrainHeightSourceControl Control(
        string name, string role, Stats control, Stats truth)
    {
        double delta = control.Median is not null && truth.Median is not null
            ? control.Median.Value - truth.Median.Value
            : 0;
        bool passed = control.Median is not null && truth.Median is not null && control.Median > truth.Median;
        return new Pm4TerrainHeightSourceControl(
            name, role,
            control.Denominator, control.WithinTolerance, control.Rate, control.Median, delta, passed,
            "control median absolute residual must exceed the true pairing");
    }

    private static void Shuffle(float[] values, int seed)
    {
        var random = new Random(seed);
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    private static string? ResolveRootAdtPath(string adtDirectory, int tileX, int tileY, string pm4FileId)
    {
        // PM4 names are zero padded (development_00_00.pm4); ADT names are not
        // (development_0_0.adt). Strip at the FIRST underscore to keep the map stem.
        string stem = pm4FileId;
        int first = stem.IndexOf('_');
        if (first >= 0)
            stem = stem[..first];

        string candidate = Path.Combine(adtDirectory, $"{stem}_{tileX}_{tileY}.adt");
        return File.Exists(candidate) ? candidate : null;
    }
}
