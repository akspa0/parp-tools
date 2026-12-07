using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>Which inverse of the local generator's placement transform is applied.</summary>
public enum Pm4GeneratorStageTransform
{
    /// <summary>Full inverse of <c>Pm4Generator.BuildPlacementTransform</c> (includes the half-turn).</summary>
    Generator,
    /// <summary>Same rotations and translation, without the leading <c>RotZ(pi)</c> half-turn.</summary>
    GeneratorNoHalfTurn,
    /// <summary>Translation only; sensitivity arm that cannot undo placement rotation.</summary>
    TranslationOnly,
}

/// <summary>One MODF row from a companion <c>_obj0.adt</c>, with its resolved model path.</summary>
public sealed record Pm4GeneratorStagePlacement(
    int Index, string TileId, int TileX, int TileY, int RowIndex,
    string ModelPath, int UniqueId, Vector3 Position, Vector3 RotationRadians,
    Vector3 BoundsMin, Vector3 BoundsMax);

/// <summary>One PM4 MSUR polygon mapped back into the producing WMO's model coordinates.</summary>
public sealed record Pm4GeneratorStageRing(
    string FileId, int TileX, int TileY, int SurfaceIndex, byte GroupKey,
    int PlacementIndex, string ModelPath, int UniqueId,
    Vector3 PlacementCentroid, IReadOnlyList<Vector3> ModelCorners,
    double SignedArea, bool Ambiguous);

/// <summary>One measured criterion with an explicit denominator, control and verdict.</summary>
public sealed record Pm4GeneratorStageCriterion(
    string Name, string Claim, string Control,
    int Denominator, int Matches, double? Rate, string Detail, string Verdict);

/// <summary>Bounded, stable sample of polygons that could not enter a same-model comparison.</summary>
public sealed record Pm4GeneratorStageResidual(
    string FileId, int SurfaceIndex, string ModelPath, int UniqueId,
    int CornerCount, double BestMaxDelta, string Reason);

/// <summary>Complete read-only generator-stage report.</summary>
public sealed record Pm4GeneratorStageReport(
    string InputDirectory, string AdtDirectory,
    int FilesTotal, int FilesZeroByte, int FilesWithMsur, int TilesWithAdt,
    int MsurPolygons, int WmoPlacements, int DistinctModels,
    int RingsMatched, int RingsUnmatched, int RingsAbsentAdt, int AmbiguousMatches,
    int ComparableRings, int PairComparisons,
    IReadOnlyList<Pm4GeneratorStageCriterion> Criteria,
    IReadOnlyList<Pm4GeneratorStageResidual> Residuals,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only Spec 279 probe of Titi's 2026-12-07 stage-1 claim: walkable WMO triangles are merged
/// and cut ONCE per model in model coordinates, shared by every placement, before stage 2 places
/// them in float32 and cuts/clips/merges per placement. If true, MSUR rings from two placements of
/// the same WMO model should coincide in model coordinates more often than under shuffled or
/// cross-model pairings.
/// </summary>
/// <remarks>
/// <para>
/// Authority: Titi's PM4 document L313–355, fetched 2026-12-07 to
/// <c>output/tmp/titi-pm4-upstream-2026-12-07.md</c> and diffed in
/// <c>specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-07.md</c>. That text is an
/// external claim, not a local receipt; this probe measures it and decides nothing by itself.
/// </para>
/// <para>
/// The forward transform inverted here is the one in the local <c>Pm4Generator</c>
/// (<c>BuildPlacementTransform</c>): <c>RotZ(pi) * Scale * RotX * RotY * RotZ * Translate</c>.
/// WMO MODF scale is unity in this corpus, so the scale factor is omitted. The half-turn is the
/// most questionable part of that convention, so a no-half-turn sensitivity arm is reported too.
/// </para>
/// <para>
/// Companion ADTs are an older split format with reversed fourCC tags and no MHDR; the minimal
/// top-level scanner follows <see cref="Pm4MsurPlacementZProbe"/>. The full
/// <c>AdtPlacementReader</c> lives in a project the PM4 core cannot reference. Every permutation
/// uses <see cref="ShuffleSeed"/>; reports carry no timestamps. Compilation and synthetic tests
/// prove arithmetic and wiring only, never runtime, visual or client behaviour.
/// </para>
/// </remarks>
public static class Pm4GeneratorStageProbe
{
    /// <summary>Fixed seed for the shuffled-model-label negative control.</summary>
    public const int ShuffleSeed = 20261207;

    /// <summary>Primary near-match tolerance, in yards, in model coordinates.</summary>
    public const double ToleranceYards = 0.05;

    /// <summary>Strict tolerance, in yards (float32 placement jitter scale).</summary>
    public const double StrictToleranceYards = 0.001;

    /// <summary>Generous bound on plausible WMO model-local coordinates, in yards.</summary>
    public const double ModelLocalExtentYards = 500.0;

    /// <summary>Padding around a MODF bounds box when admitting a polygon candidate.</summary>
    public const float BoundsPadding = 1f;

    /// <summary>Deterministic caps that bound the quadratic ring-comparison work on the full corpus.</summary>
    public const int MaxModels = 40;
    public const int MaxPlacementsPerModel = 12;
    public const int MaxRingsPerPlacement = 24;

    private const float MapOrigin = Pm4CoordinateService.MapOrigin;
    private const int ModfEntrySize = 64;

    // ── Public entry points ────────────────────────────────────────────────────────────────

    /// <summary>Loads the PM4 corpus and companion ADTs, then runs the probe.</summary>
    public static Pm4GeneratorStageReport AnalyzeDirectory(
        string inputDirectory, string? adtDirectory = null,
        Pm4GeneratorStageTransform transform = Pm4GeneratorStageTransform.Generator)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        string resolvedAdt = string.IsNullOrWhiteSpace(adtDirectory)
            ? resolved
            : Pm4CoordinateService.ResolveMapDirectory(adtDirectory!);

        string[] files = Directory.GetFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase)
            .ToArray();

        var placements = new List<Pm4GeneratorStagePlacement>();
        var adtTiles = new HashSet<string>(StringComparer.Ordinal);
        int nextIndex = 0;

        // Load the 3x3 placement neighbourhood once per tile before matching polygons.
        foreach (string path in files)
        {
            string fileId = Path.GetFileName(path);
            if (!Pm4CoordinateService.TryParseTileCoordinates(fileId, out int tileX, out int tileY))
                continue;
            for (int dx = -1; dx <= 1; dx++)
            {
                for (int dy = -1; dy <= 1; dy++)
                {
                    string tileId = $"{tileX + dx}_{tileY + dy}";
                    string adtPath = ResolveAdtPath(resolvedAdt, tileX + dx, tileY + dy, fileId);
                    if (string.IsNullOrEmpty(adtPath) || !File.Exists(adtPath))
                        continue;
                    if (!adtTiles.Add(tileId))
                        continue;
                    AddPlacements(placements, ref nextIndex, tileId, tileX + dx, tileY + dy, adtPath);
                }
            }
        }

        var placementGrid = new PlacementGrid(placements);
        var rings = new List<Pm4GeneratorStageRing>();
        int zeroByte = 0, withMsur = 0, msurPolygons = 0, unmatched = 0, absentAdt = 0, ambiguous = 0;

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

            Pm4KnownChunkSet chunks = Pm4ResearchReader.Read(bytes, path).KnownChunks;
            if (chunks.Msur.Count == 0)
                continue;
            withMsur++;

            bool hasAnyAdt = false;
            for (int dx = -1; dx <= 1; dx++)
            {
                for (int dy = -1; dy <= 1; dy++)
                {
                    if (!string.IsNullOrEmpty(ResolveAdtPath(resolvedAdt, tileX + dx, tileY + dy, fileId)))
                    {
                        hasAnyAdt = true;
                        break;
                    }
                }
                if (hasAnyAdt)
                    break;
            }

            for (int i = 0; i < chunks.Msur.Count; i++)
            {
                msurPolygons++;
                if (!TryBuildRing(chunks, i, fileId, tileX, tileY, placementGrid, transform, out Pm4GeneratorStageRing? ring))
                {
                    if (hasAnyAdt) unmatched++; else absentAdt++;
                    continue;
                }
                if (ring!.Ambiguous)
                    ambiguous++;
                rings.Add(ring);
            }
        }

        return Analyze(rings, placements, resolved, resolvedAdt, files.Length, zeroByte, withMsur,
            adtTiles.Count, msurPolygons, unmatched, absentAdt, ambiguous, transform);
    }

    /// <summary>Runs the comparison over pre-extracted rings (used by unit tests).</summary>
    public static Pm4GeneratorStageReport Analyze(
        IReadOnlyList<Pm4GeneratorStageRing> rings,
        IReadOnlyList<Pm4GeneratorStagePlacement> placements,
        string inputDirectory = "", string adtDirectory = "",
        int filesTotal = -1, int filesZeroByte = 0, int filesWithMsur = -1, int tilesWithAdt = -1,
        int msurPolygons = -1, int ringsUnmatched = 0, int ringsAbsentAdt = 0, int ambiguousMatches = 0,
        Pm4GeneratorStageTransform transform = Pm4GeneratorStageTransform.Generator)
    {
        ArgumentNullException.ThrowIfNull(rings);
        ArgumentNullException.ThrowIfNull(placements);

        var criteria = new List<Pm4GeneratorStageCriterion>();
        var residuals = new List<Pm4GeneratorStageResidual>();

        string[] models = rings.Select(static r => NormalizeModel(r.ModelPath))
            .Where(static m => m.Length > 0)
            .Distinct(StringComparer.Ordinal)
            .OrderBy(static m => m, StringComparer.Ordinal)
            .ToArray();

        var byModel = new Dictionary<string, List<Pm4GeneratorStageRing>>(StringComparer.Ordinal);
        foreach (Pm4GeneratorStageRing ring in rings)
        {
            string model = NormalizeModel(ring.ModelPath);
            if (model.Length == 0)
                continue;
            if (!byModel.TryGetValue(model, out List<Pm4GeneratorStageRing>? list))
                byModel[model] = list = [];
            list.Add(ring);
        }

        // Only models with two or more distinct placements can test the shared-stage-1 claim.
        // Deterministic caps keep the quadratic comparison bounded on the full corpus; every
        // excluded ring is still counted in MsurPolygons/RingsMatched and named in the notes.
        var comparable = new Dictionary<string, List<Pm4GeneratorStageRing>>(StringComparer.Ordinal);
        int modelsCapped = 0, placementsCapped = 0, ringsCapped = 0;
        foreach ((string model, List<Pm4GeneratorStageRing> list) in byModel.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
        {
            if (list.Select(static r => r.PlacementIndex).Distinct().Count() < 2)
                continue;
            if (comparable.Count >= MaxModels)
            {
                modelsCapped++;
                continue;
            }
            var kept = new List<Pm4GeneratorStageRing>();
            int[] placementIds = list.Select(static r => r.PlacementIndex).Distinct().Order().ToArray();
            foreach (int placementId in placementIds)
            {
                if (kept.Select(static r => r.PlacementIndex).Distinct().Count() >= MaxPlacementsPerModel)
                {
                    placementsCapped++;
                    break;
                }
                Pm4GeneratorStageRing[] group = list.Where(r => r.PlacementIndex == placementId)
                    .OrderBy(static r => r.SurfaceIndex).ToArray();
                if (group.Length > MaxRingsPerPlacement)
                    ringsCapped += group.Length - MaxRingsPerPlacement;
                kept.AddRange(group.Take(MaxRingsPerPlacement));
            }
            if (kept.Select(static r => r.PlacementIndex).Distinct().Count() >= 2)
                comparable[model] = kept;
        }
        int comparableRings = comparable.Values.Sum(static l => l.Count);

        (int den, int matches, int pairComparisons) = EvaluateSameModel(comparable, ToleranceYards);
        criteria.Add(new Pm4GeneratorStageCriterion(
            "same-model-primary-0.05", "stage-1 rings shared per model in model coordinates", "none (positive claim)",
            den, matches, Rate(matches, den),
            $"ordered placement pairs compared={pairComparisons}; tolerance=+/-{ToleranceYards} yd; comparable models={comparable.Count}; caps: models={MaxModels}, placements/model={MaxPlacementsPerModel}, rings/placement={MaxRingsPerPlacement} (excluded models={modelsCapped}, placements={placementsCapped}, rings={ringsCapped})",
            "pending"));

        (int strictDen, int strictMatches, _) = EvaluateSameModel(comparable, StrictToleranceYards);
        criteria.Add(new Pm4GeneratorStageCriterion(
            "same-model-strict-0.001", "stage-1 rings shared per model in model coordinates", "primary tolerance contrast",
            strictDen, strictMatches, Rate(strictMatches, strictDen),
            $"same denominator as primary; tolerance=+/-{StrictToleranceYards} yd",
            strictDen == 0 ? "inconclusive" : "descriptive"));

        (int transDen, int transMatches, _) = EvaluateSameModel(comparable, ToleranceYards, translationOnly: true);
        criteria.Add(new Pm4GeneratorStageCriterion(
            "same-model-translation-only", "placement rotation is part of the inverse transform", "no-rotation sensitivity arm",
            transDen, transMatches, Rate(transMatches, transDen),
            $"translation-only inverse; tolerance=+/-{ToleranceYards} yd; primary rate={Rate(matches, den):F4}",
            transDen == 0 ? "inconclusive" : "descriptive"));

        // Positive control: a non-degenerate ring compared with itself must match at zero tolerance.
        // Degenerate rings (zero XY area) are excluded by RingsMatch and reported in the detail.
        Pm4GeneratorStageRing[] nonDegenerate = rings.Where(static r => Math.Abs(SignedArea(r.ModelCorners)) >= 1e-9).ToArray();
        int selfDen = nonDegenerate.Length;
        int selfMatches = nonDegenerate.Count(r => RingsMatch(r.ModelCorners, r.ModelCorners, 0.0, out _));
        criteria.Add(new Pm4GeneratorStageCriterion(
            "control-positive-self", "ring identity is measurable", "same ring vs itself, tolerance 0",
            selfDen, selfMatches, Rate(selfMatches, selfDen),
            $"every non-degenerate ring vs itself at zero tolerance; degenerate rings excluded={rings.Count - selfDen}",
            selfDen > 0 && selfMatches == selfDen ? "control-separates" : "control-failed"));

        // Negative control 1: deterministic cross-model pairing.
        (int crossDen, int crossMatches) = EvaluateCrossModel(comparable, ToleranceYards);
        criteria.Add(new Pm4GeneratorStageCriterion(
            "control-different-model", "stage-1 rings shared per model in model coordinates", "different-model ring pairing",
            crossDen, crossMatches, Rate(crossMatches, crossDen),
            $"primary rate={Rate(matches, den):F4}; cross-model rate={Rate(crossMatches, crossDen):F4}",
            crossDen > 0 && crossMatches < matches ? "control-separates" : "control-failed"));

        // Negative control 2: shuffle model labels across distinct placements with a fixed seed.
        (int shuffledDen, int shuffledMatches) = EvaluateShuffled(comparable, ToleranceYards);
        criteria.Add(new Pm4GeneratorStageCriterion(
            "control-shuffled-model", "stage-1 rings shared per model in model coordinates", $"shuffled model labels (seed {ShuffleSeed})",
            shuffledDen, shuffledMatches, Rate(shuffledMatches, shuffledDen),
            $"primary rate={Rate(matches, den):F4}; shuffled rate={Rate(shuffledMatches, shuffledDen):F4}",
            shuffledDen > 0 && shuffledMatches < matches ? "control-separates" : "control-failed"));

        // Sanity: a correct inverse transform puts model corners near the model-local origin.
        int extentDen = rings.Count;
        int extentOk = rings.Count(r => r.ModelCorners.Count > 0 && r.ModelCorners.All(static v =>
            Math.Abs(v.X) <= ModelLocalExtentYards && Math.Abs(v.Y) <= ModelLocalExtentYards
            && Math.Abs(v.Z) <= ModelLocalExtentYards));
        criteria.Add(new Pm4GeneratorStageCriterion(
            "model-local-extent-sanity", "inverse transform lands in model coordinates", "none (descriptive)",
            extentDen, extentOk, Rate(extentOk, extentDen),
            $"all corners within +/-{ModelLocalExtentYards} yd on each axis; transform={transform}",
            "descriptive"));

        // The verdict needs the control rates, so it is filled in only after every arm has run.
        criteria[0] = criteria[0] with { Verdict = Verdict(matches, den, criteria) };

        // Bounded residual sample: rings that never entered a same-model comparison.
        var compared = new HashSet<Pm4GeneratorStageRing>();
        foreach (List<Pm4GeneratorStageRing> list in comparable.Values)
            foreach (Pm4GeneratorStageRing ring in list)
                compared.Add(ring);
        residuals.AddRange(rings
            .Where(r => !compared.Contains(r))
            .OrderBy(static r => r.FileId, StringComparer.Ordinal)
            .ThenBy(static r => r.SurfaceIndex)
            .Take(20)
            .Select(r => new Pm4GeneratorStageResidual(
                r.FileId, r.SurfaceIndex, r.ModelPath, r.UniqueId, r.ModelCorners.Count,
                0.0, r.Ambiguous ? "ambiguous-placement" : "no-second-placement-of-model")));

        string[] notes =
        [
            "Authority: Titi PM4.md L313-355 (https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md), fetched 2026-12-07; delta receipt specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-07.md. External claim, not a local receipt.",
            $"Shuffle seed = {ShuffleSeed}; primary tolerance = +/-{ToleranceYards} yd; strict tolerance = +/-{StrictToleranceYards} yd; bounds padding = +/-{BoundsPadding} yd; model-local sanity bound = +/-{ModelLocalExtentYards} yd.",
            $"Inverse transform = {transform}. Forward convention copied from Pm4Generator.BuildPlacementTransform: RotZ(pi) * Scale * RotX * RotY * RotZ * Translate; WMO scale is unity in this corpus and is omitted. The no-half-turn arm is a sensitivity check on the most questionable term.",
            "A polygon is assigned to the WMO placement whose MODF bounds contain its centroid with the smallest box area; ambiguous (multi-candidate) assignments are retained and counted but still measured. Polygons with no containing WMO bounds are retained as unmatched, not silently dropped.",
            "Model identity is the resolved MWMO path (normalized to forward slashes, lowercase), not the per-tile MODF NameId. Placements come from the polygon's own tile and its eight neighbours; each ADT is read once with a minimal reversed-fourCC/no-MHDR scanner.",
            "Ring match requires equal corner count, equal signed-area winding in the model XY plane, and every corner within tolerance under the best cyclic shift. Stage-2 cuts/clips/merges mean even a true shared stage-1 ring can be altered, so a high but imperfect rate is the expected positive signature.",
            $"Denominators count rings in models with at least two distinct placements; pairComparisons counts ordered placement-pair evaluations. Deterministic caps: {MaxModels} models, {MaxPlacementsPerModel} placements/model, {MaxRingsPerPlacement} rings/placement (excluded models={modelsCapped}, placements={placementsCapped}, rings={ringsCapped}). Unmatched, absent-ADT and single-placement rings are reported separately and never enter the primary rate.",
            "Compilation and synthetic unit tests prove arithmetic and wiring only; real-file numbers come from the CLI run, not from tests. No runtime, visual, FPS, audio or client behaviour is claimed.",
        ];

        return new Pm4GeneratorStageReport(
            inputDirectory, adtDirectory,
            filesTotal < 0 ? rings.Select(static r => r.FileId).Distinct(StringComparer.Ordinal).Count() : filesTotal,
            filesZeroByte,
            filesWithMsur < 0 ? rings.Select(static r => r.FileId).Distinct(StringComparer.Ordinal).Count() : filesWithMsur,
            tilesWithAdt < 0 ? placements.Select(static p => p.TileId).Distinct(StringComparer.Ordinal).Count() : tilesWithAdt,
            msurPolygons < 0 ? rings.Count : msurPolygons,
            placements.Count, models.Length,
            rings.Count, ringsUnmatched, ringsAbsentAdt, ambiguousMatches,
            comparableRings, pairComparisons, criteria, residuals, notes);
    }

    // ── Transform and ring matching (public for focused tests) ─────────────────────────────

    /// <summary>Maps a placement-space vertex back into the producing model's local coordinates.</summary>
    public static Vector3 ToModelCoordinates(
        Vector3 placementVertex, Vector3 position, Vector3 rotationRadians,
        Pm4GeneratorStageTransform transform)
    {
        Matrix4x4 forward = transform switch
        {
            Pm4GeneratorStageTransform.Generator =>
                Matrix4x4.CreateRotationZ(MathF.PI)
                * Matrix4x4.CreateRotationX(rotationRadians.X)
                * Matrix4x4.CreateRotationY(rotationRadians.Y)
                * Matrix4x4.CreateRotationZ(rotationRadians.Z)
                * Matrix4x4.CreateTranslation(position),
            Pm4GeneratorStageTransform.GeneratorNoHalfTurn =>
                Matrix4x4.CreateRotationX(rotationRadians.X)
                * Matrix4x4.CreateRotationY(rotationRadians.Y)
                * Matrix4x4.CreateRotationZ(rotationRadians.Z)
                * Matrix4x4.CreateTranslation(position),
            _ => Matrix4x4.CreateTranslation(position),
        };

        return Matrix4x4.Invert(forward, out Matrix4x4 inverse)
            ? Vector3.Transform(placementVertex, inverse)
            : placementVertex;
    }

    /// <summary>True when two rings have the same corner count, winding and corners within tolerance.</summary>
    public static bool RingsMatch(
        IReadOnlyList<Vector3> a, IReadOnlyList<Vector3> b, double tolerance, out double maxDelta)
    {
        maxDelta = double.MaxValue;
        if (a.Count != b.Count || a.Count < 3)
            return false;

        double areaA = SignedArea(a), areaB = SignedArea(b);
        if (Math.Abs(areaA) < 1e-9 || Math.Abs(areaB) < 1e-9 || Math.Sign(areaA) != Math.Sign(areaB))
            return false;

        for (int shift = 0; shift < a.Count; shift++)
        {
            double worst = 0.0;
            bool ok = true;
            for (int i = 0; i < a.Count; i++)
            {
                double d = Vector3.Distance(a[i], b[(i + shift) % b.Count]);
                if (d > tolerance)
                {
                    ok = false;
                    break;
                }
                worst = Math.Max(worst, d);
            }
            if (ok)
            {
                maxDelta = worst;
                return true;
            }
        }
        return false;
    }

    /// <summary>Signed area of the XY projection; its sign is the ring winding.</summary>
    public static double SignedArea(IReadOnlyList<Vector3> ring)
    {
        double sum = 0.0;
        for (int i = 0, j = ring.Count - 1; i < ring.Count; j = i++)
            sum += ring[j].X * ring[i].Y - ring[i].X * ring[j].Y;
        return sum * 0.5;
    }

    // ── Comparison arms ────────────────────────────────────────────────────────────────────

    private static (int Denominator, int Matches, int PairComparisons) EvaluateSameModel(
        IReadOnlyDictionary<string, List<Pm4GeneratorStageRing>> comparable,
        double tolerance, bool translationOnly = false)
    {
        int den = 0, matches = 0, pairComparisons = 0;

        foreach ((_, List<Pm4GeneratorStageRing> list) in comparable.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
        {
            int[] placements = list.Select(static r => r.PlacementIndex).Distinct().Order().ToArray();
            for (int a = 0; a < placements.Length; a++)
            {
                for (int b = a + 1; b < placements.Length; b++)
                {
                    Pm4GeneratorStageRing[] left = list.Where(r => r.PlacementIndex == placements[a]).ToArray();
                    Pm4GeneratorStageRing[] right = list.Where(r => r.PlacementIndex == placements[b]).ToArray();
                    pairComparisons++;
                    den += left.Length + right.Length;
                    matches += CountMatched(left, right, tolerance, translationOnly)
                        + CountMatched(right, left, tolerance, translationOnly);
                }
            }
        }
        return (den, matches, pairComparisons);
    }

    private static int CountMatched(
        IReadOnlyList<Pm4GeneratorStageRing> left, IReadOnlyList<Pm4GeneratorStageRing> right,
        double tolerance, bool translationOnly)
    {
        int matched = 0;
        foreach (Pm4GeneratorStageRing ring in left)
        {
            foreach (Pm4GeneratorStageRing other in right)
            {
                IReadOnlyList<Vector3> a = translationOnly ? TranslateOnly(ring) : ring.ModelCorners;
                IReadOnlyList<Vector3> b = translationOnly ? TranslateOnly(other) : other.ModelCorners;
                if (RingsMatch(a, b, tolerance, out _))
                {
                    matched++;
                    break;
                }
            }
        }
        return matched;
    }

    // Translation-only arm re-places the model corners at their shared placement centroid so that
    // only ring SHAPE is compared; rotation is deliberately not undone.
    private static IReadOnlyList<Vector3> TranslateOnly(Pm4GeneratorStageRing ring)
    {
        Vector3 centroid = Vector3.Zero;
        foreach (Vector3 v in ring.ModelCorners)
            centroid += v;
        if (ring.ModelCorners.Count > 0)
            centroid /= ring.ModelCorners.Count;
        return ring.ModelCorners.Select(v => v - centroid).ToArray();
    }

    private static (int Denominator, int Matches) EvaluateCrossModel(
        IReadOnlyDictionary<string, List<Pm4GeneratorStageRing>> comparable, double tolerance)
    {
        // Pair PLACEMENTS from different models so each ring gets the same number of comparison
        // opportunities as in the same-model arm; comparing a ring against a whole other model
        // would inflate the control rate purely through extra chances.
        var groups = new List<(string Model, List<Pm4GeneratorStageRing> Rings)>();
        foreach ((string model, List<Pm4GeneratorStageRing> list) in comparable.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
        {
            foreach (IGrouping<int, Pm4GeneratorStageRing> group in list.GroupBy(static r => r.PlacementIndex).OrderBy(static g => g.Key))
                groups.Add((model, group.ToList()));
        }
        int den = 0, matches = 0;
        for (int i = 0; i < groups.Count; i++)
        {
            int j = (i + 1) % groups.Count;
            if (groups[j].Model == groups[i].Model)
                j = (j + 1) % groups.Count;
            if (groups.Count < 2 || groups[j].Model == groups[i].Model)
                continue;
            den += groups[i].Rings.Count;
            matches += CountMatched(groups[i].Rings, groups[j].Rings, tolerance, translationOnly: false);
        }
        return (den, matches);
    }

    private static (int Denominator, int Matches) EvaluateShuffled(
        IReadOnlyDictionary<string, List<Pm4GeneratorStageRing>> comparable, double tolerance)
    {
        string[] keys = comparable.Keys.OrderBy(static k => k, StringComparer.Ordinal).ToArray();
        if (keys.Length < 2)
            return (0, 0);

        // Shuffle the model labels across INDIVIDUAL placement groups, keeping every ring set
        // fixed. Groups of one real model are consecutive, so a cyclic relabel by a nonzero
        // offset always splits them across different labels — a genuine false-pairing control.
        var groups = new List<List<Pm4GeneratorStageRing>>();
        foreach (string key in keys)
        {
            foreach (IGrouping<int, Pm4GeneratorStageRing> placementGroup in comparable[key].GroupBy(static r => r.PlacementIndex).OrderBy(static g => g.Key))
                groups.Add(placementGroup.ToList());
        }
        var rng = new Random(ShuffleSeed);
        int offset = 1 + rng.Next(keys.Length - 1);

        var shuffled = new Dictionary<string, List<Pm4GeneratorStageRing>>(StringComparer.Ordinal);
        for (int i = 0; i < groups.Count; i++)
        {
            string label = keys[(i + offset) % keys.Length];
            if (!shuffled.TryGetValue(label, out List<Pm4GeneratorStageRing>? list))
                shuffled[label] = list = [];
            list.AddRange(groups[i]);
        }
        (int den, int matches, _) = EvaluateSameModel(shuffled, tolerance);
        return (den, matches);
    }

    private static string Verdict(int matches, int den, IReadOnlyList<Pm4GeneratorStageCriterion> criteria)
    {
        if (den == 0)
            return "inconclusive";
        double rate = matches / (double)den;
        double control = criteria
            .Where(static c => c.Name.StartsWith("control-", StringComparison.Ordinal)
                && !c.Name.StartsWith("control-positive-", StringComparison.Ordinal))
            .Select(static c => c.Rate ?? 0.0)
            .DefaultIfEmpty(0.0)
            .Max();
        if (rate >= 0.5 && rate >= 3.0 * Math.Max(control, 0.001))
            return "supports-shared-stage1";
        if (rate <= control)
            return "refutes-shared-stage1";
        return "partially-answered";
    }

    private static double? Rate(int numerator, int denominator)
        => denominator == 0 ? null : numerator / (double)denominator;

    private static string NormalizeModel(string path)
        => string.IsNullOrWhiteSpace(path) ? string.Empty : path.Replace('\\', '/').ToLowerInvariant();

    // ── PM4 ring extraction ────────────────────────────────────────────────────────────────

    private static bool TryBuildRing(
        Pm4KnownChunkSet chunks, int surfaceIndex, string fileId, int tileX, int tileY,
        PlacementGrid placements, Pm4GeneratorStageTransform transform,
        out Pm4GeneratorStageRing? ring)
    {
        ring = null;
        Pm4MsurEntry surface = chunks.Msur[surfaceIndex];
        long start = surface.MsviFirstIndex, end = start + surface.IndexCount;
        if (end > chunks.Msvi.Count || surface.IndexCount < 3)
            return false;

        var placementCorners = new List<Vector3>(surface.IndexCount);
        for (long k = start; k < end; k++)
        {
            uint vi = chunks.Msvi[(int)k];
            if (vi >= chunks.Msvt.Count)
                return false;
            placementCorners.Add(Pm4CoordinateService.Pm4LocalToAdtPlacement(chunks.Msvt[(int)vi]));
        }

        Vector3 centroid = Vector3.Zero;
        foreach (Vector3 v in placementCorners)
            centroid += v;
        centroid /= placementCorners.Count;

        Pm4GeneratorStagePlacement? best = null;
        double bestArea = double.MaxValue;
        bool ambiguous = false;
        foreach (Pm4GeneratorStagePlacement p in placements.Candidates(tileX, tileY, centroid))
        {
            if (centroid.X < p.BoundsMin.X - BoundsPadding || centroid.X > p.BoundsMax.X + BoundsPadding
                || centroid.Y < p.BoundsMin.Y - BoundsPadding || centroid.Y > p.BoundsMax.Y + BoundsPadding
                || centroid.Z < p.BoundsMin.Z - BoundsPadding || centroid.Z > p.BoundsMax.Z + BoundsPadding)
                continue;
            double area = (p.BoundsMax.X - p.BoundsMin.X) * (p.BoundsMax.Y - p.BoundsMin.Y);
            if (area < bestArea - 1e-6)
            {
                bestArea = area;
                best = p;
                ambiguous = false;
            }
            else if (Math.Abs(area - bestArea) <= 1e-6)
            {
                ambiguous = true;
            }
        }
        if (best is null)
            return false;

        var modelCorners = new List<Vector3>(placementCorners.Count);
        foreach (Vector3 v in placementCorners)
            modelCorners.Add(ToModelCoordinates(v, best.Position, best.RotationRadians, transform));

        ring = new Pm4GeneratorStageRing(
            fileId, tileX, tileY, surfaceIndex, surface.GroupKey, best.Index,
            best.ModelPath, best.UniqueId, centroid, modelCorners, SignedArea(modelCorners), ambiguous);
        return true;
    }

    // ── Placement spatial index ────────────────────────────────────────────────────────────

    /// <summary>
    /// Buckets each MODF row into every grid cell its padded bounds touch, so a polygon centroid
    /// only has to probe one cell per neighbouring tile instead of scanning the whole corpus.
    /// </summary>
    private sealed class PlacementGrid
    {
        private const int Cell = 64;
        private readonly Dictionary<(int TileX, int TileY, int CellX, int CellY), List<Pm4GeneratorStagePlacement>> _cells = [];

        public PlacementGrid(IReadOnlyList<Pm4GeneratorStagePlacement> placements)
        {
            foreach (Pm4GeneratorStagePlacement p in placements)
            {
                int x0 = (int)Math.Floor((p.BoundsMin.X - BoundsPadding) / Cell);
                int x1 = (int)Math.Floor((p.BoundsMax.X + BoundsPadding) / Cell);
                int y0 = (int)Math.Floor((p.BoundsMin.Y - BoundsPadding) / Cell);
                int y1 = (int)Math.Floor((p.BoundsMax.Y + BoundsPadding) / Cell);
                for (int cx = x0; cx <= x1; cx++)
                {
                    for (int cy = y0; cy <= y1; cy++)
                    {
                        var key = (p.TileX, p.TileY, cx, cy);
                        if (!_cells.TryGetValue(key, out List<Pm4GeneratorStagePlacement>? cell))
                            _cells[key] = cell = [];
                        cell.Add(p);
                    }
                }
            }
        }

        public IEnumerable<Pm4GeneratorStagePlacement> Candidates(int tileX, int tileY, Vector3 centroid)
        {
            int cx = (int)Math.Floor(centroid.X / Cell);
            int cy = (int)Math.Floor(centroid.Y / Cell);
            for (int dx = -1; dx <= 1; dx++)
            {
                for (int dy = -1; dy <= 1; dy++)
                {
                    if (_cells.TryGetValue((tileX + dx, tileY + dy, cx, cy), out List<Pm4GeneratorStagePlacement>? cell))
                    {
                        foreach (Pm4GeneratorStagePlacement p in cell)
                            yield return p;
                    }
                }
            }
        }
    }

    // ── Minimal companion-ADT reader (reversed fourCC, no MHDR) ────────────────────────────

    private static string ResolveAdtPath(string adtDirectory, int tileX, int tileY, string pm4FileId)
    {
        string stem = pm4FileId;
        int first = stem.IndexOf('_');
        if (first >= 0)
            stem = stem[..first];
        return Path.Combine(adtDirectory, $"{stem}_{tileX}_{tileY}_obj0.adt");
    }

    private static void AddPlacements(
        List<Pm4GeneratorStagePlacement> placements, ref int nextIndex,
        string tileId, int tileX, int tileY, string adtPath)
    {
        byte[] bytes = File.ReadAllBytes(adtPath);
        Dictionary<string, (int Offset, int Size)> chunks = ScanTopLevelChunks(bytes);
        if (!chunks.TryGetValue("MODF", out (int Offset, int Size) modf))
            return;

        ReadOnlySpan<byte> nameBlock = chunks.TryGetValue("MWMO", out (int O, int S) mwmo)
            ? bytes.AsSpan(mwmo.O, mwmo.S) : ReadOnlySpan<byte>.Empty;
        uint[] offsets = ReadIndexEntries(chunks.TryGetValue("MWID", out (int O2, int S2) mwid)
            ? bytes.AsSpan(mwid.O2, mwid.S2) : ReadOnlySpan<byte>.Empty);

        for (int p = modf.Offset; p + ModfEntrySize <= modf.Offset + modf.Size; p += ModfEntrySize)
        {
            uint nameId = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(p, 4));
            int uniqueId = unchecked((int)BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(p + 4, 4)));
            float rawX = ReadSingle(bytes, p + 8);
            float rawZ = ReadSingle(bytes, p + 12);
            float rawY = ReadSingle(bytes, p + 16);
            float rotX = ReadSingle(bytes, p + 20);
            float rotZ = ReadSingle(bytes, p + 24);
            float rotY = ReadSingle(bytes, p + 28);
            float bbMinX = ReadSingle(bytes, p + 32);
            float bbMinZ = ReadSingle(bytes, p + 36);
            float bbMinY = ReadSingle(bytes, p + 40);
            float bbMaxX = ReadSingle(bytes, p + 44);
            float bbMaxZ = ReadSingle(bytes, p + 48);
            float bbMaxY = ReadSingle(bytes, p + 52);

            placements.Add(new Pm4GeneratorStagePlacement(
                nextIndex++, tileId, tileX, tileY, (p - modf.Offset) / ModfEntrySize,
                ResolveName(nameId, offsets, nameBlock), uniqueId,
                new Vector3(MapOrigin - rawY, MapOrigin - rawX, rawZ),
                new Vector3(rotX, rotY, rotZ),
                new Vector3(MapOrigin - bbMaxY, MapOrigin - bbMaxX, bbMinZ),
                new Vector3(MapOrigin - bbMinY, MapOrigin - bbMinX, bbMaxZ)));
        }
    }

    private static uint[] ReadIndexEntries(ReadOnlySpan<byte> block)
    {
        var result = new uint[block.Length / 4];
        for (int i = 0; i < result.Length; i++)
            result[i] = BinaryPrimitives.ReadUInt32LittleEndian(block.Slice(i * 4, 4));
        return result;
    }

    private static string ResolveName(uint nameId, IReadOnlyList<uint> offsets, ReadOnlySpan<byte> stringBlock)
    {
        // MWID entries are BYTE offsets into the MWMO string block, not string ordinals.
        if (nameId >= offsets.Count || offsets[(int)nameId] >= stringBlock.Length)
            return $"unknown_{nameId}";
        int start = checked((int)offsets[(int)nameId]);
        int end = start;
        while (end < stringBlock.Length && stringBlock[end] != 0)
            end++;
        return Encoding.ASCII.GetString(stringBlock.Slice(start, end - start));
    }

    private static Dictionary<string, (int Offset, int Size)> ScanTopLevelChunks(byte[] bytes)
    {
        Dictionary<string, (int, int)> chunks = ScanChunks(bytes, padOdd: false);
        return chunks.Count >= 2 ? chunks : ScanChunks(bytes, padOdd: true);
    }

    private static Dictionary<string, (int Offset, int Size)> ScanChunks(byte[] bytes, bool padOdd)
    {
        var chunks = new Dictionary<string, (int, int)>(StringComparer.Ordinal);
        int position = 0;
        while (position + 8 <= bytes.Length)
        {
            string tag = Encoding.ASCII.GetString(bytes, position, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(position + 4, 4));
            if (size < 0 || position + 8 + size > bytes.Length)
                break;
            if (!chunks.ContainsKey(tag))
                chunks[tag] = (position + 8, size);
            string reversed = new string(tag.Reverse().ToArray());
            if (!chunks.ContainsKey(reversed))
                chunks[reversed] = (position + 8, size);
            position += 8 + size + (padOdd ? size & 1 : 0);
        }
        return chunks;
    }

    private static float ReadSingle(byte[] bytes, int offset)
        => BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(offset, 4)));
}
