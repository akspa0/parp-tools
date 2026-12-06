using System.Buffers.Binary;
using System.Numerics;
using System.Text;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Research;

/// <summary>One nonzero <c>MSUR._0x1C</c> surface, with its footprint in ADT placement space.</summary>
public sealed record Pm4MsurZSurface(
    string FileId, int TileX, int TileY, int SurfaceIndex,
    byte GroupKey, uint Raw, float Z,
    double MinX, double MaxX, double MinY, double MaxY);

/// <summary>One MDDF/MODF placement row from a companion <c>_obj0.adt</c>.</summary>
public sealed record Pm4MsurZPlacement(
    int Index, string TileId, int TileX, int TileY, int RowIndex,
    string Kind, uint UniqueId, float Z, int Scale, ushort Flags,
    double X, double Y);

/// <summary>One measured claim with an explicit denominator, rate, MAE and verdict.</summary>
public sealed record Pm4MsurZCriterion(
    string Name, string Rival, string Control,
    int Denominator, int Matches, double? Rate, double? Mae,
    string Detail, string Verdict);

/// <summary>A candidate-bearing object whose <c>_0x1C</c> did not match bit-exactly.</summary>
public sealed record Pm4MsurZResidual(
    string FileId, int SurfaceIndex, byte GroupKey, uint Raw, float Z,
    float BestPlacementZ, double AbsDelta, string BestTile, string Kind, bool WithinTolerance);

/// <summary>Complete read-only Q05 discriminating report.</summary>
public sealed record Pm4MsurZReport(
    string InputDirectory, string AdtDirectory,
    int FilesTotal, int FilesZeroByte, int FilesWithMsur, int TilesWithAdt,
    int NonzeroSurfaces, int DistinctNonzeroValues, int PlacementRows,
    int ObjectsWithCandidate, int BitExactMatches, int WithinToleranceMatches,
    IReadOnlyList<Pm4MsurZCriterion> Criteria,
    IReadOnlyList<Pm4MsurZResidual> UnmatchedResiduals,
    IReadOnlyList<string> Notes);

/// <summary>
/// Read-only Spec 279 Q05 probe: does <c>MSUR._0x1C</c> track a WMO MODF placement height
/// bit-exactly, including equal-elevation and scaled counterexamples, and do bit-0x04
/// class-20/21 floors instead carry a WMO liquid height?
/// </summary>
/// <remarks>
/// <para>
/// Authority: Titi's PM4 document, upstream
/// <see href="https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md"/> (L1056, L1086,
/// L1147, L1150), fetched 2026-12-06 (101,885 bytes, byte-identical to the earlier fetch) and
/// diffed in <c>specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md</c>.
/// The stale <c>.secrets/from_Titi/PM4.md</c> snapshot is not used as authority. Those lines are
/// external claims, not local receipts; this probe measures them but decides nothing by itself.
/// </para>
/// <para>
/// Companion ADTs in this corpus are an older format with reversed fourCC tags
/// (<c>REVM</c>/<c>XDMM</c>/<c>FDDM</c>/<c>FDOM</c>) and no MHDR. The minimal top-level chunk
/// scanner below follows <see cref="Pm4MshdRectangleOriginProbe"/>; the full
/// <c>AdtPlacementReader</c> lives in a project the PM4 core cannot reference.
/// </para>
/// <para>
/// Every permutation uses the fixed seed <see cref="ShuffleSeed"/>; ordering is stable and the
/// JSON report carries no timestamps. Compilation and synthetic tests prove arithmetic and
/// wiring only, never runtime, visual or client behaviour.
/// </para>
/// </remarks>
public static class Pm4MsurPlacementZProbe
{
    /// <summary>Fixed seed for the shuffled-placement-row negative control.</summary>
    public const int ShuffleSeed = 20261206;

    /// <summary>Bit-exact is the primary criterion; this is the secondary yard tolerance.</summary>
    public const double ToleranceYards = 0.001;

    /// <summary>Horizontal padding around a surface footprint when admitting a placement candidate.</summary>
    public const float FootprintPadding = 1f;

    /// <summary>Coarse spatial index cell size in ADT placement yards.</summary>
    public const int GridCell = 64;

    private const float MapOrigin = Pm4CoordinateService.MapOrigin;
    private const int ModfEntrySize = 64;
    private const int MddfEntrySize = 36;

    // Upstream L1147/L1150 named liquid heights (yards). The ziggurat value is 167.567 + 4.709.
    private static readonly float[] NamedLiquidHeights = [95.474f, 94.321f, 172.276f];
    private static readonly string[] NamedLiquidLabels = ["canals-95.474", "moonwell-94.321", "ziggurat-172.276"];

    // ── Public entry points ────────────────────────────────────────────────────────────────

    /// <summary>Loads the PM4 corpus and companion ADTs, then runs the probe.</summary>
    public static Pm4MsurZReport AnalyzeDirectory(string inputDirectory, string? adtDirectory = null)
    {
        string resolved = Pm4CoordinateService.ResolveMapDirectory(inputDirectory);
        string resolvedAdt = string.IsNullOrWhiteSpace(adtDirectory)
            ? resolved
            : Pm4CoordinateService.ResolveMapDirectory(adtDirectory!);

        string[] files = Directory.GetFiles(resolved, "*.pm4", SearchOption.TopDirectoryOnly)
            .OrderBy(static p => Path.GetFileName(p), StringComparer.OrdinalIgnoreCase)
            .ToArray();

        var surfaces = new List<Pm4MsurZSurface>();
        var placements = new List<Pm4MsurZPlacement>();
        var adtTiles = new HashSet<string>(StringComparer.Ordinal);
        int zeroByte = 0, withMsur = 0, nextIndex = 0;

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

            AddSurfaces(surfaces, fileId, tileX, tileY, chunks);

            // The tile and its eight neighbours supply placement candidates. Load each ADT once.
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

        return Analyze(surfaces, placements, resolved, resolvedAdt, files.Length, zeroByte, withMsur, adtTiles.Count);
    }

    /// <summary>Runs the probe over pre-extracted surfaces and placements (used by unit tests).</summary>
    public static Pm4MsurZReport Analyze(
        IReadOnlyList<Pm4MsurZSurface> surfaces,
        IReadOnlyList<Pm4MsurZPlacement> placements,
        string inputDirectory = "", string adtDirectory = "",
        int filesTotal = -1, int filesZeroByte = 0, int filesWithMsur = -1, int tilesWithAdt = -1)
    {
        ArgumentNullException.ThrowIfNull(surfaces);
        ArgumentNullException.ThrowIfNull(placements);

        Pm4MsurZObject[] objects = BuildObjects(surfaces);
        var grid = new PlacementGrid(placements);
        var criteria = new List<Pm4MsurZCriterion>();
        var residuals = new List<Pm4MsurZResidual>();

        int nonzeroSurfaces = surfaces.Count(static s => s.Raw != 0);
        int distinct = objects.Length;

        // Primary positive claim: bit-exact / within-0.001 against the tile and its 8 neighbours.
        var primary = Evaluate(objects, grid, static o => true, static (_, _) => true, annotate: true);
        AddMatchCriteria(criteria, "nine-tile", "placement Z (WMO MODF height)", "none (positive claim)", primary);
        int bitExact = primary.BitExact, within = primary.WithinTolerance;

        // Object-count arm: count distinct WMO placement rows that a nonzero surface selects in
        // the 3x3 neighbourhood. This denominator is directly comparable to upstream's 1,061
        // "objects" (the grouped (file, raw) denominator above merges same-Z objects).
        (int objDen, int objExact, int objWithin) = EvaluatePlacementObjects(surfaces, grid);
        criteria.Add(new Pm4MsurZCriterion(
            "placement-objects-bit-exact", "placement Z (WMO MODF height)", "none (positive claim)",
            objDen, objExact, Rate(objExact, objDen), null,
            $"distinct WMO MODF rows with >=1 nonzero surface in their footprint; within-{ToleranceYards}-yd={objWithin}/{objDen}; external claim=1057/1061 (different corpus/denominator)",
            objDen == 0 ? "inconclusive"
                : objExact / (double)objDen >= 0.9 ? "supports-placement-z" : "does-not-support-placement-z"));
        criteria.Add(new Pm4MsurZCriterion(
            "placement-objects-within-0.001", "placement Z (WMO MODF height)", "none (positive claim)",
            objDen, objWithin, Rate(objWithin, objDen), null,
            $"same placement-object denominator; bit-exact={objExact}/{objDen}",
            objDen == 0 ? "inconclusive"
                : objWithin / (double)objDen >= 0.9 ? "supports-placement-z" : "does-not-support-placement-z"));

        // Non-bit-0x04 population, for the liquid-floor contrast.
        var nonLiquid = Evaluate(objects, grid, static o => !o.HasBit04, static (_, _) => true);
        AddMatchCriteria(criteria, "non-bit04", "placement Z (WMO MODF height)", "bit-0x04 contrast", nonLiquid);

        // Named counterexample set: equal-elevation and scaled placements from _obj0.adt rows.
        var equalElevation = Evaluate(objects, grid, static o => true, HasEqualElevationCandidates);
        AddMatchCriteria(criteria, "counterexample-equal-elevation", "placement Z survives equal-Z placements", "none (counterexample set)", equalElevation);

        var scaled = Evaluate(objects, grid, static o => true, HasScaledCandidates);
        AddMatchCriteria(criteria, "counterexample-scaled", "placement Z survives scaled placements", "none (counterexample set)", scaled);

        // Bit-0x04 class-20/21 floors: liquid height rather than placement Z.
        var liquid = Evaluate(objects, grid, static o => o.HasBit04 && o.IsClass20Or21, static (_, _) => true);
        AddMatchCriteria(criteria, "bit04-class20-21", "liquid height, not placement Z", "non-bit04 contrast", liquid);

        int liquidDen = liquid.Denominator;
        int liquidUnmatched = liquidDen - liquid.BitExact;
        criteria.Add(new Pm4MsurZCriterion(
            "bit04-unmatched-by-placement", "liquid height, not placement Z", "non-bit04 contrast",
            liquidDen, liquidUnmatched, Rate(liquidUnmatched, liquidDen), null,
            $"bit04-class20-21 objects with no bit-exact MODF/MDDF match in the 3x3 tile neighbourhood; non-bit04 bit-exact rate={Rate(nonLiquid.BitExact, nonLiquid.Denominator):F4}",
            liquidDen == 0 ? "inconclusive"
                : liquidUnmatched / (double)liquidDen > (nonLiquid.Denominator == 0 ? 0 : nonLiquid.BitExact / (double)nonLiquid.Denominator)
                    ? "supports-liquid" : "inconclusive"));

        AddNamedLiquidCriteria(criteria, objects);

        // Negative controls: shuffled placement rows (fixed seed) and wrong-tile placements.
        Pm4MsurZPlacement[] shuffled = ShufflePlacementZ(placements);
        var shuffledGrid = new PlacementGrid(shuffled);
        var shuffledResult = Evaluate(objects, shuffledGrid, static o => true, static (_, _) => true);
        criteria.Add(new Pm4MsurZCriterion(
            "control-shuffled-placement-z", "placement Z", "shuffled placement rows (seed 20261206)",
            shuffledResult.Denominator, shuffledResult.BitExact, Rate(shuffledResult.BitExact, shuffledResult.Denominator), shuffledResult.Mae,
            $"true bit-exact={Rate(primary.BitExact, primary.Denominator):F4} ({primary.BitExact}/{primary.Denominator}); shuffled={Rate(shuffledResult.BitExact, shuffledResult.Denominator):F4} ({shuffledResult.BitExact}/{shuffledResult.Denominator})",
            shuffledResult.BitExact < primary.BitExact ? "control-separates" : "control-failed"));

        var wrongTile = EvaluateWrongTile(objects, grid);
        criteria.Add(new Pm4MsurZCriterion(
            "control-wrong-tile", "placement Z", "wrong-tile placements",
            wrongTile.Denominator, wrongTile.BitExact, Rate(wrongTile.BitExact, wrongTile.Denominator), wrongTile.Mae,
            $"true bit-exact={Rate(primary.BitExact, primary.Denominator):F4}; wrong-tile={Rate(wrongTile.BitExact, wrongTile.Denominator):F4} ({wrongTile.BitExact}/{wrongTile.Denominator})",
            wrongTile.BitExact < primary.BitExact ? "control-separates" : "control-failed"));

        var wrongTileLiquid = EvaluateWrongTile(objects, grid, static o => o.HasBit04 && o.IsClass20Or21);
        criteria.Add(new Pm4MsurZCriterion(
            "control-wrong-tile-bit04", "liquid height, not placement Z", "wrong-tile placements",
            wrongTileLiquid.Denominator, wrongTileLiquid.BitExact, Rate(wrongTileLiquid.BitExact, wrongTileLiquid.Denominator), wrongTileLiquid.Mae,
            $"bit04 true bit-exact={Rate(liquid.BitExact, liquid.Denominator):F4}; wrong-tile={Rate(wrongTileLiquid.BitExact, wrongTileLiquid.Denominator):F4}",
            wrongTileLiquid.BitExact <= liquid.BitExact ? "control-separates" : "control-failed"));

        // Stable, bounded residual sample: candidate-bearing objects that failed bit-exact matching.
        residuals.AddRange(objects
            .Where(o => o.HasCandidate && !o.BitExact)
            .OrderBy(static o => o.FileId, StringComparer.Ordinal)
            .ThenBy(static o => o.SurfaceIndex)
            .Take(25)
            .Select(o => new Pm4MsurZResidual(
                o.FileId, o.SurfaceIndex, o.GroupKey, o.Raw, o.Z,
                o.BestZ, o.BestAbsDelta, o.BestTile, o.BestKind, o.WithinTolerance)));

        string[] notes =
        [
            "Authority: Titi PM4.md L1056/L1086/L1147/L1150 (https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md); delta receipt specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md. External claim, not a local receipt.",
            $"Shuffle seed = {ShuffleSeed}; bit-exact = IEEE-754 bit pattern equality; secondary tolerance = +/-{ToleranceYards} yd; footprint padding = +/-{FootprintPadding} yd; spatial grid cell = {GridCell} yd.",
            "Candidate placements come from the object's own tile and its eight neighbours; each ADT is read once with a minimal reversed-fourCC/no-MHDR chunk scanner (development ADTs are an older format).",
            "Objects are distinct nonzero (file, raw _0x1C) groups; their footprint is the union of all surfaces carrying that raw value. Denominators count objects with at least one footprint candidate unless stated otherwise.",
            "Equal-elevation candidates are two or more placements with bit-exact equal Z; scaled candidates are MODF/MDDF rows whose scale word differs from 1024 (1.0).",
            "Bit-0x04 floors are surfaces whose MSUR class byte has bit 0x04 set; class 20/21 are 0x14/0x15. Named liquid heights are the upstream L1147/L1150 values (canals 95.474, moonwell 94.321, ziggurat 167.567+4.709=172.276).",
            "Wrong-tile control centres the same 3x3 neighbourhood on a deterministically different tile; shuffled control permutes placement Z values with the fixed seed while keeping footprints fixed.",
            "MAE is over best-candidate absolute Z deltas only; unmatched objects have no delta and are counted separately. Pearson/correlation is not used: the claim is bit-exact identity.",
            "Compilation and synthetic unit tests prove arithmetic and wiring only; the real-file numbers come from the CLI run, not from tests. No runtime, visual, FPS, audio or client behaviour is claimed.",
        ];

        return new Pm4MsurZReport(
            inputDirectory, adtDirectory,
            filesTotal < 0 ? surfaces.Select(static s => s.FileId).Distinct(StringComparer.Ordinal).Count() : filesTotal,
            filesZeroByte,
            filesWithMsur < 0 ? surfaces.Select(static s => s.FileId).Distinct(StringComparer.Ordinal).Count() : filesWithMsur,
            tilesWithAdt < 0 ? placements.Select(static p => p.TileId).Distinct(StringComparer.Ordinal).Count() : tilesWithAdt,
            nonzeroSurfaces, distinct, placements.Count,
            primary.Denominator, bitExact, within,
            criteria, residuals, notes);
    }

    // ── Object construction ────────────────────────────────────────────────────────────────

    private sealed class Pm4MsurZObject
    {
        public required string FileId { get; init; }
        public required int TileX { get; init; }
        public required int TileY { get; init; }
        public required uint Raw { get; init; }
        public required float Z { get; init; }
        public required byte GroupKey { get; init; }
        public required bool HasBit04 { get; set; }
        public required bool IsClass20Or21 { get; set; }
        public required int SurfaceIndex { get; init; }
        public required double MinX { get; set; }
        public required double MaxX { get; set; }
        public required double MinY { get; set; }
        public required double MaxY { get; set; }
        public bool HasCandidate { get; set; }
        public bool BitExact { get; set; }
        public bool WithinTolerance { get; set; }
        public float BestZ { get; set; }
        public double BestAbsDelta { get; set; }
        public string BestTile { get; set; } = string.Empty;
        public string BestKind { get; set; } = string.Empty;
    }

    private static Pm4MsurZObject[] BuildObjects(IReadOnlyList<Pm4MsurZSurface> surfaces)
    {
        var byKey = new Dictionary<(string, uint), Pm4MsurZObject>();
        foreach (Pm4MsurZSurface s in surfaces)
        {
            if (s.Raw == 0)
                continue;

            var key = (s.FileId, s.Raw);
            if (!byKey.TryGetValue(key, out Pm4MsurZObject? o))
            {
                o = new Pm4MsurZObject
                {
                    FileId = s.FileId, TileX = s.TileX, TileY = s.TileY,
                    Raw = s.Raw, Z = s.Z, GroupKey = s.GroupKey,
                    HasBit04 = (s.GroupKey & 0x04) != 0,
                    IsClass20Or21 = s.GroupKey is 20 or 21,
                    SurfaceIndex = s.SurfaceIndex,
                    MinX = s.MinX, MaxX = s.MaxX, MinY = s.MinY, MaxY = s.MaxY,
                };
                byKey.Add(key, o);
                continue;
            }

            o.MinX = Math.Min(o.MinX, s.MinX);
            o.MaxX = Math.Max(o.MaxX, s.MaxX);
            o.MinY = Math.Min(o.MinY, s.MinY);
            o.MaxY = Math.Max(o.MaxY, s.MaxY);
            o.HasBit04 |= (s.GroupKey & 0x04) != 0;
            o.IsClass20Or21 |= s.GroupKey is 20 or 21;
        }

        return byKey.Values
            .OrderBy(static o => o.FileId, StringComparer.Ordinal)
            .ThenBy(static o => o.Raw)
            .ToArray();
    }

    // ── Spatial index and matching ─────────────────────────────────────────────────────────

    private sealed class PlacementGrid
    {
        private readonly Dictionary<(int TileX, int TileY, int CellX, int CellY), List<Pm4MsurZPlacement>> _cells = [];
        private readonly Dictionary<(int TileX, int TileY), List<Pm4MsurZPlacement>> _byTile = [];

        public PlacementGrid(IReadOnlyList<Pm4MsurZPlacement> placements)
        {
            foreach (Pm4MsurZPlacement p in placements)
            {
                if (!_byTile.TryGetValue((p.TileX, p.TileY), out List<Pm4MsurZPlacement>? tile))
                    _byTile[(p.TileX, p.TileY)] = tile = [];
                tile.Add(p);

                int cx = (int)Math.Floor(p.X / GridCell);
                int cy = (int)Math.Floor(p.Y / GridCell);
                var key = (p.TileX, p.TileY, cx, cy);
                if (!_cells.TryGetValue(key, out List<Pm4MsurZPlacement>? cell))
                    _cells[key] = cell = [];
                cell.Add(p);
            }
        }

        public IEnumerable<Pm4MsurZPlacement> Neighbourhood(
            int tileX, int tileY, double minX, double maxX, double minY, double maxY)
        {
            var seen = new HashSet<int>();
            int x0 = (int)Math.Floor((minX - FootprintPadding) / GridCell);
            int x1 = (int)Math.Floor((maxX + FootprintPadding) / GridCell);
            int y0 = (int)Math.Floor((minY - FootprintPadding) / GridCell);
            int y1 = (int)Math.Floor((maxY + FootprintPadding) / GridCell);

            for (int dx = -1; dx <= 1; dx++)
            {
                for (int dy = -1; dy <= 1; dy++)
                {
                    for (int cx = x0; cx <= x1; cx++)
                    {
                        for (int cy = y0; cy <= y1; cy++)
                        {
                            if (!_cells.TryGetValue((tileX + dx, tileY + dy, cx, cy), out List<Pm4MsurZPlacement>? cell))
                                continue;
                            foreach (Pm4MsurZPlacement p in cell)
                            {
                                if (seen.Add(p.Index))
                                    yield return p;
                            }
                        }
                    }
                }
            }
        }

        public IEnumerable<Pm4MsurZPlacement> Tile(int tileX, int tileY)
            => _byTile.TryGetValue((tileX, tileY), out List<Pm4MsurZPlacement>? tile) ? tile : [];

        public string[] TileIds()
            => _byTile.Keys.Select(static k => $"{k.TileX}_{k.TileY}")
                .OrderBy(static s => s, StringComparer.Ordinal).ToArray();
    }

    private readonly record struct Evaluation(
        int Denominator, int BitExact, int WithinTolerance, double Mae, int Candidates);

    private static Evaluation Evaluate(
        IReadOnlyList<Pm4MsurZObject> objects,
        PlacementGrid grid,
        Func<Pm4MsurZObject, bool> objectFilter,
        Func<Pm4MsurZObject, IReadOnlyList<Pm4MsurZPlacement>, bool> candidateFilter,
        bool annotate = false)
    {
        int den = 0, exact = 0, within = 0, candidates = 0;
        double sum = 0;

        foreach (Pm4MsurZObject o in objects)
        {
            if (!objectFilter(o))
                continue;

            IReadOnlyList<Pm4MsurZPlacement> pool = grid.Neighbourhood(o.TileX, o.TileY, o.MinX, o.MaxX, o.MinY, o.MaxY).ToArray();
            if (!candidateFilter(o, pool))
                continue;

            Pm4MsurZPlacement? best = null;
            double bestAbs = double.MaxValue;
            foreach (Pm4MsurZPlacement p in pool)
            {
                if (p.X < o.MinX - FootprintPadding || p.X > o.MaxX + FootprintPadding
                    || p.Y < o.MinY - FootprintPadding || p.Y > o.MaxY + FootprintPadding)
                    continue;

                double d = Math.Abs(o.Z - p.Z);
                if (d >= bestAbs)
                    continue;
                bestAbs = d;
                best = p;
            }

            if (best is null)
                continue;

            den++;
            candidates += pool.Count;
            sum += bestAbs;
            bool bitExact = BitConverter.SingleToUInt32Bits(o.Z) == BitConverter.SingleToUInt32Bits(best.Z);
            bool withinTol = bestAbs <= ToleranceYards;
            if (bitExact) exact++;
            if (withinTol) within++;

            // Annotate the primary pass for the bounded residual sample.
            if (annotate)
            {
                o.HasCandidate = true;
                o.BitExact = bitExact;
                o.WithinTolerance = withinTol;
                o.BestZ = best.Z;
                o.BestAbsDelta = bestAbs;
                o.BestTile = best.TileId;
                o.BestKind = best.Kind;
            }
        }

        return new Evaluation(den, exact, within, den == 0 ? 0 : sum / den, candidates);
    }

    private static Evaluation EvaluateWrongTile(
        IReadOnlyList<Pm4MsurZObject> objects, PlacementGrid grid,
        Func<Pm4MsurZObject, bool>? objectFilter = null)
    {
        string[] tiles = grid.TileIds();
        int den = 0, exact = 0, within = 0;
        double sum = 0;

        foreach (Pm4MsurZObject o in objects)
        {
            if (objectFilter is not null && !objectFilter(o))
                continue;
            if (tiles.Length < 2)
                continue;

            int at = Array.IndexOf(tiles, $"{o.TileX}_{o.TileY}");
            string wrongId = tiles[(at + 1 + tiles.Length) % tiles.Length];
            if (wrongId == $"{o.TileX}_{o.TileY}")
                wrongId = tiles[(at + 2 + tiles.Length) % tiles.Length];
            string[] parts = wrongId.Split('_');
            if (parts.Length != 2 || !int.TryParse(parts[0], out int wx) || !int.TryParse(parts[1], out int wy))
                continue;

            Pm4MsurZPlacement? best = null;
            double bestAbs = double.MaxValue;
            foreach (Pm4MsurZPlacement p in grid.Tile(wx, wy))
            {
                if (p.X < o.MinX - FootprintPadding || p.X > o.MaxX + FootprintPadding
                    || p.Y < o.MinY - FootprintPadding || p.Y > o.MaxY + FootprintPadding)
                    continue;
                double d = Math.Abs(o.Z - p.Z);
                if (d >= bestAbs)
                    continue;
                bestAbs = d;
                best = p;
            }
            if (best is null)
                continue;

            den++;
            sum += bestAbs;
            if (BitConverter.SingleToUInt32Bits(o.Z) == BitConverter.SingleToUInt32Bits(best.Z)) exact++;
            if (bestAbs <= ToleranceYards) within++;
        }

        return new Evaluation(den, exact, within, den == 0 ? 0 : sum / den, 0);
    }

    private static (int Denominator, int BitExact, int WithinTolerance) EvaluatePlacementObjects(
        IReadOnlyList<Pm4MsurZSurface> surfaces, PlacementGrid grid)
    {
        var candidates = new HashSet<int>();
        var exact = new HashSet<int>();
        var within = new HashSet<int>();

        foreach (Pm4MsurZSurface s in surfaces)
        {
            if (s.Raw == 0)
                continue;
            foreach (Pm4MsurZPlacement p in grid.Neighbourhood(s.TileX, s.TileY, s.MinX, s.MaxX, s.MinY, s.MaxY))
            {
                if (p.Kind != "WMO")
                    continue;
                if (p.X < s.MinX - FootprintPadding || p.X > s.MaxX + FootprintPadding
                    || p.Y < s.MinY - FootprintPadding || p.Y > s.MaxY + FootprintPadding)
                    continue;

                candidates.Add(p.Index);
                if (BitConverter.SingleToUInt32Bits(s.Z) == BitConverter.SingleToUInt32Bits(p.Z))
                    exact.Add(p.Index);
                if (Math.Abs(s.Z - p.Z) <= ToleranceYards)
                    within.Add(p.Index);
            }
        }

        return (candidates.Count, exact.Count, within.Count);
    }

    private static bool HasEqualElevationCandidates(Pm4MsurZObject o, IReadOnlyList<Pm4MsurZPlacement> pool)
    {
        var byZ = new Dictionary<uint, int>();
        foreach (Pm4MsurZPlacement p in pool)
        {
            uint bits = BitConverter.SingleToUInt32Bits(p.Z);
            byZ[bits] = byZ.GetValueOrDefault(bits) + 1;
        }
        return byZ.Values.Any(static c => c >= 2);
    }

    private static bool HasScaledCandidates(Pm4MsurZObject o, IReadOnlyList<Pm4MsurZPlacement> pool)
        => pool.Any(static p => p.Scale != 1024);

    private static void AddMatchCriteria(
        List<Pm4MsurZCriterion> criteria, string prefix, string rival, string control, Evaluation e)
    {
        criteria.Add(new Pm4MsurZCriterion(
            $"{prefix}-bit-exact", rival, control,
            e.Denominator, e.BitExact, Rate(e.BitExact, e.Denominator), e.Mae,
            $"candidate pool rows summed={e.Candidates}; within-{ToleranceYards}-yd={e.WithinTolerance}/{e.Denominator}",
            e.Denominator == 0 ? "inconclusive"
                : e.BitExact / (double)e.Denominator >= 0.9 ? "supports-placement-z" : "does-not-support-placement-z"));

        criteria.Add(new Pm4MsurZCriterion(
            $"{prefix}-within-0.001", rival, control,
            e.Denominator, e.WithinTolerance, Rate(e.WithinTolerance, e.Denominator), e.Mae,
            $"bit-exact={e.BitExact}/{e.Denominator}; tolerance=+/-{ToleranceYards} yd",
            e.Denominator == 0 ? "inconclusive"
                : e.WithinTolerance / (double)e.Denominator >= 0.9 ? "supports-placement-z" : "does-not-support-placement-z"));
    }

    private static void AddNamedLiquidCriteria(List<Pm4MsurZCriterion> criteria, IReadOnlyList<Pm4MsurZObject> objects)
    {
        Pm4MsurZObject[] liquid = objects.Where(static o => o.HasBit04 && o.IsClass20Or21).ToArray();
        for (int i = 0; i < NamedLiquidHeights.Length; i++)
        {
            // Upstream heights are decimal literals rounded to 3 places, so bit-exact float
            // equality is the wrong test; use the same +/-0.001 yd tolerance as the main claim.
            int matches = liquid.Count(o => Math.Abs(o.Z - NamedLiquidHeights[i]) <= ToleranceYards);
            int bitExact = liquid.Count(o => o.Raw == BitConverter.SingleToUInt32Bits(NamedLiquidHeights[i]));
            criteria.Add(new Pm4MsurZCriterion(
                $"bit04-named-liquid-{NamedLiquidLabels[i]}", "liquid height, not placement Z", "named upstream height",
                liquid.Length, matches, Rate(matches, liquid.Length), null,
                $"bit04 class-20/21 objects whose _0x1C is within +/-{ToleranceYards} yd of {NamedLiquidHeights[i]:F3} yd ({NamedLiquidLabels[i]}); bit-exact-to-decimal-literal={bitExact}",
                matches > 0 ? "supports-liquid" : "no-named-height-match"));
        }

        double[] zs = liquid.Select(static o => (double)o.Z).Order().ToArray();
        criteria.Add(new Pm4MsurZCriterion(
            "bit04-height-domain", "liquid height, not placement Z", "none (descriptive)",
            zs.Length, zs.Length, 1.0, null,
            zs.Length == 0 ? "no bit04 class-20/21 objects"
                : $"distinct={zs.Distinct().Count()}; min={zs[0]:F3}; median={zs[zs.Length / 2]:F3}; max={zs[^1]:F3}",
            "descriptive"));
    }

    private static Pm4MsurZPlacement[] ShufflePlacementZ(IReadOnlyList<Pm4MsurZPlacement> placements)
    {
        uint[] zBits = placements.Select(static p => BitConverter.SingleToUInt32Bits(p.Z)).ToArray();
        var rng = new Random(ShuffleSeed);
        for (int i = zBits.Length - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (zBits[i], zBits[j]) = (zBits[j], zBits[i]);
        }
        return placements.Select((p, i) => p with { Z = BitConverter.UInt32BitsToSingle(zBits[i]) }).ToArray();
    }

    private static double? Rate(int numerator, int denominator)
        => denominator == 0 ? null : numerator / (double)denominator;

    // ── PM4 surface extraction ──────────────────────────────────────────────────────────────

    private static void AddSurfaces(
        List<Pm4MsurZSurface> surfaces, string fileId, int tileX, int tileY, Pm4KnownChunkSet chunks)
    {
        IReadOnlyList<Vector3> msvt = chunks.Msvt;
        IReadOnlyList<uint> msvi = chunks.Msvi;

        for (int i = 0; i < chunks.Msur.Count; i++)
        {
            Pm4MsurEntry s = chunks.Msur[i];
            if (s._0x1C == 0)
                continue;

            double minX = double.MaxValue, maxX = double.MinValue;
            double minY = double.MaxValue, maxY = double.MinValue;
            long start = s.MsviFirstIndex, end = start + s.IndexCount;
            if (end > msvi.Count)
                continue;

            for (long k = start; k < end; k++)
            {
                uint vi = msvi[(int)k];
                if (vi >= msvt.Count)
                    continue;
                Vector3 p = Pm4CoordinateService.Pm4LocalToAdtPlacement(msvt[(int)vi]);
                minX = Math.Min(minX, p.X); maxX = Math.Max(maxX, p.X);
                minY = Math.Min(minY, p.Y); maxY = Math.Max(maxY, p.Y);
            }
            if (minX == double.MaxValue)
                continue;

            surfaces.Add(new Pm4MsurZSurface(
                fileId, tileX, tileY, i, s.GroupKey, s._0x1C,
                BitConverter.UInt32BitsToSingle(s._0x1C), minX, maxX, minY, maxY));
        }
    }

    // ── Minimal companion-ADT reader (reversed fourCC, no MHDR) ────────────────────────────

    private static string ResolveAdtPath(string adtDirectory, int tileX, int tileY, string pm4FileId)
    {
        // PM4 names are zero padded (development_01_00.pm4); ADT names are not
        // (development_1_0_obj0.adt). Strip at the FIRST underscore to keep the map stem.
        string stem = pm4FileId;
        int first = stem.IndexOf('_');
        if (first >= 0)
            stem = stem[..first];
        string candidate = Path.Combine(adtDirectory, $"{stem}_{tileX}_{tileY}_obj0.adt");
        if (File.Exists(candidate))
            return candidate;
        return string.Empty;
    }

    private static void AddPlacements(
        List<Pm4MsurZPlacement> placements, ref int nextIndex,
        string tileId, int tileX, int tileY, string adtPath)
    {
        byte[] bytes = File.ReadAllBytes(adtPath);
        Dictionary<string, (int Offset, int Size)> chunks = ScanTopLevelChunks(bytes);

        AddRows(bytes, placements, ref nextIndex, tileId, tileX, tileY, chunks, "MODF", ModfEntrySize, "WMO");
        AddRows(bytes, placements, ref nextIndex, tileId, tileX, tileY, chunks, "MDDF", MddfEntrySize, "M2");
    }

    private static void AddRows(
        byte[] bytes,
        List<Pm4MsurZPlacement> placements, ref int nextIndex,
        string tileId, int tileX, int tileY,
        IReadOnlyDictionary<string, (int Offset, int Size)> chunks,
        string tag, int entrySize, string kind)
    {
        if (!chunks.TryGetValue(tag, out (int Offset, int Size) chunk))
            return;

        for (int p = chunk.Offset; p + entrySize <= chunk.Offset + chunk.Size; p += entrySize)
        {
            uint uniqueId = BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(p + 4, 4));
            float rawX = ReadSingle(bytes, p + 8);
            float z = ReadSingle(bytes, p + 12);
            float rawY = ReadSingle(bytes, p + 16);
            ushort flags = BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(p + 56, 2));
            int scale = kind == "WMO"
                ? BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(p + 62, 2))
                : BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(p + 32, 2));

            placements.Add(new Pm4MsurZPlacement(
                nextIndex++, tileId, tileX, tileY, (p - chunk.Offset) / entrySize,
                kind, uniqueId, z, scale, flags, MapOrigin - rawY, MapOrigin - rawX));
        }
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
