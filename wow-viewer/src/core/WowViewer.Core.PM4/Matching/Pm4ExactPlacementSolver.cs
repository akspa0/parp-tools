using System.Numerics;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Matching;

/// <summary>Tuning options for exact 7-DOF Kabsch/Umeyama + trimmed ICP PM4 placement refinement.</summary>
public sealed record Pm4ExactPlacementOptions(
    int MaxIterations = 15,
    float ConvergenceTolerance = 1e-5f,
    float InitialInlierRadiusYards = 12.0f,
    float FinalInlierRadiusYards = 1.5f,
    float TrimFraction = 0.75f,
    float MinScale = 0.05f,
    float MaxScale = 20.0f,
    float MaxShiftYards = 12.0f,
    bool AllowWmoScaleFit = false,
    float ExactVertexToleranceYards = 0.002f,
    float BitExactToleranceYards = 1e-5f,
    float WmoZLockRmsSlackYards = 0.05f);

/// <summary>Single paired-correspondence Umeyama similarity fit result in ADT placement space.</summary>
public sealed record Pm4UmeyamaFit(
    Vector3 AdtPosition,
    Vector3 RotationDegrees,
    float Scale,
    float RmsErrorYards,
    bool DegenerateFallback);

/// <summary>Refined 7-DOF pose verified against Titi's forward <see cref="Pm4TitiPlacementMath"/> placement rule.</summary>
public sealed record Pm4ExactPlacementResult(
    Vector3 AdtPosition,
    Vector3 RotationDegrees,
    float Scale,
    int Scale1024,
    float RmsErrorYards,
    float MaxInlierErrorYards,
    int InlierCount,
    int ExactVertexMatchCount,
    int BitExactVertexCount,
    int Iterations,
    bool Converged,
    bool ImprovedOverInitial);

/// <summary>
/// Inverse 7-DOF placement solver (Kabsch/Umeyama + trimmed ICP) operating in Titi's stored
/// <c>MSVT</c> frame (<c>v_stored = s * R * v_local + t_stored</c>, <c>R = Rz(rot.Y) * Ry(rot.X) * Rx(rot.Z)</c>).
/// Strictly enforces proper rotations (<c>det(R) = +1</c>, never mirrors), handles coplanar rank-2
/// floors, supports WMO <c>MSUR+0x1C</c> Z locking, and snaps M2 scales to integer <c>1/1024</c>
/// steps verified with <see cref="Pm4TitiPlacementMath"/>.
/// </summary>
public static class Pm4ExactPlacementSolver
{
    private const double DegToRad = Math.PI / 180.0;
    private const double RadToDeg = 180.0 / Math.PI;
    private const double RankEpsilon = 1e-10;
    private const double GimbalEpsilon = 1e-6;
    private const double JacobiTolerance = 1e-15;
    private const int JacobiMaxSweeps = 30;
    private const float ZeroEpsilon = 1e-4f;

    /// <summary>Converts an ADT placement (world) point into Titi's stored <c>MSVT</c> frame.</summary>
    public static Vector3 WorldToStored(Vector3 world)
        => new(Pm4CoordinateService.MapOrigin - world.X, Pm4CoordinateService.MapOrigin - world.Y, world.Z);

    /// <summary>Converts a stored <c>MSVT</c> point into ADT placement (world) space.</summary>
    public static Vector3 StoredToWorld(Vector3 stored)
        => Pm4CoordinateService.Pm4LocalToAdtPlacement(stored);

    /// <summary>
    /// Inverts placed world-space vertices back into object-local coordinates using
    /// <c>v_local = (1 / scale) * R^T * (WorldToStored(w) - t_stored)</c> in double precision.
    /// </summary>
    public static Vector3[] InvertPlacementToLocal(
        IReadOnlyList<Vector3> worldPoints,
        Vector3 adtPosition,
        Vector3 rotationDegrees,
        float scale)
    {
        ArgumentNullException.ThrowIfNull(worldPoints);
        if (worldPoints.Count == 0)
            return [];

        float safeScale = scale > 0f && float.IsFinite(scale) ? scale : 1f;
        double invScale = 1.0 / safeScale;
        float[] m = Pm4TitiPlacementMath.BuildPlacementMatrix([rotationDegrees.X, rotationDegrees.Y, rotationDegrees.Z], 1f);
        Vector3 tStored = WorldToStored(adtPosition);

        Vector3[] local = new Vector3[worldPoints.Count];
        for (int i = 0; i < worldPoints.Count; i++)
        {
            Vector3 s = WorldToStored(worldPoints[i]);
            double dx = s.X - tStored.X;
            double dy = s.Y - tStored.Y;
            double dz = s.Z - tStored.Z;

            // R^T * d (rows of R are columns of R^T).
            double lx = ((m[0] * dx) + (m[3] * dy) + (m[6] * dz)) * invScale;
            double ly = ((m[1] * dx) + (m[4] * dy) + (m[7] * dz)) * invScale;
            double lz = ((m[2] * dx) + (m[5] * dy) + (m[8] * dz)) * invScale;
            local[i] = new Vector3((float)lx, (float)ly, (float)lz);
        }

        return local;
    }

    /// <summary>
    /// Extracts ADT Euler angles <c>(rotX, rotY, rotZ)</c> in degrees corresponding to
    /// <c>R = Rz(rotY) * Ry(rotX) * Rx(rotZ)</c> used by <see cref="Pm4TitiPlacementMath.BuildPlacementMatrix"/>.
    /// </summary>
    public static Vector3 ExtractEulerDegrees(double[,] r)
    {
        ArgumentNullException.ThrowIfNull(r);
        if (r.GetLength(0) < 3 || r.GetLength(1) < 3)
            throw new ArgumentException("Expected a 3x3 rotation matrix.", nameof(r));

        double sinY = Math.Clamp(-r[2, 0], -1.0, 1.0);
        double ay = Math.Asin(sinY);
        double ax;
        double az;

        if (Math.Abs(Math.Cos(ay)) > GimbalEpsilon)
        {
            az = Math.Atan2(r[1, 0], r[0, 0]);
            ax = Math.Atan2(r[2, 1], r[2, 2]);
        }
        else
        {
            // Gimbal lock: cos(ay) ~ 0, choose ax = 0 so r01 = -sz, r11 = cz.
            ax = 0.0;
            az = Math.Atan2(-r[0, 1], r[1, 1]);
        }

        float rotX = (float)(ay * RadToDeg);
        float rotY = NormalizeYawDegrees((float)(az * RadToDeg));
        float rotZ = (float)(ax * RadToDeg);
        return new Vector3(rotX, rotY, rotZ);
    }

    /// <summary>
    /// Solves the paired-correspondence 7-DOF similarity transform (Umeyama 1991) mapping
    /// <paramref name="localPoints"/> into <paramref name="targetStoredPoints"/> with strictly
    /// proper rotation (<c>det(R) = +1</c>).
    /// </summary>
    public static Pm4UmeyamaFit Solve7DofUmeyama(
        IReadOnlyList<Vector3> localPoints,
        IReadOnlyList<Vector3> targetStoredPoints,
        bool allowScale = true,
        float fixedScale = 1f,
        float minScale = 0.05f,
        float maxScale = 20f,
        Vector3? fallbackRotationDegrees = null)
    {
        ArgumentNullException.ThrowIfNull(localPoints);
        ArgumentNullException.ThrowIfNull(targetStoredPoints);
        if (localPoints.Count != targetStoredPoints.Count)
            throw new ArgumentException("Point lists must have equal length.", nameof(targetStoredPoints));

        int n = localPoints.Count;
        Vector3 fallbackRot = fallbackRotationDegrees ?? Vector3.Zero;
        float safeFixedScale = fixedScale > 0f && float.IsFinite(fixedScale) ? fixedScale : 1f;
        if (n == 0)
            return new Pm4UmeyamaFit(Vector3.Zero, fallbackRot, safeFixedScale, float.PositiveInfinity, DegenerateFallback: true);

        double mx = 0d, my = 0d, mz = 0d;
        double qx = 0d, qy = 0d, qz = 0d;
        for (int i = 0; i < n; i++)
        {
            Vector3 p = localPoints[i];
            Vector3 q = targetStoredPoints[i];
            mx += p.X; my += p.Y; mz += p.Z;
            qx += q.X; qy += q.Y; qz += q.Z;
        }

        double invN = 1.0 / n;
        mx *= invN; my *= invN; mz *= invN;
        qx *= invN; qy *= invN; qz *= invN;

        double varP = 0d;
        double[,] h = new double[3, 3];
        for (int i = 0; i < n; i++)
        {
            double px = localPoints[i].X - mx;
            double py = localPoints[i].Y - my;
            double pz = localPoints[i].Z - mz;
            double dx = targetStoredPoints[i].X - qx;
            double dy = targetStoredPoints[i].Y - qy;
            double dz = targetStoredPoints[i].Z - qz;

            varP += (px * px) + (py * py) + (pz * pz);
            h[0, 0] += dx * px; h[0, 1] += dx * py; h[0, 2] += dx * pz;
            h[1, 0] += dy * px; h[1, 1] += dy * py; h[1, 2] += dy * pz;
            h[2, 0] += dz * px; h[2, 1] += dz * py; h[2, 2] += dz * pz;
        }

        varP *= invN;
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                h[r, c] *= invN;

        // Compute symmetric 3x3 M = H^T * H and its eigendecomposition M = V * diag(lambda) * V^T.
        double[,] m = new double[3, 3];
        for (int r = 0; r < 3; r++)
        {
            for (int c = 0; c < 3; c++)
                m[r, c] = (h[0, r] * h[0, c]) + (h[1, r] * h[1, c]) + (h[2, r] * h[2, c]);
        }

        JacobiEigen3x3(m, out double[] lambda, out double[,] vCols);
        SortEigenDescending(lambda, vCols);

        // Enforce right-handed V (det(V) = +1).
        if (Determinant3x3(vCols) < 0.0)
        {
            vCols[0, 2] = -vCols[0, 2];
            vCols[1, 2] = -vCols[1, 2];
            vCols[2, 2] = -vCols[2, 2];
        }

        double s0 = lambda[0] > 0.0 ? Math.Sqrt(lambda[0]) : 0.0;
        double s1 = lambda[1] > 0.0 ? Math.Sqrt(lambda[1]) : 0.0;
        double s2 = lambda[2] > 0.0 ? Math.Sqrt(lambda[2]) : 0.0;

        double[,] rMat;
        double traceNumerator;
        bool degenerate = false;

        if (n < 3 || varP < RankEpsilon || s1 <= RankEpsilon)
        {
            degenerate = true;
            rMat = BuildRotationMatrixDouble(fallbackRot);
            double tr = 0d;
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++)
                    tr += rMat[r, c] * h[r, c];
            traceNumerator = tr;
        }
        else
        {
            double[] hv0 = MulMatVec(h, GetCol(vCols, 0));
            double[] hv1 = MulMatVec(h, GetCol(vCols, 1));
            double[] u0 = NormalizeVec(hv0, s0);
            double[] u1 = OrthogonalizeAndNormalize(hv1, u0, null);
            double[] u2;
            double signS2;

            if (s2 > RankEpsilon)
            {
                double[] hv2 = MulMatVec(h, GetCol(vCols, 2));
                u2 = OrthogonalizeAndNormalize(hv2, u0, u1);
                if (VecLength(u2) < 0.5)
                {
                    u2 = Cross(u0, u1);
                    signS2 = 1.0;
                }
                else
                {
                    double detU = Dot(u0, Cross(u1, u2));
                    if (detU < 0.0)
                    {
                        u2 = [-u2[0], -u2[1], -u2[2]];
                        signS2 = -1.0;
                    }
                    else
                    {
                        signS2 = 1.0;
                    }
                }
            }
            else
            {
                // Coplanar rank-2: complete right-handed basis with cross product, never mirror.
                u2 = Cross(u0, u1);
                signS2 = 1.0;
            }

            double[,] uCols = SetCols(u0, u1, u2);
            rMat = MulMatMatTranspose(uCols, vCols);
            traceNumerator = s0 + s1 + (signS2 * s2);
        }

        double scaleD;
        if (allowScale && !degenerate && varP > RankEpsilon)
        {
            double rawScale = traceNumerator / varP;
            scaleD = double.IsFinite(rawScale) ? Math.Clamp(rawScale, minScale, maxScale) : safeFixedScale;
        }
        else
        {
            scaleD = safeFixedScale;
        }

        double rmx = (rMat[0, 0] * mx) + (rMat[0, 1] * my) + (rMat[0, 2] * mz);
        double rmy = (rMat[1, 0] * mx) + (rMat[1, 1] * my) + (rMat[1, 2] * mz);
        double rmz = (rMat[2, 0] * mx) + (rMat[2, 1] * my) + (rMat[2, 2] * mz);

        double tx = qx - (scaleD * rmx);
        double ty = qy - (scaleD * rmy);
        double tz = qz - (scaleD * rmz);

        Vector3 adtPos = new(
            (float)(Pm4CoordinateService.MapOrigin - tx),
            (float)(Pm4CoordinateService.MapOrigin - ty),
            (float)tz);
        Vector3 rotDeg = degenerate ? fallbackRot : ExtractEulerDegrees(rMat);

        double errSqSum = 0d;
        for (int i = 0; i < n; i++)
        {
            Vector3 p = localPoints[i];
            Vector3 q = targetStoredPoints[i];
            double sx = tx + (scaleD * ((rMat[0, 0] * p.X) + (rMat[0, 1] * p.Y) + (rMat[0, 2] * p.Z)));
            double sy = ty + (scaleD * ((rMat[1, 0] * p.X) + (rMat[1, 1] * p.Y) + (rMat[1, 2] * p.Z)));
            double sz = tz + (scaleD * ((rMat[2, 0] * p.X) + (rMat[2, 1] * p.Y) + (rMat[2, 2] * p.Z)));
            double ex = sx - q.X;
            double ey = sy - q.Y;
            double ez = sz - q.Z;
            errSqSum += (ex * ex) + (ey * ey) + (ez * ez);
        }

        float rms = (float)Math.Sqrt(errSqSum * invN);
        return new Pm4UmeyamaFit(adtPos, rotDeg, (float)scaleD, rms, degenerate);
    }

    /// <summary>
    /// Refines an initial object placement against target stored-frame <c>MSVT</c> points using
    /// trimmed ICP + Umeyama 7-DOF solving, optional WMO <c>MSUR+0x1C</c> Z lock, and integer
    /// <c>scale1024</c> snapping verified through <see cref="Pm4TitiPlacementMath"/>.
    /// </summary>
    public static Pm4ExactPlacementResult RefineIcp(
        IReadOnlyList<Vector3> localPoints,
        IReadOnlyList<Vector3> targetStoredPoints,
        Vector3 initialAdtPosition,
        Vector3 initialRotationDegrees,
        float initialScale,
        bool isWmo,
        float? lockedWmoPlacementZ = null,
        Pm4ExactPlacementOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(localPoints);
        ArgumentNullException.ThrowIfNull(targetStoredPoints);
        options ??= new Pm4ExactPlacementOptions();

        float safeInitScale = initialScale > 0f && float.IsFinite(initialScale) ? initialScale : 1f;
        int initScale1024 = Math.Clamp((int)MathF.Round(safeInitScale * 1024f), 1, ushort.MaxValue);
        Pm4PlacementVertexOrder order = isWmo ? Pm4PlacementVertexOrder.Wmo : Pm4PlacementVertexOrder.M2Corner12;

        if (localPoints.Count < 3 || targetStoredPoints.Count < 3)
        {
            PoseStats emptyStats = EvaluatePose(localPoints, targetStoredPoints, initialAdtPosition, initialRotationDegrees, safeInitScale, order, options);
            return new Pm4ExactPlacementResult(
                initialAdtPosition, initialRotationDegrees, safeInitScale, initScale1024,
                emptyStats.Rms, emptyStats.MaxInlierErr, emptyStats.InlierCount, emptyStats.ExactCount, emptyStats.BitExactCount,
                0, false, false);
        }

        PoseStats initialStats = EvaluatePose(localPoints, targetStoredPoints, initialAdtPosition, initialRotationDegrees, safeInitScale, order, options);
        Vector3 curPos = initialAdtPosition;
        Vector3 curRot = initialRotationDegrees;
        float curScale = safeInitScale;
        bool allowScale = !isWmo || options.AllowWmoScaleFit;

        int maxIter = Math.Max(1, options.MaxIterations);
        float initRadius = MathF.Max(options.FinalInlierRadiusYards, options.InitialInlierRadiusYards);
        float finalRadius = MathF.Max(0.05f, options.FinalInlierRadiusYards);
        float trimFraction = Math.Clamp(options.TrimFraction, 0.1f, 1.0f);
        float tol = MathF.Max(1e-7f, options.ConvergenceTolerance);

        List<Vector3> matchedLocal = new(localPoints.Count);
        List<Vector3> matchedTarget = new(localPoints.Count);
        List<(int LocalIdx, int TargetIdx, float DistSq)> pairs = new(localPoints.Count);

        bool converged = false;
        int iterations = 0;

        for (int iter = 0; iter < maxIter; iter++)
        {
            iterations = iter + 1;
            float alpha = maxIter > 1 ? iter / (float)(maxIter - 1) : 1f;
            float radius = initRadius * MathF.Pow(finalRadius / initRadius, alpha);
            float radiusSq = radius * radius;

            float[] mat = Pm4TitiPlacementMath.BuildPlacementMatrix([curRot.X, curRot.Y, curRot.Z], curScale);
            Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(curPos);

            pairs.Clear();
            for (int i = 0; i < localPoints.Count; i++)
            {
                Vector3 projected = Pm4TitiPlacementMath.PlaceVertex(mat, localPoints[i], storedPos, order);
                int bestIdx = -1;
                float bestDistSq = float.PositiveInfinity;
                for (int j = 0; j < targetStoredPoints.Count; j++)
                {
                    float dSq = Vector3.DistanceSquared(projected, targetStoredPoints[j]);
                    if (dSq < bestDistSq)
                    {
                        bestDistSq = dSq;
                        bestIdx = j;
                    }
                }

                if (bestIdx >= 0 && bestDistSq <= radiusSq)
                    pairs.Add((i, bestIdx, bestDistSq));
            }

            if (pairs.Count < 3)
                break;

            pairs.Sort(static (a, b) => a.DistSq.CompareTo(b.DistSq));
            int keepCount = pairs.Count >= 6
                ? Math.Max(3, (int)Math.Ceiling(pairs.Count * trimFraction))
                : pairs.Count;

            matchedLocal.Clear();
            matchedTarget.Clear();
            for (int k = 0; k < keepCount; k++)
            {
                matchedLocal.Add(localPoints[pairs[k].LocalIdx]);
                matchedTarget.Add(targetStoredPoints[pairs[k].TargetIdx]);
            }

            Pm4UmeyamaFit fit = Solve7DofUmeyama(
                matchedLocal, matchedTarget, allowScale, curScale, options.MinScale, options.MaxScale, curRot);

            if (!IsFinite(fit.AdtPosition) || !IsFinite(fit.RotationDegrees) || !float.IsFinite(fit.Scale))
                break;

            if (Vector3.Distance(fit.AdtPosition, initialAdtPosition) > options.MaxShiftYards)
                break;

            float deltaPos = Vector3.Distance(fit.AdtPosition, curPos);
            float deltaRot = AngleDeltaMagnitude(fit.RotationDegrees, curRot);
            float deltaScale = MathF.Abs(fit.Scale - curScale);

            curPos = fit.AdtPosition;
            curRot = fit.RotationDegrees;
            curScale = fit.Scale;

            if (deltaPos < tol && deltaRot < tol && deltaScale < tol)
            {
                converged = true;
                break;
            }
        }

        // WMO MSUR+0x1C Z lock: prefer exact MODF Z when it stays within slack of unconstrained RMS.
        PoseStats bestStats = EvaluatePose(localPoints, targetStoredPoints, curPos, curRot, curScale, order, options);
        if (isWmo && lockedWmoPlacementZ.HasValue && float.IsFinite(lockedWmoPlacementZ.Value) && MathF.Abs(lockedWmoPlacementZ.Value) > ZeroEpsilon)
        {
            Vector3 lockedPos = curPos with { Z = lockedWmoPlacementZ.Value };
            if (Vector3.Distance(lockedPos, initialAdtPosition) <= options.MaxShiftYards)
            {
                PoseStats lockedStats = EvaluatePose(localPoints, targetStoredPoints, lockedPos, curRot, curScale, order, options);
                if (lockedStats.Rms <= bestStats.Rms + options.WmoZLockRmsSlackYards)
                {
                    curPos = lockedPos;
                    bestStats = lockedStats;
                }
            }
        }

        // Integer 1/1024 scale snapping + Titi forward verification.
        int bestScale1024 = Math.Clamp((int)MathF.Round(curScale * 1024f), 1, ushort.MaxValue);
        if (allowScale)
        {
            int bakedCandidate = (int)Pm4TitiPlacementMath.BakeScalePlusOne(bestScale1024);
            int[] candidates =
            [
                Math.Max(1, bestScale1024 - 1),
                bestScale1024,
                Math.Min(ushort.MaxValue, bestScale1024 + 1),
                Math.Clamp(bakedCandidate, 1, ushort.MaxValue),
            ];

            bool haveInlierPairs = matchedLocal.Count >= 3 && matchedLocal.Count == matchedTarget.Count;
            Vector3 chosenPos = curPos;
            Vector3 chosenRot = curRot;
            float snappedScale = Pm4TitiPlacementMath.ScaleOf(bestScale1024);
            int chosenS1024 = bestScale1024;
            PoseStats snappedStats = new(float.PositiveInfinity, float.PositiveInfinity, 0, 0, 0);

            HashSet<int> tested = [];
            for (int c = 0; c < candidates.Length; c++)
            {
                int s1024 = candidates[c];
                if (!tested.Add(s1024))
                    continue;
                float sVal = Pm4TitiPlacementMath.ScaleOf(s1024);
                Vector3 candPos = curPos;
                Vector3 candRot = curRot;
                if (haveInlierPairs)
                {
                    Pm4UmeyamaFit rigidFit = Solve7DofUmeyama(
                        matchedLocal, matchedTarget, allowScale: false, fixedScale: sVal,
                        minScale: options.MinScale, maxScale: options.MaxScale, fallbackRotationDegrees: curRot);
                    if (IsFinite(rigidFit.AdtPosition) && IsFinite(rigidFit.RotationDegrees)
                        && Vector3.Distance(rigidFit.AdtPosition, initialAdtPosition) <= options.MaxShiftYards)
                    {
                        candPos = rigidFit.AdtPosition;
                        candRot = rigidFit.RotationDegrees;
                    }
                }

                PoseStats candStats = EvaluatePose(localPoints, targetStoredPoints, candPos, candRot, sVal, order, options);
                if (candStats.Rms < snappedStats.Rms)
                {
                    snappedStats = candStats;
                    snappedScale = sVal;
                    chosenS1024 = s1024;
                    chosenPos = candPos;
                    chosenRot = candRot;
                }
            }

            if (snappedStats.Rms <= bestStats.Rms + 1e-3f)
            {
                curPos = chosenPos;
                curRot = chosenRot;
                curScale = snappedScale;
                bestScale1024 = chosenS1024;
                bestStats = snappedStats;
            }
        }

        bool improved = float.IsFinite(bestStats.Rms)
            && (!float.IsFinite(initialStats.Rms) || bestStats.Rms <= initialStats.Rms + ZeroEpsilon);

        if (!improved)
        {
            return new Pm4ExactPlacementResult(
                initialAdtPosition, initialRotationDegrees, safeInitScale, initScale1024,
                initialStats.Rms, initialStats.MaxInlierErr, initialStats.InlierCount,
                initialStats.ExactCount, initialStats.BitExactCount,
                iterations, converged, false);
        }

        return new Pm4ExactPlacementResult(
            curPos, curRot, curScale, bestScale1024,
            bestStats.Rms, bestStats.MaxInlierErr, bestStats.InlierCount,
            bestStats.ExactCount, bestStats.BitExactCount,
            iterations, converged, true);
    }

    private readonly record struct PoseStats(float Rms, float MaxInlierErr, int InlierCount, int ExactCount, int BitExactCount);

    private static PoseStats EvaluatePose(
        IReadOnlyList<Vector3> localPoints,
        IReadOnlyList<Vector3> targetStoredPoints,
        Vector3 adtPos,
        Vector3 rotDeg,
        float scale,
        Pm4PlacementVertexOrder order,
        Pm4ExactPlacementOptions options)
    {
        if (localPoints.Count == 0 || targetStoredPoints.Count == 0)
            return new PoseStats(float.PositiveInfinity, float.PositiveInfinity, 0, 0, 0);

        float[] mat = Pm4TitiPlacementMath.BuildPlacementMatrix([rotDeg.X, rotDeg.Y, rotDeg.Z], scale);
        Vector3 storedPos = Pm4TitiPlacementMath.BuildStoredPosition(adtPos);
        float inlierSq = options.FinalInlierRadiusYards * options.FinalInlierRadiusYards;
        float exactTol = options.ExactVertexToleranceYards;
        float bitExactTol = options.BitExactToleranceYards;

        double sumSq = 0d;
        float maxInlierErr = 0f;
        int inliers = 0;
        int exactCount = 0;
        int bitExactCount = 0;

        for (int i = 0; i < localPoints.Count; i++)
        {
            Vector3 projected = Pm4TitiPlacementMath.PlaceVertex(mat, localPoints[i], storedPos, order);
            float bestDistSq = float.PositiveInfinity;
            for (int j = 0; j < targetStoredPoints.Count; j++)
            {
                float dSq = Vector3.DistanceSquared(projected, targetStoredPoints[j]);
                if (dSq < bestDistSq)
                    bestDistSq = dSq;
            }

            float dist = MathF.Sqrt(bestDistSq);
            sumSq += bestDistSq;
            if (bestDistSq <= inlierSq)
            {
                inliers++;
                if (dist > maxInlierErr)
                    maxInlierErr = dist;
            }

            if (dist <= exactTol)
                exactCount++;
            if (dist <= bitExactTol)
                bitExactCount++;
        }

        float rms = (float)Math.Sqrt(sumSq / localPoints.Count);
        return new PoseStats(rms, inliers > 0 ? maxInlierErr : rms, inliers, exactCount, bitExactCount);
    }

    private static double[,] BuildRotationMatrixDouble(Vector3 rotDeg)
    {
        double ay = rotDeg.X * DegToRad;
        double az = rotDeg.Y * DegToRad;
        double ax = rotDeg.Z * DegToRad;
        double sx = Math.Sin(ax), cx = Math.Cos(ax);
        double sy = Math.Sin(ay), cy = Math.Cos(ay);
        double sz = Math.Sin(az), cz = Math.Cos(az);

        return new double[3, 3]
        {
            { cz * cy, (cz * sy * sx) - (sz * cx), (cz * sy * cx) + (sz * sx) },
            { sz * cy, (sz * sy * sx) + (cz * cx), (sz * sy * cx) - (cz * sx) },
            { -sy, cy * sx, cy * cx },
        };
    }

    private static void JacobiEigen3x3(double[,] aInput, out double[] eigenvalues, out double[,] eigenvectors)
    {
        double[,] a = (double[,])aInput.Clone();
        eigenvectors = new double[3, 3]
        {
            { 1.0, 0.0, 0.0 },
            { 0.0, 1.0, 0.0 },
            { 0.0, 0.0, 1.0 },
        };

        for (int sweep = 0; sweep < JacobiMaxSweeps; sweep++)
        {
            double maxOff = Math.Max(Math.Abs(a[0, 1]), Math.Max(Math.Abs(a[0, 2]), Math.Abs(a[1, 2])));
            if (maxOff <= JacobiTolerance)
                break;

            for (int p = 0; p < 2; p++)
            {
                for (int q = p + 1; q < 3; q++)
                {
                    double apq = a[p, q];
                    if (Math.Abs(apq) <= JacobiTolerance)
                        continue;

                    double app = a[p, p];
                    double aqq = a[q, q];
                    double tau = (aqq - app) / (2.0 * apq);
                    double t = tau >= 0.0
                        ? 1.0 / (tau + Math.Sqrt(1.0 + (tau * tau)))
                        : -1.0 / (-tau + Math.Sqrt(1.0 + (tau * tau)));
                    double c = 1.0 / Math.Sqrt(1.0 + (t * t));
                    double s = t * c;

                    a[p, p] = app - (t * apq);
                    a[q, q] = aqq + (t * apq);
                    a[p, q] = 0.0;
                    a[q, p] = 0.0;

                    for (int k = 0; k < 3; k++)
                    {
                        if (k == p || k == q)
                            continue;
                        double akp = a[k, p];
                        double akq = a[k, q];
                        a[k, p] = a[p, k] = (c * akp) - (s * akq);
                        a[k, q] = a[q, k] = (s * akp) + (c * akq);
                    }

                    for (int k = 0; k < 3; k++)
                    {
                        double vkp = eigenvectors[k, p];
                        double vkq = eigenvectors[k, q];
                        eigenvectors[k, p] = (c * vkp) - (s * vkq);
                        eigenvectors[k, q] = (s * vkp) + (c * vkq);
                    }
                }
            }
        }

        eigenvalues = [a[0, 0], a[1, 1], a[2, 2]];
    }

    private static void SortEigenDescending(double[] values, double[,] cols)
    {
        for (int i = 0; i < 2; i++)
        {
            int maxIdx = i;
            for (int j = i + 1; j < 3; j++)
            {
                if (values[j] > values[maxIdx])
                    maxIdx = j;
            }

            if (maxIdx == i)
                continue;

            (values[i], values[maxIdx]) = (values[maxIdx], values[i]);
            for (int r = 0; r < 3; r++)
                (cols[r, i], cols[r, maxIdx]) = (cols[r, maxIdx], cols[r, i]);
        }
    }

    private static double[] GetCol(double[,] m, int col) => [m[0, col], m[1, col], m[2, col]];

    private static double[,] SetCols(double[] c0, double[] c1, double[] c2) => new double[3, 3]
    {
        { c0[0], c1[0], c2[0] },
        { c0[1], c1[1], c2[1] },
        { c0[2], c1[2], c2[2] },
    };

    private static double[] MulMatVec(double[,] m, double[] v) =>
    [
        (m[0, 0] * v[0]) + (m[0, 1] * v[1]) + (m[0, 2] * v[2]),
        (m[1, 0] * v[0]) + (m[1, 1] * v[1]) + (m[1, 2] * v[2]),
        (m[2, 0] * v[0]) + (m[2, 1] * v[1]) + (m[2, 2] * v[2]),
    ];

    private static double[,] MulMatMatTranspose(double[,] a, double[,] b)
    {
        double[,] res = new double[3, 3];
        for (int r = 0; r < 3; r++)
        {
            for (int c = 0; c < 3; c++)
                res[r, c] = (a[r, 0] * b[c, 0]) + (a[r, 1] * b[c, 1]) + (a[r, 2] * b[c, 2]);
        }

        return res;
    }

    private static double[] NormalizeVec(double[] v, double fallbackScale)
    {
        double len = fallbackScale > RankEpsilon ? fallbackScale : VecLength(v);
        if (len <= RankEpsilon)
            return [1.0, 0.0, 0.0];
        double inv = 1.0 / len;
        return [v[0] * inv, v[1] * inv, v[2] * inv];
    }

    private static double[] OrthogonalizeAndNormalize(double[] v, double[] u0, double[]? u1)
    {
        double d0 = Dot(v, u0);
        double[] res = [v[0] - (d0 * u0[0]), v[1] - (d0 * u0[1]), v[2] - (d0 * u0[2])];
        if (u1 is not null)
        {
            double d1 = Dot(res, u1);
            res = [res[0] - (d1 * u1[0]), res[1] - (d1 * u1[1]), res[2] - (d1 * u1[2])];
        }

        double len = VecLength(res);
        if (len <= RankEpsilon)
            return [0.0, 0.0, 0.0];
        double inv = 1.0 / len;
        return [res[0] * inv, res[1] * inv, res[2] * inv];
    }

    private static double VecLength(double[] v) => Math.Sqrt((v[0] * v[0]) + (v[1] * v[1]) + (v[2] * v[2]));
    private static double Dot(double[] a, double[] b) => (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]);

    private static double[] Cross(double[] a, double[] b) =>
    [
        (a[1] * b[2]) - (a[2] * b[1]),
        (a[2] * b[0]) - (a[0] * b[2]),
        (a[0] * b[1]) - (a[1] * b[0]),
    ];

    private static double Determinant3x3(double[,] m)
        => (m[0, 0] * ((m[1, 1] * m[2, 2]) - (m[1, 2] * m[2, 1])))
         - (m[0, 1] * ((m[1, 0] * m[2, 2]) - (m[1, 2] * m[2, 0])))
         + (m[0, 2] * ((m[1, 0] * m[2, 1]) - (m[1, 1] * m[2, 0])));

    private static float AngleDeltaMagnitude(Vector3 a, Vector3 b)
    {
        static float ShortDelta(float x, float y)
        {
            float d = (x - y) % 360f;
            if (d > 180f) d -= 360f;
            if (d < -180f) d += 360f;
            return MathF.Abs(d);
        }

        return ShortDelta(a.X, b.X) + ShortDelta(a.Y, b.Y) + ShortDelta(a.Z, b.Z);
    }

    private static float NormalizeYawDegrees(float yaw) => ((yaw % 360f) + 360f) % 360f;
    private static bool IsFinite(Vector3 v) => float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z);
}
