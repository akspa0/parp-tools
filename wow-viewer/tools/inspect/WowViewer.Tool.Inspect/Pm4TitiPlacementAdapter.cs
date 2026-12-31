using System.Numerics;
using WowViewer.Core.Maps;
using WowViewer.Core.PM4.Services;

/// <summary>
/// Shared adapter that turns ADT M2/WMO placements into world bounds and footprint hulls using
/// Titi's bit-exact float32 placement law (<see cref="Pm4TitiPlacementMath"/>), replacing the
/// duplicated double-precision <c>Matrix4x4</c> chains in the PM4 matching supports.
/// </summary>
internal static class Pm4TitiPlacementAdapter
{
    public static void TransformM2Bounds(
        AdtModelPlacement placement,
        Vector3 localMin,
        Vector3 localMax,
        out Vector3 worldMin,
        out Vector3 worldMax,
        out Vector2[] footprintHull)
    {
        // Cataclysm _obj0 stores the 1/576-baked integer scale; restore the two-decimal
        // original before Titi's six-decimal scale_of round-trip.
        int storedScale = (int)MathF.Round(placement.Scale * 1024f);
        float scale = Pm4TitiPlacementMath.ScaleOf((int)Pm4TitiPlacementMath.BakeScalePlusOne(storedScale));

        Pm4TitiPlacementMath.TransformLocalBoundsToWorld(
            localMin,
            localMax,
            placement.Position,
            placement.Rotation,
            scale,
            out worldMin,
            out worldMax,
            out Vector3[] worldCorners,
            Pm4PlacementVertexOrder.M2Solid);

        footprintHull = Pm4CorrelationMath.BuildFootprintHull(worldCorners, maxSamples: worldCorners.Length);
    }

    public static void TransformWmoBounds(
        AdtWorldModelPlacement placement,
        Vector3 localMin,
        Vector3 localMax,
        out Vector3 worldMin,
        out Vector3 worldMax,
        out Vector2[] footprintHull)
    {
        Pm4TitiPlacementMath.TransformLocalBoundsToWorld(
            localMin,
            localMax,
            placement.Position,
            placement.Rotation,
            scale: 1f,
            out worldMin,
            out worldMax,
            out Vector3[] worldCorners,
            Pm4PlacementVertexOrder.Wmo);

        footprintHull = Pm4CorrelationMath.BuildFootprintHull(worldCorners, maxSamples: worldCorners.Length);
    }

    public static void TransformWmoBounds(
        AdtWorldModelPlacement placement,
        Vector3 localMin,
        Vector3 localMax,
        out Vector3 worldMin,
        out Vector3 worldMax)
    {
        TransformWmoBounds(placement, localMin, localMax, out worldMin, out worldMax, out _);
    }
}
