using System.Numerics;
using WoWViewer.Terrain;
using ObjectInstance = WowViewer.Core.Runtime.World.WorldObjectInstance;

namespace WoWViewer;

/// <summary>
/// Narrow stateless adapter applying the shared <see cref="SelectionCategoryPolicy"/> to enabled
/// object bounding boxes and selected-object accents in <see cref="WorldScene"/> without adding
/// god-class state or extra draw passes (Spec 286 U4, FR-017/FR-018).
/// </summary>
internal static class SelectionBoundsOverlayAdapter
{
    public static Vector3 ResolveEnabledBoundsColor(in ObjectInstance inst, string defaultAssetKind, bool colorSpawns)
    {
        string kind = string.IsNullOrWhiteSpace(inst.AssetKind) ? defaultAssetKind : inst.AssetKind;
        SelectionCategoryStyle style = SelectionCategoryPolicy.Resolve(
            assetKind: kind,
            assetPath: inst.ModelPath,
            modelName: inst.ModelName,
            isNpcSpawn: ExternalSpawnLayer.IsNpcSpawn(in inst),
            isGameObjectSpawn: ExternalSpawnLayer.IsGameObjectSpawn(in inst),
            colorSpawns: colorSpawns);

        return style.BoundsColor;
    }

    public static Vector3 ResolveSelectedCategoryColor(in ObjectInstance inst, string defaultAssetKind)
    {
        string kind = string.IsNullOrWhiteSpace(inst.AssetKind) ? defaultAssetKind : inst.AssetKind;
        SelectionCategoryStyle style = SelectionCategoryPolicy.Resolve(
            assetKind: kind,
            assetPath: inst.ModelPath,
            modelName: inst.ModelName,
            isNpcSpawn: ExternalSpawnLayer.IsNpcSpawn(in inst),
            isGameObjectSpawn: ExternalSpawnLayer.IsGameObjectSpawn(in inst),
            colorSpawns: true);

        return style.BoundsColor;
    }
}
