using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using WowViewer.Core.PM4.Mastering;
using WowViewer.Core.PM4.Recovery;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Tests;

/// <summary>
/// Synthetic two-tile fixtures for the read-only PM4 ghost-tile inference slice: one real tile
/// (with a root ADT) and one ghost tile (without one) sharing a border, a cross-tile MSLK link,
/// a border-reaching MSUR, an MPRL anchor, a shared model path/unique id and liquid leaves.
/// </summary>
public sealed class Pm4GhostInferenceTests
{
    private const string MapStem = "dev";
    private const string SharedModelPath = "World\\Wmo\\Shared\\hall.wmo";
    private const uint SharedUniqueId = 1001u;
    private const uint RealTileId = 0xFFFF_0000u;
    private const uint GhostTileId = 0xFFFF_0100u;

    private static readonly JsonSerializerOptions ManifestJsonOptions = new() { WriteIndented = false };

    private static readonly JsonSerializerOptions ProvenanceJsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = true,
        IncludeFields = true,
    };

    [Fact]
    public void Infer_RecoversAllFiveConstraintKinds_AndReportsDanglingLinksAsUnresolved()
    {
        string root = CreateFixture(out string pm4Dir, out string provenanceDir);
        try
        {
            Pm4GhostInferenceManifest manifest = Pm4GhostInferenceService.Infer(pm4Dir, provenanceDir);

            Assert.Equal(Pm4GhostInferenceService.SchemaVersion, manifest.SchemaVersion);
            Assert.Equal(2, manifest.Summary.TileCount);
            Assert.Equal(1, manifest.Summary.GhostTileCount);
            Assert.Equal(1, manifest.Summary.RealTileCount);

            Pm4GhostInferenceTile real = Assert.Single(manifest.Tiles, static t => !t.IsGhost);
            Pm4GhostInferenceTile ghost = Assert.Single(manifest.Tiles, static t => t.IsGhost);
            Assert.Equal(0, real.TileX);
            Assert.Equal(0, real.TileY);
            Assert.Equal(RealTileId, real.TileId);
            Assert.Equal("dev_0_0.adt", real.RootAdtPath);
            Assert.Equal(0, ghost.TileX);
            Assert.Equal(1, ghost.TileY);
            Assert.Equal(GhostTileId, ghost.TileId);
            Assert.Null(ghost.RootAdtPath);

            // MPRR inventory: leaf counts, liquid quarter-yard heights and coverage.
            Assert.Equal(2, ghost.Mprr.LeafCount);
            Assert.Equal(1, ghost.Mprr.WalkableLeaves);
            Assert.Equal(1, ghost.Mprr.LiquidLeaves);
            Assert.Equal(80, Assert.Single(ghost.Mprr.LiquidHeights).QuarterYards);
            Assert.Equal(20.0f, Assert.Single(ghost.Mprr.LiquidHeights).HeightYards);
            Assert.NotNull(ghost.Mprr.Coverage);
            Assert.Equal(0, ghost.Mprr.Coverage.MinX);
            Assert.Equal(511, ghost.Mprr.Coverage.MaxY);

            // MPRL inventory: (s1, Z, s0), edge index, surface index, marker.
            Pm4GhostMprlRow contact = Assert.Single(ghost.Mprl.Contacts);
            Assert.Equal(200.0f, contact.S1, 3);
            Assert.Equal(48.0f, contact.Z, 3);
            Assert.Equal(SharedBorderU + 0.05f, contact.S0, 2);
            Assert.Equal(-1, contact.PolygonEdgeIndex);
            Assert.Equal(0, (int)contact.TouchedMsurIndex);
            Assert.Equal(0x3FFF, (int)contact.InteriorMarker);

            // MSUR inventory: normal, plane D, placement Z, MSVI/MSLK windows, group key.
            Assert.Equal(2, ghost.Msur.Count);
            Assert.Equal(-1.0f, ghost.Msur[0].NormalZ, 5);
            Assert.Equal(50.0f, ghost.Msur[0].PlaneD, 3);
            Assert.Equal(50.0f, ghost.Msur[0].PlacementZ, 3);
            Assert.Equal(0u, ghost.Msur[0].MsviFirstIndex);
            Assert.Equal(3, (int)ghost.Msur[0].IndexCount);
            Assert.Equal(0u, ghost.Msur[0].MslkFirstIndex);
            Assert.Equal(2, (int)ghost.Msur[0].MslkIndexCount);
            Assert.Equal(0x12, (int)ghost.Msur[0].GroupKey);

            // Border points and portal vertices.
            Assert.Equal(2, ghost.MscnBorder.Count);
            Assert.Equal("surface", ghost.MscnBorder[0].PairedKind);
            Assert.Equal(0, ghost.MscnBorder[0].PairedSurfaceIndex);
            Assert.Equal("connection", ghost.MscnBorder[1].PairedKind);
            Assert.Equal(0u, ghost.MscnBorder[1].PairedConnectionId);
            Assert.Equal([0u], ghost.MscnBorder[1].GroupObjectIds);
            Assert.Equal(2, ghost.MspvBorder.Count);
            Assert.All(ghost.MspvBorder, static row => Assert.Equal("u_low", row.BorderSide));

            // Cross-tile MSLK: one resolved, two dangling with explicit reasons.
            Assert.Equal(3, manifest.Summary.CrossTileLinkCount);
            Assert.Equal(1, manifest.Summary.CrossTileLinksResolved);
            Assert.Equal(2, manifest.Summary.CrossTileLinksDangling);
            Assert.Equal(3, ghost.MslkCrossTile.Count);

            Pm4GhostMslkCrossTileRow resolved = Assert.Single(ghost.MslkCrossTile, static r => r.Status == "resolved");
            Assert.Equal(RealTileId, resolved.TargetTileId);
            Assert.Equal(0, resolved.TargetTileX);
            Assert.Equal(0, resolved.TargetTileY);
            Assert.Equal(0, (int)resolved.TargetRefIndex);
            Assert.True(resolved.TargetTileIsReal);
            Assert.Equal(0x02, (int)resolved.TypeFlags);
            Assert.Equal(3, resolved.PortalVertexCount);
            Assert.Equal(50.0f, resolved.PortalZMean!.Value, 3);
            Assert.Equal(49.0f, resolved.TargetPlaneD!.Value, 3);

            Pm4GhostMslkCrossTileRow missingTile = Assert.Single(ghost.MslkCrossTile, static r => r.UnresolvedReason == "target_tile_missing");
            Assert.Equal("unresolved", missingTile.Status);
            Assert.Equal(0xFFFF_0505u, missingTile.TargetTileId);
            Assert.Null(missingTile.TargetPlaneD);

            Pm4GhostMslkCrossTileRow badRef = Assert.Single(ghost.MslkCrossTile, static r => r.UnresolvedReason == "target_msur_index_out_of_range");
            Assert.Equal("unresolved", badRef.Status);
            Assert.Equal(RealTileId, badRef.TargetTileId);
            Assert.Equal(99, (int)badRef.TargetRefIndex);
            Assert.Null(badRef.TargetPlaneD);

            // Provenance model reuse.
            Pm4GhostProvenanceModel shared = Assert.Single(ghost.ProvenanceModels, static m => m.UniqueId == SharedUniqueId);
            Assert.Equal(SharedModelPath, shared.ModelPath);
            Assert.True(shared.AppearsInRealTile);
            Assert.True(shared.PathAppearsInRealTile);
            Pm4GhostModelTileRef realRef = Assert.Single(shared.RealTileRefs);
            Assert.Equal("dev_0_0.pm4", realRef.FileName);
            Assert.Equal(49.0f, realRef.PlacementZ, 3);
            Assert.Equal(40.0f, realRef.BoundsMinZ, 3);
            Assert.Equal(60.0f, realRef.BoundsMaxZ, 3);
            Assert.False(Assert.Single(ghost.ProvenanceModels, static m => m.UniqueId == 2002u).AppearsInRealTile);

            // Recovered constraints: all five kinds, with real-neighbour references.
            Assert.Equal(5, ghost.RecoveredConstraints.Count);
            Assert.Equal(1, manifest.Summary.BorderSurfaceZConstraints);
            Assert.Equal(1, manifest.Summary.CrossTilePortalConstraints);
            Assert.Equal(1, manifest.Summary.MprlAnchorConstraints);
            Assert.Equal(1, manifest.Summary.SharedModelGeometryConstraints);
            Assert.Equal(1, manifest.Summary.LiquidWaterTableConstraints);
            Assert.Empty(real.RecoveredConstraints);

            Pm4RecoveredConstraint border = Assert.Single(ghost.RecoveredConstraints, static c => c.Kind == ConstraintKinds.BorderSurfaceZ);
            Assert.Equal("high", border.Confidence);
            Assert.Equal(0, border.SurfaceIndex);
            Assert.Equal(50.0f, border.Z!.Value, 3);
            Assert.Null(border.ReferenceZ);

            Pm4RecoveredConstraint portal = Assert.Single(ghost.RecoveredConstraints, static c => c.Kind == ConstraintKinds.CrossTilePortal);
            Assert.Equal("high", portal.Confidence);
            Assert.Equal("0_0", portal.TargetTile);
            Assert.Equal(resolved.LinkIndex, portal.LinkIndex);
            Assert.Equal(50.0f, portal.Z!.Value, 3);
            Assert.Equal(49.0f, portal.ReferenceZ!.Value, 3);

            Pm4RecoveredConstraint anchor = Assert.Single(ghost.RecoveredConstraints, static c => c.Kind == ConstraintKinds.MprlAnchor);
            Assert.Equal("0_0", anchor.TargetTile);
            Assert.Equal(48.0f, anchor.Z!.Value, 3);
            Assert.Equal(49.0f, anchor.ReferenceZ!.Value, 3);
            Assert.Contains("side=u_low", anchor.Detail, StringComparison.Ordinal);

            Pm4RecoveredConstraint model = Assert.Single(ghost.RecoveredConstraints, static c => c.Kind == ConstraintKinds.SharedModelGeometry);
            Assert.Equal("high", model.Confidence);
            Assert.Equal(SharedModelPath, model.ModelPath);
            Assert.Equal(SharedUniqueId, model.UniqueId);
            Assert.Equal(50.0f, model.Z!.Value, 3);
            Assert.Equal(49.0f, model.ReferenceZ!.Value, 3);
            Assert.Contains("real_bounds_min=(0.0000,0.0000,40.0000)", model.Detail, StringComparison.Ordinal);

            Pm4RecoveredConstraint liquid = Assert.Single(ghost.RecoveredConstraints, static c => c.Kind == ConstraintKinds.LiquidWaterTable);
            Assert.Equal("0_0", liquid.TargetTile);
            Assert.Equal(20.0f, liquid.Z!.Value, 3);
            Assert.Equal(20.5f, liquid.ReferenceZ!.Value, 3);

            // A dangling link must never produce a cross_tile_portal constraint.
            Assert.DoesNotContain(ghost.RecoveredConstraints, static c =>
                c.Kind == ConstraintKinds.CrossTilePortal && c.LinkIndex is 1 or 2);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Infer_IsDeterministicAcrossTwoRuns_ByteForByte()
    {
        string root = CreateFixture(out string pm4Dir, out string provenanceDir);
        try
        {
            byte[] first = JsonSerializer.SerializeToUtf8Bytes(
                Pm4GhostInferenceService.Infer(pm4Dir, provenanceDir), ManifestJsonOptions);
            byte[] second = JsonSerializer.SerializeToUtf8Bytes(
                Pm4GhostInferenceService.Infer(pm4Dir, provenanceDir), ManifestJsonOptions);

            Assert.Equal(first, second);
            Assert.Equal(
                Convert.ToHexStringLower(SHA256.HashData(first)),
                Convert.ToHexStringLower(SHA256.HashData(second)));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Infer_WithoutProvenanceDirectory_EmitsNoModelConstraints()
    {
        string root = CreateFixture(out string pm4Dir, out _);
        try
        {
            Pm4GhostInferenceManifest manifest = Pm4GhostInferenceService.Infer(pm4Dir);
            Assert.Equal(0, manifest.Summary.SharedModelGeometryConstraints);
            Assert.All(manifest.Tiles, static t => Assert.Empty(t.ProvenanceModels));
            Assert.Contains(manifest.Notes, static n => n.Contains("No --provenance-dir", StringComparison.Ordinal));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    // ================================================================ fixture construction

    private static float SharedBorderU => Pm4TitiPlacementMath.ComputeTileBorderPlanes(1).Low;

    private static string CreateFixture(out string pm4Dir, out string provenanceDir)
    {
        string root = Path.Combine(
            AppContext.BaseDirectory,
            "pm4-ghost-inference-fixture-" + Guid.NewGuid().ToString("N"));
        pm4Dir = Path.Combine(root, "pm4");
        provenanceDir = Path.Combine(root, "provenance");
        Directory.CreateDirectory(pm4Dir);
        Directory.CreateDirectory(provenanceDir);

        // The real tile has a root ADT; the ghost tile has none.
        File.WriteAllBytes(Path.Combine(pm4Dir, $"{MapStem}_0_0.adt"), []);

        Pm4MasteredTile realTile = BuildRealTile();
        Pm4MasteredTile ghostTile = BuildGhostTile();

        string realPm4Path = Path.Combine(pm4Dir, $"{MapStem}_0_0.pm4");
        string ghostPm4Path = Path.Combine(pm4Dir, $"{MapStem}_0_1.pm4");
        File.WriteAllBytes(realPm4Path, Pm4BinaryWriter.WriteMastered(realTile));
        File.WriteAllBytes(ghostPm4Path, Pm4BinaryWriter.WriteMastered(ghostTile));

        File.WriteAllText(
            Path.Combine(provenanceDir, Path.GetFileName(realPm4Path) + ".provenance.json"),
            JsonSerializer.Serialize(realTile.Provenance, ProvenanceJsonOptions));
        File.WriteAllText(
            Path.Combine(provenanceDir, Path.GetFileName(ghostPm4Path) + ".provenance.json"),
            JsonSerializer.Serialize(ghostTile.Provenance, ProvenanceJsonOptions));

        return root;
    }

    private static Pm4MasteredTile BuildRealTile()
    {
        float border = SharedBorderU;
        Vector3[] msvt =
        [
            new(border, 150f, 49f),
            new(border, 250f, 49f),
            new(border - 5f, 200f, 49f),
        ];

        Pm4GenerationMsur[] msur =
        [
            new(
                GroupKey: 0x12,
                IndexCount: 3,
                AttributeMask: 0,
                Padding: 0,
                Normal: new Vector3(0f, 0f, -1f),
                Height: 49f,
                MsviFirstIndex: 0,
                MscnRefIndex: 0,
                PackedParams: BitConverter.SingleToUInt32Bits(49f)),
        ];

        Pm4SurfaceProvenance[] provenance =
        [
            new(
                AssetKind: "WMO",
                ModelPath: SharedModelPath,
                UniqueId: SharedUniqueId,
                Position: new Vector3(10f, 20f, 49f),
                RotationDegrees: Vector3.Zero,
                Scale: 1f,
                WorldBoundsMin: new Vector3(0f, 0f, 40f),
                WorldBoundsMax: new Vector3(100f, 100f, 60f),
                PlacementZ: 49f,
                SourceTileX: 0,
                SourceTileY: 0,
                MsurIndex: 0,
                SurfaceClass: 0x12),
        ];

        return new Pm4MasteredTile(
            Version: 0x30u,
            TileFileX: 0,
            TileFileY: 0,
            Mshd: new Pm4GenerationMshd(0, 1, 0, 0, 0, 0, 0, 0),
            Mprl: [],
            Mprr:
            [
                Pm4MprrNode16.Leaf(0, 0, 0x03, Pm4MprrNode16.DryLiquidSentinel, 0, 0, 255, 255),
                Pm4MprrNode16.Leaf(0, 0, 0x09, 82, 256, 0, 511, 255),
            ],
            DestructibleBuildings: [],
            Mspv: [],
            Mspi: [],
            Mscn: [new Vector3(border, 200f, 49f)],
            Mslk: [],
            Msvt: msvt,
            Msvi: [0u, 1u, 2u],
            Msur: msur,
            Mdos: [],
            Mdsf: [],
            Provenance: provenance);
    }

    private static Pm4MasteredTile BuildGhostTile()
    {
        float border = SharedBorderU;
        Vector3[] msvt =
        [
            // Surface 0 reaches the u_low border (shared with the real tile at y=0).
            new(border, 100f, 50f),
            new(border, 110f, 50f),
            new(border + 5f, 105f, 50f),
            // Surface 1 is interior.
            new(border + 100f, 100f, 60f),
            new(border + 110f, 100f, 60f),
            new(border + 105f, 110f, 60f),
        ];

        Vector3[] mspv =
        [
            new(border, 100f, 49.8f),
            new(border, 110f, 50.2f),
            new(border + 5f, 105f, 50.0f),
        ];

        Pm4GenerationMsur[] msur =
        [
            new(
                GroupKey: 0x12,
                IndexCount: 3,
                AttributeMask: 2,
                Padding: 0,
                Normal: new Vector3(0f, 0f, -1f),
                Height: 50f,
                MsviFirstIndex: 0,
                MscnRefIndex: 0,
                PackedParams: BitConverter.SingleToUInt32Bits(50f)),
            new(
                GroupKey: 0x12,
                IndexCount: 3,
                AttributeMask: 1,
                Padding: 0,
                Normal: new Vector3(0f, 0f, -1f),
                Height: 60f,
                MsviFirstIndex: 3,
                MscnRefIndex: 2,
                PackedParams: BitConverter.SingleToUInt32Bits(60f)),
        ];

        Pm4GenerationMslk[] mslk =
        [
            // Resolved cross-tile link to the real tile's MSUR[0], with a portal.
            new(0x02, 0, 0, 0, 0, 3, RealTileId, 0, 0),
            // Dangling: target tile does not exist in the corpus.
            new(0x02, 0, 0, 1, 3, 3, 0xFFFF_0505u, 0, 0),
            // Dangling: target tile exists but RefIndex is out of range.
            new(0x02, 0, 0, 2, 6, 3, RealTileId, 99, 0),
        ];

        Pm4GenerationMprl[] mprl =
        [
            new(
                Unk00: 0,
                Unk02: -1,
                Unk04: 0,
                Unk06: 0x8000,
                Position: new Vector3(200f, 48f, border + 0.05f),
                Unk14: -1,
                Unk16: 0x3FFF),
        ];

        Pm4SurfaceProvenance[] provenance =
        [
            new(
                AssetKind: "WMO",
                ModelPath: SharedModelPath,
                UniqueId: SharedUniqueId,
                Position: new Vector3(10f, 20f, 50f),
                RotationDegrees: Vector3.Zero,
                Scale: 1f,
                WorldBoundsMin: new Vector3(0f, 0f, 45f),
                WorldBoundsMax: new Vector3(100f, 100f, 65f),
                PlacementZ: 50f,
                SourceTileX: 0,
                SourceTileY: 1,
                MsurIndex: 0,
                SurfaceClass: 0x12),
            new(
                AssetKind: "M2",
                ModelPath: "World\\Doodad\\ghost_only.m2",
                UniqueId: 2002u,
                Position: new Vector3(30f, 40f, 50f),
                RotationDegrees: Vector3.Zero,
                Scale: 1f,
                WorldBoundsMin: new Vector3(20f, 30f, 45f),
                WorldBoundsMax: new Vector3(40f, 50f, 55f),
                PlacementZ: 50f,
                SourceTileX: 0,
                SourceTileY: 1,
                MsurIndex: 1,
                SurfaceClass: 0x03),
        ];

        return new Pm4MasteredTile(
            Version: 0x30u,
            TileFileX: 0,
            TileFileY: 1,
            Mshd: new Pm4GenerationMshd(0, 1, 0, 0, 0, 0, 0, 0),
            Mprl: mprl,
            Mprr:
            [
                Pm4MprrNode16.Leaf(0, 1, 0x03, Pm4MprrNode16.DryLiquidSentinel, 0, 0, 255, 255),
                Pm4MprrNode16.Leaf(0, 0, 0x09, 80, 256, 0, 511, 511),
            ],
            DestructibleBuildings: [],
            Mspv: mspv,
            Mspi: [0u, 1u, 2u, 0u, 1u, 2u, 0u, 1u, 2u],
            Mscn:
            [
                new Vector3(border, 100f, 50f),
                new Vector3(border + 105f, 105f, 60f),
                new Vector3(border, 105f, 50f),
                new Vector3(border + 2f, 105f, 50f),
            ],
            Mslk: mslk,
            Msvt: msvt,
            Msvi: [0u, 1u, 2u, 3u, 4u, 5u],
            Msur: msur,
            Mdos: [],
            Mdsf: [],
            Provenance: provenance);
    }
}
