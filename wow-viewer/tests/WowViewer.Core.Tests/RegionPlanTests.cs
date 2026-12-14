using System.Text.Json;
using WowViewer.Core.IO.Maps;

namespace WowViewer.Core.Tests;

/// <summary>
/// T004: the Spec 317 chunk-assignment plan loads from its JSON mirror and the writer's plan
/// validation enforces full chunk coverage and the >=4x4 donor-patch rule (ADR 317 D12-D13).
/// </summary>
public sealed class RegionPlanTests
{
    [Fact]
    public void ValidatePlanAcceptsFullCoverageWithAValidPatch()
    {
        RegionPlan plan = BuildPlan(donorChunks: 16, patchExtent: 4, patchDetail: 2, assignmentDetail: 2);
        Assert.Empty(ContiguousRegionWriter.ValidatePlan(plan));
    }

    [Fact]
    public void ValidatePlanNamesMissingChunks()
    {
        RegionPlan plan = BuildPlan(donorChunks: 0, patchExtent: 4, patchDetail: 2, assignmentDetail: 2, chunkCount: 255);
        IReadOnlyList<string> failures = ContiguousRegionWriter.ValidatePlan(plan);
        Assert.Contains(failures, failure => failure.StartsWith("missing_chunks:0_0:1", StringComparison.Ordinal));
    }

    [Fact]
    public void ValidatePlanRejectsAPatchSmallerThanFourByFour()
    {
        RegionPlan plan = BuildPlan(donorChunks: 16, patchExtent: 3, patchDetail: 2, assignmentDetail: 2);
        IReadOnlyList<string> failures = ContiguousRegionWriter.ValidatePlan(plan);
        Assert.Contains(failures, failure => failure.StartsWith("patch_too_small", StringComparison.Ordinal));
    }

    [Fact]
    public void ValidatePlanRejectsADetailClassMismatch()
    {
        RegionPlan plan = BuildPlan(donorChunks: 16, patchExtent: 4, patchDetail: 3, assignmentDetail: 1);
        IReadOnlyList<string> failures = ContiguousRegionWriter.ValidatePlan(plan);
        Assert.Contains(failures, failure => failure.StartsWith("detail_class_mismatch", StringComparison.Ordinal));
    }

    [Fact]
    public void ValidatePlanRejectsADonorChunkWithoutAPatch()
    {
        RegionPlan plan = BuildPlan(donorChunks: 16, patchExtent: 4, patchDetail: 2, assignmentDetail: 2, patchId: null);
        IReadOnlyList<string> failures = ContiguousRegionWriter.ValidatePlan(plan);
        Assert.Contains(failures, failure => failure.StartsWith("donor_without_patch", StringComparison.Ordinal));
    }

    [Fact]
    public void LoadReadsTheJsonMirror()
    {
        string work = NewWorkDirectory();
        try
        {
            string path = Path.Combine(work, "region-plan.json");
            var payload = new
            {
                assignments = new[]
                {
                    new
                    {
                        tile_x = 0, tile_y = 0, chunk = 0, source = "donor",
                        donor_ref = "3_0_1_8303/Azeroth/1_1/0", transform = "identity",
                        z_scale = 1.0f, z_offset = 0.0f, detail_class = 2, confidence = 0.9f,
                        patch_id = "patch/run/0",
                    },
                },
                patches = new[]
                {
                    new
                    {
                        patch_id = "patch/run/0", tile_x = 0, tile_y = 0,
                        chunk_mask_base64 = Convert.ToBase64String(new byte[32]),
                        min_extent_chunks = 4, detail_class = 2, mae_yd = 1.5f,
                    },
                },
            };
            File.WriteAllText(path, JsonSerializer.Serialize(payload));

            RegionPlan plan = RegionPlan.Load(path);

            Assert.Single(plan.Assignments);
            Assert.Single(plan.Patches);
            Assert.Equal(ChunkSource.Donor, plan.Assignments[0].Source);
            Assert.Equal("patch/run/0", plan.Assignments[0].PatchId);
            Assert.Equal(32, plan.Patches[0].ChunkMask.Length);
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    private static RegionPlan BuildPlan(
        int donorChunks,
        int patchExtent,
        int patchDetail,
        int assignmentDetail,
        int chunkCount = 256,
        string? patchId = "patch/run/0")
    {
        var assignments = new List<ChunkAssignment>(chunkCount);
        for (int chunk = 0; chunk < chunkCount; chunk++)
        {
            bool isDonor = chunk < donorChunks;
            assignments.Add(new ChunkAssignment(
                0, 0, chunk,
                isDonor ? ChunkSource.Donor : ChunkSource.Estimate,
                isDonor ? "3_0_1_8303/Azeroth/1_1/0" : null,
                isDonor ? "identity" : null,
                isDonor ? 1.0f : null,
                isDonor ? 0.0f : null,
                assignmentDetail,
                0.9f,
                isDonor ? patchId : null));
        }

        var patches = new List<DonorPatch>
        {
            new("patch/run/0", 0, 0, new byte[32], patchExtent, patchDetail, 1.5f),
        };

        return new RegionPlan { Assignments = assignments, Patches = patches };
    }

    private static string NewWorkDirectory()
    {
        string path = Path.Combine(Path.GetTempPath(), "wowviewer-317-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }
}
