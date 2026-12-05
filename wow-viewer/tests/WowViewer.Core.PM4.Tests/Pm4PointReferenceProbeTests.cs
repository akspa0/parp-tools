using System.Numerics;
using WowViewer.Core.PM4.Models;
using WowViewer.Core.PM4.Research;
using WowViewer.Core.PM4.Services;

namespace WowViewer.Core.PM4.Tests;

public sealed class Pm4PointReferenceProbeTests
{
    [Fact]
    public void ATruePointOnSharedBoundaryBeatsWrongIndexAndWrongStreamCandidates()
    {
        var input = File();
        var result = Pm4PointReferenceProbe.Analyze([input]);
        var real = Assert.Single(result.PointRows, r => r.Candidate == "source-MSCN");
        Assert.Equal(2, real.BothBoundariesTight);
        Assert.Equal(0, Assert.Single(result.PointRows, r => r.Candidate == "source-MSCN-plus-1-control").BothBoundariesTight);
        Assert.Equal(0, Assert.Single(result.PointRows, r => r.Candidate == "source-MSVT").BothBoundariesTight);
        Assert.Equal(2, Assert.Single(result.SubtypeRows, r => r.Hypothesis == "source-zero-based").MatchesOtherBoundary);
        Assert.Equal(0, Assert.Single(result.SubtypeRows, r => r.Hypothesis == "source-shift-1-control").MatchesOtherBoundary);
    }

    [Fact]
    public void PointOnSegmentInteriorIsRecognizedWithoutBeingMistakenForVertexOrCentroid()
    {
        var real = Assert.Single(Pm4PointReferenceProbe.Analyze([File()]).PointRows, r => r.Candidate == "source-MSCN");
        Assert.Equal(0, real.SourceVertexTight);
        Assert.Equal(0, real.SourceCentroidTight);
        Assert.Equal(2, real.SourceBoundaryTight);
    }

    [Fact]
    public void MissingAddressedTileDoesNotEraseSourcePointMeasurementOrInventTargetContact()
    {
        var input = File();
        input = input with { Document = input.Document with { KnownChunks = input.Document.KnownChunks with
        {
            Mslk = input.Document.KnownChunks.Mslk.Select(l => l with { LinkId = 0xFFFF0909 }).ToArray(),
        } } };
        var result = Pm4PointReferenceProbe.Analyze([input]);
        var real = Assert.Single(result.PointRows, r => r.Candidate == "source-MSCN");
        Assert.Equal(2, result.MissingTargetLinks);
        Assert.Equal(2, real.SourceBoundaryTight);
        Assert.Equal(0, real.TargetAvailable);
        Assert.Equal(0, real.BothBoundariesTight);
    }

    [Fact]
    public void InvalidSubtypeIsCountedRatherThanModuloMappedToAnEdge()
    {
        var input = File();
        input = input with { Document = input.Document with { KnownChunks = input.Document.KnownChunks with
        {
            Mslk = input.Document.KnownChunks.Mslk.Select(l => l with { Subtype = 255 }).ToArray(),
        } } };
        Assert.All(Pm4PointReferenceProbe.Analyze([input]).SubtypeRows, r => Assert.Equal(0, r.ValidOrdinal));
    }

    [Fact]
    public void SelectedEdgeVerticalPlaneSupportsConnectionGeometryWithoutInventingHeightContact()
    {
        var input = File();
        input = input with { Document = input.Document with { KnownChunks = input.Document.KnownChunks with
        {
            Mslk = input.Document.KnownChunks.Mslk.Select(l => l with { TypeFlags = 2, MspiFirstIndex = 0, MspiIndexCount = 4 }).ToArray(),
            Mspv = [new(2, 0, 5), new(0, 2, 5), new(0, 2, 10), new(2, 0, 10)],
            Mspi = [0, 1, 2, 3],
        } } };
        var result = Pm4PointReferenceProbe.Analyze([input], includePointCandidates: false);
        var real = Assert.Single(result.SubtypeRows, r => r.Hypothesis == "source-zero-based");
        Assert.Empty(result.PointRows);
        Assert.Equal(2, real.AuxiliaryInSelectedVerticalPlane);
        Assert.Equal(0, real.EndpointsOnAuxiliaryBoundary);
        Assert.Equal(0, Assert.Single(result.SubtypeRows, r => r.Hypothesis == "source-shift-1-control").AuxiliaryInSelectedVerticalPlane);
    }

    [Fact]
    public void MprrBlock16_ClassifiesLeafInternalAndFlaggedVariant()
    {
        Assert.Equal(
            MprrBlockKind.Leaf,
            MprrBlock16.Classify(10, 0x0302, 0xFFFF, 0, 1, 2, 3, 4, blockCount: 100));
        Assert.Equal(
            MprrBlockKind.InternalQuadtree,
            MprrBlock16.Classify(0, 0, 1, 0, 2, 0, 3, 0, blockCount: 100));
        Assert.Equal(
            MprrBlockKind.FlaggedVariant,
            MprrBlock16.Classify(0, 0x0900, 0x1234, 0, 1, 2, 3, 4, blockCount: 100));
        Assert.Equal(
            MprrBlockKind.Unclassified,
            MprrBlock16.Classify(0, 0, 100, 0, 2, 0, 3, 0, blockCount: 100));

        var leaf = new MprrBlock16(0, 10, 0x0302, 0xFFFF, 0, 1, 2, 3, 4, MprrBlockKind.Leaf);
        Assert.True(leaf.IsLeaf);
        Assert.Equal(10, leaf.MprlFirstIndex);
        Assert.Equal(2, leaf.MprlCount);
        Assert.Equal(0x03, leaf.HighFlags);
        Assert.True(leaf.BoundsOrdered);

        var internalNode = new MprrBlock16(1, 0, 0, 1, 0, 2, 0, 3, 0, MprrBlockKind.InternalQuadtree);
        Assert.True(internalNode.IsInternalQuadtree);
        Assert.Equal([0, 1, 2, 3], internalNode.ChildBlockIndices);

        var flagged = new MprrBlock16(2, 0, 0x0900, 0x1234, 0, 1, 2, 3, 4, MprrBlockKind.FlaggedVariant);
        Assert.True(flagged.IsLeaf);
        Assert.True(flagged.IsLiquid);
        Assert.Equal(0x1234, flagged.LiquidHeightQuarterYards);
    }

    [Fact]
    public void MprrBlocks_OnRealDevelopmentChunks_AreOrdered512LeavesAndValidInternalPointers()
    {
        string directory = Pm4TestPaths.DevelopmentDirectoryPath;
        if (!Directory.Exists(directory))
            return;

        int filesWithMprr = 0;
        long leaves = 0, orderedLeaves = 0, leavesInGrid = 0;
        long internalNodes = 0, validPointers = 0, totalPointers = 0;

        foreach (string path in Directory.EnumerateFiles(directory, "*.pm4"))
        {
            IReadOnlyList<MprrBlock16> blocks = Pm4MprrAnalyzer.ParseFile(path);
            if (blocks.Count == 0)
                continue;

            filesWithMprr++;
            foreach (MprrBlock16 block in blocks)
            {
                if (block.IsLeaf)
                {
                    leaves++;
                    if (block.BoundsOrdered)
                        orderedLeaves++;
                    if (block.MaxX < 512 && block.MaxY < 512)
                        leavesInGrid++;
                }
                else if (block.IsInternalQuadtree)
                {
                    internalNodes++;
                    foreach (int child in block.ChildBlockIndices)
                    {
                        totalPointers++;
                        if (child >= 0 && child < blocks.Count)
                            validPointers++;
                    }
                }
            }
        }

        Assert.True(filesWithMprr > 0, "No development PM4 files with MPRR were found.");
        Assert.True(leaves > 0, "No MPRR leaf blocks were parsed.");
        Assert.Equal(leaves, orderedLeaves);
        Assert.Equal(leaves, leavesInGrid);
        Assert.True(internalNodes > 0, "No MPRR internal quadtree nodes were parsed.");
        Assert.Equal(totalPointers, validPointers);
    }

    [Fact]
    public void Pd4ResearchReader_ReadsRealPd4FilesWithSwappedMsvtCoordinates()
    {
        string directory = Path.GetFullPath(Path.Combine(
            Pm4TestPaths.DevelopmentDirectoryPath,
            "..", "..", "..", "..", "pd4"));
        if (!Directory.Exists(directory))
            return;

        string[] files = Directory.GetFiles(directory, "*.pd4");
        Assert.Equal(2, files.Length);

        foreach (string path in files)
        {
            Pd4ResearchDocument document = Pd4ResearchReader.ReadFile(path);
            Assert.Equal(48u, document.Version);
            Assert.NotEmpty(document.KnownChunks.Msvt);
            Assert.NotEmpty(document.KnownChunks.Msur);
            Assert.NotEmpty(document.KnownChunks.Mslk);
            Assert.NotEmpty(document.KnownChunks.Mscn);
        }
    }

    [Fact]
    public void Pm4CrossTileLinkTarget_CarriesTargetTileAndSurface()
    {
        var target = new Pm4CrossTileLinkTarget(12, 34, 56);
        Assert.Equal(12, target.TargetTileX);
        Assert.Equal(34, target.TargetTileY);
        Assert.Equal(56, target.TargetMsurIndex);
    }

    private static Pm4MapAuditInput File()
    {
        Vector3[] points = [new(0, 0, 0), new(2, 0, 0), new(0, 2, 0), new(2, 0, 0), new(2, 2, 0), new(0, 2, 0)];
        var surfaces = new Pm4MsurEntry[] { new(0, 3, 1, 0, Vector3.UnitZ, 0, 0, 0, 0), new(0, 3, 1, 0, Vector3.UnitZ, 0, 3, 1, 0) };
        var links = new Pm4MslkEntry[] { new(1, 1, 0, 0, -1, 0, 0xFFFF0201, 1, 0x8000), new(1, 2, 0, 0, -1, 0, 0xFFFF0201, 0, 0x8000) };
        var chunks = new Pm4KnownChunkSet(null, links, [], [], points, [0, 1, 2, 3, 4, 5], surfaces,
            [new(1, 1, 0), new(100, 100, 100)], [], [], null, [], [], [], []);
        return new Pm4MapAuditInput("development_01_02.pm4", new Pm4ResearchDocument("synthetic", 2, [], chunks, []));
    }
}
