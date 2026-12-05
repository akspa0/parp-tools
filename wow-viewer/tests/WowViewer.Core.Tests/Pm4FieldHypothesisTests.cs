using WowViewer.Core.PM4.Research;

namespace WowViewer.Core.Tests;

/// <summary>Spec 305 US2 field-hypothesis trace, control and disposition tests.</summary>
public sealed class Pm4FieldHypothesisTests
{
    [Fact]
    public void TraceFileProducesAttributableObservationsOnRealFixture()
    {
        string? root = FindRoot();
        if (root is null) return;

        string pm4 = Path.Combine(root, "test_data", "development", "World", "Maps", "development", "development_14_50.pm4");
        if (!File.Exists(pm4)) return;

        IReadOnlyList<FieldObservation> observations = FieldTraceService.TraceFile(pm4, "14_50", "TESTDIGEST");
        Assert.NotEmpty(observations);

        Assert.Contains(observations, o => o.HypothesisId == "H-01" && o.Kind == ObservationKind.Classification && o.Notes.Contains("MPRR+"));
        Assert.Contains(observations, o => o.HypothesisId == "H-02" && o.Kind == ObservationKind.Classification);
        Assert.Contains(observations, o => o.HypothesisId == "H-03" && o.Kind == ObservationKind.RawByte && o.Notes.StartsWith("MPRL+"));
        Assert.Contains(observations, o => o.HypothesisId == "H-04" && o.Kind == ObservationKind.RawByte && o.Notes.StartsWith("MSLK+"));
        Assert.Contains(observations, o => o.HypothesisId == "H-05" && o.Kind == ObservationKind.RawByte && o.Notes.StartsWith("MSCN+"));
        Assert.All(observations, o => Assert.Equal("TESTDIGEST", o.SourceDigest));
    }

    [Fact]
    public void ControlSamplerIsDeterministicAndMarksHeldOut()
    {
        var observations = Enumerable.Range(0, 40)
            .Select(i => new FieldObservation("H-01", ObservationKind.Classification, "14_50", "D", i, i, null, null, false, false, $"n{i}"))
            .ToArray();

        var (trainA, heldA) = FieldControlSampler.Split(observations, 0.25, 305);
        var (trainB, heldB) = FieldControlSampler.Split(observations, 0.25, 305);

        Assert.Equal(trainA.Count, trainB.Count);
        Assert.Equal(heldA.Count, heldB.Count);
        Assert.Equal(10, heldA.Count);
        Assert.All(heldA, o => Assert.True(o.IsHeldOut));
        Assert.All(trainA, o => Assert.False(o.IsHeldOut));
        Assert.Equal(heldA.Select(o => o.Notes), heldB.Select(o => o.Notes));

        var shuffled = FieldControlSampler.ShuffledControl(observations, 305);
        Assert.All(shuffled, o => Assert.True(o.IsControl));
        Assert.All(shuffled, o => Assert.Equal(ObservationKind.NegativeControl, o.Kind));
    }

    [Fact]
    public void DispositionRequiresHeldOutControlAndElevationEvidence()
    {
        var h = new FieldHypothesis("H-01", "test", "0x03", "MPRR", "test", "test", "test", "set", HypothesisDisposition.Registered);

        var noControl = new[]
        {
            new FieldObservation("H-01", ObservationKind.Classification, "t", "d", 1, 2, null, null, true, false, "x")
        };
        Assert.Equal(HypothesisDisposition.Inconclusive, HypothesisDispositionService.Decide(h, noControl));

        var withControl = noControl.Append(noControl[0] with { IsHeldOut = false, IsControl = true, Kind = ObservationKind.NegativeControl }).ToArray();
        Assert.Equal(HypothesisDisposition.PredictiveOnly, HypothesisDispositionService.Decide(h, withControl));

        var withElevation = withControl.Append(new FieldObservation(
            "H-01", ObservationKind.InferredElevation, "t", "d", 1, 2, 42.5, "yards", true, false, "held-out Z")).ToArray();
        Assert.Equal(HypothesisDisposition.Decoded, HypothesisDispositionService.Decide(h, withElevation));
    }

    private static string? FindRoot()
    {
        DirectoryInfo? current = new(AppContext.BaseDirectory);
        while (current is not null)
        {
            if (File.Exists(Path.Combine(current.FullName, "WowViewer.slnx"))) return current.FullName;
            current = current.Parent;
        }
        return null;
    }
}
