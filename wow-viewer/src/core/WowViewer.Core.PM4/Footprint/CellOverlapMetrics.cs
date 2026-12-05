namespace WowViewer.Core.PM4.Footprint;

/// <summary>Cell-level precision, recall and overlap with explicit support counts.</summary>
public sealed record CellMetrics(
    double Precision,
    double Recall,
    double Overlap,
    int PredictedCells,
    int ActualCells,
    int Intersection)
{
    public static CellMetrics Empty => new(0, 0, 0, 0, 0, 0);
}

public static class CellOverlapMetrics
{
    public static CellMetrics Compute(bool[,] predicted, bool[,] actual)
    {
        ArgumentNullException.ThrowIfNull(predicted);
        ArgumentNullException.ThrowIfNull(actual);
        if (predicted.GetLength(0) != actual.GetLength(0) || predicted.GetLength(1) != actual.GetLength(1))
            throw new ArgumentException("Masks must have identical dimensions.", nameof(actual));

        int p = 0, a = 0, both = 0;
        int rows = predicted.GetLength(0), cols = predicted.GetLength(1);
        for (int y = 0; y < rows; y++)
        {
            for (int x = 0; x < cols; x++)
            {
                bool pm = predicted[y, x], am = actual[y, x];
                if (pm) p++;
                if (am) a++;
                if (pm && am) both++;
            }
        }

        double precision = p == 0 ? 0 : (double)both / p;
        double recall = a == 0 ? 0 : (double)both / a;
        int union = p + a - both;
        double overlap = union == 0 ? 0 : (double)both / union;
        return new CellMetrics(precision, recall, overlap, p, a, both);
    }
}
