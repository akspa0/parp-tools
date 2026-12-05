using System.Security.Cryptography;

namespace WowViewer.Core.IO.PM4Investigation;

/// <summary>Role an input plays in a Spec 305 source/topology receipt.</summary>
public enum SourceRole
{
    Pm4Classification,
    Pm4LiquidHeight,
    Pm4Contact,
    NativeAdtHeight,
    WdlHeight,
    MprlFallbackHeight,
    PlacementGroundTruth,
    MinimapReference
}

public enum SourceAvailability
{
    Present,
    Missing,
    Stale,
    Unavailable
}

/// <summary>
/// Identifies an input by content. A missing source is a recorded condition, never silently
/// substituted with an alternate root (Spec 305 research.md §1).
/// </summary>
public sealed record SourceAsset(
    string LogicalName,
    string ResolvedPath,
    string Sha256,
    long LengthBytes,
    SourceRole Role,
    SourceAvailability Availability,
    string BuildIdentity)
{
    public static SourceAsset FromFile(string rootDirectory, string relativePath, SourceRole role, string buildIdentity)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(rootDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(relativePath);

        string normalized = relativePath.Replace('\\', '/');
        string fullPath = Path.Combine(rootDirectory, normalized.Replace('/', Path.DirectorySeparatorChar));
        if (!File.Exists(fullPath))
        {
            return new SourceAsset(
                Path.GetFileName(normalized), normalized, string.Empty, 0,
                role, SourceAvailability.Missing, buildIdentity);
        }

        byte[] bytes = File.ReadAllBytes(fullPath);
        return new SourceAsset(
            Path.GetFileName(normalized),
            normalized,
            Convert.ToHexString(SHA256.HashData(bytes)),
            bytes.Length,
            role,
            SourceAvailability.Present,
            buildIdentity);
    }
}
