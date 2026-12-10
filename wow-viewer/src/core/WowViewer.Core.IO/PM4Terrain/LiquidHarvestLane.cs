using System.Buffers.Binary;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Liquids;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.PM4Terrain;

/// <summary>Winning source for the T019 liquid field group.</summary>
public enum LiquidHarvestSource
{
    OriginalDevelopment,
    Donor,
    None,
}

/// <summary>
/// One read-only era-aware MH2O/MCLQ candidate. The payload carries the winning source's native
/// liquid bytes — a 3.0.1 donor's MCLQ is never silently rewritten to 3.3.5 MH2O. Conversion is
/// recorded as evidence through <see cref="LiquidConverter"/> but no surface is fabricated.
/// </summary>
public sealed record LiquidHarvestCandidate(
    string Tile,
    LiquidHarvestSource Source,
    string Decision,
    FieldHarvestEvidence Evidence,
    byte[] Payload,
    string PayloadSha256,
    string Era,
    int InstanceCount,
    int ConvertibleMclqInstances,
    int OriginalScore,
    int DonorScore,
    string GuideSource,
    string? GuideHash,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Epic 311 T019 (US1): harvests liquid from original development first, donor second, with PM4
/// leaf / WL* / Museum partial chunks recorded as guides only. Reuses <see cref="Mh2oChunk"/>,
/// <see cref="MclqChunk"/> and <see cref="LiquidConverter"/>; no writer call and no output ADT.
/// </summary>
public static class LiquidHarvestLane
{
    public sealed record LiquidSignal(
        string Era,
        byte[]? Mh2oPayload,
        IReadOnlyList<(int Index, byte[] Bytes)> MclqBlobs,
        int InstanceCount,
        int ConvertibleMclqInstances)
    {
        public int Score => InstanceCount + MclqBlobs.Count;
        public static readonly LiquidSignal Empty = new("none", null, [], 0, 0);
    }

    public static LiquidHarvestCandidate Harvest(
        FieldHarvestResolution resolution,
        string? museumAdtPath,
        string? guideDirectory)
    {
        var warnings = new List<string>();
        LiquidSignal original = ReadSignal(resolution.OriginalAdtPath, warnings);
        LiquidSignal donor = ReadSignal(resolution.DonorAdtPath, warnings);

        LiquidHarvestSource source;
        LiquidSignal winner;
        string decision;
        FieldHarvestEvidence evidence;

        if (original.Score > 0 && donor.Score > original.Score)
        {
            source = LiquidHarvestSource.Donor;
            winner = donor;
            decision = "donor-wins-strictly-more-complete";
            evidence = resolution.DonorEvidence;
        }
        else if (original.Score > 0)
        {
            source = LiquidHarvestSource.OriginalDevelopment;
            winner = original;
            decision = "kept-original-present";
            evidence = resolution.OriginalEvidence;
        }
        else if (donor.Score > 0)
        {
            source = LiquidHarvestSource.Donor;
            winner = donor;
            decision = "filled-missing-from-donor";
            evidence = resolution.DonorEvidence;
        }
        else
        {
            source = LiquidHarvestSource.None;
            winner = LiquidSignal.Empty;
            decision = "no-liquid-signal";
            evidence = resolution.OriginalEvidence with
            {
                Reason = "neither original nor donor carries MH2O/MCLQ; no surface fabricated"
            };
        }

        (string guideSource, string? guideHash) = ReadGuide(museumAdtPath, guideDirectory, warnings);
        evidence = evidence with
        {
            Reason = $"{evidence.Reason}; guide: {guideSource}"
        };

        byte[] payload = Serialize(winner);
        return new LiquidHarvestCandidate(
            resolution.Tile,
            source,
            decision,
            evidence,
            payload,
            FieldHarvestPayload.Sha256(payload),
            winner.Era,
            winner.InstanceCount,
            winner.ConvertibleMclqInstances,
            original.Score,
            donor.Score,
            guideSource,
            guideHash,
            warnings);
    }

    /// <summary>
    /// Reads the native liquid format from one ADT. MH2O is parsed through <see cref="Mh2oChunk"/>;
    /// when absent, per-MCNK MCLQ payloads are parsed through <see cref="MclqChunk"/> and checked
    /// for convertibility with <see cref="LiquidConverter.MclqToMh2o"/>.
    /// </summary>
    public static LiquidSignal ReadSignal(string? path, List<string> warnings)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            return LiquidSignal.Empty;

        try
        {
            byte[] bytes = File.ReadAllBytes(path);
            using var stream = new MemoryStream(bytes, writable: false);
            MapFileSummary summary = MapFileSummaryReader.Read(stream, path);

            byte[]? mh2o = MapSummaryReaderCommon.ReadChunkPayload(stream, summary, MapChunkIds.Mh2o);
            if (mh2o is { Length: >= 256 * 12 })
            {
                Mh2oChunk parsed = Mh2oChunk.Parse(mh2o);
                return new LiquidSignal("MH2O", mh2o, [], parsed.Instances.Count, 0);
            }

            var blobs = new List<(int Index, byte[] Bytes)>();
            int convertible = 0;
            int chunkIndex = 0;
            foreach (MapChunkLocation chunk in summary.Chunks.Where(static c => c.Id == MapChunkIds.Mcnk))
            {
                byte[] payload = MapSummaryReaderCommon.ReadChunkPayload(stream, chunk);
                if (payload.Length < 0x6C)
                {
                    chunkIndex++;
                    continue;
                }

                uint flags = BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(0, 4));
                int sizeMclq = BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(0x64, 4));
                int ofsLiquid = BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(0x68, 4));
                if (sizeMclq > 0 && ofsLiquid >= 0x80 && ofsLiquid + sizeMclq <= payload.Length)
                {
                    byte[] raw = payload.AsSpan(ofsLiquid, sizeMclq).ToArray();
                    MclqLiquidType type = LiquidConverter.GetLiquidTypeFromMcnkFlags(flags);
                    MclqChunk? mclq = MclqChunk.Parse(raw, type);
                    if (mclq is not null)
                    {
                        blobs.Add((chunkIndex, raw));
                        if (LiquidConverter.MclqToMh2o(mclq, type, chunkIndex) is not null)
                            convertible++;
                    }
                }
                chunkIndex++;
            }

            return blobs.Count > 0
                ? new LiquidSignal("MCLQ", null, blobs, 0, convertible)
                : LiquidSignal.Empty;
        }
        catch (Exception ex)
        {
            warnings.Add($"liquid: could not read '{path}' ({ex.GetType().Name}: {ex.Message})");
            return LiquidSignal.Empty;
        }
    }

    /// <summary>Framed native payload: magic, era code, then the source's actual liquid bytes.</summary>
    public static byte[] Serialize(LiquidSignal signal)
        => FieldHarvestPayload.Build("LQ19", writer =>
        {
            writer.Write(signal.Era switch
            {
                "MH2O" => 1,
                "MCLQ" => 2,
                _ => 0,
            });
            if (signal.Era == "MH2O")
            {
                FieldHarvestPayload.WriteBlob(writer, signal.Mh2oPayload);
                writer.Write(signal.InstanceCount);
            }
            else if (signal.Era == "MCLQ")
            {
                writer.Write(signal.MclqBlobs.Count);
                foreach ((int index, byte[] raw) in signal.MclqBlobs)
                {
                    writer.Write(index);
                    FieldHarvestPayload.WriteBlob(writer, raw);
                }
            }
        });

    private static (string Source, string? Hash) ReadGuide(
        string? museumAdtPath, string? guideDirectory, List<string> warnings)
    {
        string? museumHash = null;
        if (!string.IsNullOrWhiteSpace(museumAdtPath) && File.Exists(museumAdtPath))
        {
            try
            {
                using var stream = File.OpenRead(museumAdtPath);
                MapFileSummary summary = MapFileSummaryReader.Read(stream, museumAdtPath);
                byte[]? payload = MapSummaryReaderCommon.ReadChunkPayload(stream, summary, MapChunkIds.Mh2o);
                if (payload is { Length: > 0 })
                    museumHash = FieldHarvestPayload.Sha256(payload);
            }
            catch (Exception ex)
            {
                warnings.Add($"liquid: Museum guide unreadable ({ex.GetType().Name}: {ex.Message})");
            }
        }

        int pm4 = guideDirectory is not null && Directory.Exists(guideDirectory)
            ? Directory.GetFiles(guideDirectory, "*.pm4").Length
            : 0;
        int wl = guideDirectory is not null && Directory.Exists(guideDirectory)
            ? Directory.GetFiles(guideDirectory, "WL*").Length
            : 0;

        string source = $"Museum MH2O guide={(museumHash is null ? "absent" : museumHash)}, "
                        + $"PM4 leaves={pm4}, WL* files={wl} (guides never win)";
        return (source, museumHash);
    }
}
