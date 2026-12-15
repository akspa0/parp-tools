using WowViewer.Core.Maps;

namespace WowViewer.Core.IO.Maps;

/// <summary>
/// Transfers donor texturing (MTEX names + per-chunk MCLY layers + MCAL alpha) onto the chunks a
/// brush transfer wrote. <see cref="DonorBrushTransfer"/> deliberately preserves every non-mesh
/// byte, so a written chunk keeps the base tile's textures — which are absent on a blank base and
/// render gray. This step rebuilds the tile through <see cref="LkAdtReader"/>/<see cref="LkAdtWriter"/>,
/// replacing only the written chunks' texture fields and merging the donor's texture names into the
/// tile's MTEX table. Terrain, placements, liquid, MCCV and every other field round-trip unchanged.
/// </summary>
public static class DonorBrushTextureTransfer
{
    /// <summary>
    /// One donor chunk's texture payload. <see cref="LkMclyEntry.TextureId"/> values index
    /// <see cref="TextureNames"/>; the transfer remaps them into the target tile's MTEX table.
    /// </summary>
    public sealed record DonorChunkTexture(
        IReadOnlyList<LkMclyEntry> Layers, byte[]? AlphaData, IReadOnlyList<string> TextureNames);

    /// <summary>
    /// Rebuilds every tile that received a written match with the donor's texturing. Returns the
    /// number of chunks that received donor layers. A chunk whose donor texture cannot be resolved
    /// keeps its base texturing (never fabricated).
    /// </summary>
    public static int Apply(
        string outputRoot,
        IReadOnlyList<WdlTileSummary> tiles,
        IReadOnlyList<BrushTransferMatch> writtenMatches,
        Func<CellCandidate, DonorChunkTexture?> resolve)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(outputRoot);
        ArgumentNullException.ThrowIfNull(tiles);
        ArgumentNullException.ThrowIfNull(writtenMatches);
        ArgumentNullException.ThrowIfNull(resolve);

        var byTile = writtenMatches
            .GroupBy(m => (m.TargetX / 16, m.TargetY / 16))
            .ToDictionary(g => g.Key, g => g.ToArray());

        int textured = 0;
        foreach (var tile in tiles.OrderBy(t => t.TileY).ThenBy(t => t.TileX))
        {
            if (!byTile.TryGetValue((tile.TileX, tile.TileY), out var matches) || matches.Length == 0)
                continue;

            string file = $"development_{tile.TileX}_{tile.TileY}.adt";
            string path = Path.Combine(outputRoot, file);
            if (!File.Exists(path)) continue;

            LkAdtData adt = LkAdtReader.Read(File.ReadAllBytes(path), null, null, tile.TileX, tile.TileY);
            // Only rebuild a complete LK tile. A mixed-format (Alpha) base or a partial tile is left
            // untouched rather than risk a lossy rebuild.
            if (adt.Chunks.Count != 256) continue;
            if (adt.Chunks[0].Heights.Length != 145 || adt.Chunks[0].Normals.Length != 448) continue;

            var names = new List<string>(adt.TextureNames);
            var chunks = adt.Chunks.ToArray();
            bool changed = false;
            foreach (var match in matches)
            {
                DonorChunkTexture? texture = resolve(match.Candidate);
                if (texture is null || texture.Layers.Count == 0) continue;

                var remapped = new List<LkMclyEntry>(texture.Layers.Count);
                foreach (LkMclyEntry layer in texture.Layers)
                {
                    int donorId = (int)layer.TextureId;
                    string name = donorId >= 0 && donorId < texture.TextureNames.Count
                        ? texture.TextureNames[donorId] : string.Empty;
                    remapped.Add(layer with { TextureId = (uint)MergeName(names, name) });
                }

                int index = ((match.TargetY % 16) * 16) + (match.TargetX % 16);
                chunks[index] = WithTexture(chunks[index], remapped, texture.AlphaData);
                textured++;
                changed = true;
            }

            if (!changed) continue;

            var rebuilt = new LkAdtData
            {
                MapName = adt.MapName,
                TileX = adt.TileX,
                TileY = adt.TileY,
                TextureNames = names,
                ModelNames = adt.ModelNames,
                WorldModelNames = adt.WorldModelNames,
                ModelPlacements = adt.ModelPlacements,
                WorldModelPlacements = adt.WorldModelPlacements,
                Chunks = chunks,
                MhdrFlags = adt.MhdrFlags,
                MfboFlightBounds = adt.MfboFlightBounds,
            };
            File.WriteAllBytes(path, LkAdtWriter.Build(rebuilt));
        }

        return textured;
    }

    /// <summary>
    /// Applies donor textures to one already-written tile by chunk index. Returns the number of
    /// chunks textured. A chunk whose donor texture cannot be resolved keeps its base texturing.
    /// </summary>
    public static int ApplyTile(string path, IReadOnlyDictionary<int, DonorChunkTexture> textures)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(textures);
        if (!File.Exists(path)) return 0;
        LkAdtData adt = LkAdtReader.Read(File.ReadAllBytes(path), null, null, 0, 0);
        if (adt.Chunks.Count != 256) return 0;
        if (adt.Chunks[0].Heights.Length != 145 || adt.Chunks[0].Normals.Length != 448) return 0;

        var names = new List<string>(adt.TextureNames);
        var chunks = adt.Chunks.ToArray();
        int applied = 0;
        foreach ((int index, DonorChunkTexture texture) in textures)
        {
            if ((uint)index >= (uint)chunks.Length || texture.Layers.Count == 0) continue;
            var remapped = new List<LkMclyEntry>(texture.Layers.Count);
            foreach (LkMclyEntry layer in texture.Layers)
            {
                int donorId = (int)layer.TextureId;
                string name = donorId >= 0 && donorId < texture.TextureNames.Count
                    ? texture.TextureNames[donorId] : string.Empty;
                remapped.Add(layer with { TextureId = (uint)MergeName(names, name) });
            }
            chunks[index] = WithTexture(chunks[index], remapped, texture.AlphaData);
            applied++;
        }
        if (applied == 0) return 0;
        var rebuilt = new LkAdtData
        {
            MapName = adt.MapName, TileX = adt.TileX, TileY = adt.TileY,
            TextureNames = names, ModelNames = adt.ModelNames,
            WorldModelNames = adt.WorldModelNames, ModelPlacements = adt.ModelPlacements,
            WorldModelPlacements = adt.WorldModelPlacements, Chunks = chunks,
            MhdrFlags = adt.MhdrFlags, MfboFlightBounds = adt.MfboFlightBounds,
        };
        File.WriteAllBytes(path, LkAdtWriter.Build(rebuilt));
        return applied;
    }

    private static int MergeName(List<string> names, string name)
    {
        if (string.IsNullOrEmpty(name)) return 0;
        int index = names.FindIndex(n => string.Equals(n, name, StringComparison.OrdinalIgnoreCase));
        if (index >= 0) return index;
        names.Add(name);
        return names.Count - 1;
    }

    private static LkMcnkData WithTexture(LkMcnkData chunk, IReadOnlyList<LkMclyEntry> layers, byte[]? alpha) =>
        new()
        {
            IndexX = chunk.IndexX,
            IndexY = chunk.IndexY,
            Flags = chunk.Flags,
            AreaId = chunk.AreaId,
            NLayers = layers.Count,
            HoleMask = chunk.HoleMask,
            BaseHeight = chunk.BaseHeight,
            Heights = chunk.Heights,
            Normals = chunk.Normals,
            ShadowMap = chunk.ShadowMap,
            AlphaMapData = alpha,
            AlphaMapSize = alpha?.Length ?? 0,
            Layers = layers,
            DoodadRefs = chunk.DoodadRefs,
            WorldModelRefs = chunk.WorldModelRefs,
            LiquidData = chunk.LiquidData,
            MccvColors = chunk.MccvColors,
            MclvLighting = chunk.MclvLighting,
            McseData = chunk.McseData,
            PosX = chunk.PosX,
            PosY = chunk.PosY,
            PosZ = chunk.PosZ,
        };
}
