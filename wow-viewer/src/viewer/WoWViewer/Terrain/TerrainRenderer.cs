using System.Diagnostics;
using System.Numerics;
using WoWViewer.DataSources;
using WoWViewer.Logging;
using WoWViewer.Rendering;
using SereniaBLPLib;
using Silk.NET.OpenGL;
using WowViewer.Core.Maps;
using WowViewer.Core.Runtime.World;

namespace WoWViewer.Terrain;

/// <summary>
/// Renders terrain chunks using a batched tile path when available, while preserving the legacy per-chunk path for consumers that still upload chunk meshes directly.
/// </summary>
public class TerrainRenderer : IDisposable
{
    private readonly GL _gl;
    private readonly ShaderProgram _shader;
    private readonly ShaderProgram _tileShader;
    private readonly IDataSource? _dataSource;
    private readonly TerrainLighting _lighting;

    private readonly int _uUseWorldUvLoc;
    private readonly int _uTileUseWorldUvLoc;
    private readonly int _uUseMccvLoc;
    private readonly int _uTileUseMccvLoc;
    private readonly int _uAlphaDebugChannelLoc;
    private readonly int _uTileAlphaDebugChannelLoc;
    private readonly int _uTileDiffuseLayerCountLoc;
    private readonly int _uTileOpacityLoc;
    private readonly int[] _uHasTexLoc = new int[4];
    private readonly int[] _uHasAlphaLoc = new int[4];
    private readonly int[] _uImplicitAlphaLoc = new int[4];
    private readonly int _uHasShadowLoc;

    private const int MaxTerrainLocalLights = SceneLightManager.MaxShaderLights;
    private readonly LocalLightUniforms _chunkLocalLights;
    private readonly LocalLightUniforms _tileLocalLights;
    private readonly SceneLight[] _localLightUploadScratch = new SceneLight[MaxTerrainLocalLights];

    private readonly uint[] _boundTexture2DByUnit = new uint[8];
    private int _activeTextureUnit = -1;

    private readonly Func<string, string?>? _texturePathResolver;
    private readonly Dictionary<string, uint> _textureCache = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<TerrainChunkMesh> _chunks = new();
    private readonly List<TerrainTileMesh> _tiles = new();
    private readonly Dictionary<(int, int), TerrainTileMesh> _tileMap = new();
    private readonly Dictionary<(int, int), List<global::WoWViewer.Terrain.TerrainChunkInfo>> _chunkInfosByTile = new();
    private readonly Dictionary<(int tileX, int tileY, int chunkX, int chunkY), global::WoWViewer.Terrain.TerrainChunkInfo> _chunkInfoByKey = new();
    private readonly Dictionary<(int tileX, int tileY, int chunkX, int chunkY), TerrainChunkMesh> _chunkMeshByKey = new();
    private int _loadedTileChunkCount;
    private int _residentChunkRevision;

    private readonly Dictionary<(int, int), List<string>> _tileTextures = new();
    private readonly Dictionary<(int, int), float> _tileAlphas = new();
    private readonly Dictionary<(int, int), float> _tileTargetAlphas = new();
    private long _lastTileFadeTimestamp;

    private const float TileFadeInDurationSeconds = 0.28f;

    private bool _wireframe;

    private readonly bool[] _showLayers = Enumerable.Repeat(true, TerrainTileMeshBuilder.MaxLayers).ToArray();

    public bool ShowLayer0 { get => _showLayers[0]; set => _showLayers[0] = value; }
    public bool ShowLayer1 { get => _showLayers[1]; set => _showLayers[1] = value; }
    public bool ShowLayer2 { get => _showLayers[2]; set => _showLayers[2] = value; }
    public bool ShowLayer3 { get => _showLayers[3]; set => _showLayers[3] = value; }

    /// <summary>Visibility of texture layer <paramref name="layer"/> (0 = base, up to <see cref="TerrainTileMeshBuilder.MaxLayers"/> - 1).</summary>
    public bool GetShowLayer(int layer) => (uint)layer < (uint)_showLayers.Length && _showLayers[layer];

    public void SetShowLayer(int layer, bool visible)
    {
        if ((uint)layer < (uint)_showLayers.Length)
            _showLayers[layer] = visible;
    }

    /// <summary>Highest per-chunk layer count among resident tiles; drives how many layer toggles the UI offers.</summary>
    public int MaxResidentLayerCount => _tiles.Count == 0 ? 0 : _tiles.Max(static t => t.MaxChunkLayerCount);

    private int ShowLayerMask
    {
        get
        {
            int mask = 0;
            for (int layer = 0; layer < _showLayers.Length; layer++)
            {
                if (_showLayers[layer])
                    mask |= 1 << layer;
            }

            return mask;
        }
    }
    public bool ShowTerrain { get; set; } = true;
    public bool UseWorldUvForDiffuse { get; set; } = true;
    public bool ShowChunkGrid { get; set; }
    public bool ShowTileGrid { get; set; }
    public bool ShowCellGrid { get; set; }
    public bool ShowAlphaMask { get; set; }
    public int AlphaMaskChannel { get; set; } = 0;
    public bool ShowShadowMap { get; set; } = true;
    public float ShadowStrength { get; set; } = TerrainLightingMath.DefaultAuthoredMcshShadowStrength;
    public bool UseMccv { get; set; } = true;

    private bool _useNearestForAlphaSampling;
    private bool _alphaSamplingDirty = true;
    public bool UseNearestForAlphaSampling
    {
        get => _useNearestForAlphaSampling;
        set
        {
            if (_useNearestForAlphaSampling == value)
                return;

            _useNearestForAlphaSampling = value;
            _alphaSamplingDirty = true;
        }
    }

    public bool ShowContours { get; set; }
    public float ContourInterval { get; set; } = 2.0f;
    public float[] LayerOpacities { get; } = [1f, 1f, 1f, 1f, 1f, 1f, 1f, 1f];
    public float AlphaMaskBlend { get; set; } = 0f;

    public int LoadedChunkCount => _loadedTileChunkCount > 0 ? _loadedTileChunkCount : _chunks.Count;
    public int ResidentChunkRevision => _residentChunkRevision;
    public TerrainLighting Lighting => _lighting;

    public readonly struct TerrainChunkInfo
    {
        public int TileX { get; }
        public int TileY { get; }
        public int ChunkX { get; }
        public int ChunkY { get; }
        public Vector3 BoundsMin { get; }
        public Vector3 BoundsMax { get; }
        public int AreaId { get; }

        public TerrainChunkInfo(int tileX, int tileY, int chunkX, int chunkY, Vector3 boundsMin, Vector3 boundsMax, int areaId)
        {
            TileX = tileX;
            TileY = tileY;
            ChunkX = chunkX;
            ChunkY = chunkY;
            BoundsMin = boundsMin;
            BoundsMax = boundsMax;
            AreaId = areaId;
        }

        public TerrainChunkInfo(global::WoWViewer.Terrain.TerrainChunkInfo info)
            : this(info.TileX, info.TileY, info.ChunkX, info.ChunkY, info.BoundsMin, info.BoundsMax, info.AreaId)
        {
        }
    }

    public TerrainChunkMesh? GetChunkAt(float worldX, float worldY)
    {
        if (TryGetChunkKey(worldX, worldY, out var key) && _chunkMeshByKey.TryGetValue(key, out var exact))
            return exact;

        if (TryGetTileKey(worldX, worldY, out var tileKey) && TryFindChunkMeshByBounds(tileKey, worldX, worldY, out var byBounds))
            return byBounds;

        // Area context must never use the nearest unrelated resident chunk. A camera over an
        // unloaded tile is unresolved until the correct resident chunk arrives.
        return null;
    }

    public TerrainChunkInfo? GetChunkInfoAt(float worldX, float worldY)
    {
        if (TryGetChunkKey(worldX, worldY, out var key) && _chunkInfoByKey.TryGetValue(key, out var exact))
            return new TerrainChunkInfo(exact);

        if (TryGetTileKey(worldX, worldY, out var tileKey) && TryFindChunkInfoByBounds(tileKey, worldX, worldY, out var byBounds))
            return new TerrainChunkInfo(byBounds);

        // Do not report the nearest unrelated chunk. That makes the UI claim an AreaName for
        // terrain that is not resident and hides coordinate/residency bugs in the streaming path.
        return null;
    }

    public bool TryGetChunkInfo(int tileX, int tileY, int chunkX, int chunkY, out TerrainChunkInfo info)
    {
        if (_chunkInfoByKey.TryGetValue((tileX, tileY, chunkX, chunkY), out var stored))
        {
            info = new TerrainChunkInfo(stored);
            return true;
        }

        info = default;
        return false;
    }

    public IEnumerable<TerrainChunkInfo> EnumerateResidentChunkInfos()
    {
        foreach (List<global::WoWViewer.Terrain.TerrainChunkInfo> infos in _chunkInfosByTile.Values)
        {
            foreach (global::WoWViewer.Terrain.TerrainChunkInfo info in infos)
                yield return new TerrainChunkInfo(info);
        }
    }

    private static bool TryGetTileKey(float worldX, float worldY, out (int tileX, int tileY) tileKey)
    {
        tileKey = default;

        float dx = WoWConstants.MapOrigin - worldX;
        float dy = WoWConstants.MapOrigin - worldY;
        if (float.IsNaN(dx) || float.IsNaN(dy) || float.IsInfinity(dx) || float.IsInfinity(dy))
            return false;

        int tileX = (int)MathF.Floor(dx / WoWConstants.ChunkSize);
        int tileY = (int)MathF.Floor(dy / WoWConstants.ChunkSize);
        if (tileX < 0 || tileX >= 64 || tileY < 0 || tileY >= 64)
            return false;

        tileKey = (tileX, tileY);
        return true;
    }

    private static bool TryGetChunkKey(float worldX, float worldY, out (int tileX, int tileY, int chunkX, int chunkY) key)
    {
        key = default;

        float dx = WoWConstants.MapOrigin - worldX;
        float dy = WoWConstants.MapOrigin - worldY;
        if (float.IsNaN(dx) || float.IsNaN(dy) || float.IsInfinity(dx) || float.IsInfinity(dy))
            return false;

        int tileX = (int)MathF.Floor(dx / WoWConstants.ChunkSize);
        int tileY = (int)MathF.Floor(dy / WoWConstants.ChunkSize);
        if (tileX < 0 || tileX >= 64 || tileY < 0 || tileY >= 64)
            return false;

        float localX = dx - tileX * WoWConstants.ChunkSize;
        float localY = dy - tileY * WoWConstants.ChunkSize;
        float chunkSize = WoWConstants.ChunkSize / 16f;

        int chunkY = Math.Clamp((int)MathF.Floor(localX / chunkSize), 0, 15);
        int chunkX = Math.Clamp((int)MathF.Floor(localY / chunkSize), 0, 15);

        key = (tileX, tileY, chunkX, chunkY);
        return true;
    }

    private static bool ContainsXY(Vector3 min, Vector3 max, float x, float y)
    {
        const float epsilon = 1e-4f;
        float minX = MathF.Min(min.X, max.X) - epsilon;
        float maxX = MathF.Max(min.X, max.X) + epsilon;
        float minY = MathF.Min(min.Y, max.Y) - epsilon;
        float maxY = MathF.Max(min.Y, max.Y) + epsilon;
        return x >= minX && x <= maxX && y >= minY && y <= maxY;
    }

    private bool TryFindChunkInfoByBounds((int tileX, int tileY) tileKey, float worldX, float worldY, out global::WoWViewer.Terrain.TerrainChunkInfo info)
    {
        info = default;

        for (int offsetX = -1; offsetX <= 1; offsetX++)
        {
            int tx = tileKey.tileX + offsetX;
            if (tx < 0 || tx >= 64)
                continue;

            for (int offsetY = -1; offsetY <= 1; offsetY++)
            {
                int ty = tileKey.tileY + offsetY;
                if (ty < 0 || ty >= 64)
                    continue;

                if (!_chunkInfosByTile.TryGetValue((tx, ty), out var infos))
                    continue;

                foreach (var chunk in infos)
                {
                    if (ContainsXY(chunk.BoundsMin, chunk.BoundsMax, worldX, worldY))
                    {
                        info = chunk;
                        return true;
                    }
                }
            }
        }

        return false;
    }

    private bool TryFindChunkMeshByBounds((int tileX, int tileY) tileKey, float worldX, float worldY, out TerrainChunkMesh mesh)
    {
        mesh = default!;

        for (int offsetX = -1; offsetX <= 1; offsetX++)
        {
            int tx = tileKey.tileX + offsetX;
            if (tx < 0 || tx >= 64)
                continue;

            for (int offsetY = -1; offsetY <= 1; offsetY++)
            {
                int ty = tileKey.tileY + offsetY;
                if (ty < 0 || ty >= 64)
                    continue;

                foreach (var chunk in _chunks)
                {
                    if (chunk.TileX != tx || chunk.TileY != ty)
                        continue;

                    if (ContainsXY(chunk.BoundsMin, chunk.BoundsMax, worldX, worldY))
                    {
                        mesh = chunk;
                        return true;
                    }
                }
            }
        }

        return false;
    }

    public TerrainRenderer(GL gl, IDataSource? dataSource, TerrainLighting lighting, Func<string, string?>? texturePathResolver = null)
    {
        _gl = gl;
        _dataSource = dataSource;
        _lighting = lighting;
        _texturePathResolver = texturePathResolver;
        _shader = CreateTerrainShader();
        _tileShader = CreateTileTerrainShader();

        _uTileDiffuseLayerCountLoc = _tileShader.GetUniformLocation("uDiffuseLayerCount");
        _uTileOpacityLoc = _tileShader.GetUniformLocation("uOpacity");
        _uUseWorldUvLoc = _shader.GetUniformLocation("uUseWorldUV");
        _uTileUseWorldUvLoc = _tileShader.GetUniformLocation("uUseWorldUV");
        _uUseMccvLoc = _shader.GetUniformLocation("uUseMccv");
        _uTileUseMccvLoc = _tileShader.GetUniformLocation("uUseMccv");
        _uAlphaDebugChannelLoc = _shader.GetUniformLocation("uAlphaDebugChannel");
        _uTileAlphaDebugChannelLoc = _tileShader.GetUniformLocation("uAlphaDebugChannel");
        _uHasShadowLoc = _shader.GetUniformLocation("uHasShadowMap");

        for (int i = 0; i < 4; i++)
            _uHasTexLoc[i] = _shader.GetUniformLocation($"uHasTex{i}");
        for (int i = 1; i < 4; i++)
            _uImplicitAlphaLoc[i] = _shader.GetUniformLocation($"uImplicitAlpha{i}");
        for (int i = 1; i < 4; i++)
            _uHasAlphaLoc[i] = _shader.GetUniformLocation($"uHasAlpha{i}");

        _chunkLocalLights = LocalLightUniforms.Resolve(_shader);
        _tileLocalLights = LocalLightUniforms.Resolve(_tileShader);

        InitializeSamplerUniforms();
        _lastTileFadeTimestamp = Stopwatch.GetTimestamp();
    }

    public void AddChunks(List<TerrainChunkMesh> chunks, IDictionary<(int, int), List<string>> tileTextures)
    {
        foreach (var chunk in chunks)
        {
            chunk.Gl = _gl;
            UploadAlphaTextures(chunk);
            UploadShadowTexture(chunk);
            _chunkMeshByKey[(chunk.TileX, chunk.TileY, chunk.ChunkX, chunk.ChunkY)] = chunk;
        }

        _chunks.AddRange(chunks);

        foreach (var kvp in tileTextures)
        {
            _tileTextures[kvp.Key] = kvp.Value;
            foreach (var textureName in kvp.Value)
                GetOrLoadTexture(textureName);
        }

        ViewerLog.Trace($"[TerrainRenderer] Now rendering {_chunks.Count} chunks, {_textureCache.Count} textures cached");
    }

    public void AddTile(TerrainTileMesh tileMesh, List<string> tileTextureNames, List<global::WoWViewer.Terrain.TerrainChunkInfo> chunkInfos, bool fadeIn = true)
    {
        var key = (tileMesh.TileX, tileMesh.TileY);
        if (_tileMap.ContainsKey(key))
            return;

        tileMesh.Gl = _gl;
        CreateDiffuseArrayTexture(tileMesh, tileTextureNames);

        _tiles.Add(tileMesh);
        _tileMap[key] = tileMesh;
        _tileAlphas[key] = fadeIn ? 0.0f : 1.0f;
        _tileTargetAlphas[key] = 1.0f;
        _chunkInfosByTile[key] = chunkInfos;
        foreach (var chunkInfo in chunkInfos)
            _chunkInfoByKey[(chunkInfo.TileX, chunkInfo.TileY, chunkInfo.ChunkX, chunkInfo.ChunkY)] = chunkInfo;

        _loadedTileChunkCount += chunkInfos.Count;
        _residentChunkRevision++;

        ViewerLog.Trace($"[TerrainRenderer] Now rendering {_tiles.Count} batched tiles ({_loadedTileChunkCount} chunks)");
    }

    public void RemoveTile(int tileX, int tileY)
    {
        var key = (tileX, tileY);
        if (_tileMap.TryGetValue(key, out var mesh))
        {
            _tiles.Remove(mesh);
            _tileMap.Remove(key);
        }

        _tileAlphas.Remove(key);
        _tileTargetAlphas.Remove(key);

        if (_chunkInfosByTile.TryGetValue(key, out var infos))
        {
            _loadedTileChunkCount -= infos.Count;
            foreach (var chunkInfo in infos)
                _chunkInfoByKey.Remove((chunkInfo.TileX, chunkInfo.TileY, chunkInfo.ChunkX, chunkInfo.ChunkY));
            _chunkInfosByTile.Remove(key);
            _residentChunkRevision++;
        }
    }

    public void RemoveChunks(List<TerrainChunkMesh> chunks)
    {
        foreach (var chunk in chunks)
        {
            _chunks.Remove(chunk);
            _chunkMeshByKey.Remove((chunk.TileX, chunk.TileY, chunk.ChunkX, chunk.ChunkY));
        }
    }

    public void ApplyTextureSamplingSettings()
    {
        foreach (var textureId in _textureCache.Values)
        {
            if (textureId == 0)
                continue;

            _gl.BindTexture(TextureTarget.Texture2D, textureId);
            RenderQualitySettings.ApplySampling(_gl, TextureTarget.Texture2D, hasMipmaps: true, TextureWrapMode.Repeat, TextureWrapMode.Repeat);
        }

        foreach (var chunk in _chunks)
        {
            foreach (var textureId in chunk.AlphaTextures.Values)
            {
                if (textureId == 0)
                    continue;

                _gl.BindTexture(TextureTarget.Texture2D, textureId);
                RenderQualitySettings.ApplySampling(_gl, TextureTarget.Texture2D, hasMipmaps: false, TextureWrapMode.ClampToEdge, TextureWrapMode.ClampToEdge);
            }

            if (chunk.ShadowTexture != 0)
            {
                _gl.BindTexture(TextureTarget.Texture2D, chunk.ShadowTexture);
                RenderQualitySettings.ApplySampling(_gl, TextureTarget.Texture2D, hasMipmaps: false, TextureWrapMode.ClampToEdge, TextureWrapMode.ClampToEdge);
            }
        }

        foreach (var tile in _tiles)
        {
            if (tile.DiffuseArrayTexture != 0)
            {
                _gl.BindTexture(TextureTarget.Texture2DArray, tile.DiffuseArrayTexture);
                RenderQualitySettings.ApplySampling(_gl, TextureTarget.Texture2DArray, hasMipmaps: true, TextureWrapMode.Repeat, TextureWrapMode.Repeat);
            }

            if (tile.AlphaShadowArrayTexture != 0)
            {
                _gl.BindTexture(TextureTarget.Texture2DArray, tile.AlphaShadowArrayTexture);
                RenderQualitySettings.ApplySampling(_gl, TextureTarget.Texture2DArray, hasMipmaps: false, TextureWrapMode.ClampToEdge, TextureWrapMode.ClampToEdge);
            }
        }

        _gl.BindTexture(TextureTarget.Texture2D, 0);
        _gl.BindTexture(TextureTarget.Texture2DArray, 0);
    }

    public int ChunksRendered { get; private set; }
    public int ChunksCulled { get; private set; }
    public int LastFrameDrawCalls { get; private set; }
    public int LastFrameUniform1Calls { get; private set; }
    public int LastFrameActiveTextureCalls { get; private set; }
    public int LastFrameActiveTextureSkips { get; private set; }
    public int LastFrameBindTextureCalls { get; private set; }
    public int LastFrameBindTextureSkips { get; private set; }

    public unsafe void Render(
        Matrix4x4 view,
        Matrix4x4 proj,
        Vector3 cameraPos,
        FrustumCuller? frustum = null,
        IReadOnlyList<(int tileX, int tileY)>? visibleTileKeys = null,
        SceneLightManager? sceneLights = null)
    {
        LastFrameDrawCalls = 0;
        LastFrameUniform1Calls = 0;
        LastFrameActiveTextureCalls = 0;
        LastFrameActiveTextureSkips = 0;
        LastFrameBindTextureCalls = 0;
        LastFrameBindTextureSkips = 0;

        if (!ShowTerrain || (_tiles.Count == 0 && _chunks.Count == 0))
            return;

        if (_alphaSamplingDirty)
            ApplyAlphaSamplingMode();

        _activeTextureUnit = -1;
        Array.Clear(_boundTexture2DByUnit, 0, _boundTexture2DByUnit.Length);

        _lighting.Update();

        if (_tiles.Count > 0)
        {
            RenderTiles(view, proj, cameraPos, frustum, visibleTileKeys, sceneLights);
            return;
        }

        _shader.Use();
        _shader.SetMat4("uView", view);
        _shader.SetMat4("uProj", proj);
        _shader.SetMat4("uModel", Matrix4x4.Identity);
        _shader.SetVec3("uLightDir", _lighting.LightDirection);
        _shader.SetVec3("uLightColor", _lighting.LightColor);
        _shader.SetVec3("uAmbientColor", _lighting.AmbientColor);
        _shader.SetVec3("uFogColor", _lighting.FogColor);
        _shader.SetFloat("uFogStart", _lighting.FogStart);
        _shader.SetFloat("uFogEnd", _lighting.FogEnd);
        _shader.SetVec3("uCameraPos", cameraPos);

        ApplySurfaceCulling();
        _gl.PolygonMode(TriangleFace.FrontAndBack, PolygonMode.Fill);
        _gl.Disable(EnableCap.Blend);
        _gl.BlendFunc(BlendingFactor.SrcAlpha, BlendingFactor.OneMinusSrcAlpha);
        _gl.Enable(EnableCap.DepthTest);
        _gl.DepthMask(true);
        _gl.DepthFunc(DepthFunction.Lequal);

        _shader.SetInt("uShowChunkGrid", ShowChunkGrid ? 1 : 0);
        _shader.SetInt("uShowTileGrid", ShowTileGrid ? 1 : 0);
        _shader.SetInt("uShowCellGrid", ShowCellGrid ? 1 : 0);
        _shader.SetInt("uShowAlphaMask", ShowAlphaMask ? 1 : 0);
        _shader.SetInt("uShowShadowMap", ShowShadowMap ? 1 : 0);
        _shader.SetFloat("uShadowStrength", Math.Clamp(ShadowStrength, 0f, 1f));
        _shader.SetInt("uShowContours", ShowContours ? 1 : 0);
        _shader.SetFloat("uContourInterval", ContourInterval);
        _shader.SetInt("uShowLayer0", ShowLayer0 ? 1 : 0);
        _shader.SetInt("uShowLayer1", ShowLayer1 ? 1 : 0);
        _shader.SetInt("uShowLayer2", ShowLayer2 ? 1 : 0);
        _shader.SetInt("uShowLayer3", ShowLayer3 ? 1 : 0);
        _shader.SetFloat("uAlphaMaskBlend", Math.Clamp(AlphaMaskBlend, 0f, 1f));
        for (int i = 0; i < 8; i++)
            _shader.SetFloat($"uLayerOpacity[{i}]", Math.Clamp(LayerOpacities[i], 0f, 1f));

        Uniform1Counted(_uUseWorldUvLoc, UseWorldUvForDiffuse ? 1 : 0);
        Uniform1Counted(_uUseMccvLoc, UseMccv ? 1 : 0);
        Uniform1Counted(_uAlphaDebugChannelLoc, Math.Clamp(AlphaMaskChannel, 0, 3));

        // Wireframe overlay default: flat-color line pass (uWireframe is flipped to 1
        // only for the dedicated wireframe submission below).
        _shader.SetInt("uWireframe", 0);
        _shader.SetVec4("uWireframeColor", TerrainWireframeLineColor);

        float chunkCullDistance = _lighting.FogEnd + 200f;
        float chunkCullDistanceSq = chunkCullDistance * chunkCullDistance;
        ChunksRendered = 0;
        ChunksCulled = 0;

        List<TerrainChunkMesh>? wireframeChunks = _wireframe ? new List<TerrainChunkMesh>() : null;

        foreach (var chunk in _chunks)
        {
            float distanceSq = WorldDistanceMath.DistanceSquaredPointToAabb(
                cameraPos,
                chunk.BoundsMin,
                chunk.BoundsMax);
            if (distanceSq > chunkCullDistanceSq)
            {
                ChunksCulled++;
                continue;
            }

            if (frustum != null && !frustum.TestAABB(chunk.BoundsMin, chunk.BoundsMax))
            {
                ChunksCulled++;
                continue;
            }

            UploadLocalLights(_chunkLocalLights, sceneLights, chunk.BoundsMin, chunk.BoundsMax);
            RenderChunk(chunk);
            ChunksRendered++;
            wireframeChunks?.Add(chunk);
        }

        if (_wireframe && wireframeChunks != null && wireframeChunks.Count > 0)
        {
            _gl.Enable(EnableCap.PolygonOffsetLine);
            _gl.PolygonOffset(-1.0f, -1.0f);
            _gl.LineWidth(1.5f);
            _gl.PolygonMode(TriangleFace.FrontAndBack, PolygonMode.Line);
            _gl.Enable(EnableCap.Blend);
            _gl.BlendFunc(BlendingFactor.SrcAlpha, BlendingFactor.OneMinusSrcAlpha);
            _shader.SetInt("uWireframe", 1);
            _wireframePassActive = true;
            foreach (var chunk in wireframeChunks)
            {
                RenderChunk(chunk);
            }
            _wireframePassActive = false;
            _shader.SetInt("uWireframe", 0);
            _gl.Disable(EnableCap.Blend);
            _gl.DepthMask(true);
            _gl.PolygonMode(TriangleFace.FrontAndBack, PolygonMode.Fill);
            _gl.LineWidth(1.0f);
            _gl.Disable(EnableCap.PolygonOffsetLine);
        }

        _gl.PolygonMode(TriangleFace.FrontAndBack, PolygonMode.Fill);
        _gl.Enable(EnableCap.CullFace);
    }

    private void ApplyAlphaSamplingMode()
    {
        _alphaSamplingDirty = false;
        int minFilter = _useNearestForAlphaSampling ? (int)TextureMinFilter.Nearest : (int)TextureMinFilter.Linear;
        int magFilter = _useNearestForAlphaSampling ? (int)TextureMagFilter.Nearest : (int)TextureMagFilter.Linear;

        foreach (var chunk in _chunks)
        {
            foreach (var texture in chunk.AlphaTextures.Values)
            {
                if (texture == 0)
                    continue;

                _gl.BindTexture(TextureTarget.Texture2D, texture);
                _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMinFilter, minFilter);
                _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMagFilter, magFilter);
            }

            if (chunk.ShadowTexture != 0)
            {
                _gl.BindTexture(TextureTarget.Texture2D, chunk.ShadowTexture);
                _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMinFilter, minFilter);
                _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMagFilter, magFilter);
            }
        }

        foreach (var tile in _tiles)
        {
            foreach (uint arrayTexture in new[] { tile.AlphaShadowArrayTexture, tile.AlphaExtArrayTexture })
            {
                if (arrayTexture == 0)
                    continue;

                _gl.BindTexture(TextureTarget.Texture2DArray, arrayTexture);
                _gl.TexParameter(TextureTarget.Texture2DArray, TextureParameterName.TextureMinFilter, minFilter);
                _gl.TexParameter(TextureTarget.Texture2DArray, TextureParameterName.TextureMagFilter, magFilter);
            }
        }

        _gl.BindTexture(TextureTarget.Texture2D, 0);
        _gl.BindTexture(TextureTarget.Texture2DArray, 0);
    }

    public unsafe void ReplaceTileAlphaShadowArray(int tileX, int tileY, byte[] alphaShadowRgba)
    {
        if (_tileMap.TryGetValue((tileX, tileY), out var tile))
        {
            if (tile.AlphaShadowArrayTexture == 0 || alphaShadowRgba == null || alphaShadowRgba.Length < 64 * 64 * 4 * 256)
                return;

            _gl.BindTexture(TextureTarget.Texture2DArray, tile.AlphaShadowArrayTexture);
            fixed (byte* ptr = alphaShadowRgba)
            {
                _gl.TexSubImage3D(TextureTarget.Texture2DArray, 0, 0, 0, 0, 64, 64, 256, PixelFormat.Rgba, PixelType.UnsignedByte, ptr);
            }
            _gl.BindTexture(TextureTarget.Texture2DArray, 0);
            _alphaSamplingDirty = true;
            return;
        }

        const int chunkSize = 64 * 64;
        const int chunkStride = chunkSize * 4;
        const int tileChunks = 16;
        int expectedLength = chunkStride * tileChunks * tileChunks;
        if (alphaShadowRgba == null || alphaShadowRgba.Length < expectedLength)
            throw new ArgumentException($"Expected alpha-shadow RGBA array length {expectedLength}.");

        foreach (var chunk in _chunks)
        {
            if (chunk.TileX != tileX || chunk.TileY != tileY)
                continue;

            int slice = chunk.ChunkY * tileChunks + chunk.ChunkX;
            int sliceBase = slice * chunkStride;
            var alpha1 = new byte[chunkSize];
            var alpha2 = new byte[chunkSize];
            var alpha3 = new byte[chunkSize];
            var shadow = new byte[chunkSize];

            for (int i = 0; i < chunkSize; i++)
            {
                int source = sliceBase + i * 4;
                alpha1[i] = alphaShadowRgba[source + 0];
                alpha2[i] = alphaShadowRgba[source + 1];
                alpha3[i] = alphaShadowRgba[source + 2];
                shadow[i] = alphaShadowRgba[source + 3];
            }

            chunk.AlphaMaps[1] = alpha1;
            chunk.AlphaMaps[2] = alpha2;
            chunk.AlphaMaps[3] = alpha3;
            chunk.ShadowMap = shadow;

            for (int layer = 1; layer <= 3; layer++)
            {
                if (chunk.AlphaTextures.TryGetValue(layer, out uint oldTexture) && oldTexture != 0)
                    _gl.DeleteTexture(oldTexture);
                chunk.AlphaTextures.Remove(layer);
            }

            if (chunk.ShadowTexture != 0)
            {
                _gl.DeleteTexture(chunk.ShadowTexture);
                chunk.ShadowTexture = 0;
            }

            chunk.AlphaTextures[1] = UploadSingleChannelTexture(alpha1);
            chunk.AlphaTextures[2] = UploadSingleChannelTexture(alpha2);
            chunk.AlphaTextures[3] = UploadSingleChannelTexture(alpha3);
            chunk.ShadowTexture = UploadSingleChannelTexture(shadow);
        }
    }

    private unsafe void RenderTiles(
        Matrix4x4 view,
        Matrix4x4 proj,
        Vector3 cameraPos,
        FrustumCuller? frustum,
        IReadOnlyList<(int tileX, int tileY)>? visibleTileKeys,
        SceneLightManager? sceneLights)
    {
        UpdateTileFades();

        _tileShader.Use();
        _tileShader.SetMat4("uView", view);
        _tileShader.SetMat4("uProj", proj);
        _tileShader.SetMat4("uModel", Matrix4x4.Identity);
        _tileShader.SetVec3("uLightDir", _lighting.LightDirection);
        _tileShader.SetVec3("uLightColor", _lighting.LightColor);
        _tileShader.SetVec3("uAmbientColor", _lighting.AmbientColor);
        _tileShader.SetVec3("uFogColor", _lighting.FogColor);
        _tileShader.SetFloat("uFogStart", _lighting.FogStart);
        _tileShader.SetFloat("uFogEnd", _lighting.FogEnd);
        _tileShader.SetVec3("uCameraPos", cameraPos);

        ApplySurfaceCulling();
        _gl.PolygonMode(TriangleFace.FrontAndBack, PolygonMode.Fill);

        _tileShader.SetInt("uShowChunkGrid", ShowChunkGrid ? 1 : 0);
        _tileShader.SetInt("uShowTileGrid", ShowTileGrid ? 1 : 0);
        _tileShader.SetInt("uShowCellGrid", ShowCellGrid ? 1 : 0);
        _tileShader.SetInt("uShowAlphaMask", ShowAlphaMask ? 1 : 0);
        _tileShader.SetInt("uShowShadowMap", ShowShadowMap ? 1 : 0);
        _tileShader.SetFloat("uShadowStrength", Math.Clamp(ShadowStrength, 0f, 1f));
        _tileShader.SetInt("uShowContours", ShowContours ? 1 : 0);
        _tileShader.SetFloat("uContourInterval", ContourInterval);
        _tileShader.SetInt("uShowLayerMask", ShowLayerMask);
        _tileShader.SetFloat("uAlphaMaskBlend", Math.Clamp(AlphaMaskBlend, 0f, 1f));
        for (int i = 0; i < 8; i++)
            _tileShader.SetFloat($"uLayerOpacity[{i}]", Math.Clamp(LayerOpacities[i], 0f, 1f));

        Uniform1Counted(_uTileUseWorldUvLoc, UseWorldUvForDiffuse ? 1 : 0);
        Uniform1Counted(_uTileUseMccvLoc, UseMccv ? 1 : 0);
        Uniform1Counted(_uTileAlphaDebugChannelLoc, Math.Clamp(AlphaMaskChannel, 0, TerrainTileMeshBuilder.MaxLayers - 1));

        // Wireframe overlay default: flat-color line pass (see chunk-path note).
        _tileShader.SetInt("uWireframe", 0);
        _tileShader.SetVec4("uWireframeColor", TerrainWireframeLineColor);

        float cullDistance = _lighting.FogEnd + 200f;
        float cullDistanceSq = cullDistance * cullDistance;
        ChunksRendered = 0;
        ChunksCulled = 0;
        LastFrameDrawCalls = 0;

        bool baseVisible = ShowLayer0;
        bool overlayVisible = (ShowLayerMask & ~1) != 0;
        bool blendOverlaysOnly = !baseVisible && overlayVisible;

        List<TerrainTileMesh>? wireframeTiles = _wireframe ? new List<TerrainTileMesh>() : null;

        foreach (var tile in _tiles)
        {
            var tileKey = (tile.TileX, tile.TileY);
            float tileOpacity = _tileAlphas.TryGetValue(tileKey, out float storedAlpha) ? storedAlpha : 1.0f;

            if (visibleTileKeys is { Count: > 0 } && !ContainsTile(visibleTileKeys, tileKey))
            {
                ChunksCulled += tile.ChunkCount;
                continue;
            }

            float distanceSq = WorldDistanceMath.DistanceSquaredPointToAabb(
                cameraPos,
                tile.BoundsMin,
                tile.BoundsMax);
            if (distanceSq > cullDistanceSq)
            {
                ChunksCulled += tile.ChunkCount;
                continue;
            }

            if (frustum != null && !frustum.TestAABB(tile.BoundsMin, tile.BoundsMax))
            {
                ChunksCulled += tile.ChunkCount;
                continue;
            }

            if (blendOverlaysOnly)
            {
                _gl.Enable(EnableCap.Blend);
                _gl.BlendFunc(BlendingFactor.SrcAlpha, BlendingFactor.OneMinusSrcAlpha);
                _gl.DepthMask(false);
            }
            else if (tileOpacity < 0.999f)
            {
                _gl.Enable(EnableCap.Blend);
                _gl.BlendFunc(BlendingFactor.SrcAlpha, BlendingFactor.OneMinusSrcAlpha);
                _gl.DepthMask(true);
            }
            else
            {
                _gl.Disable(EnableCap.Blend);
                _gl.DepthMask(true);
            }

            _gl.DepthFunc(DepthFunction.Lequal);

            BindTextureArray(0, tile.DiffuseArrayTexture);
            BindTextureArray(1, tile.AlphaShadowArrayTexture);
            BindTextureArray(2, tile.AlphaExtArrayTexture);
            _gl.Uniform1(_uTileDiffuseLayerCountLoc, tile.DiffuseLayerCount);
            _tileShader.SetInt("uHasAlphaExt", tile.AlphaExtArrayTexture != 0 ? 1 : 0);
            _tileShader.SetInt("uUseWeightedAlpha", tile.UseWeightedAlpha ? 1 : 0);
            LastFrameUniform1Calls++;
            _tileShader.SetFloat("uOpacity", tileOpacity);
            UploadLocalLights(_tileLocalLights, sceneLights, tile.BoundsMin, tile.BoundsMax);

            _gl.BindVertexArray(tile.Vao);
            _gl.DrawElements(PrimitiveType.Triangles, tile.IndexCount, DrawElementsType.UnsignedShort, null);
            _gl.BindVertexArray(0);

            LastFrameDrawCalls++;
            ChunksRendered += tile.ChunkCount;
            wireframeTiles?.Add(tile);
        }

        if (_wireframe && wireframeTiles != null && wireframeTiles.Count > 0)
        {
            _gl.Enable(EnableCap.PolygonOffsetLine);
            _gl.PolygonOffset(-1.0f, -1.0f);
            _gl.LineWidth(1.5f);
            _gl.PolygonMode(TriangleFace.FrontAndBack, PolygonMode.Line);
            _gl.Enable(EnableCap.Blend);
            _gl.BlendFunc(BlendingFactor.SrcAlpha, BlendingFactor.OneMinusSrcAlpha);
            _gl.DepthMask(false);
            _tileShader.SetInt("uWireframe", 1);
            foreach (var tile in wireframeTiles)
            {
                _gl.BindVertexArray(tile.Vao);
                _gl.DrawElements(PrimitiveType.Triangles, tile.IndexCount, DrawElementsType.UnsignedShort, null);
            }
            _tileShader.SetInt("uWireframe", 0);
            _gl.Disable(EnableCap.Blend);
            _gl.DepthMask(true);
            _gl.BindVertexArray(0);
            _gl.PolygonMode(TriangleFace.FrontAndBack, PolygonMode.Fill);
            _gl.LineWidth(1.0f);
            _gl.Disable(EnableCap.PolygonOffsetLine);
        }

        _gl.Disable(EnableCap.Blend);
        _gl.DepthMask(true);
        _gl.PolygonMode(TriangleFace.FrontAndBack, PolygonMode.Fill);
        _gl.Enable(EnableCap.CullFace);
    }

    private static bool ContainsTile(IReadOnlyList<(int tileX, int tileY)> visibleTileKeys, (int tileX, int tileY) tile)
    {
        for (int i = 0; i < visibleTileKeys.Count; i++)
        {
            if (visibleTileKeys[i] == tile)
                return true;
        }

        return false;
    }

    private void ApplySurfaceCulling()
    {
        if (_wireframe || !RenderQualitySettings.EnableTerrainBackfaceCulling)
        {
            _gl.Disable(EnableCap.CullFace);
            return;
        }

        _gl.Enable(EnableCap.CullFace);
        _gl.CullFace(TriangleFace.Back);
    }

    private void UpdateTileFades()
    {
        long now = Stopwatch.GetTimestamp();
        float deltaSeconds = (float)(now - _lastTileFadeTimestamp) / Stopwatch.Frequency;
        _lastTileFadeTimestamp = now;
        if (deltaSeconds <= 0f)
            return;

        float blend = Math.Clamp(deltaSeconds / TileFadeInDurationSeconds, 0f, 1f);
        blend = blend * blend * (3f - 2f * blend);

        foreach (var tileKey in _tileMap.Keys)
        {
            float currentAlpha = _tileAlphas.TryGetValue(tileKey, out float storedAlpha) ? storedAlpha : 1.0f;
            float targetAlpha = _tileTargetAlphas.TryGetValue(tileKey, out float storedTarget) ? storedTarget : 1.0f;
            if (MathF.Abs(currentAlpha - targetAlpha) <= 0.001f)
            {
                _tileAlphas[tileKey] = targetAlpha;
                continue;
            }

            _tileAlphas[tileKey] = currentAlpha + (targetAlpha - currentAlpha) * blend;
        }
    }

    private void Uniform1Counted(int location, int value)
    {
        _gl.Uniform1(location, value);
        LastFrameUniform1Calls++;
    }

    private unsafe void RenderChunk(TerrainChunkMesh chunk)
    {
        var textureNames = _tileTextures.GetValueOrDefault((chunk.TileX, chunk.TileY));
        if (textureNames == null || textureNames.Count == 0 || chunk.Layers.Length == 0)
        {
            _gl.Disable(EnableCap.Blend);
            _gl.DepthMask(true);
            _gl.DepthFunc(DepthFunction.Lequal);
            Uniform1Counted(_uHasTexLoc[0], 0);
            Uniform1Counted(_uHasTexLoc[1], 0);
            Uniform1Counted(_uHasTexLoc[2], 0);
            Uniform1Counted(_uHasTexLoc[3], 0);
            Uniform1Counted(_uHasAlphaLoc[1], 0);
            Uniform1Counted(_uHasAlphaLoc[2], 0);
            Uniform1Counted(_uHasAlphaLoc[3], 0);

            bool hasShadow = chunk.ShadowTexture != 0;
            Uniform1Counted(_uHasShadowLoc, hasShadow ? 1 : 0);
            if (hasShadow)
                BindTexture2D(7, chunk.ShadowTexture);

            _gl.BindVertexArray(chunk.Vao);
            _gl.DrawElements(PrimitiveType.Triangles, chunk.IndexCount, DrawElementsType.UnsignedShort, null);
            LastFrameDrawCalls++;
            _gl.BindVertexArray(0);
            return;
        }

        bool baseVisible = ShowLayer0;
        bool overlayVisible = (ShowLayer1 && chunk.Layers.Length > 1) || (ShowLayer2 && chunk.Layers.Length > 2) || (ShowLayer3 && chunk.Layers.Length > 3);

        if (_wireframePassActive)
        {
            // Wireframe overlay lines are semi-transparent; keep blending on no matter
            // which layers this chunk would use in the fill pass.
            _gl.Enable(EnableCap.Blend);
            _gl.BlendFunc(BlendingFactor.SrcAlpha, BlendingFactor.OneMinusSrcAlpha);
            _gl.DepthMask(false);
        }
        else if (!baseVisible && overlayVisible)
        {
            _gl.Enable(EnableCap.Blend);
            _gl.BlendFunc(BlendingFactor.SrcAlpha, BlendingFactor.OneMinusSrcAlpha);
            _gl.DepthMask(false);
        }
        else
        {
            _gl.Disable(EnableCap.Blend);
            _gl.DepthMask(true);
        }

        _gl.DepthFunc(DepthFunction.Lequal);
        _shader.SetInt("uUseWeightedAlpha", chunk.UseWeightedAlpha ? 1 : 0);
        BindChunkLayerTextures(chunk, textureNames);

        _gl.BindVertexArray(chunk.Vao);
        _gl.DrawElements(PrimitiveType.Triangles, chunk.IndexCount, DrawElementsType.UnsignedShort, null);
        LastFrameDrawCalls++;
        _gl.BindVertexArray(0);

        _gl.Disable(EnableCap.Blend);
        _gl.DepthMask(true);
    }

    private void InitializeSamplerUniforms()
    {
        _shader.Use();
        _shader.SetInt("uDiffuse0", 0);
        _shader.SetInt("uDiffuse1", 1);
        _shader.SetInt("uDiffuse2", 2);
        _shader.SetInt("uDiffuse3", 3);
        _shader.SetInt("uAlpha1", 4);
        _shader.SetInt("uAlpha2", 5);
        _shader.SetInt("uAlpha3", 6);
        _shader.SetInt("uShadowSampler", 7);
    }

    private void SetActiveTextureUnit(int unit)
    {
        if (_activeTextureUnit == unit)
        {
            LastFrameActiveTextureSkips++;
            return;
        }

        _gl.ActiveTexture((TextureUnit)((int)TextureUnit.Texture0 + unit));
        _activeTextureUnit = unit;
        LastFrameActiveTextureCalls++;
    }

    private void BindTexture2D(int unit, uint texture)
    {
        if ((uint)unit >= (uint)_boundTexture2DByUnit.Length)
            return;
        if (_boundTexture2DByUnit[unit] == texture)
        {
            LastFrameBindTextureSkips++;
            return;
        }

        SetActiveTextureUnit(unit);
        _gl.BindTexture(TextureTarget.Texture2D, texture);
        _boundTexture2DByUnit[unit] = texture;
        LastFrameBindTextureCalls++;
    }

    private void BindTextureArray(int unit, uint texture)
    {
        if ((uint)unit >= (uint)_boundTexture2DByUnit.Length)
            return;
        if (_boundTexture2DByUnit[unit] == texture)
        {
            LastFrameBindTextureSkips++;
            return;
        }

        SetActiveTextureUnit(unit);
        _gl.BindTexture(TextureTarget.Texture2DArray, texture);
        _boundTexture2DByUnit[unit] = texture;
        LastFrameBindTextureCalls++;
    }

    private unsafe void CreateDiffuseArrayTexture(TerrainTileMesh tileMesh, List<string> textureNames)
    {
        int maxLayers = 256;
        try { maxLayers = _gl.GetInteger(GetPName.MaxArrayTextureLayers); } catch { }

        int requestedLayers = textureNames.Count;
        int layerCount = Math.Max(1, Math.Min(requestedLayers, maxLayers));

        int maxDimension = 0;
        for (int i = 0; i < Math.Min(textureNames.Count, layerCount); i++)
        {
            if (TryLoadTerrainTexturePixels(textureNames[i], out int width, out int height, out _))
                maxDimension = Math.Max(maxDimension, Math.Max(width, height));
        }

        int targetDimension = maxDimension switch
        {
            <= 0 => 256,
            <= 64 => 64,
            <= 128 => 128,
            <= 256 => 256,
            _ => 256,
        };

        uint texture = _gl.GenTexture();
        _gl.BindTexture(TextureTarget.Texture2DArray, texture);
        _gl.TexImage3D(TextureTarget.Texture2DArray, 0, InternalFormat.Rgba8, (uint)targetDimension, (uint)targetDimension, (uint)layerCount, 0, PixelFormat.Rgba, PixelType.UnsignedByte, (void*)0);

        for (int layer = 0; layer < layerCount; layer++)
        {
            byte[] pixels;
            int width;
            int height;
            if (layer < textureNames.Count && TryLoadTerrainTexturePixels(textureNames[layer], out width, out height, out pixels))
            {
                if (width != targetDimension || height != targetDimension)
                    pixels = ResampleRgbaNearest(pixels, width, height, targetDimension, targetDimension);
            }
            else
            {
                pixels = CreateSolidRgba(targetDimension, targetDimension, 255, 255, 255, 255);
            }

            fixed (byte* ptr = pixels)
            {
                _gl.TexSubImage3D(TextureTarget.Texture2DArray, 0, 0, 0, layer, (uint)targetDimension, (uint)targetDimension, 1, PixelFormat.Rgba, PixelType.UnsignedByte, ptr);
            }
        }

        _gl.TexParameter(TextureTarget.Texture2DArray, TextureParameterName.TextureMinFilter, (int)TextureMinFilter.LinearMipmapLinear);
        _gl.TexParameter(TextureTarget.Texture2DArray, TextureParameterName.TextureMagFilter, (int)TextureMagFilter.Linear);
        _gl.TexParameter(TextureTarget.Texture2DArray, TextureParameterName.TextureWrapS, (int)TextureWrapMode.Repeat);
        _gl.TexParameter(TextureTarget.Texture2DArray, TextureParameterName.TextureWrapT, (int)TextureWrapMode.Repeat);
        _gl.GenerateMipmap(TextureTarget.Texture2DArray);
        _gl.BindTexture(TextureTarget.Texture2DArray, 0);

        tileMesh.DiffuseArrayTexture = texture;
        tileMesh.DiffuseLayerCount = layerCount;
    }

    private static byte[] CreateSolidRgba(int width, int height, byte red, byte green, byte blue, byte alpha)
    {
        var data = new byte[width * height * 4];
        for (int i = 0; i < data.Length; i += 4)
        {
            data[i + 0] = red;
            data[i + 1] = green;
            data[i + 2] = blue;
            data[i + 3] = alpha;
        }
        return data;
    }

    private static byte[] ResampleRgbaNearest(byte[] source, int sourceWidth, int sourceHeight, int destWidth, int destHeight)
    {
        var dest = new byte[destWidth * destHeight * 4];
        for (int y = 0; y < destHeight; y++)
        {
            int srcY = (int)((long)y * sourceHeight / destHeight);
            for (int x = 0; x < destWidth; x++)
            {
                int srcX = (int)((long)x * sourceWidth / destWidth);
                int sourceIndex = (srcY * sourceWidth + srcX) * 4;
                int destIndex = (y * destWidth + x) * 4;
                dest[destIndex + 0] = source[sourceIndex + 0];
                dest[destIndex + 1] = source[sourceIndex + 1];
                dest[destIndex + 2] = source[sourceIndex + 2];
                dest[destIndex + 3] = source[sourceIndex + 3];
            }
        }

        return dest;
    }

    private bool TryLoadTerrainTexturePixels(string textureName, out int width, out int height, out byte[] pixels)
    {
        width = 0;
        height = 0;
        pixels = Array.Empty<byte>();
        if (string.IsNullOrEmpty(textureName))
            return false;

        byte[]? blpData = null;
        if (_dataSource != null)
        {
            blpData = _dataSource.ReadFile(textureName) ?? _dataSource.ReadFile(textureName.Replace('/', '\\'));
        }

        if (blpData == null || blpData.Length == 0)
        {
            if (_texturePathResolver != null)
            {
                var pngPath = _texturePathResolver(textureName);
                if (pngPath != null)
                    return TryLoadPngPixels(pngPath, out width, out height, out pixels);
            }

            return false;
        }

        try
        {
            using var stream = new MemoryStream(blpData);
            using var blp = new BlpFile(stream);
            using var image = blp.GetImage(0);
            width = image.Width;
            height = image.Height;

            // ImageSharp Image<Rgba32> is already tightly-packed RGBA
            pixels = new byte[width * height * 4];
            image.CopyPixelDataTo(pixels);

            return true;
        }
        catch
        {
            return false;
        }
    }

    private static bool TryLoadPngPixels(string pngPath, out int width, out int height, out byte[] pixels)
    {
        width = 0;
        height = 0;
        pixels = Array.Empty<byte>();

        try
        {
            using var image = SixLabors.ImageSharp.Image.Load<SixLabors.ImageSharp.PixelFormats.Rgba32>(pngPath);
            width = image.Width;
            height = image.Height;
            pixels = new byte[width * height * 4];
            image.CopyPixelDataTo(pixels);

            return true;
        }
        catch
        {
            return false;
        }
    }

    private void BindChunkLayerTextures(TerrainChunkMesh chunk, List<string> textureNames)
    {
        for (int layer = 0; layer < 4; layer++)
        {
            bool hasTexture = false;
            if (layer < chunk.Layers.Length)
            {
                int textureIndex = chunk.Layers[layer].TextureIndex;
                if (textureIndex >= 0 && textureIndex < textureNames.Count)
                {
                    uint texture = GetOrLoadTexture(textureNames[textureIndex]);
                    if (texture != 0)
                    {
                        BindTexture2D(layer, texture);
                        hasTexture = true;
                    }
                }
            }

            Uniform1Counted(_uHasTexLoc[layer], hasTexture ? 1 : 0);
        }

        for (int layer = 1; layer < 4; layer++)
        {
            bool hasAlpha = chunk.AlphaTextures.TryGetValue(layer, out uint alphaTexture) && alphaTexture != 0;
            if (hasAlpha)
                BindTexture2D(3 + layer, alphaTexture);

            Uniform1Counted(_uHasAlphaLoc[layer], hasAlpha ? 1 : 0);
            Uniform1Counted(_uImplicitAlphaLoc[layer], 0);
        }

        bool hasShadow = chunk.ShadowTexture != 0;
        if (hasShadow)
            BindTexture2D(7, chunk.ShadowTexture);

        Uniform1Counted(_uHasShadowLoc, hasShadow ? 1 : 0);
    }

    /// <summary>
    /// Flat line color for the terrain wireframe overlay passes. Semi-transparent white:
    /// the operator rejected the opaque amber as too bright and consuming.
    /// </summary>
    private static readonly Vector4 TerrainWireframeLineColor = new(1.0f, 1.0f, 1.0f, 0.35f);

    /// <summary>True only during a wireframe overlay submission, so <see cref="RenderChunk"/>
    /// keeps alpha blending on for the translucent lines regardless of layer visibility.</summary>
    private bool _wireframePassActive;

    public bool IsWireframe => _wireframe;

    public void ToggleWireframe()
    {
        _wireframe = !_wireframe;
    }

    private uint GetOrLoadTexture(string textureName)
    {
        if (string.IsNullOrEmpty(textureName))
            return 0;
        if (_textureCache.TryGetValue(textureName, out uint cached))
            return cached;

        uint texture = LoadTerrainTexture(textureName);
        _textureCache[textureName] = texture;
        return texture;
    }

    private unsafe uint LoadTerrainTexture(string textureName)
    {
        if (TryLoadTerrainBlpTexture(textureName, out uint directTexture))
            return directTexture;

        if (_dataSource is not null)
        {
            string? companionPath = TerrainTextureFallbackPolicy.GetSpecularCompanionPath(textureName);
            if (companionPath is not null
                && TryLoadTerrainBlpTexture(companionPath, out uint companionTexture))
            {
                ViewerLog.Trace(
                    $"[TerrainRenderer] Recovered terrain texture '{textureName}' from '{companionPath}' " +
                    $"({TerrainTextureFallbackPolicy.SpecularCompanionRgbProxy}).");
                return companionTexture;
            }

            IReadOnlyList<string> knownBlpPaths = _dataSource.GetFileList(".blp");
            foreach (TerrainTextureFallbackCandidate candidate in TerrainTextureFallbackPolicy.GetRelatedDiffuseRgbProxyCandidates(textureName, knownBlpPaths))
            {
                if (!TryLoadTerrainBlpTexture(candidate.ResolvedPath, out uint fallbackTexture))
                    continue;

                ViewerLog.Trace(
                    $"[TerrainRenderer] Recovered terrain texture '{textureName}' from '{candidate.ResolvedPath}' " +
                    $"({candidate.ResolutionKind}).");
                return fallbackTexture;
            }

            foreach (TerrainTextureFallbackCandidate candidate in TerrainTextureFallbackPolicy.GetCatalogRgbLastResortCandidates(textureName, knownBlpPaths))
            {
                if (!TryLoadTerrainBlpTexture(candidate.ResolvedPath, out uint fallbackTexture))
                    continue;

                ViewerLog.Trace(
                    $"[TerrainRenderer] Recovered terrain texture '{textureName}' from catalog fallback " +
                    $"'{candidate.ResolvedPath}' ({candidate.ResolutionKind}).");
                return fallbackTexture;
            }
        }

        if (_texturePathResolver != null)
        {
            var pngPath = _texturePathResolver(textureName);
            if (pngPath != null)
                return LoadPngTexture(pngPath);
        }

        return 0;
    }

    private unsafe bool TryLoadTerrainBlpTexture(string textureName, out uint texture)
    {
        texture = 0;
        byte[]? blpData = _dataSource?.ReadFile(textureName)
                          ?? _dataSource?.ReadFile(textureName.Replace('/', '\\'));
        if (blpData == null || blpData.Length == 0)
            return false;

        try
        {
            using var stream = new MemoryStream(blpData);
            using var blp = new BlpFile(stream);
            using var image = blp.GetImage(0);
            int width = image.Width;
            int height = image.Height;

            // ImageSharp Image<Rgba32> is already tightly-packed RGBA
            var pixels = new byte[width * height * 4];
            image.CopyPixelDataTo(pixels);

            texture = _gl.GenTexture();
            _gl.BindTexture(TextureTarget.Texture2D, texture);
            fixed (byte* ptr = pixels)
            {
                _gl.TexImage2D(TextureTarget.Texture2D, 0, InternalFormat.Rgba, (uint)width, (uint)height, 0, PixelFormat.Rgba, PixelType.UnsignedByte, ptr);
            }

            _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMinFilter, (int)TextureMinFilter.LinearMipmapLinear);
            _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMagFilter, (int)TextureMagFilter.Linear);
            _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureWrapS, (int)TextureWrapMode.Repeat);
            _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureWrapT, (int)TextureWrapMode.Repeat);
            _gl.GenerateMipmap(TextureTarget.Texture2D);
            _gl.BindTexture(TextureTarget.Texture2D, 0);
            return true;
        }
        catch (Exception ex)
        {
            ViewerLog.Trace($"[TerrainRenderer] Failed to load texture {textureName}: {ex.Message}");
            texture = 0;
            return false;
        }
    }

    private unsafe uint LoadPngTexture(string pngPath)
    {
        try
        {
            using var image = SixLabors.ImageSharp.Image.Load<SixLabors.ImageSharp.PixelFormats.Rgba32>(pngPath);
            int width = image.Width;
            int height = image.Height;
            var pixels = new byte[width * height * 4];
            image.CopyPixelDataTo(pixels);

            uint texture = _gl.GenTexture();
            _gl.BindTexture(TextureTarget.Texture2D, texture);
            fixed (byte* ptr = pixels)
            {
                _gl.TexImage2D(TextureTarget.Texture2D, 0, InternalFormat.Rgba, (uint)width, (uint)height, 0, PixelFormat.Rgba, PixelType.UnsignedByte, ptr);
            }

            _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMinFilter, (int)TextureMinFilter.LinearMipmapLinear);
            _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMagFilter, (int)TextureMagFilter.Linear);
            _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureWrapS, (int)TextureWrapMode.Repeat);
            _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureWrapT, (int)TextureWrapMode.Repeat);
            _gl.GenerateMipmap(TextureTarget.Texture2D);
            _gl.BindTexture(TextureTarget.Texture2D, 0);
            return texture;
        }
        catch (Exception ex)
        {
            ViewerLog.Trace($"[TerrainRenderer] Failed to load PNG texture {pngPath}: {ex.Message}");
            return 0;
        }
    }

    private unsafe void UploadAlphaTextures(TerrainChunkMesh chunk)
    {
        foreach (var kvp in chunk.AlphaMaps)
        {
            int layer = kvp.Key;
            byte[] alphaData = kvp.Value;
            if (alphaData.Length < 64 * 64)
                continue;

            uint texture = _gl.GenTexture();
            _gl.BindTexture(TextureTarget.Texture2D, texture);
            fixed (byte* ptr = alphaData)
            {
                _gl.TexImage2D(TextureTarget.Texture2D, 0, InternalFormat.R8, 64, 64, 0, PixelFormat.Red, PixelType.UnsignedByte, ptr);
            }

            _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMinFilter, (int)TextureMinFilter.Linear);
            _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMagFilter, (int)TextureMagFilter.Linear);
            _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureWrapS, (int)TextureWrapMode.ClampToEdge);
            _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureWrapT, (int)TextureWrapMode.ClampToEdge);
            _gl.BindTexture(TextureTarget.Texture2D, 0);
            chunk.AlphaTextures[layer] = texture;
        }
    }

    private unsafe void UploadShadowTexture(TerrainChunkMesh chunk)
    {
        if (chunk.ShadowMap == null || chunk.ShadowMap.Length < 64 * 64)
            return;

        uint texture = _gl.GenTexture();
        _gl.BindTexture(TextureTarget.Texture2D, texture);
        fixed (byte* ptr = chunk.ShadowMap)
        {
            _gl.TexImage2D(TextureTarget.Texture2D, 0, InternalFormat.R8, 64, 64, 0, PixelFormat.Red, PixelType.UnsignedByte, ptr);
        }

        _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMinFilter, (int)TextureMinFilter.Linear);
        _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMagFilter, (int)TextureMagFilter.Linear);
        _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureWrapS, (int)TextureWrapMode.ClampToEdge);
        _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureWrapT, (int)TextureWrapMode.ClampToEdge);
        _gl.BindTexture(TextureTarget.Texture2D, 0);
        chunk.ShadowTexture = texture;
    }

    private unsafe uint UploadSingleChannelTexture(byte[] data)
    {
        uint texture = _gl.GenTexture();
        _gl.BindTexture(TextureTarget.Texture2D, texture);
        fixed (byte* ptr = data)
        {
            _gl.TexImage2D(TextureTarget.Texture2D, 0, InternalFormat.R8, 64, 64, 0, PixelFormat.Red, PixelType.UnsignedByte, ptr);
        }

        _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMinFilter, (int)TextureMinFilter.Linear);
        _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMagFilter, (int)TextureMagFilter.Linear);
        _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureWrapS, (int)TextureWrapMode.ClampToEdge);
        _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureWrapT, (int)TextureWrapMode.ClampToEdge);
        _gl.BindTexture(TextureTarget.Texture2D, 0);
        return texture;
    }

    private void UploadLocalLights(LocalLightUniforms uniforms, SceneLightManager? sceneLights, Vector3 boundsMin, Vector3 boundsMax)
    {
        if (uniforms.CountLocation < 0)
            return;

        int count = sceneLights == null
            ? 0
            : sceneLights.QueryAffecting(boundsMin, boundsMax, _localLightUploadScratch);

        _gl.Uniform1(uniforms.CountLocation, count);
        for (int i = 0; i < count; i++)
        {
            SceneLight light = _localLightUploadScratch[i];
            Vector3 color = ClampVector(light.Color, 0.0f, 4.0f);
            float intensity = Math.Clamp(FiniteOrDefault(light.Intensity, 0.0f), 0.0f, 4.0f);
            float start = Math.Clamp(FiniteOrDefault(light.AttenuationStart, 0.0f), 0.0f, 100000.0f);
            float end = MathF.Max(Math.Clamp(FiniteOrDefault(light.AttenuationEnd, 0.0f), 0.0f, 100000.0f), start + 0.001f);

            _gl.Uniform3(uniforms.PosLocations[i], light.Position.X, light.Position.Y, light.Position.Z);
            _gl.Uniform3(uniforms.ColorLocations[i], color.X, color.Y, color.Z);
            _gl.Uniform1(uniforms.IntensityLocations[i], intensity);
            _gl.Uniform1(uniforms.StartLocations[i], start);
            _gl.Uniform1(uniforms.EndLocations[i], end);
        }
    }

    private static Vector3 ClampVector(Vector3 value, float min, float max)
        => new(
            Math.Clamp(FiniteOrDefault(value.X, 0.0f), min, max),
            Math.Clamp(FiniteOrDefault(value.Y, 0.0f), min, max),
            Math.Clamp(FiniteOrDefault(value.Z, 0.0f), min, max));

    private static float FiniteOrDefault(float value, float fallback)
        => float.IsFinite(value) ? value : fallback;

    private sealed class LocalLightUniforms
    {
        public int CountLocation { get; init; } = -1;

        public int[] PosLocations { get; } = new int[MaxTerrainLocalLights];

        public int[] ColorLocations { get; } = new int[MaxTerrainLocalLights];

        public int[] IntensityLocations { get; } = new int[MaxTerrainLocalLights];

        public int[] StartLocations { get; } = new int[MaxTerrainLocalLights];

        public int[] EndLocations { get; } = new int[MaxTerrainLocalLights];

        public static LocalLightUniforms Resolve(ShaderProgram shader)
        {
            var uniforms = new LocalLightUniforms
            {
                CountLocation = shader.GetUniformLocation("uLocalLightCount")
            };

            for (int i = 0; i < MaxTerrainLocalLights; i++)
            {
                uniforms.PosLocations[i] = shader.GetUniformLocation($"uLocalLightPos[{i}]");
                uniforms.ColorLocations[i] = shader.GetUniformLocation($"uLocalLightColor[{i}]");
                uniforms.IntensityLocations[i] = shader.GetUniformLocation($"uLocalLightIntensity[{i}]");
                uniforms.StartLocations[i] = shader.GetUniformLocation($"uLocalLightStart[{i}]");
                uniforms.EndLocations[i] = shader.GetUniformLocation($"uLocalLightEnd[{i}]");
            }

            return uniforms;
        }
    }

    private ShaderProgram CreateTerrainShader()
    {
        string vertSrc = @"
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aTexCoord;
layout(location = 5) in vec4 aVertexColor;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform vec3 uLightDir;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out float vDiffuse;
out vec2 vTexCoord;
out vec4 vVertexColor;

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vec3 worldNormal = normalize(mat3(uModel) * aNormal);
    vWorldNormal = worldNormal;
    vDiffuse = max(dot(worldNormal, normalize(uLightDir)), 0.0);
    vTexCoord = aTexCoord;
    vVertexColor = aVertexColor;
    gl_Position = uProj * uView * worldPos;
}
";

        string fragSrc = @"
#version 330 core
in vec3 vWorldPos;
in vec3 vWorldNormal;
in float vDiffuse;
in vec2 vTexCoord;
in vec4 vVertexColor;

uniform sampler2D uDiffuse0;
uniform sampler2D uDiffuse1;
uniform sampler2D uDiffuse2;
uniform sampler2D uDiffuse3;
uniform sampler2D uAlpha1;
uniform sampler2D uAlpha2;
uniform sampler2D uAlpha3;
uniform sampler2D uShadowSampler;

uniform int uUseWorldUV;
uniform int uUseMccv;
uniform int uUseWeightedAlpha;
uniform int uAlphaDebugChannel;
uniform int uHasTex0;
uniform int uHasTex1;
uniform int uHasTex2;
uniform int uHasTex3;
uniform int uHasAlpha1;
uniform int uHasAlpha2;
uniform int uHasAlpha3;
uniform int uImplicitAlpha1;
uniform int uImplicitAlpha2;
uniform int uImplicitAlpha3;
    uniform int uHasShadowMap;
    uniform int uShowLayer0;
    uniform int uShowLayer1;
    uniform int uShowLayer2;
    uniform int uShowLayer3;
    uniform int uShowChunkGrid;
    uniform int uShowTileGrid;
    uniform int uShowCellGrid;
    uniform int uShowAlphaMask;
    uniform int uShowShadowMap;
uniform float uShadowStrength;
uniform float uLayerOpacity[8];
uniform float uAlphaMaskBlend;
uniform int uShowContours;
uniform float uContourInterval;
uniform vec3 uLightColor;
uniform vec3 uAmbientColor;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;
uniform vec3 uCameraPos;
uniform int uLocalLightCount;
uniform vec3 uLocalLightPos[8];
uniform vec3 uLocalLightColor[8];
uniform float uLocalLightIntensity[8];
uniform float uLocalLightStart[8];
uniform float uLocalLightEnd[8];
uniform float uOpacity;
uniform int uWireframe;
uniform vec4 uWireframeColor;

out vec4 FragColor;

vec4 SampleDiffuse(int hasTex, sampler2D s, vec2 uv)
{
    if (hasTex == 1 && uShowAlphaMask == 0)
        return texture(s, uv);
    return vec4(1.0, 1.0, 1.0, 1.0);
}

void main() {
    // Wireframe overlay pass: flat line color, no texturing. Re-drawing the textured
    // fill shader in line mode produced lines identical in color to the surface beneath
    // them, which made the terrain wireframe toggle appear to do nothing.
    if (uWireframe == 1) {
        FragColor = uWireframeColor;
        return;
    }

    float texScale = 8.0 / 33.333;
    vec2 diffuseUV = (uUseWorldUV == 1) ? (vec2(-vWorldPos.y, -vWorldPos.x) * texScale) : (vTexCoord * 8.0);

    float a1Raw = (uHasAlpha1 == 1) ? texture(uAlpha1, vTexCoord).r : 0.0;
    float a2Raw = (uHasAlpha2 == 1) ? texture(uAlpha2, vTexCoord).r : 0.0;
    float a3Raw = (uHasAlpha3 == 1) ? texture(uAlpha3, vTexCoord).r : 0.0;

    float a1 = (uShowLayer1 == 1) ? a1Raw : 0.0;
    float a2 = (uShowLayer2 == 1) ? a2Raw : 0.0;
    float a3 = (uShowLayer3 == 1) ? a3Raw : 0.0;

    float alphaDbg = -1.0;
    if (uShowAlphaMask == 1 || uAlphaMaskBlend > 0.0) {
        alphaDbg = 1.0;
        if (uAlphaDebugChannel == 1) alphaDbg = (uShowLayer1 == 1) ? a1Raw : 0.0;
        else if (uAlphaDebugChannel == 2) alphaDbg = (uShowLayer2 == 1) ? a2Raw : 0.0;
        else if (uAlphaDebugChannel == 3) alphaDbg = (uShowLayer3 == 1) ? a3Raw : 0.0;
        else {
            float inv = 1.0;
            if (uShowLayer1 == 1) inv *= (1.0 - clamp(a1Raw, 0.0, 1.0));
            if (uShowLayer2 == 1) inv *= (1.0 - clamp(a2Raw, 0.0, 1.0));
            if (uShowLayer3 == 1) inv *= (1.0 - clamp(a3Raw, 0.0, 1.0));
            alphaDbg = 1.0 - inv;
        }
    }

    float shadowVisibility = (uShowShadowMap == 1 && uHasShadowMap == 1)
        ? 1.0 - clamp(texture(uShadowSampler, vTexCoord).r, 0.0, 1.0) * clamp(uShadowStrength, 0.0, 1.0)
        : 1.0;
    vec3 localLight = vec3(0.0);
    for (int i = 0; i < 8; i++) {
        if (i >= uLocalLightCount)
            break;

        vec3 toLight = uLocalLightPos[i] - vWorldPos;
        float distanceToLight = length(toLight);
        float attenuationRange = max(uLocalLightEnd[i] - uLocalLightStart[i], 0.001);
        float attenuation = clamp((uLocalLightEnd[i] - distanceToLight) / attenuationRange, 0.0, 1.0);
        vec3 toLightDir = distanceToLight > 0.0001 ? toLight / distanceToLight : vec3(0.0, 0.0, 1.0);
        float localDiffuse = max(dot(normalize(vWorldNormal), toLightDir), 0.0);
        localLight += max(uLocalLightColor[i], vec3(0.0))
            * clamp(uLocalLightIntensity[i], 0.0, 4.0)
            * attenuation
            * localDiffuse;
    }
    vec3 lighting = uAmbientColor + uLightColor * vDiffuse * shadowVisibility + localLight;
    bool has0 = (uShowLayer0 == 1 && uHasTex0 == 1);
    bool has1 = (uShowLayer1 == 1 && uHasTex1 == 1);
    bool has2 = (uShowLayer2 == 1 && uHasTex2 == 1);
    bool has3 = (uShowLayer3 == 1 && uHasTex3 == 1);

    vec3 result = vec3(0.0);
    bool hasBase = false;
    float accumulatedAlpha = 0.0;

    if (uUseWeightedAlpha == 1) {
        // Binary-verified 3.0.1/3.3.x terrain*w weighted blend (MPHD & 0x04):
        // w0 = max(0, 1 - a1 - a2 - a3), color = w0*c0 + a1*c1 + a2*c2 + a3*c3.
        float w1 = has1 ? a1 : 0.0;
        float w2 = has2 ? a2 : 0.0;
        float w3 = has3 ? a3 : 0.0;
        float sumOverlay = w1 + w2 + w3;
        float w0 = has0 ? max(0.0, 1.0 - sumOverlay) : 0.0;
        vec3 acc = vec3(0.0);
        float totalW = 0.0;
        if (has0 && w0 > 0.0) {
            acc += SampleDiffuse(uHasTex0, uDiffuse0, diffuseUV).rgb * w0;
            totalW += w0;
        }
        if (has1 && w1 > 0.0) {
            acc += texture(uDiffuse1, diffuseUV).rgb * w1;
            totalW += w1;
        }
        if (has2 && w2 > 0.0) {
            acc += texture(uDiffuse2, diffuseUV).rgb * w2;
            totalW += w2;
        }
        if (has3 && w3 > 0.0) {
            acc += texture(uDiffuse3, diffuseUV).rgb * w3;
            totalW += w3;
        }
        if (totalW > 0.0) {
            result = (totalW > 1.0) ? (acc / totalW) : acc;
            hasBase = true;
            accumulatedAlpha = clamp(totalW, 0.0, 1.0);
        }
    } else {
        if (has0) {
            vec4 c0 = SampleDiffuse(uHasTex0, uDiffuse0, diffuseUV);
            result = c0.rgb;
            hasBase = true;
            accumulatedAlpha = 1.0;
        }
        if (has1 && a1 > 0.0) {
            vec4 c1 = texture(uDiffuse1, diffuseUV);
            if (hasBase) {
                result = mix(result, c1.rgb, a1);
                accumulatedAlpha = accumulatedAlpha + a1 * (1.0 - accumulatedAlpha);
            } else {
                result = c1.rgb;
                hasBase = true;
                accumulatedAlpha = a1;
            }
        }
        if (has2 && a2 > 0.0) {
            vec4 c2 = texture(uDiffuse2, diffuseUV);
            if (hasBase) {
                result = mix(result, c2.rgb, a2);
                accumulatedAlpha = accumulatedAlpha + a2 * (1.0 - accumulatedAlpha);
            } else {
                result = c2.rgb;
                hasBase = true;
                accumulatedAlpha = a2;
            }
        }
        if (has3 && a3 > 0.0) {
            vec4 c3 = texture(uDiffuse3, diffuseUV);
            if (hasBase) {
                result = mix(result, c3.rgb, a3);
                accumulatedAlpha = accumulatedAlpha + a3 * (1.0 - accumulatedAlpha);
            } else {
                result = c3.rgb;
                hasBase = true;
                accumulatedAlpha = a3;
            }
        }
    }

    if (hasBase) {
        result = result * lighting;
    } else {
        // Whiteplate fallback: untextured terrain diffuse is pure white lit by scene lighting.
        result = vec3(1.0) * lighting;
    }

    // MCCV is a BGRA CImVector whose RGB multiplies terrain colour, 127 being neutral.
    // The fourth byte is NOT an opacity and must not gate the tint: Blizzard tiles store
    // alpha 255 while fan-painted tiles store 0, so the old strength term discarded all of
    // the latter's paint. Removing it is a no-op where alpha is 255, since mix(x, y, 1) == y.
    // Keep this source pure ASCII - GLSL rejects non-ASCII bytes even inside comments.
    vec3 tintColor = clamp(vVertexColor.rgb * 2.0, 0.0, 2.0);
    vec3 vertexTint = (uUseMccv == 1) ? tintColor : vec3(1.0);
    result *= vertexTint;

    float dist = length(vWorldPos - uCameraPos);
    float fogFactor = clamp((uFogEnd - dist) / (uFogEnd - uFogStart), 0.0, 1.0);
    vec3 finalColor = mix(uFogColor, result, fogFactor);

    if (uShowContours == 1 && uShowLayer0 == 1) {
        float height = vWorldPos.z;
        float interval = max(uContourInterval, 0.5);
        float dh = fwidth(height);
        float modH = mod(height, interval);
        float lineWidth = max(dh * 0.8, 0.02);
        float d0 = min(modH, interval - modH);
        float contourLine = 1.0 - smoothstep(0.0, lineWidth, d0);
        contourLine = contourLine > 0.1 ? contourLine : 0.0;
        float majorInterval = interval * 5.0;
        float modMajor = mod(height, majorInterval);
        float majorLineWidth = max(dh * 1.2, 0.04);
        float d1 = min(modMajor, majorInterval - modMajor);
        float majorLine = 1.0 - smoothstep(0.0, majorLineWidth, d1);
        majorLine = majorLine > 0.1 ? majorLine : 0.0;
        vec3 minorColor = mix(finalColor, vec3(0.0), 0.4);
        vec3 majorColor = mix(finalColor, vec3(0.0), 0.6);
        finalColor = mix(finalColor, minorColor, contourLine);
        finalColor = mix(finalColor, majorColor, majorLine);
    }

    if (uShowAlphaMask == 1 && alphaDbg >= 0.0) {
        finalColor = vec3(alphaDbg);
    } else if (uAlphaMaskBlend > 0.0 && alphaDbg >= 0.0) {
        finalColor = mix(finalColor, vec3(alphaDbg), clamp(uAlphaMaskBlend, 0.0, 1.0));
    } else if (uAlphaMaskBlend > 0.0 && alphaDbg >= 0.0) {
        finalColor = mix(finalColor, vec3(alphaDbg), clamp(uAlphaMaskBlend, 0.0, 1.0));
    }

    if (uShowLayer0 == 1) {
        if (uShowChunkGrid == 1) {
            float chunkSize = 33.333;
            vec2 chunkUv = vWorldPos.xy / chunkSize;
            vec2 chunkFrac = fract(chunkUv);
            // Derivative-based width keeps chunk lines crisp and moire-free, and
            // slightly stronger than before so they read beside the toned-down
            // cell overlay (operator feedback 2026-09-06).
            vec2 chunkGrad = max(fwidth(chunkUv), vec2(1e-4));
            float d = min(min(chunkFrac.x, 1.0 - chunkFrac.x) / chunkGrad.x,
                          min(chunkFrac.y, 1.0 - chunkFrac.y) / chunkGrad.y);
            float core = 1.0 - smoothstep(0.0, 1.2, d);
            float glow = 1.0 - smoothstep(1.2, 4.0, d);
            float chunkLine = clamp(core + glow * 0.3, 0.0, 1.0);
            finalColor = mix(finalColor, vec3(0.0, 1.0, 1.0), chunkLine * 0.75);
        }
        if (uShowCellGrid == 1) {
            float cellSize = 2.0833125; // 33.333 / 16 (each chunk subdivided into 16x16 cells)
            vec2 cellUv = vWorldPos.xy / cellSize;
            vec2 cellFrac = fract(cellUv);
            // Screen-space derivative width: the line stays ~1px at any distance
            // and cannot alias into a moire pattern (the old fixed step()
            // threshold was width-invariant and shimmered badly in the distance).
            vec2 cellGrad = max(fwidth(cellUv), vec2(1e-4));
            float dx = min(cellFrac.x, 1.0 - cellFrac.x) / cellGrad.x;
            float dy = min(cellFrac.y, 1.0 - cellFrac.y) / cellGrad.y;
            float d = min(dx, dy);                          // px distance to nearest cell line
            float core = 1.0 - smoothstep(0.0, 1.0, d);     // crisp ~1px neon core
            float glow = 1.0 - smoothstep(1.0, 5.0, d);     // soft halo so the neon reads from afar
            // Fade cells out completely once they approach sub-pixel density.
            float detailFade = clamp(1.0 - (max(cellGrad.x, cellGrad.y) - 0.35) * 2.0, 0.0, 1.0);
            // Dissolve with fog like every other distant surface.
            float fade = fogFactor * fogFactor * detailFade;
            // Toned down 2026-09-06: the neon was far too opaque next to the
            // other overlays; the glow now reads as an accent, not a flood.
            float cellLine = clamp((core + glow * 0.3) * fade, 0.0, 1.0);
            finalColor = mix(finalColor, vec3(0.35, 1.0, 0.35), cellLine * 0.45);
        }
        if (uShowTileGrid == 1) {
            float tileSize = 533.333;
            vec2 tileUv = vWorldPos.xy / tileSize;
            vec2 tileFrac = fract(tileUv);
            // Derivative-based width keeps tile boundaries readable at range.
            vec2 tileGrad = max(fwidth(tileUv), vec2(1e-4));
            float d = min(min(tileFrac.x, 1.0 - tileFrac.x) / tileGrad.x,
                          min(tileFrac.y, 1.0 - tileFrac.y) / tileGrad.y);
            float core = 1.0 - smoothstep(0.0, 1.2, d);
            float glow = 1.0 - smoothstep(1.2, 4.0, d);
            float tileLine = clamp(core + glow * 0.3, 0.0, 1.0);
            finalColor = mix(finalColor, vec3(1.0, 0.3, 0.0), tileLine * 0.9);
        }
    }

    float outAlpha = 1.0;
    if (uShowLayer0 == 0) {
        outAlpha = clamp(accumulatedAlpha, 0.0, 1.0);
    }

    FragColor = vec4(finalColor, outAlpha * uOpacity);
}
";

        var program = ShaderProgram.Create(_gl, vertSrc, fragSrc);
        program.Use();
        program.SetInt("uDiffuse0", 0);
        program.SetInt("uDiffuse1", 1);
        program.SetInt("uDiffuse2", 2);
        program.SetInt("uDiffuse3", 3);
        program.SetInt("uAlpha1", 4);
        program.SetInt("uAlpha2", 5);
        program.SetInt("uAlpha3", 6);
        program.SetInt("uShadowSampler", 7);
        return program;
    }

    private ShaderProgram CreateTileTerrainShader()
    {
        string vertSrc = @"
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aTexCoord;
layout(location = 3) in uint aChunkSlice;
layout(location = 4) in uvec4 aTexIdx;
layout(location = 5) in vec4 aVertexColor;
layout(location = 6) in uvec4 aTexIdxExt;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform vec3 uLightDir;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out float vDiffuse;
out vec2 vTexCoord;
out vec4 vVertexColor;
flat out uint vChunkSlice;
flat out uvec4 vTexIdx;
flat out uvec4 vTexIdxExt;

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vec3 worldNormal = normalize(mat3(uModel) * aNormal);
    vWorldNormal = worldNormal;
    vDiffuse = max(dot(worldNormal, normalize(uLightDir)), 0.0);
    vTexCoord = aTexCoord;
    vVertexColor = aVertexColor;
    vChunkSlice = aChunkSlice;
    vTexIdx = aTexIdx;
    vTexIdxExt = aTexIdxExt;
    gl_Position = uProj * uView * worldPos;
}
";

        string fragSrc = @"
#version 330 core
in vec3 vWorldPos;
in vec3 vWorldNormal;
in float vDiffuse;
in vec2 vTexCoord;
in vec4 vVertexColor;
flat in uint vChunkSlice;
flat in uvec4 vTexIdx;
flat in uvec4 vTexIdxExt;

uniform sampler2DArray uDiffuseArray;
uniform sampler2DArray uAlphaShadowArray;
uniform sampler2DArray uAlphaExtArray;
uniform int uHasAlphaExt;
uniform int uDiffuseLayerCount;
uniform float uOpacity;
uniform int uUseWorldUV;
uniform int uUseMccv;
uniform int uUseWeightedAlpha;
uniform int uAlphaDebugChannel;
uniform int uShowLayerMask;
    uniform int uShowChunkGrid;
    uniform int uShowTileGrid;
    uniform int uShowCellGrid;
    uniform int uShowAlphaMask;
    uniform int uShowShadowMap;
uniform float uShadowStrength;
uniform float uLayerOpacity[8];
uniform float uAlphaMaskBlend;
uniform int uShowContours;
uniform float uContourInterval;
uniform vec3 uLightColor;
uniform vec3 uAmbientColor;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;
uniform vec3 uCameraPos;
uniform int uLocalLightCount;
uniform vec3 uLocalLightPos[8];
uniform vec3 uLocalLightColor[8];
uniform float uLocalLightIntensity[8];
uniform float uLocalLightStart[8];
uniform float uLocalLightEnd[8];
uniform int uWireframe;
uniform vec4 uWireframeColor;

out vec4 FragColor;

bool HasLayer(uint idx) {
    return (idx != 65535u) && (int(idx) >= 0) && (int(idx) < uDiffuseLayerCount);
}

void main() {
    // Wireframe overlay pass: flat line color, no texturing (see chunk shader note).
    if (uWireframe == 1) {
        FragColor = uWireframeColor;
        return;
    }

    float texScale = 8.0 / 33.333;
    vec2 diffuseUV = (uUseWorldUV == 1) ? (vec2(-vWorldPos.y, -vWorldPos.x) * texScale) : (vTexCoord * 8.0);

    vec4 alphaShadow = texture(uAlphaShadowArray, vec3(vTexCoord, float(vChunkSlice)));
    vec4 alphaExt = (uHasAlphaExt == 1) ? texture(uAlphaExtArray, vec3(vTexCoord, float(vChunkSlice))) : vec4(0.0);

    // Up to 8 layers: indices 0..3 in vTexIdx and 4..7 in vTexIdxExt; alpha 1..3 in the shadow
    // array RGB and alpha 4..7 in the extension array RGBA. Layer 0 has no alpha.
    uint texIdx[8] = uint[8](vTexIdx.x, vTexIdx.y, vTexIdx.z, vTexIdx.w, vTexIdxExt.x, vTexIdxExt.y, vTexIdxExt.z, vTexIdxExt.w);
    float alphaRaw[8] = float[8](1.0, alphaShadow.r, alphaShadow.g, alphaShadow.b, alphaExt.r, alphaExt.g, alphaExt.b, alphaExt.a);
    bool visible[8];
    for (int i = 0; i < 8; i++)
        visible[i] = ((uShowLayerMask >> i) & 1) == 1 && HasLayer(texIdx[i]);

    float alphaDbg = -1.0;
    if (uShowAlphaMask == 1 || uAlphaMaskBlend > 0.0) {
        alphaDbg = 1.0;
        if (uAlphaDebugChannel >= 1 && uAlphaDebugChannel <= 7) {
            alphaDbg = visible[uAlphaDebugChannel] ? alphaRaw[uAlphaDebugChannel] : 0.0;
        } else {
            float inv = 1.0;
            for (int i = 1; i < 8; i++) {
                if (visible[i]) {
                    inv *= (1.0 - clamp(alphaRaw[i], 0.0, 1.0));
                }
            }
            alphaDbg = 1.0 - inv;
        }
    }

    float shadowVisibility = (uShowShadowMap == 1)
        ? 1.0 - clamp(alphaShadow.a, 0.0, 1.0) * clamp(uShadowStrength, 0.0, 1.0)
        : 1.0;
    vec3 localLight = vec3(0.0);
    for (int i = 0; i < 8; i++) {
        if (i >= uLocalLightCount)
            break;

        vec3 toLight = uLocalLightPos[i] - vWorldPos;
        float distanceToLight = length(toLight);
        float attenuationRange = max(uLocalLightEnd[i] - uLocalLightStart[i], 0.001);
        float attenuation = clamp((uLocalLightEnd[i] - distanceToLight) / attenuationRange, 0.0, 1.0);
        vec3 toLightDir = distanceToLight > 0.0001 ? toLight / distanceToLight : vec3(0.0, 0.0, 1.0);
        float localDiffuse = max(dot(normalize(vWorldNormal), toLightDir), 0.0);
        localLight += max(uLocalLightColor[i], vec3(0.0))
            * clamp(uLocalLightIntensity[i], 0.0, 4.0)
            * attenuation
            * localDiffuse;
    }
    vec3 lighting = uAmbientColor + uLightColor * vDiffuse * shadowVisibility + localLight;
    vec3 result = vec3(0.0);
    bool hasBase = false;
    float accumulatedAlpha = 0.0;

    if (uUseWeightedAlpha == 1) {
        // Binary-verified 3.0.1/3.3.x terrain*w weighted blend (MPHD & 0x04):
        // w0 = max(0, 1 - sum(a_i)), color = w0*c0 + sum(a_i*c_i).
        float sumOverlay = 0.0;
        for (int i = 1; i < 8; i++) {
            if (visible[i]) {
                sumOverlay += alphaRaw[i] * clamp(uLayerOpacity[i], 0.0, 1.0);
            }
        }
        float w0 = visible[0] ? max(0.0, 1.0 - sumOverlay) * clamp(uLayerOpacity[0], 0.0, 1.0) : 0.0;
        vec3 acc = vec3(0.0);
        float totalW = 0.0;
        if (visible[0] && w0 > 0.0) {
            acc += texture(uDiffuseArray, vec3(diffuseUV, float(texIdx[0]))).rgb * w0;
            totalW += w0;
        }
        for (int i = 1; i < 8; i++) {
            if (visible[i]) {
                float a = alphaRaw[i] * clamp(uLayerOpacity[i], 0.0, 1.0);
                if (a > 0.0) {
                    acc += texture(uDiffuseArray, vec3(diffuseUV, float(texIdx[i]))).rgb * a;
                    totalW += a;
                }
            }
        }
        if (totalW > 0.0) {
            result = (totalW > 1.0) ? (acc / totalW) : acc;
            hasBase = true;
            accumulatedAlpha = clamp(totalW, 0.0, 1.0);
        }
    } else {
        if (visible[0]) {
            result = texture(uDiffuseArray, vec3(diffuseUV, float(texIdx[0]))).rgb * clamp(uLayerOpacity[0], 0.0, 1.0);
            hasBase = true;
            accumulatedAlpha = 1.0;
        }

        for (int i = 1; i < 8; i++) {
            if (visible[i]) {
                float a = alphaRaw[i] * clamp(uLayerOpacity[i], 0.0, 1.0);
                if (a > 0.0) {
                    vec4 layerColor = texture(uDiffuseArray, vec3(diffuseUV, float(texIdx[i])));
                    if (hasBase) {
                        result = mix(result, layerColor.rgb, a);
                        accumulatedAlpha = accumulatedAlpha + a * (1.0 - accumulatedAlpha);
                    } else {
                        result = layerColor.rgb;
                        hasBase = true;
                        accumulatedAlpha = a;
                    }
                }
            }
        }
    }

    if (hasBase) {
        result = result * lighting;
    } else {
        // Whiteplate fallback: untextured terrain diffuse is pure white lit by scene lighting.
        result = vec3(1.0) * lighting;
    }

    // MCCV is a BGRA CImVector whose RGB multiplies terrain colour, 127 being neutral.
    // The fourth byte is NOT an opacity and must not gate the tint: Blizzard tiles store
    // alpha 255 while fan-painted tiles store 0, so the old strength term discarded all of
    // the latter's paint. Removing it is a no-op where alpha is 255, since mix(x, y, 1) == y.
    // Keep this source pure ASCII - GLSL rejects non-ASCII bytes even inside comments.
    vec3 tintColor = clamp(vVertexColor.rgb * 2.0, 0.0, 2.0);
    vec3 vertexTint = (uUseMccv == 1) ? tintColor : vec3(1.0);
    result *= vertexTint;

    float dist = length(vWorldPos - uCameraPos);
    float fogFactor = clamp((uFogEnd - dist) / (uFogEnd - uFogStart), 0.0, 1.0);
    vec3 finalColor = mix(uFogColor, result, fogFactor);

    bool baseLayerShown = (uShowLayerMask & 1) == 1;
    if (uShowContours == 1 && baseLayerShown) {
        float height = vWorldPos.z;
        float interval = max(uContourInterval, 0.5);
        float dh = fwidth(height);
        float modH = mod(height, interval);
        float lineWidth = max(dh * 0.8, 0.02);
        float d0 = min(modH, interval - modH);
        float contourLine = 1.0 - smoothstep(0.0, lineWidth, d0);
        contourLine = contourLine > 0.1 ? contourLine : 0.0;
        float majorInterval = interval * 5.0;
        float modMajor = mod(height, majorInterval);
        float majorLineWidth = max(dh * 1.2, 0.04);
        float d1 = min(modMajor, majorInterval - modMajor);
        float majorLine = 1.0 - smoothstep(0.0, majorLineWidth, d1);
        majorLine = majorLine > 0.1 ? majorLine : 0.0;
        vec3 minorColor = mix(finalColor, vec3(0.0), 0.4);
        vec3 majorColor = mix(finalColor, vec3(0.0), 0.6);
        finalColor = mix(finalColor, minorColor, contourLine);
        finalColor = mix(finalColor, majorColor, majorLine);
    }

    if (uShowAlphaMask == 1 && alphaDbg >= 0.0) {
        finalColor = vec3(alphaDbg);
    } else if (uAlphaMaskBlend > 0.0 && alphaDbg >= 0.0) {
        finalColor = mix(finalColor, vec3(alphaDbg), clamp(uAlphaMaskBlend, 0.0, 1.0));
    }

    if (baseLayerShown) {
        if (uShowChunkGrid == 1) {
            float chunkSize = 33.333;
            vec2 chunkUv = vWorldPos.xy / chunkSize;
            vec2 chunkFrac = fract(chunkUv);
            // Derivative-based width keeps chunk lines crisp and moire-free, and
            // slightly stronger than before so they read beside the toned-down
            // cell overlay (operator feedback 2026-09-06).
            vec2 chunkGrad = max(fwidth(chunkUv), vec2(1e-4));
            float d = min(min(chunkFrac.x, 1.0 - chunkFrac.x) / chunkGrad.x,
                          min(chunkFrac.y, 1.0 - chunkFrac.y) / chunkGrad.y);
            float core = 1.0 - smoothstep(0.0, 1.2, d);
            float glow = 1.0 - smoothstep(1.2, 4.0, d);
            float chunkLine = clamp(core + glow * 0.3, 0.0, 1.0);
            finalColor = mix(finalColor, vec3(0.0, 1.0, 1.0), chunkLine * 0.75);
        }
        if (uShowCellGrid == 1) {
            float cellSize = 2.0833125; // 33.333 / 16 (each chunk subdivided into 16x16 cells)
            vec2 cellUv = vWorldPos.xy / cellSize;
            vec2 cellFrac = fract(cellUv);
            // Screen-space derivative width: the line stays ~1px at any distance
            // and cannot alias into a moire pattern (the old fixed step()
            // threshold was width-invariant and shimmered badly in the distance).
            vec2 cellGrad = max(fwidth(cellUv), vec2(1e-4));
            float dx = min(cellFrac.x, 1.0 - cellFrac.x) / cellGrad.x;
            float dy = min(cellFrac.y, 1.0 - cellFrac.y) / cellGrad.y;
            float d = min(dx, dy);                          // px distance to nearest cell line
            float core = 1.0 - smoothstep(0.0, 1.0, d);     // crisp ~1px neon core
            float glow = 1.0 - smoothstep(1.0, 5.0, d);     // soft halo so the neon reads from afar
            // Fade cells out completely once they approach sub-pixel density.
            float detailFade = clamp(1.0 - (max(cellGrad.x, cellGrad.y) - 0.35) * 2.0, 0.0, 1.0);
            // Dissolve with fog like every other distant surface.
            float fade = fogFactor * fogFactor * detailFade;
            // Toned down 2026-09-06: the neon was far too opaque next to the
            // other overlays; the glow now reads as an accent, not a flood.
            float cellLine = clamp((core + glow * 0.3) * fade, 0.0, 1.0);
            finalColor = mix(finalColor, vec3(0.35, 1.0, 0.35), cellLine * 0.45);
        }
        if (uShowTileGrid == 1) {
            float tileSize = 533.333;
            vec2 tileUv = vWorldPos.xy / tileSize;
            vec2 tileFrac = fract(tileUv);
            // Derivative-based width keeps tile boundaries readable at range.
            vec2 tileGrad = max(fwidth(tileUv), vec2(1e-4));
            float d = min(min(tileFrac.x, 1.0 - tileFrac.x) / tileGrad.x,
                          min(tileFrac.y, 1.0 - tileFrac.y) / tileGrad.y);
            float core = 1.0 - smoothstep(0.0, 1.2, d);
            float glow = 1.0 - smoothstep(1.2, 4.0, d);
            float tileLine = clamp(core + glow * 0.3, 0.0, 1.0);
            finalColor = mix(finalColor, vec3(1.0, 0.3, 0.0), tileLine * 0.9);
        }
    }

    float outAlpha = 1.0;
    if (!baseLayerShown) {
        outAlpha = clamp(accumulatedAlpha, 0.0, 1.0);
    }

    FragColor = vec4(finalColor, outAlpha * uOpacity);
}
";

        var program = ShaderProgram.Create(_gl, vertSrc, fragSrc);
        program.Use();
        program.SetInt("uDiffuseArray", 0);
        program.SetInt("uAlphaShadowArray", 1);
        program.SetInt("uAlphaExtArray", 2);
        return program;
    }

    public void Dispose()
    {
        _tiles.Clear();
        _tileMap.Clear();
        _chunkInfosByTile.Clear();
        _chunkInfoByKey.Clear();
        _residentChunkRevision++;
        _loadedTileChunkCount = 0;

        foreach (var chunk in _chunks)
            chunk.Dispose();
        _chunks.Clear();

        foreach (var texture in _textureCache.Values)
        {
            if (texture != 0)
                _gl.DeleteTexture(texture);
        }
        _textureCache.Clear();

        _shader.Dispose();
        _tileShader.Dispose();
    }
}
