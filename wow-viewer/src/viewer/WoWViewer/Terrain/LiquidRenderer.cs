using System.Numerics;
using WoWViewer.Logging;
using WoWViewer.Rendering;
using Silk.NET.OpenGL;
using WowViewer.Core.IO.Maps;

namespace WoWViewer.Terrain;

/// <summary>
/// Renders MCLQ liquid surfaces as semi-transparent planes over terrain.
/// Each liquid chunk is a 9×9 vertex grid (8×8 quads) with per-tile visibility flags.
/// Rendered as a separate pass after terrain with alpha blending.
/// </summary>
public class LiquidRenderer : IDisposable
{
    private readonly GL _gl;
    private readonly ShaderProgram _shader;
    private readonly ShaderProgram _wireframeShader;
    private readonly FrustumCuller _frustumCuller = new();
    private const float LiquidVisibilityPadding = 2.0f;
    private const float LiquidDistanceSlack = 96.0f;

    // Per-chunk liquid meshes (from MCLQ/MH2O)
    private readonly List<LiquidMesh> _meshes = new();
    private readonly Dictionary<(int tileX, int tileY), List<(Vector3 Min, Vector3 Max)>> _bakedBoundsByTile = new();

    // WL liquid body meshes (from loose WLW/WLQ/WLM files)
    private readonly List<LiquidMesh> _wlMeshes = new();
    private readonly Dictionary<(int tileX, int tileY), List<LiquidMesh>> _wlMeshesByTile = new();
    private readonly List<LiquidMesh> _wlExternalMeshes = new();
    private readonly HashSet<string> _hiddenWlBodies = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<(LiquidMesh Mesh, float DistSq)> _drawQueue = new();

    // Global toggles
    public bool ShowLiquid { get; set; } = true;
    public bool ShowWlLiquids { get; set; } = true;
    public bool ArbitrateWlAgainstBakedLiquids { get; set; } = true;
    public bool ShowSelectedWlWireframeOverlay { get; set; } = true;
    public string? SelectedWlBodyKey { get; set; }

    // Per-liquid-type visibility. MCLQ/MH2O and WL* both carry a LiquidType, so one
    // filter covers every terrain liquid source instead of a single "water" switch.
    public bool ShowWaterLiquid { get; set; } = true;
    public bool ShowOceanLiquid { get; set; } = true;
    public bool ShowMagmaLiquid { get; set; } = true;
    public bool ShowSlimeLiquid { get; set; } = true;

    public bool IsLiquidTypeVisible(LiquidType type) => type switch
    {
        LiquidType.Ocean => ShowOceanLiquid,
        LiquidType.Magma => ShowMagmaLiquid,
        LiquidType.Slime => ShowSlimeLiquid,
        _ => ShowWaterLiquid,
    };

    // Animation time
    private float _time;

    public int MeshCount => _meshes.Count;
    public int WlMeshCount => _wlMeshes.Count;
    public int LastVisibleTerrainMeshCount { get; private set; }
    public int LastVisibleWlMeshCount { get; private set; }

    public bool IsWlBodyVisible(string bodyKey)
    {
        if (string.IsNullOrWhiteSpace(bodyKey))
            return true;
        return !_hiddenWlBodies.Contains(bodyKey);
    }

    public void SetWlBodyVisible(string bodyKey, bool visible)
    {
        if (string.IsNullOrWhiteSpace(bodyKey))
            return;

        if (visible)
            _hiddenWlBodies.Remove(bodyKey);
        else
            _hiddenWlBodies.Add(bodyKey);
    }

    public void SetAllWlBodiesVisible(bool visible)
    {
        _hiddenWlBodies.Clear();
        if (!visible)
        {
            foreach (var mesh in _wlMeshes)
            {
                if (!string.IsNullOrWhiteSpace(mesh.WlBodyKey))
                    _hiddenWlBodies.Add(mesh.WlBodyKey);
            }
        }
    }

    public LiquidRenderer(GL gl)
    {
        _gl = gl;
        _shader = CreateLiquidShader();
        _wireframeShader = CreateWireframeShader();
    }

    /// <summary>
    /// Build and upload liquid meshes from terrain chunk data.
    /// Call on the render thread after terrain chunks are loaded.
    /// </summary>
    public void AddChunks(IEnumerable<TerrainChunkData> chunks)
    {
        int added = 0;
        foreach (var chunk in chunks)
        {
            if (chunk.Liquid == null) continue;
            var mesh = BuildLiquidMesh(chunk.Liquid);
            if (mesh != null)
            {
                _meshes.Add(mesh);
                var tileKey = (mesh.TileX, mesh.TileY);
                if (!_bakedBoundsByTile.TryGetValue(tileKey, out var bakedList))
                {
                    bakedList = new List<(Vector3 Min, Vector3 Max)>();
                    _bakedBoundsByTile.Add(tileKey, bakedList);
                }
                bakedList.Add((mesh.RawBoundsMin, mesh.RawBoundsMax));
                added++;
            }
        }
        if (added > 0)
            ViewerLog.Trace($"[LiquidRenderer] Added {added} liquid meshes (total: {_meshes.Count})");
    }

    /// <summary>
    /// Remove liquid meshes associated with unloaded tiles.
    /// </summary>
    public void RemoveChunksForTile(int tileX, int tileY)
    {
        _bakedBoundsByTile.Remove((tileX, tileY));
        for (int i = _meshes.Count - 1; i >= 0; i--)
        {
            var mesh = _meshes[i];
            if (mesh.TileX != tileX || mesh.TileY != tileY)
                continue;

            mesh.Dispose(_gl);
            _meshes.RemoveAt(i);
        }
    }

    /// <summary>
    /// Render all liquid surfaces. Call after terrain rendering.
    /// </summary>
    public unsafe void Render(
        Matrix4x4 view,
        Matrix4x4 proj,
        Vector3 cameraPos,
        TerrainLighting lighting,
        float deltaTime,
        IReadOnlyList<(int tileX, int tileY)>? visibleTileKeys = null)
    {
        bool renderTerrainLiquids = ShowLiquid && _meshes.Count > 0;
        bool renderWlLiquids = ShowWlLiquids && _wlMeshes.Count > 0;
        if (!renderTerrainLiquids && !renderWlLiquids)
        {
            LastVisibleTerrainMeshCount = 0;
            LastVisibleWlMeshCount = 0;
            return;
        }

        _time += deltaTime;
        _frustumCuller.Update(view * proj, cameraPos);
        float maxRenderDistance = MathF.Max(256f, lighting.FogEnd + LiquidDistanceSlack);
        float maxRenderDistanceSq = maxRenderDistance * maxRenderDistance;

        _shader.Use();
        _shader.SetMat4("uView", view);
        _shader.SetMat4("uProj", proj);
        _shader.SetMat4("uModel", Matrix4x4.Identity);
        _shader.SetVec3("uCameraPos", cameraPos);
        _shader.SetFloat("uTime", _time);
        _shader.SetVec3("uLightDir", lighting.LightDirection);
        _shader.SetVec3("uLightColor", lighting.LightColor);
        _shader.SetVec3("uAmbientColor", lighting.AmbientColor);
        _shader.SetVec3("uFogColor", lighting.FogColor);
        _shader.SetFloat("uFogStart", lighting.FogStart);
        _shader.SetFloat("uFogEnd", lighting.FogEnd);

        // Alpha blending for transparent water
        _gl.Enable(EnableCap.Blend);
        _gl.BlendFunc(BlendingFactor.SrcAlpha, BlendingFactor.OneMinusSrcAlpha);
        _gl.DepthMask(false); // Don't write to depth buffer
        _gl.Disable(EnableCap.CullFace);

        int visibleTerrainMeshCount = 0;
        int visibleWlMeshCount = 0;
        _drawQueue.Clear();

        if (renderTerrainLiquids)
        {
            foreach (var mesh in _meshes)
            {
                if (visibleTileKeys is { Count: > 0 } && !ContainsTile(visibleTileKeys, (mesh.TileX, mesh.TileY)))
                    continue;

                if (!IsLiquidTypeVisible(mesh.Type))
                    continue;

                if (!ShouldRenderMesh(mesh, cameraPos, maxRenderDistanceSq))
                    continue;

                Vector3 center = 0.5f * (mesh.BoundsMin + mesh.BoundsMax);
                _drawQueue.Add((mesh, Vector3.DistanceSquared(cameraPos, center)));
                visibleTerrainMeshCount++;
            }
        }

        // Render WL liquid bodies (loose project files) with strict MH2O/MCLQ > WL* overlap arbitration
        if (renderWlLiquids)
        {
            foreach (var mesh in EnumerateWlMeshesInRange(cameraPos, maxRenderDistance))
            {
                if (!string.IsNullOrWhiteSpace(mesh.WlBodyKey) && _hiddenWlBodies.Contains(mesh.WlBodyKey))
                    continue;
                if (!IsLiquidTypeVisible(mesh.Type))
                    continue;
                if (renderTerrainLiquids && ArbitrateWlAgainstBakedLiquids && mesh.TileX >= 0 && mesh.TileY >= 0
                    && _bakedBoundsByTile.TryGetValue((mesh.TileX, mesh.TileY), out var bakedBounds)
                    && WlDisplayProcessor.ShouldSkipWlFragmentForBakedCoverage(mesh.RawBoundsMin, mesh.RawBoundsMax, bakedBounds))
                    continue;
                if (!ShouldRenderMesh(mesh, cameraPos, maxRenderDistanceSq))
                    continue;

                Vector3 center = 0.5f * (mesh.BoundsMin + mesh.BoundsMax);
                _drawQueue.Add((mesh, Vector3.DistanceSquared(cameraPos, center)));
                visibleWlMeshCount++;
            }
        }

        // Sort overlapping transparent liquid meshes back-to-front (wl-draft.md §5.4 rule 6)
        _drawQueue.Sort(static (a, b) => b.DistSq.CompareTo(a.DistSq));

        for (int i = 0; i < _drawQueue.Count; i++)
        {
            LiquidMesh mesh = _drawQueue[i].Mesh;
            var (r, g, b, a) = GetLiquidColor(mesh.Type);
            _shader.SetVec4("uLiquidColor", new Vector4(r, g, b, a));
            _shader.SetFloat("uWaveScale", mesh.Type == LiquidType.Magma ? 0.0f : 1.0f);

            _gl.BindVertexArray(mesh.Vao);
            _gl.DrawElements(
                PrimitiveType.Triangles,
                mesh.IndexCount,
                mesh.UseUint32Indices ? DrawElementsType.UnsignedInt : DrawElementsType.UnsignedShort,
                null);
        }

        if (renderWlLiquids && ShowSelectedWlWireframeOverlay && !string.IsNullOrWhiteSpace(SelectedWlBodyKey))
            RenderSelectedWlWireframe(view, proj, cameraPos, maxRenderDistance, maxRenderDistanceSq);

        LastVisibleTerrainMeshCount = visibleTerrainMeshCount;
        LastVisibleWlMeshCount = visibleWlMeshCount;

        _gl.BindVertexArray(0);
        _gl.PolygonMode(TriangleFace.FrontAndBack, PolygonMode.Fill);
        _gl.LineWidth(1.0f);
        _gl.DepthMask(true);
        _gl.Disable(EnableCap.Blend);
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

    private unsafe void RenderSelectedWlWireframe(
        Matrix4x4 view,
        Matrix4x4 proj,
        Vector3 cameraPos,
        float maxRenderDistance,
        float maxRenderDistanceSq)
    {
        _wireframeShader.Use();
        _wireframeShader.SetMat4("uView", view);
        _wireframeShader.SetMat4("uProj", proj);
        _wireframeShader.SetMat4("uModel", Matrix4x4.Identity);

        _gl.DepthMask(false);
        _gl.Disable(EnableCap.CullFace);
        _gl.Enable(EnableCap.Blend);
        _gl.BlendFunc(BlendingFactor.SrcAlpha, BlendingFactor.OneMinusSrcAlpha);
        _gl.LineWidth(1.8f);
        _gl.PolygonMode(TriangleFace.FrontAndBack, PolygonMode.Line);

        foreach (var mesh in EnumerateWlMeshesInRange(cameraPos, maxRenderDistance))
        {
            if (!string.Equals(mesh.WlBodyKey, SelectedWlBodyKey, StringComparison.OrdinalIgnoreCase))
                continue;
            if (!string.IsNullOrWhiteSpace(mesh.WlBodyKey) && _hiddenWlBodies.Contains(mesh.WlBodyKey))
                continue;
            if (!IsLiquidTypeVisible(mesh.Type))
                continue;
            if (!ShouldRenderMesh(mesh, cameraPos, maxRenderDistanceSq))
                continue;

            Vector4 color = mesh.Type switch
            {
                LiquidType.Ocean => new Vector4(0.74f, 0.90f, 1.00f, 0.98f),
                LiquidType.Magma => new Vector4(1.00f, 0.78f, 0.32f, 0.98f),
                LiquidType.Slime => new Vector4(0.78f, 1.00f, 0.42f, 0.98f),
                _ => new Vector4(0.96f, 0.92f, 0.30f, 0.98f)
            };

            _wireframeShader.SetVec4("uColor", color);
            _gl.BindVertexArray(mesh.Vao);
            _gl.DrawElements(
                PrimitiveType.Triangles,
                mesh.IndexCount,
                mesh.UseUint32Indices ? DrawElementsType.UnsignedInt : DrawElementsType.UnsignedShort,
                null);
        }
    }

    private static (float r, float g, float b, float a) GetLiquidColor(LiquidType type)
    {
        return type switch
        {
            LiquidType.Water => (0.15f, 0.35f, 0.65f, 0.55f),
            LiquidType.Ocean => (0.10f, 0.25f, 0.55f, 0.60f),
            LiquidType.Magma => (0.85f, 0.30f, 0.05f, 0.75f),
            LiquidType.Slime => (0.20f, 0.70f, 0.15f, 0.65f),
            _ => (0.15f, 0.35f, 0.65f, 0.55f)
        };
    }

    /// <summary>
    /// Build a GPU mesh for a single liquid chunk.
    /// 9×9 vertices with 8×8 quads. Alpha 0.5.3: all quads rendered (no per-tile flags).
    /// </summary>
    private unsafe LiquidMesh? BuildLiquidMesh(LiquidChunkData liquid)
    {
        if (liquid.Heights.Length < 81)
            return null;

        float chunkSize = WoWConstants.ChunkSize / 16f; // Size of one MCNK chunk in world units
        float cellSize = chunkSize / 8f; // Size of one liquid cell

        // Diagnostic: log actual height values arriving at GPU mesh builder
        if (_meshes.Count < 3)
            ViewerLog.Trace($"[LiquidMesh] chunk({liquid.ChunkX},{liquid.ChunkY}) tile({liquid.TileX},{liquid.TileY}): " +
                $"h[0]={liquid.Heights[0]:F2} h[40]={liquid.Heights[40]:F2} h[80]={liquid.Heights[80]:F2} " +
                $"minH={liquid.MinHeight:F2} maxH={liquid.MaxHeight:F2} worldPos=({liquid.WorldPosition.X:F0},{liquid.WorldPosition.Y:F0},{liquid.WorldPosition.Z:F0})");

        // Build vertex positions: 81 vertices
        var positions = new Vector3[81];
        for (int vy = 0; vy < 9; vy++)
        {
            for (int vx = 0; vx < 9; vx++)
            {
                int idx = vy * 9 + vx;
                float height = liquid.Heights[idx];

                // World position: same coordinate system as terrain
                // Chunk corner is at WorldPosition, vertices extend -X and -Y
                float worldX = liquid.WorldPosition.X - vy * cellSize;
                float worldY = liquid.WorldPosition.Y - vx * cellSize;

                // MCLQ heights are absolute world Z values — same convention as terrain MCVT.
                positions[idx] = new Vector3(worldX, worldY, height);
            }
        }

        // Build index buffer: 8×8 quads, each = 2 triangles
        // Per 0.8.0 Ghidra spec: (tileFlag & 0x0F) == 0x0F means no liquid at that tile.
        // If TileFlags is null (Alpha 0.5.3), render all 64 quads.
        var indices = new List<ushort>(64 * 6);
        var intIndices = new List<int>(64 * 6);
        for (int ty = 0; ty < 8; ty++)
        {
            for (int tx = 0; tx < 8; tx++)
            {
                int tileIdx = ty * 8 + tx;
                if (liquid.TileFlags != null && tileIdx < liquid.TileFlags.Length)
                {
                    if ((liquid.TileFlags[tileIdx] & 0x0F) == 0x0F)
                        continue; // no liquid at this tile
                }

                // Quad vertices:
                // TL = (ty, tx), TR = (ty, tx+1)
                // BL = (ty+1, tx), BR = (ty+1, tx+1)
                ushort tl = (ushort)(ty * 9 + tx);
                ushort tr = (ushort)(ty * 9 + tx + 1);
                ushort bl = (ushort)((ty + 1) * 9 + tx);
                ushort br = (ushort)((ty + 1) * 9 + tx + 1);

                // Two triangles per quad
                indices.Add(tl); indices.Add(bl); indices.Add(tr);
                indices.Add(tr); indices.Add(bl); indices.Add(br);
                intIndices.Add(tl); intIndices.Add(bl); intIndices.Add(tr);
                intIndices.Add(tr); intIndices.Add(bl); intIndices.Add(br);
            }
        }

        if (indices.Count == 0) return null;

        Vector3[] normals = WlDisplayProcessor.ComputeVertexNormals(positions, intIndices.ToArray());
        var vertices = new float[81 * 6];
        for (int i = 0; i < 81; i++)
        {
            vertices[i * 6 + 0] = positions[i].X;
            vertices[i * 6 + 1] = positions[i].Y;
            vertices[i * 6 + 2] = positions[i].Z;
            vertices[i * 6 + 3] = normals[i].X;
            vertices[i * 6 + 4] = normals[i].Y;
            vertices[i * 6 + 5] = normals[i].Z;
        }

        // Upload to GPU
        uint vao = _gl.GenVertexArray();
        uint vbo = _gl.GenBuffer();
        uint ebo = _gl.GenBuffer();

        _gl.BindVertexArray(vao);

        _gl.BindBuffer(BufferTargetARB.ArrayBuffer, vbo);
        fixed (float* ptr = vertices)
            _gl.BufferData(BufferTargetARB.ArrayBuffer, (nuint)(vertices.Length * sizeof(float)), ptr, BufferUsageARB.StaticDraw);

        _gl.BindBuffer(BufferTargetARB.ElementArrayBuffer, ebo);
        var indexArray = indices.ToArray();
        fixed (ushort* ptr = indexArray)
            _gl.BufferData(BufferTargetARB.ElementArrayBuffer, (nuint)(indexArray.Length * sizeof(ushort)), ptr, BufferUsageARB.StaticDraw);

        // Position (location 0) + Normal (location 1), stride = 24 bytes
        _gl.VertexAttribPointer(0, 3, VertexAttribPointerType.Float, false, 6 * sizeof(float), (void*)0);
        _gl.EnableVertexAttribArray(0);
        _gl.VertexAttribPointer(1, 3, VertexAttribPointerType.Float, false, 6 * sizeof(float), (void*)(3 * sizeof(float)));
        _gl.EnableVertexAttribArray(1);

        _gl.BindVertexArray(0);

        float minX = liquid.WorldPosition.X - chunkSize;
        float maxX = liquid.WorldPosition.X;
        float minY = liquid.WorldPosition.Y - chunkSize;
        float maxY = liquid.WorldPosition.Y;
        float minZ = liquid.MinHeight - LiquidVisibilityPadding;
        float maxZ = liquid.MaxHeight + LiquidVisibilityPadding;

        return new LiquidMesh
        {
            Vao = vao,
            Vbo = vbo,
            Ebo = ebo,
            IndexCount = (uint)indexArray.Length,
            Type = liquid.Type,
            TileX = liquid.TileX,
            TileY = liquid.TileY,
            RawBoundsMin = new Vector3(minX, minY, liquid.MinHeight),
            RawBoundsMax = new Vector3(maxX, maxY, liquid.MaxHeight),
            BoundsMin = new Vector3(minX, minY, minZ),
            BoundsMax = new Vector3(maxX, maxY, maxZ)
        };
    }

    private ShaderProgram CreateLiquidShader()
    {
        string vertSrc = @"
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform float uTime;
uniform float uWaveScale;

out vec3 vWorldPos;
out vec3 vNormal;

void main() {
    vec3 pos = aPos;
    // Gentle wave animation (suppressed for magma crusts per wl-draft.md §5.4)
    float wave = (sin(pos.x * 0.3 + uTime * 1.5) * 0.15
                + cos(pos.y * 0.25 + uTime * 1.2) * 0.10) * uWaveScale;
    pos.z += wave;

    vec4 worldPos = uModel * vec4(pos, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = normalize(aNormal);
    gl_Position = uProj * uView * worldPos;
}
";

        string fragSrc = @"
#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;

uniform vec4 uLiquidColor;
uniform vec3 uCameraPos;
uniform vec3 uLightDir;
uniform vec3 uLightColor;
uniform vec3 uAmbientColor;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;
uniform float uTime;
uniform float uWaveScale;

out vec4 FragColor;

void main() {
    // Base liquid color
    vec3 baseColor = uLiquidColor.rgb;
    float baseAlpha = uLiquidColor.a;

    // Specular highlight from per-vertex patch normal (wl-draft.md §5.4)
    vec3 viewDir = normalize(uCameraPos - vWorldPos);
    vec3 normal = normalize(vNormal);
    vec3 lightDir = normalize(uLightDir);
    vec3 halfDir = normalize(viewDir + lightDir);
    float spec = pow(max(dot(normal, halfDir), 0.0), 32.0);

    // Lighting
    float diff = max(dot(normal, lightDir), 0.0);
    vec3 lighting = uAmbientColor + uLightColor * diff;
    vec3 litColor = baseColor * lighting + uLightColor * spec * 0.3;

    // Animated caustic pattern (suppressed on magma crusts)
    float caustic = sin(vWorldPos.x * 1.2 + uTime * 2.0)
                  * cos(vWorldPos.y * 1.1 + uTime * 1.8) * 0.5 + 0.5;
    litColor += vec3(caustic * 0.05 * uWaveScale);

    // Fog
    float dist = length(vWorldPos - uCameraPos);
    float fogFactor = clamp((uFogEnd - dist) / (uFogEnd - uFogStart), 0.0, 1.0);
    vec3 finalColor = mix(uFogColor, litColor, fogFactor);

    // Fresnel-like edge darkening: more opaque at glancing angles
    float fresnel = 1.0 - max(dot(viewDir, normal), 0.0);
    float alpha = mix(baseAlpha * 0.6, baseAlpha, fresnel);

    FragColor = vec4(finalColor, alpha);
}
";

        return ShaderProgram.Create(_gl, vertSrc, fragSrc);
    }

    private ShaderProgram CreateWireframeShader()
    {
        string vertSrc = @"
#version 330 core
layout(location = 0) in vec3 aPos;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;

void main() {
    gl_Position = uProj * uView * uModel * vec4(aPos, 1.0);
}
";

        string fragSrc = @"
#version 330 core
uniform vec4 uColor;
out vec4 FragColor;

void main() {
    FragColor = uColor;
}
";

        return ShaderProgram.Create(_gl, vertSrc, fragSrc);
    }

    /// <summary>
    /// Upload WL liquid bodies as GPU meshes for rendering.
    /// Call once after WlLiquidLoader.LoadAll() completes.
    /// </summary>
    public unsafe void AddWlBodies(IEnumerable<WlLiquidBody> bodies)
    {
        int added = 0;
        foreach (var body in bodies)
        {
            WlLiquidTileFragment[] fragments = body.TileFragments.Length > 0
                ? body.TileFragments
                : new[]
                {
                    new WlLiquidTileFragment
                    {
                        TileX = -1,
                        TileY = -1,
                        Vertices = body.Vertices,
                        Indices = body.Indices,
                        BoundsMin = body.BoundsMin,
                        BoundsMax = body.BoundsMax
                    }
                };

            foreach (WlLiquidTileFragment fragment in fragments)
            {
                if (fragment.Vertices.Length == 0 || fragment.Indices.Length == 0)
                    continue;

                LiquidMesh? mesh = UploadWlFragment(body, fragment);
                if (mesh == null)
                    continue;

                _wlMeshes.Add(mesh);
                if (fragment.TileX >= 0 && fragment.TileY >= 0)
                {
                    var key = (fragment.TileX, fragment.TileY);
                    if (!_wlMeshesByTile.TryGetValue(key, out List<LiquidMesh>? tileMeshes))
                    {
                        tileMeshes = new List<LiquidMesh>();
                        _wlMeshesByTile.Add(key, tileMeshes);
                    }

                    tileMeshes.Add(mesh);
                }
                else
                {
                    _wlExternalMeshes.Add(mesh);
                }

                added++;
            }

            ViewerLog.Info(ViewerLog.Category.Terrain,
                $"[WlLoader] Uploaded '{body.Name}' ({body.FileType}, {body.GroupLabel}): {body.BlockCount} blocks, {fragments.Length} tile fragments, type={body.Type}");
        }

        if (added > 0)
            ViewerLog.Info(ViewerLog.Category.Terrain,
                $"[LiquidRenderer] Added {added} WL tile meshes across {_wlMeshesByTile.Count} terrain tiles (total WL: {_wlMeshes.Count})");
    }

    private unsafe LiquidMesh? UploadWlFragment(WlLiquidBody body, WlLiquidTileFragment fragment)
    {
        Vector3[] normals = WlDisplayProcessor.ComputeVertexNormals(fragment.Vertices, fragment.Indices);
        var verts = new float[fragment.Vertices.Length * 6];
        for (int i = 0; i < fragment.Vertices.Length; i++)
        {
            Vector3 vertex = fragment.Vertices[i];
            Vector3 normal = normals[i];
            verts[i * 6 + 0] = vertex.X;
            verts[i * 6 + 1] = vertex.Y;
            verts[i * 6 + 2] = vertex.Z;
            verts[i * 6 + 3] = normal.X;
            verts[i * 6 + 4] = normal.Y;
            verts[i * 6 + 5] = normal.Z;
        }

        uint vao = _gl.GenVertexArray();
        uint vbo = _gl.GenBuffer();
        uint ebo = _gl.GenBuffer();
        _gl.BindVertexArray(vao);

        _gl.BindBuffer(BufferTargetARB.ArrayBuffer, vbo);
        fixed (float* ptr = verts)
            _gl.BufferData(BufferTargetARB.ArrayBuffer, (nuint)(verts.Length * sizeof(float)), ptr, BufferUsageARB.StaticDraw);

        _gl.BindBuffer(BufferTargetARB.ElementArrayBuffer, ebo);
        fixed (int* ptr = fragment.Indices)
            _gl.BufferData(BufferTargetARB.ElementArrayBuffer, (nuint)(fragment.Indices.Length * sizeof(int)), ptr, BufferUsageARB.StaticDraw);

        _gl.VertexAttribPointer(0, 3, VertexAttribPointerType.Float, false, 6 * sizeof(float), (void*)0);
        _gl.EnableVertexAttribArray(0);
        _gl.VertexAttribPointer(1, 3, VertexAttribPointerType.Float, false, 6 * sizeof(float), (void*)(3 * sizeof(float)));
        _gl.EnableVertexAttribArray(1);
        _gl.BindVertexArray(0);

        return new LiquidMesh
        {
            Vao = vao,
            Vbo = vbo,
            Ebo = ebo,
            IndexCount = (uint)fragment.Indices.Length,
            Type = body.Type,
            TileX = fragment.TileX,
            TileY = fragment.TileY,
            UseUint32Indices = true,
            WlBodyKey = body.BodyKey,
            WlBodyName = body.Name,
            WlSourcePath = body.SourcePath,
            RawBoundsMin = fragment.BoundsMin,
            RawBoundsMax = fragment.BoundsMax,
            BoundsMin = fragment.BoundsMin - new Vector3(LiquidVisibilityPadding),
            BoundsMax = fragment.BoundsMax + new Vector3(LiquidVisibilityPadding)
        };
    }

    private IEnumerable<LiquidMesh> EnumerateWlMeshesInRange(Vector3 cameraPos, float maxRenderDistance)
    {
        int cameraTileX = Math.Clamp(
            (int)MathF.Floor((WoWConstants.MapOrigin - cameraPos.X) / WoWConstants.ChunkSize), 0, 63);
        int cameraTileY = Math.Clamp(
            (int)MathF.Floor((WoWConstants.MapOrigin - cameraPos.Y) / WoWConstants.ChunkSize), 0, 63);
        int tileRadius = Math.Max(1, (int)MathF.Ceiling(maxRenderDistance / WoWConstants.ChunkSize) + 1);

        for (int tileX = Math.Max(0, cameraTileX - tileRadius); tileX <= Math.Min(63, cameraTileX + tileRadius); tileX++)
        {
            for (int tileY = Math.Max(0, cameraTileY - tileRadius); tileY <= Math.Min(63, cameraTileY + tileRadius); tileY++)
            {
                if (_wlMeshesByTile.TryGetValue((tileX, tileY), out List<LiquidMesh>? meshes))
                {
                    foreach (LiquidMesh mesh in meshes)
                        yield return mesh;
                }
            }
        }

        foreach (LiquidMesh mesh in _wlExternalMeshes)
            yield return mesh;
    }

    /// <summary>Remove all WL liquid body meshes.</summary>
    public void ClearWlBodies()
    {
        foreach (var mesh in _wlMeshes)
            mesh.Dispose(_gl);
        _wlMeshes.Clear();
        _wlMeshesByTile.Clear();
        _wlExternalMeshes.Clear();
        SelectedWlBodyKey = null;
        _hiddenWlBodies.Clear();
    }

    public void Dispose()
    {
        foreach (var mesh in _meshes)
            mesh.Dispose(_gl);
        _meshes.Clear();
        _bakedBoundsByTile.Clear();
        _drawQueue.Clear();
        foreach (var mesh in _wlMeshes)
            mesh.Dispose(_gl);
        _wlMeshes.Clear();
        _wlMeshesByTile.Clear();
        _wlExternalMeshes.Clear();
        _shader.Dispose();
        _wireframeShader.Dispose();
    }

    private bool ShouldRenderMesh(LiquidMesh mesh, Vector3 cameraPos, float maxRenderDistanceSq)
    {
        if (!_frustumCuller.TestAABB(mesh.BoundsMin, mesh.BoundsMax))
            return false;

        return DistanceSquaredPointToAabb(cameraPos, mesh.BoundsMin, mesh.BoundsMax) <= maxRenderDistanceSq;
    }

    private static float DistanceSquaredPointToAabb(Vector3 point, Vector3 min, Vector3 max)
    {
        float dx = point.X < min.X ? min.X - point.X : point.X > max.X ? point.X - max.X : 0f;
        float dy = point.Y < min.Y ? min.Y - point.Y : point.Y > max.Y ? point.Y - max.Y : 0f;
        float dz = point.Z < min.Z ? min.Z - point.Z : point.Z > max.Z ? point.Z - max.Z : 0f;
        return dx * dx + dy * dy + dz * dz;
    }
}

/// <summary>
/// GPU-resident mesh for a single liquid chunk surface.
/// </summary>
internal class LiquidMesh
{
    public uint Vao { get; init; }
    public uint Vbo { get; init; }
    public uint Ebo { get; init; }
    public uint IndexCount { get; init; }
    public LiquidType Type { get; init; }
    public int TileX { get; init; }
    public int TileY { get; init; }
    public bool UseUint32Indices { get; init; }
    public string? WlBodyKey { get; init; }
    public string? WlBodyName { get; init; }
    public string? WlSourcePath { get; init; }
    public Vector3 RawBoundsMin { get; init; }
    public Vector3 RawBoundsMax { get; init; }
    public Vector3 BoundsMin { get; init; }
    public Vector3 BoundsMax { get; init; }

    public void Dispose(GL gl)
    {
        gl.DeleteVertexArray(Vao);
        gl.DeleteBuffer(Vbo);
        gl.DeleteBuffer(Ebo);
    }
}
