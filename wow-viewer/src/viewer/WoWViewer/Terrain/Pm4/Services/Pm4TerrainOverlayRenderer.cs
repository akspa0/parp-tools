using System.Numerics;
using Silk.NET.OpenGL;
using WoWViewer.Logging;
using WoWViewer.Rendering;
using WowViewer.Core.IO.PM4Terrain;

namespace WoWViewer.Terrain.Pm4.Services;

internal sealed class Pm4TerrainOverlayRenderer : IDisposable
{
    private static readonly Pm4TerrainWeakSignalSettings DefaultWeakSignalSettings = new();
    private readonly Dictionary<Pm4TerrainTileMesh, TileBuffer> _buffers = new();
    private GL? _gl;
    private ShaderProgram? _shader;
    private bool _shaderFailed;

    public unsafe void Render(
        GL gl,
        IReadOnlyList<Pm4TerrainTileMesh> tiles,
        Matrix4x4 viewProjection,
        bool xRay,
        uint visibleClassMask = 0x7Fu,
        (int TileX, int TileY, Vector4 UvRect)? highlightedLeaf = null,
        Pm4TerrainWeakSignalSettings? weakSignal = null)
    {
        if (tiles.Count == 0 && _buffers.Count == 0)
            return;

        foreach (Pm4TerrainTileMesh mesh in _buffers.Keys.Where(mesh => !tiles.Contains(mesh)).ToArray())
        {
            Delete(gl, _buffers[mesh]);
            _buffers.Remove(mesh);
        }

        if (tiles.Count == 0 || _shaderFailed)
            return;

        _gl = gl;
        if (_shader is null)
        {
            try
            {
                _shader = ShaderProgram.Create(gl, VertexShader, FragmentShader);
            }
            catch (InvalidOperationException ex)
            {
                _shaderFailed = true;
                ViewerLog.Important(ViewerLog.Category.Terrain, $"[PM4 Terrain] {ex.Message}");
                return;
            }
        }

        gl.ActiveTexture(TextureUnit.Texture0);
        gl.PolygonMode(TriangleFace.FrontAndBack, PolygonMode.Fill);
        gl.Enable(EnableCap.Blend);
        gl.BlendFunc(BlendingFactor.SrcAlpha, BlendingFactor.OneMinusSrcAlpha);
        gl.Disable(EnableCap.CullFace);
        gl.DepthMask(false);
        // The MPRR grid is an annotation overlay on the reconstructed surface. Respect the PM4
        // X-Ray toggle: with X-Ray off, depth-test against the terrain with a small polygon offset
        // so the overlay sits on the surface instead of showing through it; with X-Ray on, draw
        // on top. A donor/fallback lattice can clip cells where the two meshes disagree, which is
        // exactly what the X-Ray toggle is for.
        if (xRay)
        {
            gl.Disable(EnableCap.DepthTest);
            gl.Disable(EnableCap.PolygonOffsetFill);
            gl.PolygonOffset(0f, 0f);
        }
        else
        {
            gl.Enable(EnableCap.DepthTest);
            gl.DepthFunc(DepthFunction.Lequal);
            gl.Enable(EnableCap.PolygonOffsetFill);
            gl.PolygonOffset(-1f, -1f);
        }

        try
        {
            _shader.Use();
            _shader.SetMat4("uVP", viewProjection);
            _shader.SetInt("uClasses", 0);
            _shader.SetFloat("uTileWidth", WoWConstants.ChunkSize);
            _shader.SetInt("uClassMask", unchecked((int)visibleClassMask));

            Pm4TerrainWeakSignalSettings activeWeakSignal = weakSignal ?? DefaultWeakSignalSettings;
            bool ampEnabled = activeWeakSignal.Enabled;
            _shader.SetInt("uAmpEnabled", ampEnabled ? 1 : 0);
            _shader.SetInt("uAmpBoundaryMode", (int)activeWeakSignal.BoundaryMode);
            _shader.SetFloat("uAmpGain", Math.Clamp(activeWeakSignal.Gain, 1f, 512f));
            _shader.SetInt("uAmpHighlightBand", activeWeakSignal.HighlightBandFootprint ? 1 : 0);
            _shader.SetInt("uAmpMaskOutsideBand", activeWeakSignal.MaskOutsideBand ? 1 : 0);

            foreach (Pm4TerrainTileMesh mesh in tiles)
            {
                if (!_buffers.TryGetValue(mesh, out TileBuffer buffer))
                {
                    buffer = Upload(gl, mesh);
                    _buffers.Add(mesh, buffer);
                }

                Pm4TerrainBandWindow ampWindow = ampEnabled
                    ? Pm4TerrainWeakSignalAmplifier.ResolveWindow(activeWeakSignal, mesh.HeightStats)
                    : default;
                _shader.SetFloat("uAmpAnchorZ", ampWindow.AnchorZ);
                _shader.SetFloat("uAmpBandMinZ", ampWindow.BandMinZ);
                _shader.SetFloat("uAmpBandMaxZ", ampWindow.BandMaxZ);

                bool isHighlightTile = highlightedLeaf is { } hl && hl.TileX == mesh.TileX && hl.TileY == mesh.TileY;
                _shader.SetInt("uHighlightActive", isHighlightTile ? 1 : 0);
                _shader.SetVec4("uHighlightUvRect", isHighlightTile ? highlightedLeaf!.Value.UvRect : Vector4.Zero);
                _shader.SetVec3("uCorner", mesh.Corner);
                gl.BindTexture(TextureTarget.Texture2D, buffer.ClassificationTexture);
                gl.BindVertexArray(buffer.VertexArray);
                gl.DrawElements(PrimitiveType.Triangles, (uint)mesh.Indices.Length, DrawElementsType.UnsignedShort, null);
            }
        }
        finally
        {
            gl.BindVertexArray(0);
            gl.BindBuffer(BufferTargetARB.ArrayBuffer, 0);
            gl.BindTexture(TextureTarget.Texture2D, 0);
            gl.UseProgram(0);
            gl.Disable(EnableCap.PolygonOffsetFill);
            gl.PolygonOffset(0f, 0f);
            gl.Enable(EnableCap.DepthTest);
            gl.DepthFunc(DepthFunction.Lequal);
            gl.DepthMask(true);
            gl.Disable(EnableCap.Blend);
            gl.Enable(EnableCap.CullFace);
        }
    }

    private static unsafe TileBuffer Upload(GL gl, Pm4TerrainTileMesh mesh)
    {
        var buffer = new TileBuffer(gl.GenVertexArray(), gl.GenBuffer(), gl.GenBuffer(), gl.GenTexture());
        gl.BindVertexArray(buffer.VertexArray);
        gl.BindBuffer(BufferTargetARB.ArrayBuffer, buffer.VertexBuffer);
        fixed (Vector3* vertices = mesh.Vertices)
            gl.BufferData(BufferTargetARB.ArrayBuffer, (nuint)(mesh.Vertices.Length * sizeof(Vector3)),
                vertices, BufferUsageARB.StaticDraw);
        gl.VertexAttribPointer(0, 3, VertexAttribPointerType.Float, false, (uint)sizeof(Vector3), null);
        gl.EnableVertexAttribArray(0);

        gl.BindBuffer(BufferTargetARB.ElementArrayBuffer, buffer.IndexBuffer);
        fixed (ushort* indices = mesh.Indices)
            gl.BufferData(BufferTargetARB.ElementArrayBuffer, (nuint)(mesh.Indices.Length * sizeof(ushort)),
                indices, BufferUsageARB.StaticDraw);

        const int edge = MprrTerrainGrid.GridSize;
        gl.BindTexture(TextureTarget.Texture2D, buffer.ClassificationTexture);
        gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMinFilter, (int)TextureMinFilter.Nearest);
        gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMagFilter, (int)TextureMagFilter.Nearest);
        gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureWrapS, (int)TextureWrapMode.ClampToEdge);
        gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureWrapT, (int)TextureWrapMode.ClampToEdge);
        fixed (byte* classes = mesh.Classification)
            gl.TexImage2D(TextureTarget.Texture2D, 0, InternalFormat.R8, edge, edge, 0, PixelFormat.Red,
                PixelType.UnsignedByte, classes);
        return buffer;
    }

    private static void Delete(GL gl, TileBuffer buffer)
    {
        gl.DeleteVertexArray(buffer.VertexArray);
        gl.DeleteBuffer(buffer.VertexBuffer);
        gl.DeleteBuffer(buffer.IndexBuffer);
        gl.DeleteTexture(buffer.ClassificationTexture);
    }

    public void Dispose()
    {
        if (_gl is not null)
        {
            foreach (TileBuffer buffer in _buffers.Values)
                Delete(_gl, buffer);
        }
        _buffers.Clear();
        _shader?.Dispose();
        _shader = null;
        _gl = null;
    }

    private readonly record struct TileBuffer(uint VertexArray, uint VertexBuffer, uint IndexBuffer, uint ClassificationTexture);

    private const string VertexShader = """
        #version 330 core
        layout(location = 0) in vec3 aPosition;
        uniform mat4 uVP;
        uniform vec3 uCorner;
        uniform float uTileWidth;
        uniform int uAmpEnabled;
        uniform int uAmpBoundaryMode;
        uniform float uAmpAnchorZ;
        uniform float uAmpBandMinZ;
        uniform float uAmpBandMaxZ;
        uniform float uAmpGain;
        out vec2 vTileUv;
        out float vRawZ;
        void main() {
            vTileUv = (uCorner.yx - aPosition.yx) / uTileWidth;
            vRawZ = aPosition.z;
            vec3 pos = aPosition;
            if (uAmpEnabled != 0)
            {
                float z = aPosition.z;
                if (uAmpBoundaryMode == 2)
                {
                    pos.z = uAmpAnchorZ + (z - uAmpAnchorZ) * uAmpGain;
                }
                else if (uAmpBoundaryMode == 1)
                {
                    if (z >= uAmpBandMinZ && z <= uAmpBandMaxZ)
                        pos.z = uAmpAnchorZ + (z - uAmpAnchorZ) * uAmpGain;
                }
                else
                {
                    if (z < uAmpBandMinZ)
                        pos.z = uAmpAnchorZ + (uAmpBandMinZ - uAmpAnchorZ) * uAmpGain + (z - uAmpBandMinZ);
                    else if (z > uAmpBandMaxZ)
                        pos.z = uAmpAnchorZ + (uAmpBandMaxZ - uAmpAnchorZ) * uAmpGain + (z - uAmpBandMaxZ);
                    else
                        pos.z = uAmpAnchorZ + (z - uAmpAnchorZ) * uAmpGain;
                }
            }
            gl_Position = uVP * vec4(pos, 1.0);
        }
        """;

    private const string FragmentShader = """
        #version 330 core
        uniform sampler2D uClasses;
        uniform int uClassMask;
        uniform int uHighlightActive;
        uniform vec4 uHighlightUvRect;
        uniform int uAmpEnabled;
        uniform int uAmpHighlightBand;
        uniform int uAmpMaskOutsideBand;
        uniform float uAmpBandMinZ;
        uniform float uAmpBandMaxZ;
        in vec2 vTileUv;
        in float vRawZ;
        out vec4 fragColor;
        void main() {
            bool inBand = vRawZ >= uAmpBandMinZ && vRawZ <= uAmpBandMaxZ;
            bool inHighlight = uHighlightActive != 0
                && vTileUv.x >= uHighlightUvRect.x && vTileUv.x <= uHighlightUvRect.z
                && vTileUv.y >= uHighlightUvRect.y && vTileUv.y <= uHighlightUvRect.w;
            if (uAmpEnabled != 0 && uAmpMaskOutsideBand != 0 && !inBand && !inHighlight)
                discard;

            int cellClass = int(round(texture(uClasses, vTileUv).r * 255.0));
            int bit = 1 << clamp(cellClass, 0, 6);
            if ((uClassMask & bit) == 0 && !inHighlight)
                discard;

            vec3 color = vec3(0.55, 0.60, 0.68);
            if (cellClass == 1) color = vec3(0.25, 0.85, 0.40);
            if (cellClass == 2) color = vec3(0.95, 0.25, 0.25);
            if (cellClass == 3) color = vec3(0.20, 0.55, 1.00);
            if (cellClass == 4) color = vec3(0.95, 0.70, 0.20);
            if (cellClass == 5) color = vec3(0.15, 0.88, 0.92);
            if (cellClass == 6) color = vec3(0.75, 0.40, 0.95);

            vec2 cell = vTileUv * vec2(textureSize(uClasses, 0));
            vec2 derivative = max(fwidth(cell), vec2(0.001));
            vec2 edge = min(fract(cell), 1.0 - fract(cell));
            vec2 lines = 1.0 - smoothstep(vec2(0.0), derivative, edge);
            float grid = max(lines.x, lines.y) * (1.0 - smoothstep(0.20, 0.65, max(derivative.x, derivative.y)));
            vec3 finalColor = mix(color, color * 0.4, grid);
            float finalAlpha = mix(0.28, 0.45, grid);

            if (uAmpEnabled != 0 && uAmpHighlightBand != 0)
            {
                if (inBand)
                {
                    finalColor = mix(finalColor, vec3(0.95, 1.0, 0.72), 0.18);
                    finalAlpha = max(finalAlpha, 0.42);
                }
                else
                {
                    finalAlpha *= 0.45;
                }
            }

            if (inHighlight)
            {
                vec2 rectSize = max(uHighlightUvRect.zw - uHighlightUvRect.xy, vec2(0.0001));
                vec2 uvDeriv = max(fwidth(vTileUv), vec2(0.0001)) * 2.0;
                float edgeDistX = min(vTileUv.x - uHighlightUvRect.x, uHighlightUvRect.z - vTileUv.x);
                float edgeDistY = min(vTileUv.y - uHighlightUvRect.y, uHighlightUvRect.w - vTileUv.y);
                float border = max(
                    1.0 - smoothstep(0.0, uvDeriv.x, edgeDistX),
                    1.0 - smoothstep(0.0, uvDeriv.y, edgeDistY));
                finalColor = mix(mix(color, vec3(1.0, 0.96, 0.45), 0.35), vec3(1.0, 1.0, 0.65), border);
                finalAlpha = max(finalAlpha, mix(0.55, 0.92, border));
            }

            fragColor = vec4(finalColor, finalAlpha);
        }
        """;
}
