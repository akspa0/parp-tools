using System.Diagnostics;
using System.Text;
using Silk.NET.OpenGL;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using WowViewer.Core.IO.Converters;
using WoWViewer.DataSources;
using WoWViewer.Logging;

namespace WoWViewer.Rendering;

/// <summary>
/// Manages loading, caching, fallback resolution, and GPU texture lifecycle for WMO materials.
/// Spec 275 Phase 5: deferred world WMO materials stream off-thread as compressed DXT mip chains via
/// <see cref="WmoMaterialTextureStreamer"/> and share GPU handles across WMOs via <see cref="M2TextureCache"/>.
/// </summary>
internal sealed class WmoMaterialManager : IDisposable
{
    private const int MaxMaterialFallbackLogs = 20;
    public const int DeferredMaterialTextureLoadsPerFrame = 4;
    public const double DeferredMaterialTextureLoadBudgetMs = 2.0;

    private readonly GL _gl;
    private readonly WmoV14ToV17Converter.WmoV14Data _wmo;
    private readonly string _modelDir;
    private readonly IDataSource? _dataSource;
    private readonly bool _deferInitialMaterialTextureLoads;

    private readonly Dictionary<int, uint> _materialTextures = new();
    private readonly HashSet<uint> _sharedTexturesHeld = new();
    private readonly HashSet<uint> _ownedUnsharedTextures = new();
    private readonly HashSet<string> _materialFallbackLogKeys = new(StringComparer.Ordinal);
    private int _materialFallbackLogCount;
    private int _pendingStreamedCount;
    private int _textureGeneration = 1;
    private bool _disposed;

    public IReadOnlyDictionary<int, uint> MaterialTextures => _materialTextures;
    public int PendingTextureLoadsCount => Math.Max(0, _pendingStreamedCount);
    internal IDataSource? TextureDataSource => _dataSource;

    public WmoMaterialManager(
        GL gl,
        WmoV14ToV17Converter.WmoV14Data wmo,
        string modelDir,
        IDataSource? dataSource,
        bool deferInitialMaterialTextureLoads)
    {
        _gl = gl;
        _wmo = wmo;
        _modelDir = modelDir;
        _dataSource = dataSource;
        _deferInitialMaterialTextureLoads = deferInitialMaterialTextureLoads;

        BlpCompressedTexture.DetectSupport(_gl);
        InitializeTextures();
    }

    public void InitializeTextures()
    {
        if (_deferInitialMaterialTextureLoads)
            QueueDeferredMaterialTextureLoads();
        else
            LoadMaterialTextures();
    }

    public bool TryGetTexture(int materialId, out uint glTex) =>
        _materialTextures.TryGetValue(materialId, out glTex);

    public void LoadMaterialTextures()
    {
        if (_dataSource == null) return;

        int loaded = 0, failed = 0;
        for (int i = 0; i < _wmo.Materials.Count; i++)
            TryLoadMaterialTextureSync(i, ref loaded, ref failed);

        ViewerLog.Trace($"[WmoRenderer] Textures: {loaded} loaded, {failed} failed out of {_wmo.Materials.Count} materials");
    }

    public void QueueDeferredMaterialTextureLoads()
    {
        if (_dataSource == null)
            return;

        _textureGeneration++;
        _pendingStreamedCount = 0;

        for (int i = 0; i < _wmo.Materials.Count; i++)
        {
            string? texName = ResolveNormalizedMaterialTextureName(_wmo.Materials[i]);
            if (string.IsNullOrEmpty(texName))
                continue;

            string requestKey = BuildSharedWmoTextureKey(texName);
            if (M2TextureCache.TryAcquire(_dataSource, requestKey, out uint sharedId) && sharedId != 0)
            {
                _materialTextures[i] = sharedId;
                if (!_sharedTexturesHeld.Add(sharedId))
                {
                    // Already hold one ref for this GL texture on this WMO instance; release the extra ref.
                    M2TextureCache.Release(_gl, _dataSource, sharedId);
                }
                WmoMaterialTextureStreamer.RecordImmediateSharedHit();
                continue;
            }

            _pendingStreamedCount++;
            WmoMaterialTextureStreamer.Enqueue(new WmoMaterialTextureStreamer.Request
            {
                Owner = this,
                Generation = _textureGeneration,
                MaterialIndex = i,
                TextureName = texName,
                SharedRequestKey = requestKey,
            });
        }
    }

    public int ProcessDeferredMaterialTextureLoads(
        int maxLoads = DeferredMaterialTextureLoadsPerFrame,
        double maxBudgetMs = DeferredMaterialTextureLoadBudgetMs)
    {
        if (!_deferInitialMaterialTextureLoads || _pendingStreamedCount <= 0 || _dataSource == null)
            return 0;

        return WmoMaterialTextureStreamer.ProcessCompleted(maxBudgetMs, maxLoads);
    }

    internal bool CompleteStreamedMaterialTexture(WmoMaterialTextureStreamer.Result result)
    {
        WmoMaterialTextureStreamer.Request request = result.Request;
        if (_disposed || request.Generation != _textureGeneration || (uint)request.MaterialIndex >= (uint)_wmo.Materials.Count)
        {
            if (result.Compressed != null || result.Pixels != null)
                WmoMaterialTextureStreamer.ForgetDecoded(WmoMaterialTextureStreamer.DecodedKey(_dataSource, result.ResolvedPath));
            return false;
        }

        if (!result.Succeeded)
        {
            _pendingStreamedCount = Math.Max(0, _pendingStreamedCount - 1);
            return false;
        }

        string resolvedKey = BuildSharedWmoTextureKey(result.ResolvedPath);
        if (M2TextureCache.TryAcquire(_dataSource, resolvedKey, out uint sharedId) && sharedId != 0)
        {
            M2TextureCache.AddAlias(_dataSource, request.SharedRequestKey, sharedId);
            BindSharedTexture(request.MaterialIndex, sharedId);
            _pendingStreamedCount = Math.Max(0, _pendingStreamedCount - 1);
            return false;
        }

        if (result.ResolvedOnly)
        {
            if (result.WaitFrames < 60)
            {
                WmoMaterialTextureStreamer.DeferShared(result);
            }
            else
            {
                WmoMaterialTextureStreamer.Enqueue(new WmoMaterialTextureStreamer.Request
                {
                    Owner = this,
                    Generation = request.Generation,
                    MaterialIndex = request.MaterialIndex,
                    TextureName = request.TextureName,
                    SharedRequestKey = request.SharedRequestKey,
                    ForceDecode = true,
                });
            }

            return false;
        }

        uint uploadedTex = result.Compressed is { } compressed
            ? UploadCompressedWmoTexture(compressed)
            : UploadRgbaWmoTexture(result.Pixels!, result.Width, result.Height);

        _pendingStreamedCount = Math.Max(0, _pendingStreamedCount - 1);
        if (uploadedTex == 0)
            return false;

        M2TextureCache.Add(_dataSource, uploadedTex, request.SharedRequestKey, resolvedKey);
        _sharedTexturesHeld.Add(uploadedTex);
        _materialTextures[request.MaterialIndex] = uploadedTex;
        return true;
    }

    private void BindSharedTexture(int materialIndex, uint textureId)
    {
        _materialTextures[materialIndex] = textureId;
        if (!_sharedTexturesHeld.Add(textureId))
            M2TextureCache.Release(_gl, _dataSource, textureId);
    }

    private static string BuildSharedWmoTextureKey(string path)
        => $"wmo|{path.Replace('/', '\\').ToLowerInvariant()}|repeat";

    private string? ResolveNormalizedMaterialTextureName(WmoV14ToV17Converter.WmoMaterial mat)
    {
        string? texName = ResolveMaterialTextureName(mat);
        if (string.IsNullOrWhiteSpace(texName))
            return null;

        if (!texName.EndsWith(".blp", StringComparison.OrdinalIgnoreCase)
            && !WowViewer.Core.IO.Files.FileDataIdPaths.TryParse(texName, out _))
        {
            texName += ".blp";
        }

        return texName;
    }

    private void TryLoadMaterialTextureSync(int i, ref int loaded, ref int failed)
    {
        string? texName = ResolveNormalizedMaterialTextureName(_wmo.Materials[i]);
        if (string.IsNullOrEmpty(texName))
            return;

        string requestKey = BuildSharedWmoTextureKey(texName);
        if (M2TextureCache.TryAcquire(_dataSource, requestKey, out uint sharedId) && sharedId != 0)
        {
            BindSharedTexture(i, sharedId);
            loaded++;
            return;
        }

        byte[]? blpData = _dataSource?.ReadFile(texName)
            ?? _dataSource?.ReadFile(texName.Replace('/', '\\'));

        if (blpData == null && _dataSource is MpqDataSource mpqDs)
        {
            var found = mpqDs.FindInFileSet(texName);
            if (found != null)
                blpData = _dataSource.ReadFile(found);
        }

        if (blpData != null && blpData.Length > 0)
        {
            uint glTex = BlpCompressedTexture.TryCreate(blpData, texName) is { } dxt
                ? UploadCompressedWmoTexture(dxt)
                : LoadWmoTextureFallbackRgba(blpData, texName);
            if (glTex != 0)
            {
                M2TextureCache.Add(_dataSource, glTex, requestKey);
                _sharedTexturesHeld.Add(glTex);
                _materialTextures[i] = glTex;
                loaded++;
            }
            else
            {
                ViewerLog.Trace($"[WmoRenderer] Mat {i}: BLP decode failed for '{texName}'");
                failed++;
            }
        }
        else
        {
            ViewerLog.Trace($"[WmoRenderer] Mat {i}: texture not found '{texName}'");
            failed++;
        }
    }

    public int ResolveBatchMaterialId(WmoV14ToV17Converter.WmoGroupData group, WmoV14ToV17Converter.WmoBatch batch)
    {
        int originalMaterialId = batch.MaterialId;
        int materialId = originalMaterialId;
        if ((uint)materialId < (uint)_wmo.Materials.Count)
            return materialId;

        int firstFace = (int)(batch.FirstIndex / 3u);
        if ((uint)firstFace < (uint)group.FaceMaterials.Count)
        {
            int faceMaterial = group.FaceMaterials[firstFace];
            if ((uint)faceMaterial < (uint)_wmo.Materials.Count)
            {
                LogMaterialFallback(group, batch, originalMaterialId, faceMaterial, "MOPY");
                return faceMaterial;
            }
        }

        int defaultMaterial = _wmo.Materials.Count > 0 ? 0 : -1;
        LogMaterialFallback(group, batch, originalMaterialId, defaultMaterial, "DEFAULT");
        return defaultMaterial;
    }

    private void LogMaterialFallback(WmoV14ToV17Converter.WmoGroupData group, WmoV14ToV17Converter.WmoBatch batch,
        int originalMaterialId, int resolvedMaterialId, string source)
    {
        if (_materialFallbackLogCount >= MaxMaterialFallbackLogs)
            return;

        string groupName = string.IsNullOrWhiteSpace(group.Name) ? "<unnamed>" : group.Name;
        string key = $"{groupName}|{batch.FirstIndex}|{batch.IndexCount}|{originalMaterialId}|{resolvedMaterialId}|{source}";
        if (!_materialFallbackLogKeys.Add(key))
            return;

        _materialFallbackLogCount++;
        ViewerLog.Info(ViewerLog.Category.Wmo,
            $"[WMO-MAT] Fallback source={source} group='{groupName}' firstIndex={batch.FirstIndex} indexCount={batch.IndexCount} material {originalMaterialId} -> {resolvedMaterialId}");
    }

    private string? ResolveMaterialTextureName(WmoV14ToV17Converter.WmoMaterial material)
    {
        string? textureName = material.BaseTextureName;
        if (!string.IsNullOrWhiteSpace(textureName))
            return textureName;

        if (_wmo.MotxRaw.Length == 0)
            return null;

        textureName = ResolveStringFromRaw(_wmo.MotxRaw, material.Texture1Offset);
        if (string.IsNullOrWhiteSpace(textureName) && material.Texture1Offset >= 8)
            textureName = ResolveStringFromRaw(_wmo.MotxRaw, material.Texture1Offset - 8);

        return textureName;
    }

    private static string? ResolveStringFromRaw(byte[] raw, uint offset)
    {
        if (raw.Length == 0 || offset >= raw.Length)
            return null;

        int start = (int)offset;
        int end = Array.IndexOf(raw, (byte)0, start);
        if (end < 0)
            end = raw.Length;
        if (end <= start)
            return null;

        return Encoding.ASCII.GetString(raw, start, end - start).Trim();
    }

    private unsafe uint UploadCompressedWmoTexture(BlpCompressedTexture compressed)
    {
        uint textureId = _gl.GenTexture();
        _gl.BindTexture(TextureTarget.Texture2D, textureId);
        fixed (byte* dataPtr = compressed.Data)
        {
            for (int level = 0; level < compressed.Levels.Count; level++)
            {
                (int width, int height, int offset, int length) = compressed.Levels[level];
                _gl.CompressedTexImage2D(TextureTarget.Texture2D, level, compressed.Format,
                    (uint)width, (uint)height, 0, (uint)length, dataPtr + offset);
            }
        }

        _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureBaseLevel, 0);
        _gl.TexParameter(TextureTarget.Texture2D, TextureParameterName.TextureMaxLevel, compressed.Levels.Count - 1);
        RenderQualitySettings.ApplySampling(_gl, TextureTarget.Texture2D, hasMipmaps: compressed.Levels.Count > 1,
            TextureWrapMode.Repeat, TextureWrapMode.Repeat);
        _gl.BindTexture(TextureTarget.Texture2D, 0);
        return textureId;
    }

    private unsafe uint UploadRgbaWmoTexture(byte[] pixels, int w, int h)
    {
        uint tex = _gl.GenTexture();
        _gl.BindTexture(TextureTarget.Texture2D, tex);
        fixed (byte* ptr = pixels)
            _gl.TexImage2D(TextureTarget.Texture2D, 0, InternalFormat.Rgba,
                (uint)w, (uint)h, 0, PixelFormat.Rgba, PixelType.UnsignedByte, ptr);
        RenderQualitySettings.ApplySampling(_gl, TextureTarget.Texture2D, hasMipmaps: true,
            TextureWrapMode.Repeat, TextureWrapMode.Repeat);
        _gl.GenerateMipmap(TextureTarget.Texture2D);
        _gl.BindTexture(TextureTarget.Texture2D, 0);
        return tex;
    }

    private uint LoadWmoTextureFallbackRgba(byte[] blpData, string name)
    {
        try
        {
            using var ms = new MemoryStream(blpData, writable: false);
            using var blp = new SereniaBLPLib.BlpFile(ms);
            using Image<Rgba32> image = blp.GetImage(0);
            int w = image.Width, h = image.Height;
            var pixels = new byte[w * h * 4];
            image.CopyPixelDataTo(pixels);
            return UploadRgbaWmoTexture(pixels, w, h);
        }
        catch (Exception ex)
        {
            ViewerLog.Trace($"[WmoRenderer] Failed to decode BLP {name}: {ex.Message}");
            return 0;
        }
    }

    public void Dispose()
    {
        if (_disposed)
            return;

        _disposed = true;
        _textureGeneration++;
        _pendingStreamedCount = 0;

        foreach (uint sharedTex in _sharedTexturesHeld)
            M2TextureCache.Release(_gl, _dataSource, sharedTex);
        _sharedTexturesHeld.Clear();

        foreach (uint ownedTex in _ownedUnsharedTextures)
            _gl.DeleteTexture(ownedTex);
        _ownedUnsharedTextures.Clear();

        _materialTextures.Clear();
    }
}
