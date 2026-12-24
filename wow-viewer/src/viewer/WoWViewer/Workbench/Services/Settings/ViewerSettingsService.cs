using System.Diagnostics;
using System.Numerics;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Text.Json;
using ImGuiNET;
using WowViewer.Core.IO.Mdx;
using WoWViewer.DataSources;
using WoWViewer.Export;
using WoWViewer.Logging;
using WoWViewer.Rendering;
using WoWViewer.Catalog;
using WoWViewer.Capture;
using WoWViewer.Population;
using WoWViewer.Terrain;
using Silk.NET.Input;
using Silk.NET.Maths;
using Silk.NET.OpenGL;
using Silk.NET.OpenGL.Extensions.ImGui;
using Silk.NET.Windowing;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.Maps;
using WowViewer.Core.Maps;
using WoWViewer.Terrain.Vlm;
using WowViewer.Core.IO.M2;
using WowViewer.Core.IO.M2Chunked;
using WowViewer.Core.IO.M2Era1121;
using WowViewer.Core.M2;
using WowViewer.Core.Runtime.M2;
using WowViewer.Core.Runtime.PromoVideo;
using WowViewer.Core.Runtime.World.Visibility;
using ObjectInstance = WowViewer.Core.Runtime.World.WorldObjectInstance;
using WowViewer.Core.IO.Converters;
using WoWViewer.Workbench;
using CoreMdxCollisionSummary = WowViewer.Core.Mdx.MdxCollisionSummary;
using CoreMdxGeometryFile = WowViewer.Core.Mdx.MdxGeometryFile;
using CoreMdxSummary = WowViewer.Core.Mdx.MdxSummary;
using CorePm4DocumentReader = WowViewer.Core.PM4.Services.Pm4ResearchReader;
using Pm4CoordinateService = WowViewer.Core.PM4.Services.Pm4CoordinateService;
using static WoWViewer.ViewerApp;
using static WoWViewer.ThemesService;
using static WoWViewer.Pm4WorkbenchService;

namespace WoWViewer;

/// <summary>
/// Viewer settings persistence: loading and saving viewer_settings.json, known-good client paths, and the persisted settings/override DTOs.
/// Extracted verbatim from <see cref="ViewerApp"/> (Epic 251 U-01). World and app state it
/// needs comes only through <see cref="IViewerAppHost"/>; the bridge members below keep the
/// names the moved code used inside ViewerApp, so no moved body was edited.
/// </summary>
internal sealed class ViewerSettingsService
{
    private readonly IViewerAppHost _host;

    internal ViewerSettingsService(IViewerAppHost host)
    {
        _host = host;
    }

    // Host bridge (same names as the former ViewerApp members).
    private ref string _activeDatasetVersionRoot => ref _host.ActiveDatasetVersionRoot;
    private ref bool _archeologyApplyToNextCapture => ref _host.ArcheologyApplyToNextCapture;
    private ref bool _archeologyApplyToVideoRecording => ref _host.ArcheologyApplyToVideoRecording;
    private ref int _archeologyMaxUniqueId => ref _host.ArcheologyMaxUniqueId;
    private ref int _archeologyMinUniqueId => ref _host.ArcheologyMinUniqueId;
    private ref bool _archeologyPlaybackLoop => ref _host.ArcheologyPlaybackLoop;
    private ref float _archeologyPlaybackSpeed => ref _host.ArcheologyPlaybackSpeed;
    private ref int _archeologyScopeIndex => ref _host.ArcheologyScopeIndex;
    private ref float _cameraSpeed => ref _host.CameraSpeed;
    private ref string _captureOutputDir => ref _host.CaptureOutputDir;
    private List<WoWViewer.Terrain.ClientBuildOption> _clientBuildOptions => _host.ClientBuildOptions;
    private ref string _datasetCatalogRoot => ref _host.DatasetCatalogRoot;
    private ref float _defaultFogEnd => ref _host.DefaultFogEnd;
    private ref float _defaultFogStart => ref _host.DefaultFogStart;
    private ref bool _enableMultisample => ref _host.EnableMultisample;
    private ref bool _enableTerrainBackfaceCulling => ref _host.EnableTerrainBackfaceCulling;
    private ref float _fovDegrees => ref _host.FovDegrees;
    private ref bool _hasExplicitWmoMliqRotationOverride => ref _host.HasExplicitWmoMliqRotationOverride;
    private ref List<KnownGoodClientPath> _knownGoodClientPaths => ref _host.KnownGoodClientPaths;
    private ref string _lastGameFolderPath => ref _host.LastGameFolderPath;
    private ref string _lastLooseOverlayPath => ref _host.LastLooseOverlayPath;
    private ref Vector2 _minimapPanOffset => ref _host.MinimapPanOffset;
    private ref float _minimapZoom => ref _host.MinimapZoom;
    private ref bool _openForgetKnownGoodClientConfirm => ref _host.OpenForgetKnownGoodClientConfirm;
    private ref string? _pendingForgetKnownGoodClientDisplayName => ref _host.PendingForgetKnownGoodClientDisplayName;
    private ref string? _pendingForgetKnownGoodClientPath => ref _host.PendingForgetKnownGoodClientPath;
    private ref Vector3 _pm4SavedOverlayRotationDegrees => ref _host.Pm4SavedOverlayRotationDegrees;
    private ref Vector3 _pm4SavedOverlayScale => ref _host.Pm4SavedOverlayScale;
    private ref Vector3 _pm4SavedOverlayTranslation => ref _host.Pm4SavedOverlayTranslation;
    private ref Dictionary<string, Pm4WmoMatchEntry> _pm4WmoMatchEntries => ref _host.Pm4WmoMatchEntries;
    private ref Pm4WmoMatchStore? _pm4WmoMatchStore => ref _host.Pm4WmoMatchStore;
    private ref SceneCursorRenderer? _sceneCursorRenderer => ref _host.SceneCursorRenderer;
    private ref int _savedDetailedAdtTileCountOverride => ref _host.SavedDetailedAdtTileCountOverride;
    private Dictionary<string, SavedObjectPathFilterMap> _savedObjectPathFiltersByMap => _host.SavedObjectPathFiltersByMap;
    private Dictionary<string, Dictionary<int, string>> _savedTaxiActorModelOverridesByMap => _host.SavedTaxiActorModelOverridesByMap;
    private ref int _selectedBuildOptionIndex => ref _host.SelectedBuildOptionIndex;
    private ref string _selectedDatasetVersionRoot => ref _host.SelectedDatasetVersionRoot;
    private ref bool _showMinimapWindow => ref _host.ShowMinimapWindow;
    private TerrainWeakSignalRestoreService _terrainWeakSignalRestore => _host.TerrainWeakSignalRestore;
    private ref bool _terrainWeakSignalRestoreAllLoadedTiles => ref _host.TerrainWeakSignalRestoreAllLoadedTiles;
    private ref float _terrainWeakSignalRestoreCandidateMaxHeight => ref _host.TerrainWeakSignalRestoreCandidateMaxHeight;
    private ref float _terrainWeakSignalRestoreCandidateMinHeight => ref _host.TerrainWeakSignalRestoreCandidateMinHeight;
    private ref bool _terrainWeakSignalRestoreEnabled => ref _host.TerrainWeakSignalRestoreEnabled;
    private ref float _terrainWeakSignalRestoreManualFactor => ref _host.TerrainWeakSignalRestoreManualFactor;
    private ref bool _terrainWeakSignalRestoreUseAutoFactor => ref _host.TerrainWeakSignalRestoreUseAutoFactor;
    private ref bool _terrainWeakSignalRestoreUseTextureSubdivisions => ref _host.TerrainWeakSignalRestoreUseTextureSubdivisions;
    private ref TextureFilteringMode _textureFilteringMode => ref _host.TextureFilteringMode;
    private ref float _uiFontScale => ref _host.UiFontScale;
    private ref UiThemeKind _uiTheme => ref _host.UiTheme;
    private ref int _videoCaptureContainerIndex => ref _host.VideoCaptureContainerIndex;
    private ref int _videoCaptureFps => ref _host.VideoCaptureFps;
    private ref bool _videoCaptureIncludeUi => ref _host.VideoCaptureIncludeUi;
    private ref string _videoEncoderExecutable => ref _host.VideoEncoderExecutable;
    private void ApplySavedPm4AlignmentToScene() => _host.ApplySavedPm4AlignmentToScene();
    private int FindBuildOptionIndex(string? buildVersion) => _host.FindBuildOptionIndex(buildVersion);
    private void RefreshClientBuildOptions() => _host.RefreshClientBuildOptions();
    private void RefreshDatasetCatalog() => _host.RefreshDatasetCatalog();

    private static readonly string ViewerSettingsPath = Path.Combine(SettingsDir, "viewer_settings.json");

    internal void QueueForgetKnownGoodClientPath(KnownGoodClientPath knownClient)
    {
        _pendingForgetKnownGoodClientPath = knownClient.Path;
        _pendingForgetKnownGoodClientDisplayName = knownClient.Name;
        _openForgetKnownGoodClientConfirm = true;
    }

    internal void ClearPendingForgetKnownGoodClientPath()
    {
        _pendingForgetKnownGoodClientPath = null;
        _pendingForgetKnownGoodClientDisplayName = null;
    }

    internal void LoadViewerSettings()
    {
        try
        {
            RefreshClientBuildOptions();

            if (!File.Exists(ViewerSettingsPath))
            {
                _hasExplicitWmoMliqRotationOverride = false;
                WmoRenderer.MliqRotationQuarterTurns = 0;
                RefreshDatasetCatalog();
                return;
            }

            string json = File.ReadAllText(ViewerSettingsPath);
            var settings = JsonSerializer.Deserialize<ViewerSettings>(json);
            if (settings == null)
                return;

            BottomBarService bottomBar = _host.UiManager.BottomBar;
            // Legacy single "Water" toggle: a saved false meant every liquid family was hidden.
            bool legacyLiquidsVisible = settings.BottomToggleWater;
            bottomBar.BottomToggleLiquidWater = settings.BottomToggleLiquidWater && legacyLiquidsVisible;
            bottomBar.BottomToggleLiquidOcean = settings.BottomToggleLiquidOcean && legacyLiquidsVisible;
            bottomBar.BottomToggleLiquidMagma = settings.BottomToggleLiquidMagma && legacyLiquidsVisible;
            bottomBar.BottomToggleLiquidSlime = settings.BottomToggleLiquidSlime && legacyLiquidsVisible;
            bottomBar.BottomToggleDoodads = settings.BottomToggleDoodads;
            bottomBar.BottomToggleWmos = settings.BottomToggleWmos;
            bottomBar.BottomToggleTerrain = settings.BottomToggleTerrain;
            bottomBar.BottomToggleMccv = settings.BottomToggleMccv;
            bottomBar.BottomTogglePm4 = settings.BottomTogglePm4;
            // Legacy single Grid toggle: a saved value applied to all three overlays.
            bottomBar.BottomToggleTileGrid = settings.BottomToggleTileGrid && settings.BottomToggleGrid;
            bottomBar.BottomToggleChunkGrid = settings.BottomToggleChunkGrid && settings.BottomToggleGrid;
            bottomBar.BottomToggleCellGrid = settings.BottomToggleCellGrid && settings.BottomToggleGrid;
            bottomBar.BottomToggleAudioMute = settings.BottomToggleAudioMute;
            bottomBar.BottomToggleAlphaMask = settings.BottomToggleAlphaMask;
            bottomBar.BottomAlphaMaskChannel = Math.Clamp(
                settings.BottomAlphaMaskChannel, 1, TerrainTileMeshBuilder.MaxLayers - 1);

            _uiTheme = Enum.IsDefined(typeof(UiThemeKind), settings.UiTheme)
                ? (UiThemeKind)settings.UiTheme
                : UiThemeKind.ModernSlate;

            int savedWmoMliqRotation = ((settings.WmoMliqRotationQuarterTurns % 4) + 4) % 4;
            if (settings.HasExplicitWmoMliqRotationOverride)
            {
                _hasExplicitWmoMliqRotationOverride = true;
                WmoRenderer.MliqRotationQuarterTurns = savedWmoMliqRotation;
            }
            else if (savedWmoMliqRotation == 3)
            {
                _hasExplicitWmoMliqRotationOverride = false;
                WmoRenderer.MliqRotationQuarterTurns = 0;
                ViewerLog.Important(ViewerLog.Category.Wmo,
                    "[ViewerSettings] Migrated legacy WMO MLIQ 270° default to neutral override; WMO liquid rotation is now resolved from the asset version path.");
            }
            else
            {
                _hasExplicitWmoMliqRotationOverride = savedWmoMliqRotation != 0;
                WmoRenderer.MliqRotationQuarterTurns = savedWmoMliqRotation;
            }

            WmoRenderer.GlobalOpacity = Math.Clamp(settings.WmoOpacity, 0f, 1f);
            WmoRenderer.TexturesEnabled = settings.WmoTexturesEnabled;
            WmoRenderer.CollisionWallOpacity = Math.Clamp(settings.CollisionWallOpacity, 0f, 1f);
            WmoRenderer.CollisionWallTexturesEnabled = settings.CollisionWallTexturesEnabled;
            M2Renderer.GlobalOpacity = Math.Clamp(settings.M2Opacity, 0f, 1f);
            MdxRenderer.GlobalOpacity = Math.Clamp(settings.M2Opacity, 0f, 1f);
            WireframeOverlaySettings.DefaultColor = new Vector3(
                Math.Clamp(settings.WireframeColorR, 0f, 1f),
                Math.Clamp(settings.WireframeColorG, 0f, 1f),
                Math.Clamp(settings.WireframeColorB, 0f, 1f));
            WireframeOverlaySettings.LineWidth = Math.Clamp(settings.WireframeLineWidth, 0.5f, 5.0f);
            WireframeOverlaySettings.BaseIntensity = Math.Clamp(settings.WireframeBaseIntensity, 0.05f, 1.0f);
            WireframeOverlaySettings.FollowModelOpacity = settings.WireframeFollowModelOpacity;
            if (_sceneCursorRenderer != null)
            {
                if (Enum.IsDefined(typeof(CursorStyle), settings.CursorStyle))
                    _sceneCursorRenderer.Style = (CursorStyle)settings.CursorStyle;
                if (settings.CursorScale > 0.1f)
                    _sceneCursorRenderer.UserScale = Math.Clamp(settings.CursorScale, 0.2f, 5.0f);
            }

            _lastGameFolderPath = settings.LastGameFolderPath ?? "";
            _lastLooseOverlayPath = settings.LastLooseOverlayPath ?? "";
            _datasetCatalogRoot = string.IsNullOrWhiteSpace(settings.LastDatasetCatalogRoot)
                ? _datasetCatalogRoot
                : settings.LastDatasetCatalogRoot;
            _selectedDatasetVersionRoot = settings.LastDatasetVersionRoot ?? string.Empty;
            _activeDatasetVersionRoot = settings.LastActiveDatasetVersionRoot ?? string.Empty;
            RefreshDatasetCatalog();
            _knownGoodClientPaths = NormalizeKnownGoodClientPaths(settings.KnownGoodClientPaths);
            _selectedBuildOptionIndex = FindBuildOptionIndex(settings.LastSelectedBuildVersion);
            _textureFilteringMode = Enum.IsDefined(typeof(TextureFilteringMode), settings.TextureFilteringMode)
                ? (TextureFilteringMode)settings.TextureFilteringMode
                : TextureFilteringMode.Trilinear;
            _enableMultisample = settings.EnableMultisample;
            _enableTerrainBackfaceCulling = settings.EnableTerrainBackfaceCulling;
            RenderQualitySettings.EnableTerrainBackfaceCulling = _enableTerrainBackfaceCulling;
            _host.GroundEffects.EnableGroundEffects = settings.EnableGroundEffects;
            _host.GroundEffects.GroundEffectDensity = float.IsFinite(settings.GroundEffectDensity)
                ? Math.Clamp(settings.GroundEffectDensity, 0.1f, 3.0f)
                : 1.0f;
            _host.GroundEffects.GroundEffectDistance = float.IsFinite(settings.GroundEffectDistance)
                ? Math.Clamp(settings.GroundEffectDistance, 30.0f, 300.0f)
                : 120.0f;
            _defaultFogStart = float.IsFinite(settings.DefaultFogStart)
                ? Math.Clamp(settings.DefaultFogStart, 0f, 5000f)
                : 200f;
            _defaultFogEnd = float.IsFinite(settings.DefaultFogEnd)
                ? Math.Clamp(settings.DefaultFogEnd, 100f, 6000f)
                : 1500f;
            // The preference owner normalises the stored value. ViewerUiManager composes it with the
            // display scale each frame, so the loader no longer writes ImGui's font scale directly
            // (a direct write bypassed the display scale and could disagree with the shell).
            _uiFontScale = _host.UiManager.ViewPreferences.LoadPersisted(settings.UiFontScale);
            _cameraSpeed = float.IsFinite(settings.CameraSpeed)
                ? Math.Clamp(settings.CameraSpeed, 1f, 500f)
                : 50f;
            _fovDegrees = float.IsFinite(settings.FovDegrees)
                ? Math.Clamp(settings.FovDegrees, 20f, 90f)
                : 45f;
            _showMinimapWindow = settings.ShowMinimapWindow;

            // 069 Phase 6: sticky archeology + tab system persistence
            _archeologyMinUniqueId = settings.ArcheologyMinUniqueId;
            _archeologyMaxUniqueId = settings.ArcheologyMaxUniqueId;
            _archeologyScopeIndex = settings.ArcheologyScopeIndex;
            _archeologyPlaybackSpeed = float.IsFinite(settings.ArcheologyPlaybackSpeed)
                ? Math.Clamp(settings.ArcheologyPlaybackSpeed, 1f, 5000f)
                : 50f;
            _archeologyPlaybackLoop = settings.ArcheologyPlaybackLoop;
            _archeologyApplyToNextCapture = settings.ArcheologyApplyToNextCapture;
            _archeologyApplyToVideoRecording = settings.ArcheologyApplyToVideoRecording;
            // Legacy navigation/layout intentionally reset by ViewerUiManager.LoadLayout.
            _terrainWeakSignalRestoreEnabled = false;
            _terrainWeakSignalRestoreAllLoadedTiles = false;
            _terrainWeakSignalRestoreUseTextureSubdivisions = true;
            _terrainWeakSignalRestoreUseAutoFactor = settings.EnableWeakSignalTerrainRestoreAutoFactor;
            _terrainWeakSignalRestoreManualFactor = float.IsFinite(settings.WeakSignalTerrainRestoreManualFactor)
                ? Math.Clamp(settings.WeakSignalTerrainRestoreManualFactor, 1f, TerrainWeakSignalRestoreMaxFactor)
                : 16f;
            _terrainWeakSignalRestoreCandidateMinHeight = float.IsFinite(settings.WeakSignalTerrainRestoreCandidateMinHeight)
                ? TerrainWeakSignalRestoreService.ClampTerrainWeakSignalRestoreZ(settings.WeakSignalTerrainRestoreCandidateMinHeight)
                : TerrainWeakSignalRestoreDefaultMinZ;
            _terrainWeakSignalRestoreCandidateMaxHeight = float.IsFinite(settings.WeakSignalTerrainRestoreCandidateMaxHeight)
                ? TerrainWeakSignalRestoreService.ClampTerrainWeakSignalRestoreZ(settings.WeakSignalTerrainRestoreCandidateMaxHeight)
                : TerrainWeakSignalRestoreDefaultMaxZ;
            _terrainWeakSignalRestore.GetTerrainWeakSignalRestoreCandidateRange(out _terrainWeakSignalRestoreCandidateMinHeight, out _terrainWeakSignalRestoreCandidateMaxHeight);
            _minimapZoom = float.IsFinite(settings.MinimapZoom)
                ? Math.Clamp(settings.MinimapZoom, 1f, 32f)
                : 4f;
            _minimapPanOffset = new Vector2(
                float.IsFinite(settings.MinimapPanOffsetX) ? settings.MinimapPanOffsetX : 0f,
                float.IsFinite(settings.MinimapPanOffsetY) ? settings.MinimapPanOffsetY : 0f);
            _captureOutputDir = string.IsNullOrWhiteSpace(settings.CaptureOutputDir)
                ? Path.Combine(OutputDir, "captures")
                : settings.CaptureOutputDir;
            _videoEncoderExecutable = string.IsNullOrWhiteSpace(settings.VideoEncoderExecutable)
                ? "ffmpeg"
                : settings.VideoEncoderExecutable;
            _videoCaptureFps = Math.Clamp(settings.VideoCaptureFps, 12, 60);
            _videoCaptureIncludeUi = settings.VideoCaptureIncludeUi;
            _videoCaptureContainerIndex = Math.Clamp(settings.VideoCaptureContainerIndex, 0, 1);
            _savedDetailedAdtTileCountOverride = Math.Clamp(settings.DetailedAdtTileCountOverride, 0, Terrain.TerrainManager.MaxManualDetailedTileCount);
            _pm4SavedOverlayTranslation = new Vector3(settings.Pm4TranslationX, settings.Pm4TranslationY, settings.Pm4TranslationZ);
            _pm4SavedOverlayRotationDegrees = new Vector3(settings.Pm4RotationX, settings.Pm4RotationY, settings.Pm4RotationZ);
            _pm4SavedOverlayScale = new Vector3(settings.Pm4ScaleX, settings.Pm4ScaleY, settings.Pm4ScaleZ);
            if (MathF.Abs(_pm4SavedOverlayScale.X) < 0.0001f ||
                MathF.Abs(_pm4SavedOverlayScale.Y) < 0.0001f ||
                MathF.Abs(_pm4SavedOverlayScale.Z) < 0.0001f)
            {
                _pm4SavedOverlayScale = Vector3.One;
            }

            // Migrate the short-lived MirrorX default workaround back to neutral scale
            // now that PM4 tile-local coordinates are remapped at conversion time.
            bool isLegacyMirrorX = MathF.Abs(_pm4SavedOverlayScale.X + 1f) < 0.0001f
                && MathF.Abs(_pm4SavedOverlayScale.Y - 1f) < 0.0001f
                && MathF.Abs(_pm4SavedOverlayScale.Z - 1f) < 0.0001f;
            if (isLegacyMirrorX
                && _pm4SavedOverlayTranslation.LengthSquared() < 0.0001f
                && _pm4SavedOverlayRotationDegrees.LengthSquared() < 0.0001f)
            {
                _pm4SavedOverlayScale = Vector3.One;
            }
            if (_pm4SavedOverlayRotationDegrees == Vector3.Zero && MathF.Abs(settings.Pm4YawDegrees) > 0.001f)
                _pm4SavedOverlayRotationDegrees = new Vector3(0f, 0f, settings.Pm4YawDegrees);

            // Load PM4 WMO match store
            _pm4WmoMatchStore = new Pm4WmoMatchStore(AppContext.BaseDirectory);
            _pm4WmoMatchEntries = _pm4WmoMatchStore.Load();

                        _savedTaxiActorModelOverridesByMap.Clear();
                        if (settings.TaxiActorModelOverrides != null)
                        {
                            foreach (SavedTaxiActorOverride savedOverride in settings.TaxiActorModelOverrides)
                            {
                                if (savedOverride == null
                                    || string.IsNullOrWhiteSpace(savedOverride.MapName)
                                    || savedOverride.RouteId < 0
                                    || string.IsNullOrWhiteSpace(savedOverride.ModelPath))
                                {
                                    continue;
                                }

                                if (!_savedTaxiActorModelOverridesByMap.TryGetValue(savedOverride.MapName, out Dictionary<int, string>? overridesByRoute))
                                {
                                    overridesByRoute = new Dictionary<int, string>();
                                    _savedTaxiActorModelOverridesByMap[savedOverride.MapName] = overridesByRoute;
                                }

                                overridesByRoute[savedOverride.RouteId] = savedOverride.ModelPath.Trim().Replace('/', '\\');
                            }
                        }

                        _savedObjectPathFiltersByMap.Clear();
                        if (settings.ObjectPathFilters != null)
                        {
                            foreach (SavedObjectPathFilterMap savedMap in settings.ObjectPathFilters)
                            {
                                if (string.IsNullOrWhiteSpace(savedMap.MapName))
                                    continue;

                                List<SavedObjectPathFilterEntry> savedEntries = savedMap.Filters
                                    .Where(entry => !string.IsNullOrWhiteSpace(entry.PathPrefix) && (entry.AppliesToWmo || entry.AppliesToMdx))
                                    .Select(entry => new SavedObjectPathFilterEntry
                                    {
                                        PathPrefix = entry.PathPrefix.Trim().Replace('/', '\\').Trim('\\'),
                                        AppliesToWmo = entry.AppliesToWmo,
                                        AppliesToMdx = entry.AppliesToMdx,
                                    })
                                    .Where(entry => !string.IsNullOrWhiteSpace(entry.PathPrefix))
                                    .OrderBy(entry => entry.PathPrefix, StringComparer.OrdinalIgnoreCase)
                                    .ToList();

                                if (savedEntries.Count == 0 && savedMap.Enabled)
                                    continue;

                                _savedObjectPathFiltersByMap[savedMap.MapName] = new SavedObjectPathFilterMap
                                {
                                    MapName = savedMap.MapName,
                                    Enabled = savedMap.Enabled,
                                    Filters = savedEntries,
                                };
                            }
                        }

            ApplySavedPm4AlignmentToScene();
        }
        catch (Exception ex)
        {
            ViewerLog.Trace($"[ViewerSettings] Failed to load settings: {ex.Message}");
        }
    }

    internal void SaveViewerSettings()
    {
        try
        {
            Directory.CreateDirectory(SettingsDir);

            _host.UiManager.BottomBar.CaptureSceneState(
                _host.WorldScene,
                _host.TerrainManager,
                _host.VlmTerrainManager);

            var settings = new ViewerSettings
            {
                UiTheme = (int)_uiTheme,
                WmoMliqRotationQuarterTurns = WmoRenderer.MliqRotationQuarterTurns,
                HasExplicitWmoMliqRotationOverride = _hasExplicitWmoMliqRotationOverride,
                WmoOpacity = WmoRenderer.GlobalOpacity,
                WmoTexturesEnabled = WmoRenderer.TexturesEnabled,
                CollisionWallOpacity = WmoRenderer.CollisionWallOpacity,
                CollisionWallTexturesEnabled = WmoRenderer.CollisionWallTexturesEnabled,
                M2Opacity = M2Renderer.GlobalOpacity,
                WireframeColorR = WireframeOverlaySettings.DefaultColor.X,
                WireframeColorG = WireframeOverlaySettings.DefaultColor.Y,
                WireframeColorB = WireframeOverlaySettings.DefaultColor.Z,
                WireframeLineWidth = WireframeOverlaySettings.LineWidth,
                WireframeBaseIntensity = WireframeOverlaySettings.BaseIntensity,
                WireframeFollowModelOpacity = WireframeOverlaySettings.FollowModelOpacity,
                BottomToggleWater = _host.UiManager.BottomBar.BottomToggleLiquidWater
                    || _host.UiManager.BottomBar.BottomToggleLiquidOcean
                    || _host.UiManager.BottomBar.BottomToggleLiquidMagma
                    || _host.UiManager.BottomBar.BottomToggleLiquidSlime,
                BottomToggleLiquidWater = _host.UiManager.BottomBar.BottomToggleLiquidWater,
                BottomToggleLiquidOcean = _host.UiManager.BottomBar.BottomToggleLiquidOcean,
                BottomToggleLiquidMagma = _host.UiManager.BottomBar.BottomToggleLiquidMagma,
                BottomToggleLiquidSlime = _host.UiManager.BottomBar.BottomToggleLiquidSlime,
                BottomToggleDoodads = _host.UiManager.BottomBar.BottomToggleDoodads,
                BottomToggleWmos = _host.UiManager.BottomBar.BottomToggleWmos,
                BottomToggleTerrain = _host.UiManager.BottomBar.BottomToggleTerrain,
                BottomToggleMccv = _host.UiManager.BottomBar.BottomToggleMccv,
                BottomTogglePm4 = _host.UiManager.BottomBar.BottomTogglePm4,
                BottomToggleGrid = _host.UiManager.BottomBar.BottomToggleTileGrid
                    || _host.UiManager.BottomBar.BottomToggleChunkGrid
                    || _host.UiManager.BottomBar.BottomToggleCellGrid,
                BottomToggleTileGrid = _host.UiManager.BottomBar.BottomToggleTileGrid,
                BottomToggleChunkGrid = _host.UiManager.BottomBar.BottomToggleChunkGrid,
                BottomToggleCellGrid = _host.UiManager.BottomBar.BottomToggleCellGrid,
                BottomToggleAudioMute = _host.UiManager.BottomBar.BottomToggleAudioMute,
                BottomToggleAlphaMask = _host.UiManager.BottomBar.BottomToggleAlphaMask,
                BottomAlphaMaskChannel = _host.UiManager.BottomBar.BottomAlphaMaskChannel,
                CursorStyle = (int)(_sceneCursorRenderer?.Style ?? CursorStyle.ClassicOSArrow),
                CursorScale = _sceneCursorRenderer?.UserScale ?? 1.0f,
                LastGameFolderPath = _lastGameFolderPath,
                LastLooseOverlayPath = _lastLooseOverlayPath,
                LastDatasetCatalogRoot = _datasetCatalogRoot,
                LastDatasetVersionRoot = string.IsNullOrWhiteSpace(_selectedDatasetVersionRoot)
                    ? null
                    : _selectedDatasetVersionRoot,
                LastActiveDatasetVersionRoot = string.IsNullOrWhiteSpace(_activeDatasetVersionRoot)
                    ? null
                    : _activeDatasetVersionRoot,
                LastSelectedBuildVersion = _clientBuildOptions.Count > 0
                    ? _clientBuildOptions[Math.Clamp(_selectedBuildOptionIndex, 0, _clientBuildOptions.Count - 1)].BuildVersion
                    : null,
                TextureFilteringMode = (int)_textureFilteringMode,
                EnableMultisample = _enableMultisample,
                EnableTerrainBackfaceCulling = _enableTerrainBackfaceCulling,
                EnableGroundEffects = _host.GroundEffects.EnableGroundEffects,
                GroundEffectDensity = _host.GroundEffects.GroundEffectDensity,
                GroundEffectDistance = _host.GroundEffects.GroundEffectDistance,
                DefaultFogStart = _defaultFogStart,
                DefaultFogEnd = _defaultFogEnd,
                CameraSpeed = _cameraSpeed,
                FovDegrees = _fovDegrees,
                KnownGoodClientPaths = _knownGoodClientPaths,
                UiFontScale = _uiFontScale,
                ShowMinimapWindow = _showMinimapWindow,
                ShowBottomDrawer = false,
                EnableWeakSignalTerrainRestore = false,
                EnableWeakSignalTerrainRestoreAllLoadedTiles = false,
                EnableWeakSignalTerrainRestoreUseChunkMode = false,
                EnableWeakSignalTerrainRestoreUseTextureSubdivisions = true,
                EnableWeakSignalTerrainRestoreAutoFactor = _terrainWeakSignalRestoreUseAutoFactor,
                EnableWeakSignalTerrainRestoreUseShadowHeuristic = false,
                WeakSignalTerrainRestoreManualFactor = _terrainWeakSignalRestoreManualFactor,
                WeakSignalTerrainRestoreCandidateMinHeight = _terrainWeakSignalRestoreCandidateMinHeight,
                WeakSignalTerrainRestoreCandidateMaxHeight = _terrainWeakSignalRestoreCandidateMaxHeight,
                MinimapZoom = _minimapZoom,
                MinimapPanOffsetX = _minimapPanOffset.X,
                MinimapPanOffsetY = _minimapPanOffset.Y,
                CaptureOutputDir = _captureOutputDir,
                VideoEncoderExecutable = _videoEncoderExecutable,
                VideoCaptureFps = _videoCaptureFps,
                VideoCaptureIncludeUi = _videoCaptureIncludeUi,
                VideoCaptureContainerIndex = _videoCaptureContainerIndex,
                DetailedAdtTileCountOverride = _savedDetailedAdtTileCountOverride,
                Pm4TranslationX = _pm4SavedOverlayTranslation.X,
                Pm4TranslationY = _pm4SavedOverlayTranslation.Y,
                Pm4TranslationZ = _pm4SavedOverlayTranslation.Z,
                Pm4RotationX = _pm4SavedOverlayRotationDegrees.X,
                Pm4RotationY = _pm4SavedOverlayRotationDegrees.Y,
                Pm4RotationZ = _pm4SavedOverlayRotationDegrees.Z,
                Pm4ScaleX = _pm4SavedOverlayScale.X,
                Pm4ScaleY = _pm4SavedOverlayScale.Y,
                Pm4ScaleZ = _pm4SavedOverlayScale.Z,
                Pm4YawDegrees = _pm4SavedOverlayRotationDegrees.Z,
                TaxiActorModelOverrides = _savedTaxiActorModelOverridesByMap
                    .OrderBy(entry => entry.Key, StringComparer.OrdinalIgnoreCase)
                    .SelectMany(entry => entry.Value
                        .OrderBy(routeEntry => routeEntry.Key)
                        .Select(routeEntry => new SavedTaxiActorOverride
                        {
                            MapName = entry.Key,
                            RouteId = routeEntry.Key,
                            ModelPath = routeEntry.Value
                        }))
                    .ToList(),
                ObjectPathFilters = _savedObjectPathFiltersByMap.Values
                    .OrderBy(entry => entry.MapName, StringComparer.OrdinalIgnoreCase)
                    .Select(entry => new SavedObjectPathFilterMap
                    {
                        MapName = entry.MapName,
                        Enabled = entry.Enabled,
                        Filters = entry.Filters
                            .OrderBy(filter => filter.PathPrefix, StringComparer.OrdinalIgnoreCase)
                            .Select(filter => new SavedObjectPathFilterEntry
                            {
                                PathPrefix = filter.PathPrefix,
                                AppliesToWmo = filter.AppliesToWmo,
                                AppliesToMdx = filter.AppliesToMdx,
                            })
                            .ToList(),
                    })
                    .ToList(),
                ArcheologyMinUniqueId = _archeologyMinUniqueId,
                ArcheologyMaxUniqueId = _archeologyMaxUniqueId,
                ArcheologyScopeIndex = _archeologyScopeIndex,
                ArcheologyPlaybackSpeed = _archeologyPlaybackSpeed,
                ArcheologyPlaybackLoop = _archeologyPlaybackLoop,
                ArcheologyApplyToNextCapture = _archeologyApplyToNextCapture,
                ArcheologyApplyToVideoRecording = _archeologyApplyToVideoRecording
            };

            string json = JsonSerializer.Serialize(settings, new JsonSerializerOptions
            {
                WriteIndented = true
            });

            File.WriteAllText(ViewerSettingsPath, json);
        }
        catch (Exception ex)
        {
            ViewerLog.Trace($"[ViewerSettings] Failed to save settings: {ex.Message}");
        }
    }

    private static List<KnownGoodClientPath> NormalizeKnownGoodClientPaths(List<KnownGoodClientPath>? knownGoodClientPaths)
    {
        if (knownGoodClientPaths == null || knownGoodClientPaths.Count == 0)
            return new List<KnownGoodClientPath>();

        var normalizedEntries = new List<KnownGoodClientPath>();
        var seenPaths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var entry in knownGoodClientPaths)
        {
            if (entry == null || string.IsNullOrWhiteSpace(entry.Path))
                continue;

            string normalizedPath;
            try
            {
                normalizedPath = Path.GetFullPath(entry.Path);
            }
            catch
            {
                continue;
            }

            if (!seenPaths.Add(normalizedPath))
                continue;

            string name = string.IsNullOrWhiteSpace(entry.Name)
                ? Path.GetFileName(Path.TrimEndingDirectorySeparator(normalizedPath))
                : entry.Name.Trim();

            normalizedEntries.Add(new KnownGoodClientPath
            {
                Name = name,
                Path = normalizedPath,
                BuildVersion = string.IsNullOrWhiteSpace(entry.BuildVersion) ? null : entry.BuildVersion.Trim()
            });
        }

        return normalizedEntries
            .OrderBy(entry => entry.Name, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    private sealed class ViewerSettings
    {
        public int UiTheme { get; set; } = (int)UiThemeKind.PreAlphaBrass;
        public float UiFontScale { get; set; } = 1.0f;
        public int WmoMliqRotationQuarterTurns { get; set; }
        public bool HasExplicitWmoMliqRotationOverride { get; set; }
        public float WmoOpacity { get; set; } = 1.0f;
        public bool WmoTexturesEnabled { get; set; } = true;
        public float CollisionWallOpacity { get; set; } = 1.0f;
        public bool CollisionWallTexturesEnabled { get; set; } = true;
        public float M2Opacity { get; set; } = 1.0f;
        public float WireframeColorR { get; set; } = 1.0f;
        public float WireframeColorG { get; set; } = 0.85f;
        public float WireframeColorB { get; set; } = 0.3f;
        public float WireframeLineWidth { get; set; } = 1.0f;
        public float WireframeBaseIntensity { get; set; } = 0.75f;
        public bool WireframeFollowModelOpacity { get; set; } = true;
        public bool BottomToggleWater { get; set; } = true;
        public bool BottomToggleLiquidWater { get; set; } = true;
        public bool BottomToggleLiquidOcean { get; set; } = true;
        public bool BottomToggleLiquidMagma { get; set; } = true;
        public bool BottomToggleLiquidSlime { get; set; } = true;
        public bool BottomToggleDoodads { get; set; } = true;
        public bool BottomToggleWmos { get; set; } = true;
        public bool BottomToggleTerrain { get; set; } = true;
        public bool BottomToggleMccv { get; set; } = true;
        public bool BottomTogglePm4 { get; set; }
        public bool BottomToggleGrid { get; set; }
        public bool BottomToggleTileGrid { get; set; }
        public bool BottomToggleChunkGrid { get; set; }
        public bool BottomToggleCellGrid { get; set; }
        public bool BottomToggleAudioMute { get; set; } = true;
        public bool BottomToggleAlphaMask { get; set; }
        public int BottomAlphaMaskChannel { get; set; } = 1;
        public int CursorStyle { get; set; } = (int)Rendering.CursorStyle.ClassicOSArrow;
        public float CursorScale { get; set; } = 1.0f;
        public string? LastGameFolderPath { get; set; }
        public string? LastLooseOverlayPath { get; set; }
        public string? LastDatasetCatalogRoot { get; set; }
        public string? LastDatasetVersionRoot { get; set; }
        public string? LastActiveDatasetVersionRoot { get; set; }
        public string? LastSelectedBuildVersion { get; set; }
        public int TextureFilteringMode { get; set; } = (int)Rendering.TextureFilteringMode.Trilinear;
        public bool EnableMultisample { get; set; } = true;
        public bool EnableTerrainBackfaceCulling { get; set; } = true;
        public List<KnownGoodClientPath> KnownGoodClientPaths { get; set; } = new();
        public bool ShowMinimapWindow { get; set; } = true;
        public bool ShowLeftSidebar { get; set; } = true;
        public bool ShowRightSidebar { get; set; } = true;
        public bool ShowWorkspaceBarsPanel { get; set; } = true;
        public bool ShowBottomDrawer { get; set; } = true;
        public bool EnableWeakSignalTerrainRestore { get; set; }
        public bool EnableWeakSignalTerrainRestoreAllLoadedTiles { get; set; } = true;
        public bool EnableWeakSignalTerrainRestoreUseChunkMode { get; set; }
        public bool EnableWeakSignalTerrainRestoreUseTextureSubdivisions { get; set; } = true;
        public bool EnableWeakSignalTerrainRestoreAutoFactor { get; set; } = true;
        public bool EnableWeakSignalTerrainRestoreUseShadowHeuristic { get; set; }
        public float WeakSignalTerrainRestoreManualFactor { get; set; } = 16f;
        public float WeakSignalTerrainRestoreCandidateMinHeight { get; set; } = TerrainWeakSignalRestoreDefaultMinZ;
        public float WeakSignalTerrainRestoreCandidateMaxHeight { get; set; } = TerrainWeakSignalRestoreDefaultMaxZ;
        public float LeftSidebarWidth { get; set; } = DefaultSidebarWidth;
        public float RightSidebarWidth { get; set; } = DefaultRightSidebarWidth;
        public float BottomDrawerHeight { get; set; } = DefaultBottomDrawerHeight;
        public float MinimapZoom { get; set; } = 4f;
        public float MinimapPanOffsetX { get; set; }
        public float MinimapPanOffsetY { get; set; }
        public string CaptureOutputDir { get; set; } = Path.Combine(OutputDir, "captures");
        public string VideoEncoderExecutable { get; set; } = "ffmpeg";
        public int VideoCaptureFps { get; set; } = 30;
        public bool VideoCaptureIncludeUi { get; set; }
        public int VideoCaptureContainerIndex { get; set; }
        public int DetailedAdtTileCountOverride { get; set; }
        public float Pm4TranslationX { get; set; }
        public float Pm4TranslationY { get; set; }
        public float Pm4TranslationZ { get; set; }
        public float Pm4RotationX { get; set; }
        public float Pm4RotationY { get; set; }
        public float Pm4RotationZ { get; set; }
        public float Pm4ScaleX { get; set; } = 1f;
        public float Pm4ScaleY { get; set; } = 1f;
        public float Pm4ScaleZ { get; set; } = 1f;
        public float Pm4YawDegrees { get; set; }
        public List<SavedTaxiActorOverride> TaxiActorModelOverrides { get; set; } = new();
        public List<SavedObjectPathFilterMap> ObjectPathFilters { get; set; } = new();

        // 069 Phase 6: sticky archeology settings
        public int ArcheologyMinUniqueId { get; set; } = -1;
        public int ArcheologyMaxUniqueId { get; set; } = -1;
        public int ArcheologyScopeIndex { get; set; }

        // 069 Phase 7: archeology playback + capture integration
        public float ArcheologyPlaybackSpeed { get; set; } = 50f;
        public bool ArcheologyPlaybackLoop { get; set; }
        public bool ArcheologyApplyToNextCapture { get; set; }
        public bool ArcheologyApplyToVideoRecording { get; set; }

        // 069 tab system persistence

        // Global fog defaults
        public float DefaultFogStart { get; set; } = 200f;
        public float DefaultFogEnd { get; set; } = 1500f;

        // Camera defaults
        public float CameraSpeed { get; set; } = 50f;
        public float FovDegrees { get; set; } = 45f;

        // Ground effects & detail doodads
        public bool EnableGroundEffects { get; set; } = true;
        public float GroundEffectDensity { get; set; } = 1.0f;
        public float GroundEffectDistance { get; set; } = 120.0f;
    }

    private sealed class SavedTaxiActorOverride
    {
        public string MapName { get; set; } = "";
        public int RouteId { get; set; }
        public string ModelPath { get; set; } = "";
    }
}
