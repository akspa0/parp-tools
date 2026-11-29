using WoWViewer.Workbench.Services.TerrainControls;
using WoWViewer.Workbench.Services.TerrainAnalysis;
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
using WowViewer.Core.IO.Mdx;
using WowViewer.Core.M2;
using WoWViewer.Terrain.Vlm;
using WowViewer.Core.Runtime.M2;
using WowViewer.Core.Runtime.PromoVideo;
using WowViewer.Core.Runtime.World.Visibility;
using ObjectInstance = WowViewer.Core.Runtime.World.WorldObjectInstance;
using WowViewer.Core.IO.Converters;
using WowViewer.Core.IO.Maps;
using WoWViewer.Terrain.Vlm;
using WoWViewer.Workbench;
using CoreMdxCollisionSummary = WowViewer.Core.Mdx.MdxCollisionSummary;
using CoreMdxGeometryFile = WowViewer.Core.Mdx.MdxGeometryFile;
using CoreMdxSummary = WowViewer.Core.Mdx.MdxSummary;
using CorePm4DocumentReader = WowViewer.Core.PM4.Services.Pm4ResearchReader;
using Pm4CoordinateService = WowViewer.Core.PM4.Services.Pm4CoordinateService;

namespace WoWViewer;

/// <summary>
/// Main viewer application. Owns window, GL context, ImGui, camera, renderer.
/// Provides menu bar, file browser, model info panel, and 3D viewport.
/// </summary>
public partial class ViewerApp : IDisposable, Workbench.Pages.IEditorPageHost, IViewerAppHost
{
    internal enum Pm4WorkbenchTab
    {
        Overlay,
        Selection,
    }

    internal enum WorkspaceMode
    {
        Viewer,
        Editor,
        Archaeology,
    }



    internal enum EditorWorkspaceTask
    {
        Terrain,
        Objects,
        Pm4Evidence,
        Inspect,
        Publish,
    }




    private const string ViewerProductTitle = "parp-tools WoWViewer";
    internal static readonly string ViewerDisplayVersion = GetViewerDisplayVersion();
    internal static string ViewerProductName => $"{ViewerProductTitle} v{ViewerDisplayVersion}";

    private IWindow _window = null!;
    private GL _gl = null!;
    private IInputContext _input = null!;
    private ImGuiController _imGui = null!;
    private Camera _camera = new();
    private ISceneRenderer? _renderer;

    // Data source
    private IDataSource? _dataSource;
    private ReplaceableTextureResolver? _texResolver;
    private DBCD.Providers.IDBCProvider? _dbcProvider;
    private string? _dbdDir;
    private string? _dbcBuild;
    internal const float MaxTerrainFogDistance = 20000f;

    private readonly List<WoWViewer.Terrain.ClientBuildOption> _clientBuildOptions = new();
    private string? _lastVirtualPath; // Virtual path of last loaded file (for DBC lookup)
    private string _statusMessage = "No data source loaded. Use File > Open Game Folder (MPQ) first, then Open File for standalone assets.";
    private AreaTableService? _areaTableService;
    private string _currentAreaName = "";
    private WowViewer.Core.World.AreaLookupResult? _currentAreaLookup;
    private int _currentMapId = -1; // MapID of the currently loaded world
    private string? _lastWorldSceneWdtPath;
    private Vector3 _lastWorldSceneCameraPosition;
    private float _lastWorldSceneCameraYaw = 180f;
    private float _lastWorldSceneCameraPitch = -20f;
    private readonly Dictionary<string, Dictionary<int, string>> _savedTaxiActorModelOverridesByMap = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, SavedObjectPathFilterMap> _savedObjectPathFiltersByMap = new(StringComparer.OrdinalIgnoreCase);

    // Map discovery
    private List<MapDefinition> _discoveredMaps = new();

    /// <summary>
    /// Ordering for every map list. Defaults to Map ID because every row is labelled
    /// <c>[id] Name</c> and the id is how the DBC, phase relationships and external tooling
    /// refer to maps; name ordering left that leading number in no order at all.
    /// </summary>
    private MapListSortMode _mapListSortMode = MapListSortMode.MapId;
    private Md5TranslateIndex? _md5Index;
    private MinimapRenderer? _minimapRenderer;
    private WdlPreviewRenderer? _wdlPreviewRenderer;
    private WdlPreviewCacheService? _wdlPreviewCacheService;
    private bool _showWdlPreview = false;
    private MapDefinition? _selectedMapForPreview;
    private Vector2? _selectedSpawnTile; // WDL tile coordinates (0-63)
    private Vector3? _pendingWorldSpawnOverride;
    private float _minimapZoom = 4f; // Number of tiles visible in each direction from camera
    private bool _fullscreenMinimap = false; // M key toggles fullscreen minimap
    private Vector2 _minimapPanOffset = Vector2.Zero; // Pan offset for click-and-drag
    private (int tileX, int tileY)? _pendingMinimapTeleportTile;
    private int _pendingMinimapTeleportClickCount;
    private Rendering.LoadingScreen? _loadingScreen;

    // Output directories (next to the executable)
    internal static readonly string OutputDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "output");
    internal static readonly string CacheDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "output", "cache");
    internal static readonly string ExportDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "output", "export");
    internal static readonly string ProjectsDir = Path.Combine(OutputDir, "projects");
    internal static readonly string SettingsDir = Path.Combine(OutputDir, "settings");
    internal const int MinimapTeleportConfirmClicks = 3;

    // File browser state
    private List<string> _filteredFiles = new();
    private string _searchFilter = "";
    private string _extensionFilter = ".mdx";
    private int _selectedFileIndex = -1;
    private string? _loadedFilePath;
    private string? _loadedFileName;

    // Model info
    private string _modelInfo = "";
    private readonly Dictionary<string, string?> _standaloneSkinPathCache = new(StringComparer.OrdinalIgnoreCase);
    private readonly HashSet<string> _loggedStandaloneMissingSkinPaths = new(StringComparer.OrdinalIgnoreCase);
    private readonly HashSet<string> _reportedAreaDiagnostics = new(StringComparer.Ordinal);
    
    // Stored loaded model data for export (avoids re-parsing from disk)
    private WmoV14ToV17Converter.WmoV14Data? _loadedWmo;

    internal static string GetViewerDisplayVersion()
    {
        var informational = typeof(ViewerApp).Assembly
            .GetCustomAttribute<AssemblyInformationalVersionAttribute>()
            ?.InformationalVersion;
        if (!string.IsNullOrWhiteSpace(informational))
        {
            // The .NET SDK appends "+<git-commit>" build metadata to
            // InformationalVersion; display only the bare version number.
            int metadataStart = informational.IndexOf('+');
            return metadataStart >= 0 ? informational[..metadataStart] : informational;
        }

        return typeof(ViewerApp).Assembly.GetName().Version?.ToString(3) ?? "unknown";
    }
    private MdxFile? _loadedMdx;
    private M2StaticRenderModel? _loadedM2Runtime;

    // Mouse state
    private float _lastMouseX, _lastMouseY;
    private bool _mouseDown;
    private float _pendingSceneMouseWheelDelta;

    // UI state
    private bool _showModelInfo = true;
    private bool _hideUiChrome;
    private bool _showLogViewer = false;
    private bool _showMinimapWindow = false;
    private bool _showPerfWindow = false;
    private WorkspaceMode _workspaceMode = WorkspaceMode.Viewer;
    private EditorWorkspaceTask _editorWorkspaceTask = EditorWorkspaceTask.Terrain;

    // 069 Phase 1: tab system state. On by default; can toggle off via View > Legacy Sidebar UI.
    private WorkbenchTab _activeTopTab = WorkbenchTab.Viewer;
    private int _activeBottomTabIndex = 0;
    private int _activePm4TabIndex = 0;

    // Workbench popout (069 Phase 14: single resizable panel, no window sprawl)

    // 069 Phase 6: sticky archeology settings (persist across viewer restarts).
    private int _archeologyMinUniqueId = -1; // -1 = unset (use first detected value)
    private int _archeologyMaxUniqueId = -1; // -1 = unset
    private int _archeologyScopeIndex = 0;   // 0 = PerMap, 1 = CameraTile

    // 069 Phase 7: archeology playback (animate Visible Range End over time).
    private bool _archeologyPlaybackActive = false;
    private float _archeologyPlaybackSpeed = 50f; // uniqueIds per second
    private bool _archeologyPlaybackLoop = false;

    // 069 Phase 7: capture integration flags
    private bool _archeologyApplyToNextCapture = false;
    private bool _archeologyApplyToVideoRecording = false;
    private bool _autoOpenWorldMapsPanel;
    private AssetCatalogView? _catalogView;
    private bool _wantOpenFile = false;
    private bool _wantExportGlb = false;
    private bool _wantExportGlbCollision = false;
    private bool _wantExportMapGlbTiles = false;
    internal string _projectOutputRootDir = ProjectsDir;
    private string _editorProjectOutputDir = string.Empty;
    private string? _selectedPlacementSaveTargetPath;
    private string _selectedPlacementSaveStatus = "Select a tile-backed world object to stage a translation-only save.";


    internal enum TerrainTileScope
    {
        CurrentTile = 0,
        LoadedTiles = 1,
        WholeMap = 2,
        CustomList = 3,
        RectRange = 4,
    }

    internal enum TerrainExportKind
    {
        None = 0,
        AlphaCurrentTileAtlas = 1,
        AlphaCurrentTileChunksFolder = 2,
        AlphaLoadedTilesFolder = 3,
        AlphaWholeMapFolder = 4,
        Heightmap257CurrentTilePerTile = 10,
        Heightmap257LoadedTilesFolderPerTile = 11,
        Heightmap257WholeMapFolderPerMap = 12,
        MccvCurrentTilePng = 20,
        MccvLoadedTilesFolder = 21,
        MccvWholeMapFolder = 22,
    }

    internal enum TerrainImportKind
    {
        None = 0,
        AlphaFolder = 1,
        Heightmap257Folder = 10,
        MccvFolder = 20,
    }

    private bool _wantTerrainExport;
    private TerrainExportKind _terrainExportKind = TerrainExportKind.None;
    private bool _wantTerrainImport;
    private TerrainImportKind _terrainImportKind = TerrainImportKind.None;
    private bool _showAlphaFolderImportScope;
    private bool _showHeightmapFolderImportScope;
    private bool _showMccvFolderImportScope;
    private TerrainTileScope _terrainTileScope = TerrainTileScope.LoadedTiles;
    private TerrainTileScope _mapGlbScope = TerrainTileScope.CurrentTile;
    private int _terrainTileRangeStartX;
    private int _terrainTileRangeStartY;
    private int _terrainTileRangeEndX = 63;
    private int _terrainTileRangeEndY = 63;

    private bool _chunkToolEnabled;
    private ChunkClipboard? _chunkClipboard;
    private string _chunkClipboardStatus = "";
    private (int tileX, int tileY, int chunkX, int chunkY)? _chunkClipboardCopiedKey;
    private (int tileX, int tileY, int chunkX, int chunkY)? _chunkClipboardLockedTargetKey;
    private bool _chunkClipboardCtrlCWasPressed;
    private bool _chunkClipboardCtrlVWasPressed;
    private readonly HashSet<(int tileX, int tileY, int chunkX, int chunkY)> _selectedChunks = new();
    private ChunkClipboardSet? _chunkClipboardSet;
    private bool _chunkClipboardShowOverlay = true;
    private TerrainAnalysisPreviewTexture? _terrainAnalysisLocalTexture;
    private TerrainAnalysisPreviewTexture? _terrainAnalysisGlobalTexture;
    private TerrainAnalysisPreviewTexture? _terrainAnalysisAlphaTexture;
    internal const float TerrainWeakSignalRestoreDefaultMinZ = -10f;
    internal const float TerrainWeakSignalRestoreDefaultMaxZ = 10f;
    internal const float TerrainWeakSignalRestoreMaxFactor = 512f;
    private bool _terrainWeakSignalRestoreEnabled;
    private bool _terrainWeakSignalRestoreAllLoadedTiles = true;
    private bool _terrainWeakSignalRestoreUseTextureSubdivisions = true;
    private bool _terrainWeakSignalRestoreUseAutoFactor = true;
    private float _terrainWeakSignalRestoreManualFactor = 16f;
    internal float _terrainWeakSignalRestoreCandidateMinHeight = TerrainWeakSignalRestoreDefaultMinZ;
    internal float _terrainWeakSignalRestoreCandidateMaxHeight = TerrainWeakSignalRestoreDefaultMaxZ;
    private string _terrainWeakSignalRestoreStatus = string.Empty;
    private readonly Dictionary<(int tileX, int tileY), WowViewer.Core.Runtime.World.Terrain.Stratigraphy.StratigraphyTileAnalysis> _stratigraphyTileAnalyses = new();
    private bool _stratigraphyUnhideDevMeshes = true;
    private bool _stratigraphyPreserveNegativeFloor = true;
    private bool _stratigraphyPolarityInverted = false;
    private WowViewer.Core.Runtime.World.Terrain.Stratigraphy.StratigraphyAnchorMode _stratigraphyAnchorMode = WowViewer.Core.Runtime.World.Terrain.Stratigraphy.StratigraphyAnchorMode.LowestZ_Floor;
    private bool _stratigraphyUseNeighborAutoFit = false;
    private bool _stratigraphyUseWdlMagnetization = false;
    private float _stratigraphyWdlMagnetizationStrength = 1.0f;
    private (int tileX, int tileY)? _terrainAnalysisPreviewCompareTile;
    private float? _terrainAnalysisPreviewSimilarity;
    private readonly List<TerrainHiddenTileCandidate> _terrainAnalysisHiddenCandidates = new();
    private int _terrainAnalysisHiddenSelectedIndex = -1;
    private string _terrainAnalysisHiddenStatus = string.Empty;
    private Terrain.BoundingBoxRenderer? _editorOverlayBb;
    private bool _standaloneWmoGroupOverlayEnabled = true;
    private bool _standaloneWmoGroupLabelsAllEnabled = true;
    private bool _standaloneWmoOverlayIncludeHiddenGroups = true;
    private int _hoveredStandaloneWmoGroupIndex = -1;
    private int _selectedStandaloneWmoGroupIndex = -1;
    private readonly HashSet<int> _highlightedStandaloneWmoGroupIndices = new();

    private sealed class TerrainShadowStudyResult
    {
        public int SampleCount { get; init; }
        public int ShadowedSampleCount { get; init; }
        public float ShadowedAverageHeight { get; init; }
        public float LitAverageHeight { get; init; }
        public float BestAgreement { get; init; }
        public float BestPrecision { get; init; }
        public float BestRecall { get; init; }
        public float BestAzimuthDegrees { get; init; }
        public float BestSlopePerWorldUnit { get; init; }
        public int BestRaySteps { get; init; }
    }

    internal sealed class ChunkClipboard
    {
        public float[] Heights { get; }
        public Vector3[] Normals { get; }
        public int HoleMask { get; }
        public WoWViewer.Terrain.TerrainLayer[] Layers { get; }
        public Dictionary<int, byte[]> AlphaMaps { get; }
        public byte[]? ShadowMap { get; }
        public byte[]? MccvColors { get; }

        public ChunkClipboard(WoWViewer.Terrain.TerrainChunkData chunk)
        {
            Heights = (float[])chunk.Heights.Clone();
            Normals = (Vector3[])chunk.Normals.Clone();
            HoleMask = chunk.HoleMask;
            Layers = chunk.Layers.ToArray();
            AlphaMaps = TerrainChunkMath.CloneAlphaMaps(chunk.AlphaMaps);
            ShadowMap = chunk.ShadowMap != null ? (byte[])chunk.ShadowMap.Clone() : null;
            MccvColors = chunk.MccvColors != null ? (byte[])chunk.MccvColors.Clone() : null;
        }
    }

    internal sealed class ChunkClipboardSet
    {
        public int OriginGlobalChunkX { get; }
        public int OriginGlobalChunkY { get; }
        public Dictionary<(int dx, int dy), ChunkClipboard> Chunks { get; } = new();

        public ChunkClipboardSet(int originGlobalChunkX, int originGlobalChunkY)
        {
            OriginGlobalChunkX = originGlobalChunkX;
            OriginGlobalChunkY = originGlobalChunkY;
        }
    }

    // Sidebar layout
    private bool _showLeftSidebar = true;
    private bool _showRightSidebar = true;
    internal const float DefaultSidebarWidth = 360f;
    internal const float DefaultRightSidebarWidth = 480f;
    internal const float SidebarMinWidth = 280f;
    internal const float SidebarCompactMinWidth = 240f;
    internal const float SidebarMaxWidth = 1080f;
    internal const float DefaultBottomDrawerHeight = 280f;
    private const float BottomDrawerSplitterHeight = 8f;
    internal const float SceneViewportHardMinWidth = 240f;
    internal float _leftSidebarWidth = DefaultSidebarWidth;
    internal float _rightSidebarWidth = DefaultRightSidebarWidth;
    internal float _bottomDrawerHeight = DefaultBottomDrawerHeight;
    internal const float MenuBarHeight = 22f;
    internal const float ToolbarHeight = 32f;
    internal const float BottomBarHeight = 36f;
    internal const float StatusBarHeight = 24f;

    private float GetActiveToolbarHeight()
    {
        return _hideUiChrome ? 0f : ToolbarHeight;
    }

    private float GetTopChromeHeight()
    {
        return _hideUiChrome ? 0f : 28f;
    }

    private bool IsBottomDrawerVisible()
    {
        return false;
    }

    /// <summary>When true, load all tiles at startup instead of AOI streaming. Default: false (stream tiles as camera moves).</summary>
    public bool FullLoadMode { get; set; } = false;

    // Terrain/World state
    private TerrainManager? _terrainManager;
    private VlmTerrainManager? _vlmTerrainManager;
    private WorldScene? _worldScene;
    private SceneCursorRenderer? _sceneCursorRenderer;
    private SceneClusterSelector3D? _sceneClusterSelector3D;
    private CameraHudRig? _cameraHudRig;
    private float _uiFontScale = 1.0f;

    // Object picking state
    private int _selectedObjectIndex = -1; // -1=none, 0..modf-1=WMO, modf..modf+mddf-1=MDX
    private string _selectedObjectType = "";
    private string _selectedObjectInfo = "";
        private int _selectedAreaPoiId = -1;
    private string _taxiActorModelOverrideInput = "";
    private int _taxiActorModelOverrideInputRouteId = -1;
    private int _taxiActorModelOverrideTargetRouteId = -1;
    private bool _layoutObjectPreviewMode;
    private bool _layoutObjectPreviewStateCaptured;
    private bool _layoutObjectPreviewSavedObjectsVisible = true;
    private bool _layoutObjectPreviewSavedWmosVisible = true;
    private bool _layoutObjectPreviewSavedDoodadsVisible = true;
    private WorldObjectVisibilityProfile _layoutObjectPreviewSavedVisibilityProfile = WorldObjectVisibilityProfile.Performance;
    private SqlWorldPopulationService? _sqlPopulationService;
    private bool _sqlForceStreamRefresh;
    private string _wlLayerSelectedBodyKey = "";
    private bool _wlLayerListIsolationEnabled;
    private Vector3 _pm4SavedOverlayTranslation = Vector3.Zero;
    private Vector3 _pm4SavedOverlayRotationDegrees = Vector3.Zero;
    private Vector3 _pm4SavedOverlayScale = Vector3.One;
    private Pm4ObjectMatchObject? _hoveredPm4ObjectMatch;
    private (int tileX, int tileY, uint ck24, int objectPart)? _hoveredPm4ObjectMatchKey;
    private int _hoveredPm4ObjectMatchCacheMaxMatches = -1;
    private int _pm4ObjectMatchMaxMatchesPerObject = 5;
    private Pm4WmoMatchStore? _pm4WmoMatchStore;
    private Dictionary<string, Pm4WmoMatchEntry> _pm4WmoMatchEntries = new(StringComparer.OrdinalIgnoreCase);

    // Camera speed (adjustable via UI)
    private float _cameraSpeed = 50f;
    // Field of view in degrees (adjustable via UI)
    private float _fovDegrees = 45f;
    private int _savedDetailedAdtTileCountOverride;

    private bool _autoFrameModelOnLoad = true;
    private bool _hasExplicitWmoMliqRotationOverride;

    // Sky gradient for standalone model viewing
    private uint _skyVao, _skyVbo, _skyShader;
    private bool _skyReady;

    // Folder dialog workaround (ImGui doesn't have native dialogs)
    private bool _showFolderInput = false;
    private string _folderInputBuf = "";
    private bool _showBuildSelectionDialog;
    private int _selectedBuildOptionIndex;
    private bool _showListfileInput = false;
    private bool _showRosettaDatastoreDialog = false;
    private string _lastGameFolderPath = "";
    private string _lastLooseOverlayPath = "";
    private List<KnownGoodClientPath> _knownGoodClientPaths = new();
    private string? _pendingKnownGoodClientPath;
    private string? _pendingKnownGoodClientBuildVersion;
    private bool _pendingKnownGoodClientAttachLooseFolder;
    private bool _openForgetKnownGoodClientConfirm;
    private string? _pendingForgetKnownGoodClientPath;
    private string? _pendingForgetKnownGoodClientDisplayName;

    // FPS counter
    private int _frameCount;
    private double _fpsTimer;
    private double _currentFps;
    private double _frameTimeMs;

    // Map Converter state
    private bool _showMapConverterDialog = false;
    private string _mapConvertSourcePath = "";
    private string _mapConvertOutputDir = "";
    private string _mapConvertProjectSourceKey = string.Empty;
    private string _mapConvertLkMapDir = ""; // Split ADT → Alpha: directory containing split ADT files

    // WMO Converter state
    private bool _showWmoConverterDialog = false;
    private string _wmoConvertSourcePath = "";

    // Terrain-derived minimap export state. This is intentionally separate from the retired
    // offline dataset workflow: it invokes the direct client terrain synthesis command.
    private bool _showSynthesizedMinimapExportDialog;

    // ML Dataset build state
    private bool _showVlmExportDialog = false;
    private string _vlmClientPath = "";
    private string _vlmMapName = "development";
    private string _vlmOutputDir = "";

    // ML Dataset manifest and validation state
    private string _mkHarvestDatasetRoot = "";
    private int _mkHarvestViewerValidationQueued = 0;
    private int _mkHarvestViewerValidationCompleted = 0;
    private int _mkHarvestViewerValidationFailed = 0;

    // Terrain texture transfer state
    private bool _showTerrainTextureTransferDialog = false;
    private string _terrainTransferSourceDir = Pm4CoordinateService.DefaultDevelopmentMapDirectory;
    private string _terrainTransferTargetDir = Pm4CoordinateService.DefaultDevelopmentMapDirectory;
    private string _terrainTransferOutputDir = Path.Combine("output", "terrain-texture-transfer-ui");

    // U-01 composition root (AGENTS.md §10): features extracted from ViewerApp live in owned
    // services; each gets this instance only as IViewerAppHost.
    private readonly ConverterDialogsService _converterDialogs;
    private readonly DatasetExportDialogsService _datasetExportDialogs;
    private readonly TerrainWeakSignalRestoreService _terrainWeakSignalRestore;
    private readonly TerrainTileIoService _terrainTileIo;
    private readonly ChunkEditService _chunkEdit;
    private readonly PlacementEditService _placementEditing;
    private readonly SqlSpawnStreamingService _sqlSpawnStreaming;
    private readonly TaxiAndAreaPoiSelectionService _taxiAndAreaPoi;
    private readonly SceneHoverAndPickService _sceneHoverPick;
    private readonly ViewerUiManager _uiManager;
    private readonly WdlPreviewService _wdlPreview;
    private readonly AreaContextService _areaContext;
    private readonly StandaloneModelLoaderService _modelLoader;
    private readonly WorldLoaderService _worldLoader;
    private readonly DataSourceSessionService _dataSourceSession;
    private readonly TerrainQueryService _terrainQuery;
    private readonly StratigraphyService _stratigraphy;
    private readonly ProjectOutputService _projectOutput;
    private readonly WorldObjectsPanelService _worldObjectsPanel;
    private readonly ViewerSettingsService _settings;
    private readonly CascAhdrSourceService _cascAhdrSource;
    private readonly ClientDialogsService _clientDialogs;
    private readonly MainMenuBarService _mainMenuBar;
    private readonly Pm4WorkbenchService _pm4Workbench;
    private readonly ExportWorkbenchService _exportWorkbench;
    private readonly Pm4DoodadDuplicationService _pm4DoodadDuplication;
    private readonly Pm4MapWidePropagationService _pm4MapWidePropagation;
    private readonly TerrainLayersPanelService _terrainLayersPanel;
    private readonly MccvHoleDetectionService _mccvHoleDetection;
    private readonly PerfPanelService _perfPanel;
    private readonly TaxiPanelService _taxiPanel;
    private readonly TaxiPlaylistService _taxiPlaylist;
    private readonly ShowreelOverlayService _showreelOverlay;
    private readonly ArchaeologyPanelService _archaeologyPanel;
    private readonly ModelInspectorPanelService _modelInspector;
    private readonly TerrainControlsPanelService _terrainControlsPanel;
    private readonly NavigatorPanelService _navigatorPanel;
    private readonly ViewerChromeService _viewerChrome;
    private readonly LightingPanelService _lightingPanel;
    private readonly AudioPanelService _audioPanel;
    private readonly ThemesService _themes;
    private readonly TerrainInspectionPanelService _terrainInspection;
    private readonly InvestigationService _investigation;
    private readonly InspectorPayloadsService _inspectorPayloads;
    private readonly WorkbenchPanelsService _workbenchPanels;
    private readonly LogViewerService _logViewer;
    private readonly RenderQualityService _renderQuality;
    private readonly DatasetCatalogService _datasetCatalog;
    private readonly WmoGroupsPanelService _wmoGroupsPanel;
    private readonly SettingsWindowService _settingsWindow;
    private readonly SynthesizedMinimapExportService _synthesizedMinimapExport;
    private readonly MlTrainingService _mlTraining;
    private readonly TerrainAnalysisService _terrainAnalysis;
    private readonly MinimapAndStatusService _minimapAndStatus;
    private readonly StartupAutomationService _startupAutomation;
    private readonly CameraPathsService _cameraPaths;
    private readonly CaptureAutomationService _captureAutomation;
    private readonly RecordingCoordinatorService _recordingCoordinator;
    private readonly WorkspacesService _workspaces;
    private readonly EditorPanelsService _editorPanels;
    private readonly GroundEffectSceneService _groundEffects;

    public ViewerApp()
    {
        _converterDialogs = new ConverterDialogsService(this);
        _datasetExportDialogs = new DatasetExportDialogsService(this);
        _terrainWeakSignalRestore = new TerrainWeakSignalRestoreService(this);
        _terrainTileIo = new TerrainTileIoService(this);
        _chunkEdit = new ChunkEditService(this);
        _placementEditing = new PlacementEditService(this);
        _sqlSpawnStreaming = new SqlSpawnStreamingService(this);
        _taxiAndAreaPoi = new TaxiAndAreaPoiSelectionService(this);
        _sceneHoverPick = new SceneHoverAndPickService(this);
        _uiManager = new ViewerUiManager(this);
        _wdlPreview = new WdlPreviewService(this);
        _areaContext = new AreaContextService(this);
        _modelLoader = new StandaloneModelLoaderService(this);
        _worldLoader = new WorldLoaderService(this);
        _dataSourceSession = new DataSourceSessionService(this);
        _terrainQuery = new TerrainQueryService(this);
        _stratigraphy = new StratigraphyService(this);
        _projectOutput = new ProjectOutputService(this);
        _worldObjectsPanel = new WorldObjectsPanelService(this);
        _groundEffects = new GroundEffectSceneService(this);
        _settings = new ViewerSettingsService(this);
        _cascAhdrSource = new CascAhdrSourceService(this);
        _clientDialogs = new ClientDialogsService(this);
        _mainMenuBar = new MainMenuBarService(this);
        _pm4Workbench = new Pm4WorkbenchService(this);
        _exportWorkbench = new ExportWorkbenchService(this);
        _pm4DoodadDuplication = new Pm4DoodadDuplicationService(this);
        _pm4MapWidePropagation = new Pm4MapWidePropagationService(this);
        _terrainLayersPanel = new TerrainLayersPanelService(this);
        _mccvHoleDetection = new MccvHoleDetectionService();
        _perfPanel = new PerfPanelService(this);
        _taxiPanel = new TaxiPanelService(this);
        _taxiPlaylist = new TaxiPlaylistService(this);
        _showreelOverlay = new ShowreelOverlayService(this);
        _archaeologyPanel = new ArchaeologyPanelService(this);
        _modelInspector = new ModelInspectorPanelService(this);
        _terrainControlsPanel = new TerrainControlsPanelService(this);
        _navigatorPanel = new NavigatorPanelService(this);
        _viewerChrome = new ViewerChromeService(this);
        _lightingPanel = new LightingPanelService(this);
        _audioPanel = new AudioPanelService(this);
        _themes = new ThemesService(this);
        _terrainInspection = new TerrainInspectionPanelService(this);
        _investigation = new InvestigationService(this);
        _inspectorPayloads = new InspectorPayloadsService(this);
        _workbenchPanels = new WorkbenchPanelsService(this);
        _logViewer = new LogViewerService(this);
        _renderQuality = new RenderQualityService(this);
        _datasetCatalog = new DatasetCatalogService(this);
        _wmoGroupsPanel = new WmoGroupsPanelService(this);
        _settingsWindow = new SettingsWindowService(this);
        _synthesizedMinimapExport = new SynthesizedMinimapExportService(this);
        _mlTraining = new MlTrainingService(this);
        _terrainAnalysis = new TerrainAnalysisService(this);
        _minimapAndStatus = new MinimapAndStatusService(this);
        _startupAutomation = new StartupAutomationService(this);
        _cameraPaths = new CameraPathsService(this);
        _captureAutomation = new CaptureAutomationService(this);
        _recordingCoordinator = new RecordingCoordinatorService(this);
        _workspaces = new WorkspacesService(this);
        _editorPanels = new EditorPanelsService(this);
    }

    public void Run(string[]? initialArgs = null)
    {
        var opts = WindowOptions.Default;
        opts.Size = new Vector2D<int>(1600, 900);
        opts.Title = ViewerProductName;
        opts.API = new GraphicsAPI(ContextAPI.OpenGL, ContextProfile.Core, ContextFlags.ForwardCompatible, new APIVersion(3, 3));
        opts.VSync = true;
        opts.FramesPerSecond = 60.0;
        opts.UpdatesPerSecond = 60.0;

        _window = Window.Create(opts);
        _window.Load += () => OnLoad(initialArgs);
        _window.Render += OnRender;
        _window.Update += OnUpdate;
        _window.Resize += OnWindowResize;
        _window.FramebufferResize += OnResize;
        _window.Closing += OnClose;

        _window.Run();
    }

    private void OnLoad(string[]? initialArgs)
    {
        _gl = _window.CreateOpenGL();
        _window.VSync = true;
        // 1 ms system timer resolution so the OnRender cadence wait sleeps in ~1 ms steps
        // instead of the ~15.6 ms default granularity. The OS reverts this at process exit.
        if (OperatingSystem.IsWindows())
            timeBeginPeriod(1);
        // Opt-in UI frame/layout diagnostic: logs per-frame shell state, layout rects and
        // ImGui draw-data sizes to output/settings/ui-oscilloscope.log only when PARP_UI_OSCILLOSCOPE=1.
        if (Environment.GetEnvironmentVariable("PARP_UI_OSCILLOSCOPE") == "1")
            _uiOscilloscope = new UiOscilloscope();
        _input = _window.CreateInput();
        _imGui = new ImGuiController(_gl, _window, _input);
        _uiManager.SyncImGuiWindowMetrics(_window.Size, _window.FramebufferSize);
        ImGui.GetIO().ConfigFlags &= ~ImGuiConfigFlags.DockingEnable;

        _gl.Enable(EnableCap.DepthTest);
        _gl.DepthFunc(DepthFunction.Lequal);
        _gl.Enable(EnableCap.CullFace);

        _loadingScreen = new Rendering.LoadingScreen(_gl);
        _sceneCursorRenderer = new SceneCursorRenderer(_gl, _dataSource, _texResolver);
        _sceneClusterSelector3D = new SceneClusterSelector3D(_gl);
        _cameraHudRig = new CameraHudRig(_gl);

        _sqlSpawnStreaming.TryAutoPopulateAlphaCoreRoot();
        _settings.LoadViewerSettings();
        _uiManager.LoadLayout(_window.Size.X);
        _themes.ApplyActiveUiTheme();
        _captureAutomation.LoadCameraShotPoints();
        _renderQuality.DetectRenderQualityCapabilities();
        _renderQuality.ApplyRenderQualitySettings(refreshTextures: false);

        // Mouse input for viewport (not consumed by ImGui)
        foreach (var mouse in _input.Mice)
        {
            mouse.MouseDown += (_, btn) =>
            {
                _uiManager.QueueImGuiMouseButtonEvent(btn, down: true);

                if (btn == MouseButton.Right && _uiManager.CanSceneConsumeMouse(_lastMouseX, _lastMouseY))
                    _mouseDown = true;
                if (btn == MouseButton.Left && _uiManager.CanSceneConsumeMouse(_lastMouseX, _lastMouseY))
                {
                    bool shift = ImGui.GetIO().KeyShift;
                    var terrainRenderer = _terrainManager?.Renderer ?? _vlmTerrainManager?.Renderer;
                    bool chunkToolActive = _uiManager.Destination == WorkbenchTab.Editor && _chunkToolEnabled;
                    if (terrainRenderer != null && chunkToolActive)
                    {
                        bool ctrl = ImGui.GetIO().KeyCtrl;

                        if (ctrl && !shift)
                        {
                            if (_chunkEdit.TryLockChunkPasteTarget(terrainRenderer))
                                return;
                        }
                        else if (shift)
                        {
                            if (_chunkEdit.TryHandleChunkSelectionClick(terrainRenderer, shift))
                                return;
                        }
                    }

                    if (_worldScene != null)
                        _sceneHoverPick.PickObjectAtMouse(_lastMouseX, _lastMouseY, addPm4ToCollection: shift);
                    else if (terrainRenderer != null && !shift && !chunkToolActive
                        && _terrainQuery.TryPickTerrainChunkUnderMouse(terrainRenderer, out var terrainChunk))
                    {
                        if (_archaeologyPanel.DonorChunkEdit.Enabled
                            && _archaeologyPanel.DonorChunkEdit.TryToggleAt(terrainChunk))
                            return;
                        _terrainInspection.SelectTerrainChunkFromClick(terrainChunk);
                    }
                }
            };
            mouse.MouseUp += (_, btn) =>
            {
                _uiManager.QueueImGuiMouseButtonEvent(btn, down: false);

                if (btn == MouseButton.Right) _mouseDown = false;
            };
            mouse.MouseMove += (_, pos) =>
            {
                float dx = pos.X - _lastMouseX;
                float dy = pos.Y - _lastMouseY;
                _lastMouseX = pos.X;
                _lastMouseY = pos.Y;

                if (_mouseDown && !_uiManager.IsSceneMouseCaptureBlocked(_lastMouseX, _lastMouseY))
                {
                    if (_captureAutomation._taxiRideCameraEnabled)
                    {
                        _captureAutomation.AdjustTaxiRideFreeLook(-dx * 0.5f, -dy * 0.5f);
                    }
                    else
                    {
                        _camera.Yaw -= dx * 0.5f;   // Drag left = look left, Drag right = look right
                        _camera.Pitch -= dy * 0.5f; // Drag up = look up, Drag down = look down
                        _camera.Pitch = Math.Clamp(_camera.Pitch, -89f, 89f);
                    }
                }
            };
            mouse.Scroll += (_, scroll) =>
            {
                _pendingSceneMouseWheelDelta += scroll.Y;
            };
        }

        _startupAutomation.ApplyStartupAutomation(initialArgs);
    }

    private void OnUpdate(double dt)
    {
        _uiManager.SyncImGuiWindowMetrics(_window.Size, _window.FramebufferSize);
        // The cursor renderer is constructed before any client is opened, so it starts with a null
        // data source. Re-point it every frame; SetDataSource early-outs when the reference is
        // unchanged, and a real change drops the cached cursor model so it re-resolves from the
        // newly opened client instead of staying on the procedural fallback forever.
        _sceneCursorRenderer?.SetDataSource(_dataSource, _texResolver);
        _uiManager.FlushPendingImGuiMouseButtonEvents();
        // ImGui NewFrame moved to OnRender, paired with _imGui.Render there — see the note in
        // OnRender. Running it on the update schedule desynced the ImGui frame from rendering.
        HandleSceneMouseWheelInput();
        // Chrome shortcuts are handled in HandleKeyboardInput from the Silk keyboard; the
        // viewer does not feed key events to ImGui, so the ImGui-based path is not used.
        HandleKeyboardInput((float)dt);
        _cameraPaths.UpdateCameraPathPlayback(dt);
        _cameraPaths.UpdateCameraPathPreload();
        _captureAutomation.UpdateTaxiRideCamera();
        _recordingCoordinator.Update(dt);
        _taxiPlaylist.Update(dt);
        _showreelOverlay.Update(dt);
        _archaeologyPanel.UpdateArcheologyPlayback(dt);
        // Spec 256 amendment: ready tiles upload by time budget, not one per frame — at 4 FPS one per
        // frame left thousands of decoded tiles waiting. A tile upload is well under 1 ms.
        _minimapRenderer?.ProcessPendingLoads(
            maxLoads: (_fullscreenMinimap || _showMinimapWindow) ? 32 : 16,
            maxBudgetMs: (_fullscreenMinimap || _showMinimapWindow) ? 6.0 : 2.0);
        // Spec 256 P2b / Spec 275 Phase 5: upload M2 and WMO textures decoded off-thread (budgeted).
        Rendering.M2TextureStreamer.ProcessCompleted(budgetMs: 4.0);
        Rendering.WmoMaterialTextureStreamer.ProcessCompleted(budgetMs: 3.0);
        _sqlSpawnStreaming.UpdateSqlSpawnStreaming();
        _terrainWeakSignalRestore.UpdateTerrainWeakSignalRestoreForCamera();
    }

    private (int tileX, int tileY) GetCameraTile()
    {
        int tileX = (int)MathF.Floor((WoWConstants.MapOrigin - _camera.Position.X) / WoWConstants.ChunkSize);
        int tileY = (int)MathF.Floor((WoWConstants.MapOrigin - _camera.Position.Y) / WoWConstants.ChunkSize);
        return (tileX, tileY);
    }

    private bool _mKeyWasPressed = false;
    private bool _leftBracketWasPressed = false;
    private bool _rightBracketWasPressed = false;
    private bool _f1WasPressed = false;
    private bool _pKeyWasPressed = false;
    private bool _iKeyWasPressed = false;
    private bool _tabKeyWasPressed = false;
    private bool _escKeyWasPressed = false;
    private bool _leftArrowWasPressed = false;
    private bool _rightArrowWasPressed = false;
    private bool _spaceWasPressed = false;

    private void HandleSceneMouseWheelInput()
    {
        if (MathF.Abs(_pendingSceneMouseWheelDelta) <= float.Epsilon)
            return;

        float scrollDelta = _pendingSceneMouseWheelDelta;
        _pendingSceneMouseWheelDelta = 0f;

        if (!_uiManager.CanSceneConsumeMouse(_lastMouseX, _lastMouseY))
            return;

        _camera.Move(5f * scrollDelta, 0f, 0f, 1f);
    }

    private bool CanSceneConsumeKeyboardInput()
    {
        return !IsSceneKeyboardCaptureBlocked();
    }

    private bool IsSceneKeyboardCaptureBlocked()
    {
        ImGuiIOPtr io = ImGui.GetIO();
        return _uiManager.IsSceneKeyboardCaptureBlocked();
    }

    private void HandleKeyboardInput(float dt)
    {
        if (_input.Keyboards.Count == 0) return;
        var kb = _input.Keyboards[0];
        bool canSceneConsumeKeyboard = CanSceneConsumeKeyboardInput();

        bool ctrlDown = kb.IsKeyPressed(Key.ControlLeft) || kb.IsKeyPressed(Key.ControlRight);
        bool cDown = kb.IsKeyPressed(Key.C);
        bool vDown = kb.IsKeyPressed(Key.V);
        bool ctrlCDown = ctrlDown && cDown;
        bool ctrlVDown = ctrlDown && vDown;
        bool cameraPathKeyboardAction = _cameraPaths.HandleCameraPathKeyboardInput(kb, ctrlDown, shiftDown: kb.IsKeyPressed(Key.ShiftLeft) || kb.IsKeyPressed(Key.ShiftRight));

        if (_uiManager.Destination == WorkbenchTab.Editor && _chunkToolEnabled && canSceneConsumeKeyboard)
        {
            var terrainRenderer = _terrainManager?.Renderer ?? _vlmTerrainManager?.Renderer;
            if (terrainRenderer != null)
            {
                if (ctrlCDown && !_chunkClipboardCtrlCWasPressed)
                    _chunkEdit.ExecuteChunkClipboardCopy(terrainRenderer);

                if (ctrlVDown && !_chunkClipboardCtrlVWasPressed)
                    _chunkEdit.ExecuteChunkClipboardPaste(terrainRenderer);
            }
        }

        _chunkClipboardCtrlCWasPressed = ctrlCDown;
        _chunkClipboardCtrlVWasPressed = ctrlVDown;

        bool tabPressed = kb.IsKeyPressed(Key.Tab);
        if (canSceneConsumeKeyboard && tabPressed && !_tabKeyWasPressed)
            _uiManager.ToggleChrome();
        _tabKeyWasPressed = tabPressed;

        // Chrome shortcuts are read from the Silk keyboard: the viewer does not feed key
        // events to ImGui, so ImGui.IsKeyPressed never fires for them.
        if (canSceneConsumeKeyboard)
        {
            if (kb.IsKeyPressed(Key.LeftBracket) && !_leftBracketWasPressed) _uiManager.ToggleLeftSidebar();
            if (kb.IsKeyPressed(Key.RightBracket) && !_rightBracketWasPressed) _uiManager.ToggleRightSidebar();
            if (kb.IsKeyPressed(Key.M) && !_mKeyWasPressed)
                _minimapAndStatus.ToggleFullscreenMinimap();
            if (kb.IsKeyPressed(Key.F1) && !_f1WasPressed) _uiManager.RequestKeyboardShortcuts();
        }
        _leftBracketWasPressed = kb.IsKeyPressed(Key.LeftBracket);
        _rightBracketWasPressed = kb.IsKeyPressed(Key.RightBracket);
        _mKeyWasPressed = kb.IsKeyPressed(Key.M);
        _f1WasPressed = kb.IsKeyPressed(Key.F1);

        bool escPressed = kb.IsKeyPressed(Key.Escape);
        if (escPressed && !_escKeyWasPressed && !ImGui.GetIO().WantTextInput)
        {
            if (_uiManager.Popups.IsOpen)
            {
                _uiManager.CloseTopmostPopup();
            }
            else if (canSceneConsumeKeyboard)
            {
                if (_fullscreenMinimap)
                {
                    _minimapAndStatus.ToggleFullscreenMinimap();
                }
                else if (_sceneClusterSelector3D != null && _sceneClusterSelector3D.IsActive)
                {
                    _sceneClusterSelector3D.Close();
                    _sceneHoverPick.ClearPendingClickSelection();
                }
                else if (_worldScene != null)
                {
                    _sceneHoverPick.ClearPendingClickSelection();
                    _investigation.ClearSelectedWlLiquidBody(clearListIsolation: true);
                    _worldScene.Selection.ClearSelection();
                    _worldScene.TaxiActors.ClearTaxiSelection();
                    _worldScene.Pm4Overlay.ClearPm4ObjectSelection();
                    _taxiAndAreaPoi.ClearSelectedAreaPoiInfo();
                    _selectedObjectIndex = -1;
                    _selectedObjectType = "";
                    _selectedObjectInfo = "";
                }
            }
        }
        _escKeyWasPressed = escPressed;

        bool pPressed = kb.IsKeyPressed(Key.P);
        if (canSceneConsumeKeyboard && pPressed && !_pKeyWasPressed)
        {
            _uiManager.ToggleRightDock(ViewerPanel.PM4);
        }
        _pKeyWasPressed = pPressed;

        bool iPressed = kb.IsKeyPressed(Key.I);
        if (canSceneConsumeKeyboard && iPressed && !_iKeyWasPressed)
        {
            _uiManager.ToggleRightDock(ViewerPanel.Inspector);
        }
        _iKeyWasPressed = iPressed;

        // Arrow keys and spacebar for MDX animation control
        if (!cameraPathKeyboardAction && _renderer is IModelRenderer modelRenderer && modelRenderer.Animator != null && modelRenderer.Animator.Sequences.Count > 0)
        {
            var animator = modelRenderer.Animator;
            int currentSeq = animator.CurrentSequence;
            
            if (currentSeq >= 0 && currentSeq < animator.Sequences.Count)
            {
                var seq = animator.Sequences[currentSeq];
                float duration = seq.Time.End - seq.Time.Start;
                float currentFrame = animator.CurrentFrame;
                
                // Left arrow: step backward
                bool leftPressed = kb.IsKeyPressed(Key.Left);
                if (canSceneConsumeKeyboard && leftPressed && !_leftArrowWasPressed)
                {
                    animator.IsPlaying = false;
                    animator.StepToPrevKeyframe();
                }
                _leftArrowWasPressed = leftPressed;
                
                // Right arrow: step forward
                bool rightPressed = kb.IsKeyPressed(Key.Right);
                if (canSceneConsumeKeyboard && rightPressed && !_rightArrowWasPressed)
                {
                    animator.IsPlaying = false;
                    animator.StepToNextKeyframe();
                }
                _rightArrowWasPressed = rightPressed;
                
                // Spacebar: toggle play/pause
                bool spacePressed = kb.IsKeyPressed(Key.Space);
                if (canSceneConsumeKeyboard && spacePressed && !_spaceWasPressed)
                {
                    animator.IsPlaying = !animator.IsPlaying;
                }
                _spaceWasPressed = spacePressed;
            }
        }

        if (_captureAutomation._taxiRideCameraEnabled || !canSceneConsumeKeyboard)
            return;

        // Free-fly: WASD moves the camera position, Shift = 5x boost
        bool shift = kb.IsKeyPressed(Key.ShiftLeft) || kb.IsKeyPressed(Key.ShiftRight);
        float speed = _cameraSpeed * dt * (shift ? 5f : 1f);

        bool w = kb.IsKeyPressed(Key.W);
        bool a = kb.IsKeyPressed(Key.A);
        bool s = !ctrlDown && kb.IsKeyPressed(Key.S);
        bool d = kb.IsKeyPressed(Key.D);
        bool q = kb.IsKeyPressed(Key.Q);
        bool e = !ctrlDown && kb.IsKeyPressed(Key.E);

        if (w || a || s || d || q || e)
        {
            float forward = (w ? 1 : 0) - (s ? 1 : 0);
            float right = (d ? 1 : 0) - (a ? 1 : 0);
            float up = (q ? 1 : 0) - (e ? 1 : 0);
            _camera.Move(forward, right, up, speed);
        }
    }

    // Presentation cadence (see OnRender): paces frame starts to an even interval regardless
    // of VSync state, because an uncapped OpenGL swap stream races DWM composition on Windows.
    private readonly System.Diagnostics.Stopwatch _presentClock = System.Diagnostics.Stopwatch.StartNew();
    private long _nextPresentTargetTicks;

    [System.Runtime.InteropServices.DllImport("winmm.dll")]
    private static extern void timeBeginPeriod(uint msPeriod);

    // TEMPORARY DIAGNOSTIC (UI flicker hunt): PARP_UI_OSCILLOSCOPE=1 enables per-frame state
    // logging; remove together with UiOscilloscope once the flicker root cause is fixed.
    private UiOscilloscope? _uiOscilloscope;

    private unsafe void OnRender(double dt)
    {
        if (_window.WindowState == WindowState.Minimized)
        {
            System.Threading.Thread.Sleep(50);
            return;
        }

        if (_window.Size.X <= 0 || _window.Size.Y <= 0 || _window.FramebufferSize.X <= 0 || _window.FramebufferSize.Y <= 0)
        {
            System.Threading.Thread.Sleep(16);
            return;
        }

        _uiOscilloscope?.SampleState(
            _hideUiChrome, _showLeftSidebar, _showRightSidebar,
            _uiManager.LeftDockOpen, _uiManager.RightDockOpen,
            (int)_uiManager.ActiveLeftPanel, (int)_uiManager.ViewerPanel, (int)_uiManager.Destination, _activeBottomTabIndex,
            _loadingScreen?.IsActive ?? false, _fullscreenMinimap, _sqlSpawnStreaming.ChatVisible,
            _uiManager.TryGetSceneViewportRect(out float oscSceneX, out float oscSceneY, out float oscSceneW, out float oscSceneH),
            oscSceneX, oscSceneY, oscSceneW, oscSceneH,
            _uiManager.GetRegionRect(UiRegion.LeftDock), _uiManager.GetRegionRect(UiRegion.RightDock),
            (float)_currentFps, (float)(dt * 1000.0));

        // Presentation cadence safeguard: pace frame starts to an even ~60 FPS interval
        // regardless of VSync state. An uncapped OpenGL swap stream races DWM composition on
        // Windows and can present just-cleared or half-drawn buffers between composition
        // cycles, which reads as whole-window flicker; an even cadence keeps swaps clear of
        // that race. When VSync is working, SwapBuffers already blocks to vblank and this
        // wait adds nothing. The previous dt-gated version flapped: after any throttled frame
        // dt exceeded the gate, the limiter disengaged and reset, producing alternating
        // throttled and unthrottled presents — itself an irregular, flicker-amplifying pattern.
        {
            const double minPresentIntervalSeconds = 1.0 / 60.0;
            long frequency = System.Diagnostics.Stopwatch.Frequency;
            long minIntervalTicks = (long)(minPresentIntervalSeconds * frequency);
            long nowTicks = _presentClock.ElapsedTicks;
            if (_nextPresentTargetTicks == 0)
                _nextPresentTargetTicks = nowTicks;
            while (_presentClock.ElapsedTicks < _nextPresentTargetTicks)
            {
                double remainingMs = (_nextPresentTargetTicks - _presentClock.ElapsedTicks) * 1000.0 / frequency;
                if (remainingMs > 2.5)
                    System.Threading.Thread.Sleep(1);
                else
                    System.Threading.Thread.SpinWait(32);
            }
            // Never catch up: after a slow frame the next target starts from now, so a burst
            // of immediate frames cannot follow a late one.
            _nextPresentTargetTicks = Math.Max(_nextPresentTargetTicks + minIntervalTicks,
                _presentClock.ElapsedTicks + minIntervalTicks);
        }
        _datasetExportDialogs.PromotePendingMlFinalizeAfterExport();
        _captureAutomation.PromotePendingMkHarvestViewerValidationCapturePlan();
        _captureAutomation.PromotePendingRoofCaptureBatch();
        _captureAutomation.PrepareNextCaptureRequest();

        // FPS tracking
        _frameCount++;
        _fpsTimer += dt;
        _frameTimeMs = dt * 1000.0;
        if (_fpsTimer >= 1.0)
        {
            _currentFps = _frameCount / _fpsTimer;
            _frameCount = 0;
            _fpsTimer = 0;
        }

        _gl.Clear(ClearBufferMask.ColorBufferBit | ClearBufferMask.DepthBufferBit);

        // If loading screen is active, render it instead of the normal scene.
        // Keep it up until the initial AOI tiles have all finished loading (no more
        // background loads or pending GPU uploads). This prevents the map from appearing
        // half-loaded while tiles are still streaming in.
        if (_loadingScreen != null && _loadingScreen.IsActive)
        {
            bool isWmoOnly = _worldScene != null && _terrainManager != null && _terrainManager.Adapter.IsWmoBased;
            bool hasTiles = _terrainManager != null && _terrainManager.LoadedTileCount > 0;
            bool stillStreaming = _terrainManager != null && _terrainManager.IsStreaming;
            // Dismiss when: WMO-only map, OR tiles are loaded AND no more streaming in progress
            if (isWmoOnly || (hasTiles && !stillStreaming))
            {
                _loadingScreen.Disable();
            }
            else
            {
                // Still loading — update AOI so tiles start streaming
                if (_terrainManager != null)
                    _terrainManager.UpdateAOI(_camera.Position, _camera.Forward);
                // Update progress bar based on loaded vs expected tiles
                if (_terrainManager != null && _terrainManager.LoadedTileCount > 0)
                    _loadingScreen.UpdateProgress(_terrainManager.LoadedTileCount, _terrainManager.LoadedTileCount + 10);
                var sz = _window.Size;
                _loadingScreen.Render(sz.X, sz.Y);
                return;
            }
        }

        // Render 3D scene first (always set up viewport and 3D scene cursor even on startup when _renderer is null)
        var size = _window.Size;
        bool hasSceneViewportRect = _uiManager.TryGetSceneViewportRect(out float sceneViewportX, out float sceneViewportY, out float sceneViewportWidth, out float sceneViewportHeight);
        int sceneFramebufferX = 0;
        int sceneFramebufferY = 0;
        uint sceneFramebufferWidth = 0;
        uint sceneFramebufferHeight = 0;
        bool hasSceneViewport = hasSceneViewportRect
            && _uiManager.TryGetSceneFramebufferViewport(out sceneFramebufferX, out sceneFramebufferY, out sceneFramebufferWidth, out sceneFramebufferHeight);
        if (hasSceneViewport)
            _gl.Viewport(sceneFramebufferX, sceneFramebufferY, sceneFramebufferWidth, sceneFramebufferHeight);
        else
            _gl.Viewport(0, 0, (uint)Math.Max(1, _window.FramebufferSize.X), (uint)Math.Max(1, _window.FramebufferSize.Y));

        float aspect = hasSceneViewport
            ? sceneViewportWidth / Math.Max(sceneViewportHeight, 1f)
            : (float)size.X / Math.Max(size.Y, 1);
        float farPlane = _terrainQuery.GetSceneFarPlane();
        Matrix4x4 view;
        Matrix4x4 proj;
        if (!_captureAutomation.TryGetMkHarvestViewerValidationSceneMatrices(aspect, out view, out proj))
        {
            view = _camera.GetViewMatrix();
            proj = Matrix4x4.CreatePerspectiveFieldOfView(_fovDegrees * MathF.PI / 180f, aspect, 0.1f, farPlane);
        }

        if (_renderer != null)
        {
            // Update terrain AOI before rendering
            if (_terrainManager != null)
                _terrainManager.UpdateAOI(_camera.Position, _camera.Forward);
            else if (_vlmTerrainManager != null)
                _vlmTerrainManager.UpdateAOI(_camera.Position);

            // Hover picking only runs while the pointer is over the viewport. Running it while
            // the pointer is over a sidebar made the Inspector content collapse to "nothing
            // selected", which moved the controls under the cursor and lost the hover every frame.
            bool pointerOverScene = _uiManager.CanSceneConsumeMouse(_lastMouseX, _lastMouseY);
            if (_worldScene != null && pointerOverScene)
                _sceneHoverPick.UpdateWorldSceneWireframeReveal(view, proj);

            if (_worldScene != null && pointerOverScene)
                _sceneHoverPick.UpdateWorldSceneHoveredAssetInfo(view, proj);

            // Update native-style ZoneText/SubzoneText from the resident chunk metadata under the
            // camera. Batched terrain owns one GPU mesh per tile, so the area lookup must use the
            // resident chunk-info index instead of the legacy per-chunk GPU mesh list.
            var areaChunkRenderer = _terrainManager?.Renderer ?? _vlmTerrainManager?.Renderer;
            _areaContext.UpdateCurrentAreaContext(areaChunkRenderer);
            _worldScene?.SetCurrentAreaLookup(_currentAreaLookup);
            _areaContext.UpdateAreaOverlay(areaChunkRenderer);

            // Render the scene
            if (_renderer is IModelRenderer modelRenderer)
            {
                // Standalone MDX: render with proper lighting matching terrain viewer
                RenderSkyGradient();
                var lightDir = Vector3.Normalize(new Vector3(-0.5f, 0.8f, 0.3f));
                var lightColor = new Vector3(1.0f, 0.95f, 0.9f);
                var ambientColor = new Vector3(0.35f, 0.35f, 0.4f);
                var fogColor = new Vector3(0.5f, 0.6f, 0.7f);
                float fogStart = farPlane * 0.5f;
                float fogEnd = farPlane;
                var scale = Matrix4x4.CreateScale(-1f, 1f, 1f); // MirrorX for standalone
                modelRenderer.UpdateAnimation(); // Advance skeletal animation before rendering
                _gl.Disable(EnableCap.Blend);
                modelRenderer.RenderWithTransform(scale, view, proj, RenderPass.Opaque, 1.0f,
                    fogColor, fogStart, fogEnd, _camera.Position, lightDir, lightColor, ambientColor);
                _gl.Enable(EnableCap.DepthTest);
                _gl.DepthFunc(DepthFunction.Lequal);
                modelRenderer.RenderWithTransform(scale, view, proj, RenderPass.Transparent, 1.0f,
                    fogColor, fogStart, fogEnd, _camera.Position, lightDir, lightColor, ambientColor);
            }
            else if (_renderer is WmoRenderer wmoR)
            {
                // Standalone WMO: render with proper lighting
                RenderSkyGradient();
                var lightDir = Vector3.Normalize(new Vector3(-0.5f, 0.8f, 0.3f));
                var lightColor = new Vector3(1.0f, 0.95f, 0.9f);
                var ambientColor = new Vector3(0.35f, 0.35f, 0.4f);
                var fogColor = new Vector3(0.5f, 0.6f, 0.7f);
                float fogStart = farPlane * 0.5f;
                float fogEnd = farPlane;
                wmoR.RenderWithTransform(Matrix4x4.Identity, view, proj,
                    fogColor, fogStart, fogEnd, _camera.Position, lightDir, lightColor, ambientColor);
                _wmoGroupsPanel.DrawStandaloneWmoGroupOverlay(wmoR, view, proj, sceneViewportX, sceneViewportY, sceneViewportWidth, sceneViewportHeight);
            }
            else
            {
                // WorldScene / VLM terrain — handles its own lighting
                _renderer.Render(view, proj);
                if (_worldScene != null && _groundEffects.EnableGroundEffects)
                {
                    var lightDir = Vector3.Normalize(new Vector3(-0.5f, 0.8f, 0.3f));
                    var lightColor = new Vector3(1.0f, 0.95f, 0.9f);
                    var ambientColor = new Vector3(0.35f, 0.35f, 0.4f);
                    var fogColor = new Vector3(0.5f, 0.6f, 0.7f);
                    float fogStart = _renderQuality._defaultFogStart;
                    float fogEnd = _renderQuality._defaultFogEnd;
                    _groundEffects.Render(view, proj, _camera.Position, lightDir, lightColor, ambientColor, fogColor, fogStart, fogEnd);
                }
                _terrainQuery.DrawEditorOverlays(view, proj);
                if (hasSceneViewportRect)
                {
                    _areaContext.DrawAreaOverlayLabels(
                        view,
                        proj,
                        sceneViewportX,
                        sceneViewportY,
                        sceneViewportWidth,
                        sceneViewportHeight);
                }
            }
        }
        else
        {
            // Empty / startup scene: render clean backdrop gradient so the viewport is lively
            RenderSkyGradient();
        }

        if (hasSceneViewportRect)
        {
            if (_cameraHudRig != null && _cameraHudRig.Enabled && !_hideUiChrome)
            {
                float hudAspect = (float)sceneViewportWidth / Math.Max(1, sceneViewportHeight);
                _cameraHudRig.Render(_camera, proj, _fovDegrees, hudAspect);
            }

            // World-space selection rings belong in the 3D pass: they are scene geometry and must
            // occlude and be occluded like scene geometry. The cursor itself does NOT draw here -
            // see the overlay pass after ImGui.
            _sceneHoverPick.RenderSceneClusterSelector3D(proj);
        }

        if (hasSceneViewport)
            _gl.Viewport(0, 0, (uint)Math.Max(1, _window.FramebufferSize.X), (uint)Math.Max(1, _window.FramebufferSize.Y));

        _recordingCoordinator.CaptureVideoFrameIfNeeded(includeUi: false, dt);
        _captureAutomation.CompleteCaptureIfReady(includeUi: false);

        // Render ImGui overlay when the native ImGui context is live. Startup capture and
        // teardown can briefly produce frames where the controller still exists but the
        // underlying context is not available.
        if (ViewerUiManager.HasImGuiContext())
        {
            bool hideHardwareCursor = _sceneCursorRenderer != null
                && _sceneCursorRenderer.Style != CursorStyle.ClassicOSArrow
                && _uiManager.CanSceneConsumeMouse(_lastMouseX, _lastMouseY);

            if (hideHardwareCursor)
            {
                ImGui.SetMouseCursor(ImGuiMouseCursor.None);
            }

            if (_input != null)
            {
                CursorMode targetMode = hideHardwareCursor ? CursorMode.Hidden : CursorMode.Normal;
                foreach (var mouse in _input.Mice)
                {
                    if (mouse.Cursor.CursorMode != targetMode)
                    {
                        mouse.Cursor.CursorMode = targetMode;
                    }
                }
            }

            // The ImGui frame is bound to THIS callback: NewFrame here, EndFrame in Render below,
            // always paired inside OnRender. It previously lived in OnUpdate, and Silk.NET's
            // independent update/render schedules (the 60/60 caps) invoke the two callbacks on
            // different cycles — widget code then ran outside a begun frame, corrupting the
            // ImGui stack. That corruption was the UI flicker, and it crashed in igEndMenu /
            // igBeginPopupModal (Windows Event Log, 2026-11-04 01:03 and 01:31).
            _imGui.Update((float)dt);
            try
            {
                DrawUI();
                // The in-app path picker is a global modal: drive it every frame so it works from
                // any surface, independent of which panel opened it.
                ImGuiPathPicker.Instance.Draw();
            }
            finally
            {
                // Close the frame even if a widget threw: one recovered frame beats process
                // termination, and the next frame starts from a clean stack.
                _imGui.Render();
            }
        }

        _recordingCoordinator.CaptureVideoFrameIfNeeded(includeUi: true, dt);
        _captureAutomation.CompleteCaptureIfReady(includeUi: true);

        // The scene cursor is drawn LAST, after ImGui and after both capture taps.
        //
        // It used to draw with the rest of the 3D pass, which put it underneath every ImGui window:
        // a menu dropdown, a popup, a docked panel or the hover card that opens next to the pointer
        // would all paint over it. Because the hardware cursor is hidden while the 3D cursor is
        // active, that left no pointer at all exactly where the user was trying to aim. GL depth
        // cannot fix this - ImGui is a separate pass - so the only correct place is after it.
        //
        // Drawing after the capture taps also keeps the cursor out of recorded frames, which is
        // where it belongs.
        if (hasSceneViewportRect)
        {
            if (hasSceneViewport)
                _gl.Viewport(sceneFramebufferX, sceneFramebufferY, sceneFramebufferWidth, sceneFramebufferHeight);

            _sceneHoverPick.RenderSceneCursor(view, proj, sceneViewportX, sceneViewportY, sceneViewportWidth, sceneViewportHeight);

            if (hasSceneViewport)
                _gl.Viewport(0, 0, (uint)Math.Max(1, _window.FramebufferSize.X), (uint)Math.Max(1, _window.FramebufferSize.Y));
        }

        if (ViewerUiManager.HasImGuiContext())
        {
            ImDrawDataPtr oscDrawData = ImGui.GetDrawData();
            _uiOscilloscope?.SampleDrawData(oscDrawData.TotalVtxCount, oscDrawData.TotalIdxCount, oscDrawData.CmdListsCount);
        }
    }

    /// <summary>
    /// Render a fullscreen sky gradient background for standalone model viewing.
    /// Top = light blue sky, bottom = darker horizon. Drawn before the model with depth test off.
    /// </summary>
    private unsafe void RenderSkyGradient()
    {
        if (!_skyReady)
        {
            // Fullscreen triangle (covers entire screen with one triangle)
            // xy = NDC position, z = vertical interpolant (0=bottom, 1=top)
            float[] verts = {
                -1f, -1f, 0f,  // bottom-left
                 3f, -1f, 0f,  // bottom-right (oversized)
                -1f,  3f, 1f,  // top-left (oversized)
            };

            string vertSrc = @"#version 330 core
layout(location=0) in vec3 aPos;
out float vHeight;
void main() {
    gl_Position = vec4(aPos.xy, 0.9999, 1.0);
    vHeight = (aPos.y + 1.0) * 0.5;
}";
            string fragSrc = @"#version 330 core
in float vHeight;
out vec4 FragColor;
uniform vec3 uTopColor;
uniform vec3 uBotColor;
void main() {
    vec3 col = mix(uBotColor, uTopColor, vHeight);
    FragColor = vec4(col, 1.0);
}";

            uint vs = _gl.CreateShader(ShaderType.VertexShader);
            _gl.ShaderSource(vs, vertSrc);
            _gl.CompileShader(vs);
            _gl.GetShader(vs, ShaderParameterName.CompileStatus, out int vsStatus);
            if (vsStatus == 0)
            {
                string log = _gl.GetShaderInfoLog(vs);
                _gl.DeleteShader(vs);
                Logging.ViewerLog.Error(Logging.ViewerLog.Category.General, $"[SkyGradient] Vertex shader compile failed: {log}");
                return;
            }

            uint fs = _gl.CreateShader(ShaderType.FragmentShader);
            _gl.ShaderSource(fs, fragSrc);
            _gl.CompileShader(fs);
            _gl.GetShader(fs, ShaderParameterName.CompileStatus, out int fsStatus);
            if (fsStatus == 0)
            {
                string log = _gl.GetShaderInfoLog(fs);
                _gl.DeleteShader(vs);
                _gl.DeleteShader(fs);
                Logging.ViewerLog.Error(Logging.ViewerLog.Category.General, $"[SkyGradient] Fragment shader compile failed: {log}");
                return;
            }

            _skyShader = _gl.CreateProgram();
            _gl.AttachShader(_skyShader, vs);
            _gl.AttachShader(_skyShader, fs);
            _gl.LinkProgram(_skyShader);
            _gl.GetProgram(_skyShader, ProgramPropertyARB.LinkStatus, out int linkStatus);
            _gl.DeleteShader(vs);
            _gl.DeleteShader(fs);
            if (linkStatus == 0)
            {
                string log = _gl.GetProgramInfoLog(_skyShader);
                _gl.DeleteProgram(_skyShader);
                _skyShader = 0;
                Logging.ViewerLog.Error(Logging.ViewerLog.Category.General, $"[SkyGradient] Shader link failed: {log}");
                return;
            }

            _skyVao = _gl.GenVertexArray();
            _skyVbo = _gl.GenBuffer();
            _gl.BindVertexArray(_skyVao);
            _gl.BindBuffer(BufferTargetARB.ArrayBuffer, _skyVbo);
            fixed (float* p = verts)
                _gl.BufferData(BufferTargetARB.ArrayBuffer, (nuint)(verts.Length * sizeof(float)), p, BufferUsageARB.StaticDraw);
            _gl.EnableVertexAttribArray(0);
            _gl.VertexAttribPointer(0, 3, VertexAttribPointerType.Float, false, 3 * sizeof(float), (void*)0);
            _gl.BindVertexArray(0);
            _skyReady = true;
        }

        // Draw sky gradient (depth write off, depth test off)
        _gl.Disable(EnableCap.DepthTest);
        _gl.DepthMask(false);
        _gl.UseProgram(_skyShader);

        // WoW-ish sky colors: light blue top, pale horizon bottom
        int topLoc = _gl.GetUniformLocation(_skyShader, "uTopColor");
        int botLoc = _gl.GetUniformLocation(_skyShader, "uBotColor");
        _gl.Uniform3(topLoc, 0.35f, 0.55f, 0.85f);  // sky blue
        _gl.Uniform3(botLoc, 0.65f, 0.72f, 0.80f);   // pale horizon

        _gl.BindVertexArray(_skyVao);
        _gl.DrawArrays(PrimitiveType.Triangles, 0, 3);
        _gl.BindVertexArray(0);

        // Restore depth state for model rendering
        _gl.Enable(EnableCap.DepthTest);
        _gl.DepthMask(true);
        _gl.Clear(ClearBufferMask.DepthBufferBit);
    }

    private void DrawUI()
    {
        if (!ViewerUiManager.HasImGuiContext())
            return;

        _uiManager.Draw();

        if (_recordingCoordinator.ActiveTourPresentation is FeatureTourPresentation presentation)
            PromoTourOverlayRenderer.Draw(presentation);

        _showreelOverlay.Draw();


        // Fullscreen minimap overlay (M key toggle)
        if (_fullscreenMinimap && (_worldScene != null || _vlmTerrainManager != null))
            _minimapAndStatus.DrawFullscreenMinimap();

        // Modal dialogs
        if (_showFolderInput)
            _clientDialogs.DrawFolderInputDialog();
        if (_showBuildSelectionDialog)
            _clientDialogs.DrawBuildSelectionDialog();
        if (_showListfileInput)
            _clientDialogs.DrawListfileInputDialog();
        if (_mlTraining._showMlTrainingDialog || _mlTraining.IsMlTrainingProcessActive())
            _mlTraining.UpdateMlTrainingMonitor();
        if (_showVlmExportDialog)
            _datasetExportDialogs.DrawVlmExportDialog();
        if (_mlTraining._showMlTrainingDialog)
            _mlTraining.DrawMlTrainingDialog();
        if (_showTerrainTextureTransferDialog)
            _datasetExportDialogs.DrawTerrainTextureTransferDialog();
        if (_showAlphaFolderImportScope)
            _terrainTileIo.DrawAlphaFolderImportScopeDialog();
        if (_showHeightmapFolderImportScope)
            _terrainTileIo.DrawHeightmapFolderImportScopeDialog();
        if (_showMccvFolderImportScope)
            _terrainTileIo.DrawMccvFolderImportScopeDialog();
        if (_showMapConverterDialog)
            _converterDialogs.DrawMapConverterDialog();
        if (_showWmoConverterDialog)
            _converterDialogs.DrawWmoConverterDialog();
        if (_showSynthesizedMinimapExportDialog)
            _synthesizedMinimapExport.DrawSynthesizedMinimapExportDialog();
        if (_showRosettaDatastoreDialog)
            _clientDialogs.DrawRosettaDatastoreDialog();

        _sceneHoverPick.DrawSceneHoverAssetOverlay();
        _sceneHoverPick.DrawClickSelectionOverlay();
        _sceneHoverPick.DrawSelectedEntityNameplate();

        _autoOpenWorldMapsPanel = false;
    }


    private void RefreshSelectedWorldObjectInfo()
    {
        if (_worldScene == null)
            return;

        ObjectInstance? selected = _worldScene.Selection.SelectedInstance;
        if (!selected.HasValue)
        {
            _selectedObjectIndex = -1;
            _selectedObjectType = "";
            _selectedObjectInfo = "";
            return;
        }

        _selectedAreaPoiId = -1;

        ObjectInstance inst = selected.Value;
        string type = _worldScene.Selection.SelectedObjectType switch
        {
            Terrain.ObjectType.Wmo => "WMO",
            Terrain.ObjectType.WmoDoodad => "WMO Doodad",
            _ => "MDX"
        };
        int idx = _worldScene.Selection.SelectedObjectIndex;
        float wowX = WoWConstants.MapOrigin - inst.PlacementPosition.Y;
        float wowY = WoWConstants.MapOrigin - inst.PlacementPosition.X;
        float wowZ = inst.PlacementPosition.Z;

        _selectedObjectType = type;
        _selectedObjectIndex = idx;

        // WMO doodads come from MODD, which has no uniqueId — uniqueId identifies an MDDF/MODF
        // placement in an ADT. Showing the MODD table index under a "UniqueId" label asserts a
        // relationship that does not exist. Label it for what it is.
        string identityLine = _worldScene.Selection.SelectedObjectType == Terrain.ObjectType.WmoDoodad
            ? $"Doodad def: {inst.PlacementEntryIndex} (MODD index, WMO-local; MODD has no uniqueId)\n"
            : (inst.SpawnId.HasValue
                ? (inst.DisplayId.HasValue
                    ? $"Spawn GUID: {inst.SpawnId.Value}  DisplayID: {inst.DisplayId.Value}\n"
                    : $"Spawn GUID: {inst.SpawnId.Value}\n")
                : (inst.UniqueId > 0 ? $"UniqueId: {inst.UniqueId}\n" : ""));

        string entityHeader = "";
        if (!string.IsNullOrEmpty(inst.DisplayName))
        {
            string sub = !string.IsNullOrEmpty(inst.Subname) ? $" <{inst.Subname}>" : "";
            string entry = inst.SpawnEntryId.HasValue ? $" [Entry {inst.SpawnEntryId.Value}]" : "";
            entityHeader = $"Entity: {inst.DisplayName}{sub}{entry}\n";
        }

        string skinLine = inst.CustomTextures is { Length: > 0 }
            ? $"Skin: {string.Join(", ", inst.CustomTextures)}\n"
            : "";

        _selectedObjectInfo = entityHeader +
            $"{type} [{idx}] {inst.ModelName}\n" +
            $"Path: {inst.ModelPath}\n" +
            skinLine +
            identityLine +
            $"Local: ({inst.PlacementPosition.X:F1}, {inst.PlacementPosition.Y:F1}, {inst.PlacementPosition.Z:F1})\n" +
            $"WoW:   ({wowX:F1}, {wowY:F1}, {wowZ:F1})\n" +
            $"Rotation: ({inst.PlacementRotation.X:F1}, {inst.PlacementRotation.Y:F1}, {inst.PlacementRotation.Z:F1})\n" +
            $"Scale: {inst.PlacementScale:F3}\n" +
            $"BB: ({inst.BoundsMin.X:F1},{inst.BoundsMin.Y:F1},{inst.BoundsMin.Z:F1}) - ({inst.BoundsMax.X:F1},{inst.BoundsMax.Y:F1},{inst.BoundsMax.Z:F1})"
            // A placeholder box around the placement point is not the object's extent. Say which
            // one this is rather than letting the operator read a guess as a measurement.
            + (inst.BoundsResolved ? "" : "  [placeholder — model not loaded]");
    }

    private void ResetCamera()
    {
        // Reset to default free-fly position facing origin
        _camera.Position = new System.Numerics.Vector3(50f, 0f, 20f);
        _camera.Yaw = 180f;
        _camera.Pitch = -10f;
    }

    private void OnWindowResize(Vector2D<int> size)
    {
        if (size.X <= 0 || size.Y <= 0)
            return;

        _uiManager.SyncImGuiWindowMetrics(size, _window.FramebufferSize);
    }

    private void OnResize(Vector2D<int> size)
    {
        if (size.X <= 0 || size.Y <= 0)
            return;

        _gl.Viewport(0, 0, (uint)size.X, (uint)size.Y);
        _uiManager.SyncImGuiWindowMetrics(_window.Size, size);
    }

    private bool _disposed;

    private void ApplyLayoutObjectPreviewModeToScene()
    {
        if (_worldScene == null)
            return;

        if (_layoutObjectPreviewMode)
        {
            if (!_layoutObjectPreviewStateCaptured)
            {
                _layoutObjectPreviewSavedObjectsVisible = _worldScene.ObjectsVisible;
                _layoutObjectPreviewSavedWmosVisible = _worldScene.WmosVisible;
                _layoutObjectPreviewSavedDoodadsVisible = _worldScene.DoodadsVisible;
                _layoutObjectPreviewSavedVisibilityProfile = _worldScene.ObjectVisibilityProfile;
                _layoutObjectPreviewStateCaptured = true;
            }

            _worldScene.ObjectsVisible = true;
            _worldScene.WmosVisible = true;
            _worldScene.DoodadsVisible = false;
            _worldScene.ObjectVisibilityProfile = WorldObjectVisibilityProfile.Performance;
            return;
        }

        if (_layoutObjectPreviewStateCaptured)
        {
            _worldScene.ObjectsVisible = _layoutObjectPreviewSavedObjectsVisible;
            _worldScene.WmosVisible = _layoutObjectPreviewSavedWmosVisible;
            _worldScene.DoodadsVisible = _layoutObjectPreviewSavedDoodadsVisible;
            _worldScene.ObjectVisibilityProfile = _layoutObjectPreviewSavedVisibilityProfile;
            _layoutObjectPreviewStateCaptured = false;
        }
    }

    private void OnClose()
    {
        Dispose();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _recordingCoordinator.StopRecording("Stopped video recording during shutdown.");
        _captureAutomation.StopVideoRecording("Stopped video recording during shutdown.");
        _captureAutomation.StopTaxiRideCamera();
        _mlTraining.ShutdownMlTrainingMonitor();

        ISceneRenderer? renderer = _renderer;
        WorldScene? worldScene = _worldScene;
        TerrainManager? terrainManager = _terrainManager;
        VlmTerrainManager? vlmTerrainManager = _vlmTerrainManager;

        _settings.SaveViewerSettings();
        _uiManager.SaveLayout();

        _loadingScreen?.Dispose();
        _sceneCursorRenderer?.Dispose();
        _sceneCursorRenderer = null;
        _sceneClusterSelector3D?.Dispose();
        _sceneClusterSelector3D = null;
        _cameraHudRig?.Dispose();
        _cameraHudRig = null;
        _wdlPreviewCacheService?.Dispose();
        _wdlPreviewRenderer?.Dispose();
        _editorOverlayBb?.Dispose();
        _terrainAnalysisLocalTexture?.Dispose();
        _terrainAnalysisGlobalTexture?.Dispose();
        _terrainAnalysisAlphaTexture?.Dispose();
        _sqlPopulationService?.Dispose();
        if (!ReferenceEquals(renderer, worldScene)
            && !ReferenceEquals(renderer, terrainManager)
            && !ReferenceEquals(renderer, vlmTerrainManager))
        {
            renderer?.Dispose();
        }

        worldScene?.Dispose();
        if (worldScene == null)
            terrainManager?.Dispose();

        if (!ReferenceEquals(vlmTerrainManager, renderer))
            vlmTerrainManager?.Dispose();
        else if (worldScene == null)
            vlmTerrainManager?.Dispose();

        _minimapRenderer?.Dispose();
        _dataSource?.Dispose();
        if (_skyReady)
        {
            _gl.DeleteVertexArray(_skyVao);
            _gl.DeleteBuffer(_skyVbo);
            _gl.DeleteProgram(_skyShader);
        }
        _imGui?.Dispose();
        _input?.Dispose();
        _gl?.Dispose();
    }


    internal sealed class SavedObjectPathFilterMap
    {
        public string MapName { get; set; } = "";
        public bool Enabled { get; set; } = true;
        public List<SavedObjectPathFilterEntry> Filters { get; set; } = new();
    }

    internal sealed class SavedObjectPathFilterEntry
    {
        public string PathPrefix { get; set; } = "";
        public bool AppliesToWmo { get; set; }
        public bool AppliesToMdx { get; set; }
    }

    internal sealed class KnownGoodClientPath
    {
        public string Name { get; set; } = "";
        public string Path { get; set; } = "";
        public string? BuildVersion { get; set; }
    }
}
