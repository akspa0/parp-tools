using System.Numerics;
using System.Text;
using System.Text.Json;
using System.Globalization;
using ImGuiNET;
using WoWViewer.Logging;
using WoWViewer.Terrain;
using WoWViewer.UI;
using WoWViewer.Workbench;
using MslkEntry = WowViewer.Core.PM4.Models.Pm4MslkEntry;
using WowViewer.Core.IO.Files;
using WowViewer.Core.IO.PM4Terrain;
using WowViewer.Core.PM4.Mastering;
using static WoWViewer.ViewerApp;

namespace WoWViewer;

// Inspection exports and preservation of existing saved overlay state. Matching is offline.
internal sealed partial class Pm4WorkbenchService
{

    /// <summary>
    /// Single export command set, hosted by Viewer > PM4 > Selection.
    /// </summary>
    internal void DrawPm4ExportCommandSet()
    {
        if (_worldScene == null)
        {
            ImGui.TextDisabled("Load a world with PM4 data to export.");
            return;
        }

        if (ImGui.Button("Export Objects JSON..."))
            RunPm4Export(ExportPm4ObjectsJson);
        if (ImGui.Button("Export OBJ Set..."))
            RunPm4Export(ExportPm4ObjectsObjSet);
        if (SharedUiWidgets.ActionButton("Export PM4 Tile to GLB...##Pm4TileGlbExport"))
            ExportActiveTilePm4Glb();
        if (SharedUiWidgets.ActionButton("Export All Loaded PM4 to GLB...##Pm4AllGlbExport"))
            ExportAllLoadedPm4Glb();
        if (ImGui.Button("Export LLM Evidence Bundle..."))
            RunPm4Export(ExportPm4LlmEvidenceBundle);
        if (ImGui.Button("Export Visible Overlay Report"))
            RunPm4Export(ExportPm4OverlayReport);
        if (ImGui.Button("Save Merged Placements to Zarr v60"))
            SaveMergedPlacementsToZarr();
        if (SharedUiWidgets.ActionButton("Patch & Export Monolithic ADTs..."))
            SavePatchedAdts();
        if (SharedUiWidgets.ActionButton("Save Taught Project..."))
            SaveTaughtProject();
        if (SharedUiWidgets.ActionButton("Export Taught Manifest..."))
            ExportTaughtManifest();
    }

    internal void SaveTaughtProject()
    {
        try
        {
            string map = !string.IsNullOrEmpty(_host.LoadedFileName)
                ? Path.GetFileNameWithoutExtension(_host.LoadedFileName)
                : "development";
            string path = _host.Pm4DoodadDuplication.SaveTaughtProject(map);
            _statusMessage = $"✓ Saved {_host.Pm4DoodadDuplication.TaughtPairings.Count} taught pairings to {path}";
        }
        catch (Exception ex)
        {
            _statusMessage = $"Save taught project failed: {ex.Message}";
        }
    }

    internal void ExportTaughtManifest()
    {
        try
        {
            string map = !string.IsNullOrEmpty(_host.LoadedFileName)
                ? Path.GetFileNameWithoutExtension(_host.LoadedFileName)
                : "development";
            string path = _host.Pm4DoodadDuplication.ExportTaughtPairingsManifest(map);
            _statusMessage = $"✓ Exported taught manifest to {path}";
        }
        catch (Exception ex)
        {
            _statusMessage = $"Export taught manifest failed: {ex.Message}";
        }
    }

    internal void SavePatchedAdts()
    {
        try
        {
            var res = _host.Pm4DoodadDuplication.SavePatchedAdts();
            _statusMessage = $"✓ Saved {res.tilesWritten} patched ADTs to {res.outDir} ({res.placementsAdded} placements).";
        }
        catch (Exception ex)
        {
            _statusMessage = $"Save patched ADTs failed: {ex.Message}";
        }
    }

    internal void SaveMergedPlacementsToZarr()
    {
        try
        {
            string outDir = Path.Combine(ExportDir, "zarr_v60");
            Directory.CreateDirectory(outDir);
            string map = !string.IsNullOrEmpty(_host.LoadedFileName)
                ? Path.GetFileNameWithoutExtension(_host.LoadedFileName)
                : "development";
            string path = _host.Pm4DoodadDuplication.SaveMergedPlacementsToZarr(outDir, map);
            _statusMessage = $"Saved merged placements to Zarr v60: {path}";
        }
        catch (Exception ex)
        {
            _statusMessage = $"Save merged placements failed: {ex.Message}";
        }
    }

    // Include picker/output-root setup failures in the same reporting contract as writer failures.
    internal void RunPm4Export(Action export)
    {
        try
        {
            Directory.CreateDirectory(ExportDir);
            export();
        }
        catch (Exception ex)
        {
            _statusMessage = $"PM4 export failed: {ex.Message}";
            ViewerLog.Error(ViewerLog.Category.Terrain, $"[PM4 Export] Export setup failed: {ex}");
        }
    }

    internal void ExportPm4ObjectsJson()
    {
        if (_worldScene == null)
            return;

        if (_pm4JsonExportRunning)
        {
            _statusMessage = "A PM4 JSON export is already running.";
            return;
        }

        string defaultName = $"pm4_objects_{DateTime.Now:yyyyMMdd_HHmmss}.json";
        ImGuiPathPicker.Instance.Open(
            "Save PM4 Objects JSON",
            ImGuiPathPickerMode.SaveFile,
            ExportDir,
            ".json",
            picked =>
            {
                if (string.IsNullOrWhiteSpace(picked))
                    return;

                // Spec 231 D6: the interchange JSON includes full geometry, which walks
                // every loaded PM4 file — run it off the render thread with a re-entrancy
                // guard so the viewer stays responsive during the dump.
                WorldScene scene = _worldScene;
                _pm4JsonExportRunning = true;
                _statusMessage = "Exporting PM4 objects JSON… (running in background; the viewer stays responsive)";
                _ = Task.Run(() =>
                {
                    try
                    {
                        string json = scene.Pm4Overlay.BuildPm4OverlayInterchangeJson(includeGeometry: true);
                        File.WriteAllText(picked, json, Encoding.UTF8);
                        _statusMessage = $"Exported PM4 objects JSON: {picked}";
                    }
                    catch (Exception ex)
                    {
                        _statusMessage = $"PM4 JSON export failed: {ex.Message}";
                        ViewerLog.Error(ViewerLog.Category.Terrain, $"[PM4 Export] JSON export failed: {ex}");
                    }
                    finally
                    {
                        _pm4JsonExportRunning = false;
                    }
                });
            },
            defaultName);
    }

    /// <summary>True while a background PM4 OBJ export is in flight; guards re-entrancy.</summary>
    private bool _pm4ObjExportRunning;

    /// <summary>
    /// True while a background PM4 objects JSON dump is in flight.
    /// </summary>
    private bool _pm4JsonExportRunning;

    /// <summary>
    /// True while a background PM4 mastering export is in flight.
    /// </summary>
    private bool _pm4MasteringRunning;

    /// <summary>
    /// Spec 329 T012: Masters Titi-faithful <c>.pm4</c> tiles (and per-<c>MSUR</c> provenance JSON)
    /// from the currently loaded map's loose root <c>.adt</c> directory using
    /// <see cref="Pm4MapMasteringService"/> and the active <see cref="IDataSource"/>.
    /// </summary>
    public void ExportMasteredPm4Tiles()
    {
        if (_worldScene == null)
        {
            _statusMessage = "Load a world map before mastering PM4 tiles.";
            return;
        }

        if (_pm4MasteringRunning)
        {
            _statusMessage = "PM4 mastering export is already running.";
            return;
        }

        string mapName = ResolveLoadedMapName();
        string? mapDir = TryResolveLoadedMapDirectory(mapName);
        if (string.IsNullOrWhiteSpace(mapDir) || !Directory.Exists(mapDir))
        {
            _statusMessage = $"PM4 mastering requires a loose map directory with root .adt files (none resolved for '{mapName}').";
            ViewerLog.Error(ViewerLog.Category.Terrain, $"[PM4 Master] {_statusMessage}");
            return;
        }

        bool hasAdt = Directory.EnumerateFiles(mapDir, "*.adt", SearchOption.TopDirectoryOnly).Any();
        if (!hasAdt)
        {
            _statusMessage = $"No loose .adt files found in '{mapDir}' for PM4 mastering.";
            ViewerLog.Error(ViewerLog.Category.Terrain, $"[PM4 Master] {_statusMessage}");
            return;
        }

        Directory.CreateDirectory(ExportDir);
        string initialOutput = Path.Combine(ExportDir, "pm4_mastered", mapName);
        Directory.CreateDirectory(initialOutput);

        ImGuiPathPicker.Instance.Open(
            "Choose output folder for mastered PM4 tile(s)",
            pickFolder: true,
            initialPath: initialOutput,
            filterExtension: null,
            picked =>
            {
                if (string.IsNullOrWhiteSpace(picked))
                    return;

                DataSourceArchiveCatalog? catalog = _host.DataSource is { } ds
                    ? new DataSourceArchiveCatalog(ds)
                    : null;

                Pm4MasteringOptions options = Pm4MasteringOptions.Default;
                _pm4MasteringRunning = true;
                _statusMessage = $"Mastering PM4 tiles for '{mapName}'… (running in background; the viewer stays responsive)";
                ViewerLog.Info(ViewerLog.Category.Terrain,
                    $"[PM4 Master] Starting mastering for '{mapName}' from '{mapDir}' -> '{picked}'");

                _ = Task.Run(() =>
                {
                    try
                    {
                        Pm4MapMasteringReport report = Pm4MapMasteringService.MasterMapDirectory(
                            mapDirectory: mapDir,
                            mapName: mapName,
                            outputDirectory: picked,
                            options: options,
                            archiveCatalog: catalog,
                            tileFilter: null,
                            writeProvenanceJson: true);

                        string warningSuffix = report.Warnings.Count > 0
                            ? $" ({report.Warnings.Count} warning(s); see log)"
                            : string.Empty;
                        _statusMessage =
                            $"Mastered {report.TilesMastered} PM4 tile(s) for '{report.MapName}' to {report.OutputDirectory} (skipped {report.TilesSkipped}){warningSuffix}.";
                        ViewerLog.Info(ViewerLog.Category.Terrain,
                            $"[PM4 Master] Finished '{report.MapName}': mastered={report.TilesMastered}, skipped={report.TilesSkipped}, pd4={report.Pd4Written}, warnings={report.Warnings.Count} -> {report.OutputDirectory}");
                        for (int i = 0; i < report.Warnings.Count; i++)
                            ViewerLog.Important(ViewerLog.Category.Terrain, $"[PM4 Master] {report.Warnings[i]}");
                    }
                    catch (Exception ex)
                    {
                        _statusMessage = $"PM4 mastering failed: {ex.Message}";
                        ViewerLog.Error(ViewerLog.Category.Terrain, $"[PM4 Master] Mastering failed: {ex}");
                    }
                    finally
                    {
                        _pm4MasteringRunning = false;
                    }
                });
            });
    }

    private string ResolveLoadedMapName()
    {
        string? sessionMap = _host.GetCurrentSessionMapName();
        if (!string.IsNullOrWhiteSpace(sessionMap))
            return sessionMap;

        string?[] candidates =
        [
            _host.LoadedFileName,
            _host.LastWorldSceneWdtPath,
            _host.LoadedFilePath,
        ];

        for (int i = 0; i < candidates.Length; i++)
        {
            string? candidate = candidates[i];
            if (!string.IsNullOrWhiteSpace(candidate))
            {
                string stem = Path.GetFileNameWithoutExtension(candidate);
                if (!string.IsNullOrWhiteSpace(stem))
                    return stem;
            }
        }

        return "development";
    }

    private string? TryResolveLoadedMapDirectory(string mapName)
    {
        string? localWdt = _host.TryGetLoadedLocalWdtPath();
        if (!string.IsNullOrWhiteSpace(localWdt))
        {
            string? dir = Path.GetDirectoryName(localWdt);
            if (!string.IsNullOrWhiteSpace(dir) && Directory.Exists(dir))
                return dir;
        }

        string?[] wdtCandidates =
        [
            _host.LastWorldSceneWdtPath,
            _host.LoadedFilePath,
            !string.IsNullOrWhiteSpace(mapName) ? $@"World\Maps\{mapName}\{mapName}.wdt" : null,
        ];

        for (int i = 0; i < wdtCandidates.Length; i++)
        {
            string? candidate = wdtCandidates[i];
            if (string.IsNullOrWhiteSpace(candidate))
                continue;

            if (File.Exists(candidate))
            {
                string? dir = Path.GetDirectoryName(candidate);
                if (!string.IsNullOrWhiteSpace(dir) && Directory.Exists(dir))
                    return dir;
            }

            if (Directory.Exists(candidate))
                return candidate;

            if (_host.DataSource != null
                && _host.DataSource.TryResolveWritablePath(candidate, out string? resolvedPath)
                && !string.IsNullOrWhiteSpace(resolvedPath))
            {
                string? dir = Path.GetDirectoryName(resolvedPath);
                if (!string.IsNullOrWhiteSpace(dir) && Directory.Exists(dir))
                    return dir;
            }
        }

        return null;
    }

    /// <summary>
    /// Non-owning <see cref="IArchiveCatalog"/> adapter over the viewer's active <see cref="IDataSource"/>.
    /// </summary>
    private sealed class DataSourceArchiveCatalog : IArchiveCatalog
    {
        private readonly WoWViewer.DataSources.IDataSource _dataSource;

        public DataSourceArchiveCatalog(WoWViewer.DataSources.IDataSource dataSource)
        {
            _dataSource = dataSource ?? throw new ArgumentNullException(nameof(dataSource));
        }

        public bool FileExists(string virtualPath) => _dataSource.FileExists(virtualPath);

        public byte[]? ReadFile(string virtualPath) => _dataSource.ReadFile(virtualPath);

        public IEnumerable<byte[]?> ReadFileCopiesLowestFirst(string virtualPath)
            => _dataSource.ReadFileCopies(virtualPath);

        public IReadOnlyList<string> GetAllKnownFiles() => _dataSource.GetFileList();

        public IReadOnlyList<string> ExtractInternalListfiles() => [];

        public void LoadArchives(IEnumerable<string> searchPaths) { }

        public void LoadListfile(string path) { }

        public void LoadListfileEntries(IEnumerable<string> entries) { }

        public void Dispose()
        {
            // Non-owning wrapper: ViewerApp owns the IDataSource lifecycle.
        }
    }

    internal void ExportPm4ObjectsObjSet()
    {
        if (_worldScene == null)
            return;

        if (_pm4ObjExportRunning)
        {
            _statusMessage = "PM4 OBJ export is already running.";
            return;
        }

        Directory.CreateDirectory(ExportDir);
        ImGuiPathPicker.Instance.Open(
            "Choose a folder for PM4 OBJ export",
            pickFolder: true,
            initialPath: ExportDir,
            filterExtension: null,
            picked =>
            {
                if (string.IsNullOrWhiteSpace(picked))
                    return;

                // The export re-reads and re-decodes every PM4 file on the map and writes one
                // OBJ per object. Run it off the render thread — synchronously it stalled the
                // frame loop for the whole export and the window appeared frozen. The MPQ data
                // source is safe for concurrent reads: terrain streaming already reads it from
                // background workers (MaxConcurrentMpqReads semaphore in TerrainManager).
                WorldScene scene = _worldScene;
                _pm4ObjExportRunning = true;
                _statusMessage = "Exporting PM4 OBJ set… (running in background; the viewer stays responsive)";
                _ = Task.Run(() =>
                {
                    try
                    {
                        Pm4OfflineObjExportSummary summary = scene.Pm4Overlay.ExportPm4ObjectsAsObjDirectory(picked);
                        _statusMessage =
                            $"Exported PM4 OBJ set: {summary.ExportedObjectCount} objects across {summary.ExportedTileCount} tiles to {summary.OutputDirectory} (manifest: {summary.ManifestPath}).";
                        ViewerLog.Info(ViewerLog.Category.Terrain,
                            $"[PM4 Export] OBJ set finished: {summary.ExportedObjectCount} objects, {summary.ExportedTileCount} tiles -> {summary.OutputDirectory}");
                    }
                    catch (Exception ex)
                    {
                        _statusMessage = $"PM4 OBJ export failed: {ex.Message}";
                        ViewerLog.Error(ViewerLog.Category.Terrain, $"[PM4 Export] OBJ export failed: {ex}");
                    }
                    finally
                    {
                        _pm4ObjExportRunning = false;
                    }
                });
            });
    }

    internal void InvalidatePm4DerivedReports()
    {
        _hoveredPm4ObjectMatch = null;
        _hoveredPm4ObjectMatchKey = null;
        _hoveredPm4ObjectMatchCacheMaxMatches = -1;
        _pm4OutlineCache = null;
    }

    private void FocusCameraOnBounds(Vector3 boundsMin, Vector3 boundsMax)
    {
        Vector3 center = (boundsMin + boundsMax) * 0.5f;
        Vector3 extent = Vector3.Max(boundsMax - boundsMin, new Vector3(1f, 1f, 1f));
        float distance = MathF.Max(extent.Length() * 1.35f, 80f);

        _camera.Position = center + new Vector3(distance, 0f, MathF.Max(extent.Z * 0.6f, 30f));
        _camera.Yaw = 180f;
        _camera.Pitch = -18f;
    }

    internal void ApplySavedPm4AlignmentToScene()
    {
        if (_worldScene == null)
            return;

        _worldScene.Pm4Overlay.Pm4OverlayTranslation = _pm4SavedOverlayTranslation;
        _worldScene.Pm4Overlay.Pm4OverlayRotationDegrees = _pm4SavedOverlayRotationDegrees;
        _worldScene.Pm4Overlay.Pm4OverlayScale = _pm4SavedOverlayScale;
        InvalidatePm4DerivedReports();
    }

    internal void ExportActiveTilePm4Glb()
    {
        if (_worldScene == null) return;
        var overlay = _worldScene.Pm4Overlay;
        int tileX = 0, tileY = 0;
        bool hasTile = false;

        if (overlay.SelectedPm4ObjectKey.HasValue)
        {
            tileX = overlay.SelectedPm4ObjectKey.Value.tileX;
            tileY = overlay.SelectedPm4ObjectKey.Value.tileY;
            hasTile = true;
        }
        else if (overlay._pm4TileObjects.Count > 0)
        {
            var first = overlay._pm4TileObjects.Keys.First();
            tileX = first.tileX;
            tileY = first.tileY;
            hasTile = true;
        }

        if (!hasTile || !overlay._pm4TileObjects.TryGetValue((tileX, tileY), out var list) || list.Count == 0)
        {
            _statusMessage = "No active PM4 tile with objects loaded to export.";
            return;
        }

        string mapName = !string.IsNullOrEmpty(_host.LoadedFileName)
            ? Path.GetFileNameWithoutExtension(_host.LoadedFileName)
            : "development";
        string outDir = Path.Combine(AppContext.BaseDirectory, "output", "exports", "pm4_glb", mapName);
        Directory.CreateDirectory(outDir);
        string glbPath = Path.Combine(outDir, $"{mapName}_tile_{tileX:D2}_{tileY:D2}_pm4.glb");

        try
        {
            WoWViewer.Export.Pm4GlbExporter.ExportTilePm4Glb(
                _host.TerrainManager,
                _host.DataSource,
                null,
                tileX,
                tileY,
                list,
                glbPath,
                includeTerrain: true,
                _host.Pm4DoodadDuplication.TaughtPairings);

            _statusMessage = $"✓ Exported PM4 GLB ({list.Count} objects) to {glbPath}";
        }
        catch (Exception ex)
        {
            _statusMessage = $"Export PM4 GLB failed: {ex.Message}";
        }
    }

    internal void ExportAllLoadedPm4Glb()
    {
        if (_worldScene == null) return;
        var overlay = _worldScene.Pm4Overlay;
        if (overlay._pm4TileObjects.Count == 0)
        {
            _statusMessage = "No PM4 tiles loaded to export.";
            return;
        }

        string mapName = !string.IsNullOrEmpty(_host.LoadedFileName)
            ? Path.GetFileNameWithoutExtension(_host.LoadedFileName)
            : "development";
        string outDir = Path.Combine(AppContext.BaseDirectory, "output", "exports", "pm4_glb", mapName);
        Directory.CreateDirectory(outDir);
        string glbPath = Path.Combine(outDir, $"{mapName}_all_loaded_pm4.glb");

        try
        {
            WoWViewer.Export.Pm4GlbExporter.ExportAllLoadedPm4Glb(
                _host.TerrainManager,
                _host.DataSource,
                null,
                overlay._pm4TileObjects,
                glbPath,
                includeTerrain: true,
                _host.Pm4DoodadDuplication.TaughtPairings);

            int totalObjects = overlay._pm4TileObjects.Values.Sum(l => l.Count);
            _statusMessage = $"✓ Exported combined PM4 GLB ({totalObjects} objects across {overlay._pm4TileObjects.Count} tiles) to {glbPath}";
        }
        catch (Exception ex)
        {
            _statusMessage = $"Export all PM4 GLB failed: {ex.Message}";
        }
    }

    internal void ExportSelectedPm4ObjectGlb()
    {
        if (_worldScene == null) return;
        var overlay = _worldScene.Pm4Overlay;
        string mapName = !string.IsNullOrEmpty(_host.LoadedFileName)
            ? Path.GetFileNameWithoutExtension(_host.LoadedFileName)
            : "development";
        string outDir = Path.Combine(AppContext.BaseDirectory, "output", "exports", "pm4_glb", mapName);
        Directory.CreateDirectory(outDir);

        if (overlay.SelectedCompoundObject != null)
        {
            var compound = overlay.SelectedCompoundObject;
            string glbPath = Path.Combine(outDir, $"{mapName}_tile_{compound.TileX:D2}_{compound.TileY:D2}_compound_{compound.CompoundId}.glb");
            try
            {
                WoWViewer.Export.Pm4GlbExporter.ExportCompoundObjectGlb(compound, glbPath);
                _statusMessage = $"✓ Exported compound PM4 object #{compound.CompoundId} ({compound.ConstituentHulls.Count} hulls) to {glbPath}";
            }
            catch (Exception ex)
            {
                _statusMessage = $"Export compound PM4 GLB failed: {ex.Message}";
            }
            return;
        }

        if (!overlay.SelectedPm4ObjectKey.HasValue) return;
        var key = overlay.SelectedPm4ObjectKey.Value;
        if (!overlay._pm4TileObjects.TryGetValue((key.tileX, key.tileY), out var list))
            return;

        var obj = list.FirstOrDefault(o => o.Ck24 == key.ck24 && o.ObjectPartId == key.objectPart)
               ?? list.FirstOrDefault(o => o.Ck24 == key.ck24);
        if (obj == null) return;

        string singleGlbPath = Path.Combine(outDir, $"{mapName}_tile_{key.tileX:D2}_{key.tileY:D2}_obj_{key.objectPart}.glb");
        try
        {
            WoWViewer.Export.Pm4GlbExporter.ExportSingleObjectGlb(obj, key.tileX, key.tileY, singleGlbPath);
            _statusMessage = $"✓ Exported selected PM4 object to {singleGlbPath}";
        }
        catch (Exception ex)
        {
            _statusMessage = $"Export single PM4 GLB failed: {ex.Message}";
        }
    }

}
