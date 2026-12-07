# WoWViewer Desktop App

`src/viewer/WoWViewer/` is the active desktop viewer and editor shell. It hosts the
OpenGL viewport, ImGui workbench, client source selection, world navigation, scene inspection,
performance panels, camera tools, audio diagnostics, and PM4/editor workflows.

The current app is editor and inspection tooling. Future player-model camera or game-mode work
belongs beside this shell as explicit SpecKit work; it should not rewrite working editor camera,
terrain loading, or renderer behavior as a side effect of new tooling.

## Run

From the repository root:

```powershell
dotnet run --project I:/parp/parp-tools/wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj -c Debug
```

Launch into a configured client root and world:

```powershell
dotnet run --project I:/parp/parp-tools/wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj -c Debug -- `
  --game-path "H:\CLIENTS\WoW-0.5.3.3368-Client" `
  --world "World\Maps\Kalimdor\Kalimdor.wdt"
```

`H:\CLIENTS` is an approved local library path for this workspace, but it is still runtime
configuration. Do not bake it into source code, tests, or portable documentation examples that
are meant to run elsewhere.

## Main Surfaces (`ViewerUiManager` v0.7.2)

| Surface | Role |
|---|---|
| Top Menu (`File`, `View`, `Help`) | Shared path-picker file/client loaders, `Workspaces` switcher, `Text Size` & layout/scale recovery, `Keyboard Shortcuts` (`F1`), searchable `UI Reference`, and `About`. |
| Left Action Rail & `LeftDock` (`[`) | `Workspace` (camera, fog, lighting, sky), `File Browser` (`WC3 Beta` + client archives), `Maps` (auto-opens on client activation), `Assets`, `Texture Masks`, `Taxi`, `Capture`, `Diagnostics`, `Audio`, and `Options`. |
| Right Action Rail & `RightDock` (`]`) | Docked below the upper-right `Minimap` (`M` fullscreen): `Inspector` (`I`), `World`, `Gossip`, `PM4` (`P`), `Reconstruction`, `Exports`, `Spawns`, plus the `Editor` and `Archaeology` workbenches. |
| Viewport & Contextual Header | Full-width OpenGL 3.3 scene, 3D client cursor, top-middle contextual selected-object bar with shared category colors, hover tooltips, and collapsed-by-default lower-left `Chat` dock. |
| Bottom Toolbar & Status Bar | Non-scrolling scene toggles (`Water`, `Ocean`, `Magma`, `Slime`, `Doodads`, `WMOs`, `Terrain`, `PM4`, `Tile`/`Chunk`/`Cell`, `Mute`, `Layers`, M2/WMO opacity) and status strip with FPS-hover diagnostics disclosure. |

See [the user guide](../../../docs/WoWViewer/USERGUIDE.md) and [generated UI reference](../../../docs/WoWViewer/UI-REFERENCE.md) for controls and end-user workflows.

## Development Boundaries

- Keep shared logic in `src/core/`; viewer code should compose library APIs instead of duplicating readers or algorithms.
- Keep new tools opt-in. Do not alter protected base renderer, terrain, camera, or format behavior to make a generated artifact look correct.
- Treat frame history and capture artifacts as evidence, not assumptions. A build is not visual or FPS proof.
- Real-client visual, audio, FPS, and long capture validation remain operator-owned unless a spec says the proof is automated.

## Validation

```powershell
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
```

There is no dedicated viewer test assembly today. Viewer changes usually need source inspection,
focused core tests for extracted logic, and a real viewer or capture proof when behavior is visual.
