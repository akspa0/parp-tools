# parp-tools

World of Warcraft client-data tooling. **The main project is [`wow-viewer/`](wow-viewer/)** — the WoWViewer 3D world viewer, format libraries, CLI tools, and the data-harvester.

Start here: [`wow-viewer/README.md`](wow-viewer/README.md).

## Repository layout

- [`wow-viewer/`](wow-viewer/) — active development: the WoWViewer desktop app, `WowViewer.Core.*` libraries, `WowViewer.Tool.*` CLIs, tests, specs, and the Python `data-harvester/`.
- [`gillijimproject_refactor/`](gillijimproject_refactor/) — historic artifact, read-only. A port of [mjollna-wow/gillijimproject](https://github.com/mjollna-wow/gillijimproject) done in the GPT-4.0 era. Not part of the current build.

## Quick start

```powershell
dotnet build wow-viewer/WowViewer.slnx -c Debug
dotnet test wow-viewer/WowViewer.slnx -c Debug
dotnet run --project wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj -c Debug
```

Bring your own game data; no client data is shipped.

## License & safety

Historical preservation, data analysis, and format interoperability research only. Do not distribute copyrighted client data or commercial game assets.
