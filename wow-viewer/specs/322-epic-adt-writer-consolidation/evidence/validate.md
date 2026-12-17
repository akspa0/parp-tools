# Epic 322 T013 — adt validate on the bounded real development ADT set

- **Run (UTC):** 2026-12-17T05:45:14Z
- **Exit code:** 0
- **Command:** wow-viewer/scripts/run-operator-runs.ps1 step `322T013`

## Output

```text
WowViewer.Tool.Inspect ADT structural validation
Input: I:\parp\parp-tools\wow-viewer\test_data\original_development\World\Maps\development
  files=1225   passed=1225   FAILED=0

Walked strictly as offset + 8 + size, no padding assumed and no recovery attempted -
the contract a client relies on. Real ADTs have no odd-sized chunks at all.

  ok    development_0_0_obj0.adt           chunks= 263 odd=  1 mcnk= 256  ok, 15 world-model placements
        top-level chunks: MVER MMDX MMID MWMO MWID MDDF MODF
        ... and 1224 more passing (--verbose to list)

```

