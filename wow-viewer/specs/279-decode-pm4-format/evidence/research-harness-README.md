# PM4 Research Harness — read-only investigation loop

**Type:** operator documentation for the Spec 279 manifest-driven research harness.
**Manifest:** [`research-manifest.json`](research-manifest.json).
**Authority:** [`coverage-gap-register-2026-12-06.md`](coverage-gap-register-2026-12-06.md) (37 rows).

## What this is — and is not

This harness is an **orchestration/regression harness for an already-defined read-only investigation
loop**. It runs registered probes, checks §9.2 receipt shape, detects status drift between a manifest
row and its receipt, and ranks the next test.

It is **NOT an automatic hypothesis generator**. It does not invent questions, rivals, mechanisms or
next tests; those come from the register and its receipts. It does not decide what a measurement
means. A recommendation is an advisory ranking, not a research result.

## Commands

All commands run from the repository root (`i:/parp/parp-tools`):

```powershell
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research status
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research validate
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research run
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research next
```

Common options: `--manifest <path>` (defaults to the manifest above), `--output <json>` (optional
machine-readable report). `run` also accepts `--corpus <dir>` and `--output-root <repo-relative-dir>`.

### `status`

Aggregates row counts by the exact status strings in the manifest, lists Open/Partially answered rows
ranked by priority (High > Med > Low, then id), lists operator-blocked rows separately, and reports
drift.

**Drift heuristic (documented, deliberately simple):** for each row with a `receiptPath`, read the
first `## Disposition` heading section, find the earliest occurrence of a known status keyword
(`Partially answered`, `Operator-blocked`, `Resolved`, `Refuted`, `Open`), and compare it with the
manifest status by substring. A compound status such as Q19's
`Refuted (claim); Resolved (metric + one-way classification)` matches either keyword. A receipt with
no Disposition section produces a warning, not drift. This is a triage signal for a human, not an
authority: the register remains the status authority.

### `validate`

For every row with a `receiptPath`, checks that the file exists and contains the six §9.2-shaped
markers: question/rivals, exact commands + exit status, criterion→evidence table, controls,
limitations and disposition. Headings are matched case-insensitively; the criterion→evidence table is
detected by the words "criterion" and "evidence" anywhere in the file.

Missing sections are **soft warnings** and do not change the exit code. A missing receipt file is a
**hard error** and sets exit code 1. Older receipts that predate the §9.2 format are expected to warn.

### `run`

Executes every registered read-only probe with the manifest seed, writes one JSON report per probe
under `wow-viewer/output/pm4-research/` by default, and prints pass/fail per probe plus an explicit
skip reason for every row that is operator-blocked or has no implemented probe.

- Output-root containment is enforced: a path outside the repository is rejected before any write.
- Probes are invoked in-process through their support classes or the existing read-only analyzers;
  no client roots, GPU, training or operator runs are touched.
- `mprl-0x14` and `mprr-leaf-shape` have no harness-safe JSON writer (the former's own writer throws
  on NaN rates from zero-denominator files), so their deterministic console output is wrapped in a
  JSON report by the harness. `m2-terrain-footprint`'s `generatedAt` field is stripped so repeated
  runs can be hash-compared.
- A probe failure is reported per probe; it does not abort the remaining probes.

### `next`

Recommends one analyzable **format question**: excludes Resolved, Refuted and operator-blocked rows,
then excludes `kind: task` / `kind: residual` rows (§2 bookkeeping and audit items) so a High-priority
bookkeeping task cannot outrank a concrete §7 discriminating test. Remaining rows rank by priority,
then `probed: false` before `probed: true` (so an already-investigated question cannot monopolise the
ranking), then by whether a read-only probe is implemented. The result is advisory only.

## Manifest schema

Top level: `schemaVersion`, `seed`, `corpus`, `defaultOutputRoot`, `sourceRegister`, `notes`,
`registeredProbes[]`, `rows[]`.

Each `rows[]` entry:

| Field | Meaning |
|---|---|
| `id` | Register row id (`Q01`–`Q20`, `T021`, `U01-U17`, etc.). |
| `kind` | `format-question` (default, §7 Q-row), `task` or `residual` (§2 bookkeeping/audit). Only format questions are eligible for `next`. |
| `probed` | `true` once a discriminating probe has been run for the row. `next` prefers unprobed rows at equal priority. |
| `question` | Question text from the register. |
| `status` | Exact register status; do not invent new values. |
| `priority` | `High`, `Med` or `Low` from the register. |
| `rivals` | Competing explanations named by the register; `[]` when none is named. |
| `nextTest` | Register's recommended next test, unchanged. |
| `operatorBlocked` | `true` when the row needs operator artifacts or real-client proof. |
| `receiptPath` | Receipt path relative to the manifest directory, or `null`. |
| `probeCommand` | Command from `registeredProbes[]` for an implemented read-only probe, or `null`. |
| `fixtures` | e.g. `corpus`, `companion-adt`, `museum`, `client-root`, `screenshots`. |

`registeredProbes[]` entries carry `command`, optional `rowId`, `invocation` (`support-class` or
`analyzer`), `fixtures` and `description`. A probe may exist without a row (for example
`m2-terrain-footprint`, whose signal has no register row).

## Adding a new question

1. Add the row to the coverage-gap register first; the register is the status authority.
2. Copy one manifest row, set `id`, `question`, `status`, `priority`, `rivals`, `nextTest`,
   `operatorBlocked`, `receiptPath` and `fixtures` from that register row.
3. Set `probeCommand` to `null` unless a read-only probe already exists. If it does, add or reference
   a `registeredProbes[]` entry with the exact command name.
4. Re-run `status`, `validate` and `next`. Do not hand-edit a status to make drift disappear; fix the
   register or the receipt and let the harness report the new state.

## Fixed seed and reproducibility

The manifest seed is `20261206`. Every permutation, shuffle and control in the registered probes uses
that value; probe ordering is stable (command name for probes, id for rows). JSON reports contain no
timestamps that the harness uses for comparison; volatile fields such as `generatedAt` are stripped.
Re-running `run` against the same corpus should produce byte-identical probe reports.

## What the harness CANNOT do

- **Generate hypotheses.** It does not create questions, rivals, mechanisms or next tests.
- **Resolve operator-blocked rows.** It skips them with an explicit reason; screenshots, Museum
  fixtures, client roots and real-client proof remain operator-owned.
- **Prove runtime, visual, FPS, audio or real-client behaviour.** Builds, unit tests and read-only
  probes are not such proof (SC-005).
- **Auto-promote statuses, auto-check tasks, or edit the register, reference, spec, tasks or memory
  bank.** It only writes JSON reports under the managed output root and optional `--output` files.
- **Claim full PM4 comprehension.** Open and operator-blocked rows remain; the harness reports them.
- **Decide a semantic question.** A passing probe is a measurement with controls, not a decoded field
  meaning; status changes require a human-authored §9.2 receipt and primary-agent integration.
