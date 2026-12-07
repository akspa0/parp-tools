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
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research drive --dry-run --max-iterations 2
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research spec
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research docs --dry-run
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research docs --check
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research docs
```

Common options: `--manifest <path>` (defaults to the manifest above), `--output <json>` (optional
machine-readable report). `run` also accepts `--corpus <dir>` and `--output-root <repo-relative-dir>`.
`drive`, `spec` and `docs` are a separate orchestration layer (see below); they do not change the
report/recommend-only contract of `status|validate|run|next`.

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

Recommends one analyzable **format or research question** (`format-question` or `research-question`): excludes Resolved, Refuted and operator-blocked rows,
then excludes `kind: task` / `kind: residual` rows (§2 bookkeeping, audit and operator-fixture items) so a High-priority
bookkeeping task cannot outrank a concrete §7/§2 discriminating test. Remaining rows rank by priority,
then `probed: false` before `probed: true` (so an already-investigated question cannot monopolise the
ranking), then by whether a read-only probe is implemented. The result is advisory only.

### `drive` — orchestration loop (separate layer)

`drive` runs the loop the operator would otherwise run by hand, without changing the harness's
report-only contract or any probe's measurement:

1. `next` -> recommended question.
2. If the question has a registered probe: run **only that probe** through the harness's own
   `RunSingleProbe` path, write a §9.2 receipt stub from the probe's JSON report (question, rivals,
   exact command + exit status, criterion->evidence table, controls, limitations, placeholder
   disposition), regenerate the compact per-chunk "Measured facts" table in the research reference
   from the §9.2 receipts (unless `--no-docs`), set the manifest row's `probed` flag, and (unless
   `--no-commit`) `git add`/`git commit` the receipt + changed docs + manifest.
3. If the question has no probe: emit `probe-spec.json` (question, rivals, controls, expected output,
   suggested probe name and manifest registration entry) and stop.

Flags:

| Flag | Meaning |
|---|---|
| `--max-iterations N` | Maximum loop iterations (default `1`). |
| `--stop-on-failure` | Stop the loop when a probe exits non-zero (default: record the failure and continue). |
| `--dry-run` | Print what would run/write/commit; write nothing, commit nothing. Safe default for inspection. |
| `--no-commit` | Write the receipt, managed docs and manifest `probed` flag but do not `git add`/`git commit`. |
| `--no-docs` | Skip the automatic managed-doc regeneration. Drive output reports `docs: skipped (--no-docs)`. |
| `--receipt-dir <dir>` | Receipt directory (default: the manifest directory). Must be repo-contained. |
| `--spec <json>` | Probe-spec path (default: `<output-root>/probe-spec.json`). Must be repo-contained. |
| `--corpus <dir>` / `--output-root <dir>` | Same meaning as `run`; both must be repo-contained. |
| `--model-pin <text>` | Recorded in the receipt header (default: the fallback pin). |
| `--generated-at <iso>` / `--date-stamp <yyyy-MM-dd>` | Pin the receipt timestamp/filename (tests and reproducible runs). |

Stop conditions: `--max-iterations` reached, `--stop-on-failure` after a failed probe, no unprobed
question remains, or a question with no implemented probe (spec emitted). Output-root, receipt-dir and
spec-path containment is enforced before any write, including in `--dry-run`.

The receipt's **Disposition** section is an explicit placeholder that repeats the current manifest
status and says it is unchanged. The driver never promotes a status to Resolved/Refuted; the
operator/agent fills the disposition after reading the numbers.

### `spec` — probe spec for the next unregistered question

`spec` ranks the next analyzable format question that has **no** registered read-only probe (same
eligibility rules as `next`, restricted to unregistered rows) and prints a structured JSON spec:
`id`, `question`, `status`, `priority`, `rivals`, `nextTest`, `fixtures`, suggested `controls`,
`expectedOutput`, `suggestedProbeName`, `suggestedCommand`, `suggestedReceiptPath`, and a ready-to-paste
`registration.registeredProbesEntry`. An agent or human can implement the probe mechanically, register
it in the manifest, then re-run `drive`. `--output <json>` writes the spec (repo-contained); without it
the spec is printed to stdout only.

### `docs` — regenerate the compact per-chunk facts table in the research reference

`docs` rebuilds one marker-delimited section in the single managed research reference from the §9.2
receipts under `specs/279-decode-pm4-format/evidence/`:

- [`docs/research/pm4-format-reference.md`](../../../docs/research/pm4-format-reference.md)

The wiki drafts ([`pm4-pd4-draft.md`](../../../docs/wowdev-wiki/pm4-pd4-draft.md) and
[`pm4-data-relationships.md`](../../../docs/wowdev-wiki/pm4-data-relationships.md)) are hand-curated
full specs and are **never** written by this automation.

The section is bounded by `<!-- PM4-DOC-FACTS:BEGIN -->` / `<!-- PM4-DOC-FACTS:END -->` and is replaced
wholesale on every run, so regeneration is idempotent. It is a compact per-chunk summary: one row per
PM4 chunk carrying the single most important measured fact (the disposition, the key number and a
relative link to the receipt). All 16 PM4 chunks appear; a chunk with no probed finding gets
`no probe finding recorded`. No status, open question, next test or editorial is emitted.
Driver-generated receipt stubs are excluded because their criterion cell is the register's next test,
not a measurement.

| Flag | Meaning |
|---|---|
| `--dry-run` | Print the generated section and per-doc stale/current state; write nothing. |
| `--check` | Exit 1 if the research reference is stale; write nothing. Exit 0 when it is current. |
| (none) | Write the regenerated section to the research reference when it is stale. |

`drive` calls the same updater automatically after each successful probe run (unless `--no-docs`)
and reports `docs: updated`, `docs: unchanged` or `docs: skipped (--no-docs)` per iteration. Changed
docs are included in the driver's git commit when committing is enabled.

## Manifest schema

Top level: `schemaVersion`, `seed`, `corpus`, `defaultOutputRoot`, `sourceRegister`, `notes`,
`registeredProbes[]`, `rows[]`.

Each `rows[]` entry:

| Field | Meaning |
|---|---|
| `id` | Register row id (`Q01`–`Q20`, `T021`, `U01-U17`, etc.). |
| `kind` | `format-question` (default, §7 Q-row), `research-question` (concrete §2/residual read-only research target), `task` or `residual` (§2 bookkeeping/audit/operator-fixture). Only `format-question` and `research-question` are eligible for `next`/`spec`/`drive`. |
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
- **Auto-promote statuses, auto-check tasks, or edit the register, spec, tasks or memory bank.** The
  only documentation it writes is the marker-delimited compact per-chunk facts table in the managed
  research reference; all other prose in that file is untouched, and the hand-curated wiki drafts are
  never written. It also writes JSON reports under the managed output root and optional `--output`
  files.
- **Claim full PM4 comprehension.** Open and operator-blocked rows remain; the harness reports them.
- **Decide a semantic question.** A passing probe is a measurement with controls, not a decoded field
  meaning; status changes require a human-authored §9.2 receipt and primary-agent integration.

## What is now automated vs still hand-guided

Automated by `drive`/`spec`:

- Selecting the next question (`next` ranking) and running only its registered probe.
- Writing the §9.2 receipt **stub** from the probe's JSON report and setting the manifest `probed`
  flag (and optionally committing the receipt, changed docs and manifest).
- Regenerating the marker-delimited compact per-chunk facts table in the research reference after
  every successful probe run, and on demand with `pm4 research docs`. The wiki drafts are hand-curated
  and are never written.
- Emitting a structured probe spec for the next unregistered question, including a ready-to-paste
  manifest registration entry.

Still hand-guided (deliberately):

- **Implementing a probe** for a question that has none. `spec` describes the measurement; it does not
  write the probe code.
- **Reading the numbers and writing the disposition.** The driver's receipt disposition is a
  placeholder; a human/agent must interpret the report and author the real §9.2 disposition.
- **Promoting a status** in the register/manifest. The driver never changes a status.
- **Operator-owned work:** client roots, Museum fixtures, screenshots, GPU/training jobs, long
  captures, real-client proof and release pushes.
- **Registering a new probe** in `research-manifest.json` (the spec provides the entry, but the edit is
  a deliberate manifest change).
