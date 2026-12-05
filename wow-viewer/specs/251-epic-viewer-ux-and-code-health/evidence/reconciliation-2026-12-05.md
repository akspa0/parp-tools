# Reconciliation Receipt — 2026-12-05

Owner: Epic 251 U-02. Skill: `speckit-weekly-reconciliation`. Scope: harness context reduction,
spec archive, memory-bank compression, sub-agent routing. No runtime, visual, FPS, audio or client
proof is claimed.

## 1. Files changed

- `AGENTS.md` — rewritten as a 119-line router; OpenRouter DeepSeek sub-agent mandate in critical
  rules and §2; weekly reconciliation in §9.
- `wow-viewer/AGENTS.md` — 13-line router stub pointing to root and detail docs.
- `wow-viewer/docs/agent/subagent-protocol.md`, `governance.md`, `code-ownership.md`,
  `skills-catalog.md` — new canonical detail docs.
- `wow-viewer/memory-bank/activeContext.md` (71 → 18 lines), `progress.md` (240 → 24 lines),
  `coding_standards.md` (two path fixes).
- `wow-viewer/memory-bank/archive/2026-12-05-pre-harness-consolidation-{active-context,progress}.md`
  — preserved originals.
- `wow-viewer/specs/STATUS.md` (124 → 61 lines) — active-only registry.
- `wow-viewer/specs/archived/README.md` — regenerated index (268 archived directories).
- 31 completed spec directories moved with `git mv` from `wow-viewer/specs/` to
  `wow-viewer/specs/archived/`; relative links inside them repaired against original targets.
- `.roo/skills/speckit-weekly-reconciliation/SKILL.md` plus copies in `.opencode/skills/` and
  `.codex/skills/`.
- Helper scripts under `wow-viewer/output/tmp/` (gitignored): `archive-specs-2026-12-05.ps1`,
  `validate-harness-2026-12-05.ps1`, `validate-active-links-2026-12-05.ps1`,
  `fix-archived-links-2026-12-05.ps1`, and result logs.

## 2. Commands and exit status

| Command | Exit | Real output |
|---|---|---|
| `npx -y skills@latest --help` | 0 | skills.sh CLI help (add/use/find/list/update) |
| `npx -y skills find "code review" --json` | 0 | `mattpocock/skills@code-review` 976.7K installs; `trailofbits/skills@spec-to-code-compliance` 7.3K |
| `npx -y skills find "documentation" --json` | 0 | `anthropics/skills@doc-coauthoring` 110.3K; `wshobson/agents@on-call-handoff-patterns` 11.2K |
| `npx -y skills list --json` | 0 | Only `speckit-cleanup` installed (project, Roo Code) |
| `powershell -NoProfile -ExecutionPolicy Bypass -File wow-viewer/output/tmp/archive-specs-2026-12-05.ps1` | completed; exit code not captured by harness | 31 directories moved; active specs 26, archived 268 |
| `powershell -NoProfile -ExecutionPolicy Bypass -File wow-viewer/output/tmp/validate-active-links-2026-12-05.ps1` | 0 | `ACTIVE LINKS CHECKED: 862`, `ACTIVE BROKEN: 22` (pre-fix) |
| `powershell -NoProfile -ExecutionPolicy Bypass -File wow-viewer/output/tmp/fix-archived-links-2026-12-05.ps1` | 0 | `FILES FIXED: 3` (Specs 249, 286, 304) |
| Re-run of `validate-active-links-2026-12-05.ps1` | 0 | `ACTIVE LINKS CHECKED: 863`, `ACTIVE BROKEN: 17` (all pre-existing or false positives) |

## 3. Criterion → evidence

| Criterion | Evidence |
|---|---|
| AGENTS.md is a lean router with an enforceable sub-agent mandate | 119 lines; `MUST delegate long-horizon implementation and research tasks to sub-agents` present in critical rules and §2; detail docs linked |
| Default sub-agent model is pinned | `openrouter/deepseek/deepseek-v4.1-flash-1017`, high reasoning effort, in AGENTS.md §2 and `docs/agent/subagent-protocol.md` with harness templates |
| Memory bank condensed without losing history | `activeContext.md` 18 lines, `progress.md` 24 lines; both originals preserved in `memory-bank/archive/` with dated filenames |
| Only current unimplemented/partially-implemented plans remain in `specs/` | 26 active directories (7 epics + 19 specs); 268 archived; `STATUS.md` 61 lines, active-only |
| Archived spec links still resolve | Path-aware repair; 3 residual cross-spec links fixed; final active-link check 862 checked / 17 broken |
| Weekly reconciliation skill exists and is discoverable | `SKILL.md` in `.roo/`, `.opencode/`, `.codex/`; registered in AGENTS.md §9 and `docs/agent/skills-catalog.md` |
| skills.sh shortlist recorded without installing anything | `docs/agent/skills-catalog.md` with 10 candidates and exact install commands; `skills list` still shows only `speckit-cleanup` |

## 4. Residual broken links (not introduced by this pass)

- 2 false positives in `specs/270-.../evidence/investigation-2026-10-20.md` — a markdown code snippet
  containing link-open tokens, not links. One additional false positive is this receipt quoting them.
- 14 placeholders in `specs/286-view-controls-userguide/tasks.md` — operator proof and screenshot
  files that are explicitly owed (`u0`–`u5` receipts, `screenshots/`, `images/spec-286/`). Do not
  fabricate these; they remain operator-owned.

## 5. Spec-sync flags

- None. No `spec.md`, `plan.md` or `tasks.md` content was edited; only directory paths and links.
- Unrelated dirty work preserved: Spec 305 research/spec/receipt/test and
  `HybridTerrainHeightResolver.cs`, plus pre-existing `.gitignore` and `imgui.ini` changes.
