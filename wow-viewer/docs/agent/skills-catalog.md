# Skills Catalog

Local skills and a shortlist from [skills.sh](https://skills.sh/). Install external skills only with
operator approval; discovery commands are read-only apart from the npm cache.

## Local skills (already available)

| Skill | Use |
|---|---|
| `harness-engineering` | AGENTS.md, context engineering, multi-agent and memory design |
| `writing-for-agents` | Editing AGENTS.md, CLAUDE.md and SKILL.md files |
| `doc-hygiene` | Doc sync, plan chunking, memory-bank compression checks |
| `find-skills` | Discover and install skills |
| `speckit-specify` / `speckit-plan` / `speckit-tasks` | Spec Kit authoring pipeline |
| `speckit-cleanup` | Monthly deep receipt/symbol audit |
| `speckit-weekly-reconciliation` | Weekly archive/compress/link-repair pass (default cadence) |
| `terrain-alpha-regression`, `wowarchive-client-staging`, `x64dbg`, `wow-viewer-*` | Domain-specific project skills under `.codex/skills/` |

## skills.sh shortlist

Search with `npx -y skills find "<query>"`. Install with
`npx -y skills add <owner>/<repo>@<skill> -a roo` (or the target harness agent id).

| Package | Why it helps here |
|---|---|
| `trailofbits/skills@spec-to-code-compliance` | Checks implementation against spec text — complements §9.2 receipts |
| `affaan-m/ecc@verification-loop` | Machine-checkable stop conditions; reduces premature "done" |
| `mattpocock/skills@code-review` | High-install general review pass before integration |
| `riekelt/multi-agent-review@multi-agent-review` | Independent evaluator pattern for sub-agent output |
| `warpdotdev/common-skills@cross-critique` | Cheap cross-agent critique of a bounded deliverable |
| `wshobson/agents@dotnet-backend-patterns` | .NET/C# conventions for the core libraries |
| `github/awesome-copilot@csharp-docs` | XML doc and C# documentation conventions |
| `wshobson/agents@on-call-handoff-patterns` | Handoff artifact structure for context resets |
| `backnotprop/pstack@blast-radius` | Change-impact survey before touching shared readers |
| `getsentry/skills@find-bugs` | Focused defect hunt on a changed slice |

Not installed as of 2026-12-05. Add only the ones that earn their keep; remove any skill that never
triggers (harness entropy).
