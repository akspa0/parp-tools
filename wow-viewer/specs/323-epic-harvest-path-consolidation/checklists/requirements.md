# Specification Quality Checklist: Epic 323 — Harvest Path Consolidation

**Purpose**: Validate specification completeness and quality before proceeding to planning
**Created**: 2026-12-17
**Feature**: [spec.md](../spec.md)

## Content Quality

- [x] No implementation details (languages, frameworks, APIs) — the spec names the existing harvest paths as the subject
- [x] Focused on user value and business needs — one harvest path, one contract, no regressions
- [x] Written for non-technical stakeholders — the "why" is readable
- [x] All mandatory sections completed

## Requirement Completeness

- [x] No [NEEDS CLARIFICATION] markers remain
- [x] Requirements are testable and unambiguous
- [x] Success criteria are measurable
- [x] Success criteria are technology-agnostic (one harvest path, deprecation notice, contract doc, viewer unchanged)
- [x] All acceptance scenarios are defined
- [x] Edge cases are identified
- [x] Scope is clearly bounded (harvest paths + zarr/address contract; viewer untouched)
- [x] Dependencies and assumptions identified

## Feature Readiness

- [x] All functional requirements have clear acceptance criteria
- [x] User scenarios cover primary flows
- [x] Feature meets measurable outcomes defined in Success Criteria
- [x] No implementation details leak into specification

## Notes

- The legacy `harvest` NPZ/stream paths are deprecated, not deleted, until the zarr covers the same
  signals.
- The `mddf`/`modf` zarr gap is named, not silently dropped.
