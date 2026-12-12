# Specification Quality Checklist: Multi-era donor harvest (TensorStore/Zarr v3 + Gemma embeddings)

**Purpose**: Validate specification completeness and quality before proceeding to planning
**Created**: 2026-12-12
**Feature**: [spec.md](../spec.md)

## Content Quality

- [x] No implementation details beyond operator-named technologies (TensorStore/Zarr v3,
      Gemma embeddings are user requirements, not invented design)
- [x] Focused on user value and business needs (one source of truth for any-era reconstruction)
- [x] Written for non-technical stakeholders (scenarios describe operator outcomes)
- [x] All mandatory sections completed (scenarios, requirements, success criteria, assumptions)

## Requirement Completeness

- [x] No [NEEDS CLARIFICATION] markers remain (all gaps resolved with documented defaults)
- [x] Requirements are testable and unambiguous (each FR has a concrete test or gate; FR01a
      direct chunk addressing and FR01b cross-map MCVT+WDL correlation added 2026-12-12 per
      operator directive)
- [x] Success criteria are measurable (100% accounting, <1 s p95 warm query, byte parity,
      resumable harvest)
- [x] Success criteria are technology-agnostic (no framework names in the criteria)
- [x] All acceptance scenarios are defined (US1–US4 each carry a Test paragraph)
- [x] Edge cases are identified (changed/removed tiles, empty maps, missing WDL, split vs
      alpha formats, interrupted harvest, cold restart, symmetric cells)
- [x] Scope is clearly bounded (map-attached data only; no whole-MPQ harvest; no migration
      of deleted v50/v60 datasets)
- [x] Dependencies and assumptions identified (Spec 313/315 lineage, frozen readers/writers,
      operator-owned harvest runs, client roots as runtime config)

## Feature Readiness

- [x] All functional requirements have clear acceptance criteria (FR01–FR07 map to US1–US4
      tests and success criteria 1–4)
- [x] User scenarios cover primary flows (harvest, retrieve, reconstruct, retain extras)
- [x] Feature meets measurable outcomes defined in Success Criteria
- [x] No implementation details leak into specification (storage/serve vs inference boundary
      stated as an ownership rule, not a design)

## Notes

- All items pass. Ready for `speckit-clarify` (optional) or `speckit-plan`.
- Defaults documented in Assumptions: build identities recorded per harvest (not hardcoded);
  map-attached data scope; embedding-Gemma model family; cell-level primary / tile-level
  secondary retrieval units; no migration of the deleted v50/v60 datasets.
