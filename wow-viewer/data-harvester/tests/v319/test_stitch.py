"""Spec 319 stitch-plan interface tests (T002 stub; T012–T014 implement)."""

from __future__ import annotations

import pytest

from harvester.v319.stitch import (
    CONFLICT_POLICY_V1,
    MAP_NAME,
    build_stitch_plan,
    resolve_chunk,
)


def test_conflict_policy_v1_is_frozen() -> None:
    assert CONFLICT_POLICY_V1 == "score-then-coherence"
    assert MAP_NAME == "northrend_prealpha"


def test_resolve_chunk_is_not_implemented_yet() -> None:
    with pytest.raises(NotImplementedError):
        resolve_chunk({}, consensus_gate=0.6)


def test_build_stitch_plan_is_not_implemented_yet() -> None:
    with pytest.raises(NotImplementedError):
        build_stitch_plan("ledger.parquet", consensus_gate=0.6)
