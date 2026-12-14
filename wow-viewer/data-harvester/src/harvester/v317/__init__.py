"""Spec 317 development-map rebuild package.

Phase 1 surface (T001-T011): height-field IO, model identity, the run manifest,
the curation wrapper and the evaluation gate harness. The estimator, pairing,
segmentation and writer land in later tasks.
"""

from .curation import (
    CurationRecord,
    CurationVerdict,
    GateResult,
    curate_donor,
    curate_height_field,
    validate_record,
)
from .evaluate import CheckOutcome, EvaluationReport, evaluate_manifest, write_report
from .heightio import (
    CHUNKS,
    GRID,
    TILE_CELLS,
    HeightField,
    HeightFieldError,
    array_sha256,
    canonical_bytes,
    read_height_index,
    read_height_npz,
    validate_height,
    write_height_index,
    write_height_npz,
)
from .manifest import (
    MANIFEST_COLUMNS,
    RunHeader,
    fingerprint_dir,
    read_manifest,
    read_run_json,
    validate_manifest,
    write_manifest,
    write_run_json,
)
from .model_identity import (
    ModelFamily,
    ModelIdentity,
    ModelIdentityError,
    file_sha256,
    model_key_for,
)
from .pairing import PairingError, PairingRow, build_pairing, read_pairing, write_pairing

__all__ = [
    "CHUNKS",
    "GRID",
    "MANIFEST_COLUMNS",
    "TILE_CELLS",
    "CheckOutcome",
    "CurationRecord",
    "CurationVerdict",
    "EvaluationReport",
    "GateResult",
    "HeightField",
    "HeightFieldError",
    "ModelFamily",
    "ModelIdentity",
    "ModelIdentityError",
    "PairingError",
    "PairingRow",
    "RunHeader",
    "array_sha256",
    "build_pairing",
    "canonical_bytes",
    "curate_donor",
    "curate_height_field",
    "evaluate_manifest",
    "file_sha256",
    "fingerprint_dir",
    "model_key_for",
    "read_height_index",
    "read_height_npz",
    "read_manifest",
    "read_pairing",
    "read_run_json",
    "validate_height",
    "validate_manifest",
    "validate_record",
    "write_height_index",
    "write_height_npz",
    "write_manifest",
    "write_pairing",
    "write_report",
    "write_run_json",
]
