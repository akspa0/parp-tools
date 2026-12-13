"""Spec 316 multi-era donor harvest package.

Phase 1/2 surface: contracts, ``donor-stream-v1`` frames, the TensorStore Zarr v3
writer, the A2 verification gate, direct addressing and the plain-file reader.
Correlation (Phase 4) and embeddings (Phase 5) are declared stubs.
"""

from .contracts import (
    ARCHIVE_DIRNAME,
    SCHEMA_VERSION,
    STREAM_VERSION,
    ArchiveRevision,
    CatalogRow,
    EraProfile,
    RevisionState,
    SignalForm,
    SignalSpec,
    VerificationState,
    get_signal_spec,
    resolve_era_profile,
    supported_kinds,
)
from .stream import Frame, StreamProtocolError, read_frames, write_frame, write_sentinel
from .verify import VerificationResult, verify_frame

__all__ = [
    "ARCHIVE_DIRNAME",
    "SCHEMA_VERSION",
    "STREAM_VERSION",
    "ArchiveRevision",
    "CatalogRow",
    "EraProfile",
    "Frame",
    "RevisionState",
    "SignalForm",
    "SignalSpec",
    "StreamProtocolError",
    "VerificationResult",
    "VerificationState",
    "get_signal_spec",
    "read_frames",
    "resolve_era_profile",
    "supported_kinds",
    "verify_frame",
    "write_frame",
    "write_sentinel",
]
