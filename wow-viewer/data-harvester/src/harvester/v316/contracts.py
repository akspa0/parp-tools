"""Spec 316 archive contracts: layout constants, revision registry, signal registry.

This module is the code-level mirror of
``wow-viewer/specs/316-multi-era-donor-harvest/data-model.md``. Shapes, dtypes and
kind names here are the single contract between the C# decoder, the Python
TensorStore writer, the Parquet index and the C# plain-file reader.

Contract: ``wow-viewer/specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md``
(the zarr v3 layout, the address grammar and the signal-kind tiers; the C# mirror of
the address grammar is ``DonorArchiveAddress`` in ``DonorArchiveAddress.cs``).

Nothing in this module reads a client archive or a Zarr store.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

SCHEMA_VERSION = "donor-archive-v1"
STREAM_VERSION = "donor-stream-v1"
ARCHIVE_DIRNAME = "donor-archive"

TILE_GRID = 64
CHUNKS_PER_TILE = 256
CHUNK_GRID = 16
CELLS_PER_CHUNK = 81
TILE_WORLD_SIZE_YD = 533.3333333333334

#: Raw MCCV chunk payload size (145 vertices x 4 bytes) — the 2026-12-12 bug class.
MCCV_RAW_BYTES = 580
#: Raw MCNR chunk payload size (145 normals x 3 bytes + 13 bytes padding).
MCNR_RAW_BYTES = 448
#: Raw MCSH chunk payload size (64 x 64 bits).
MCSH_RAW_BYTES = 512

#: Generous world-height bounds in yards. Real terrain is roughly -1000..3000 yd;
#: the bound exists to reject garbage/denormal floats, not to clip legitimate data.
WORLD_HEIGHT_MIN_YD = -100_000.0
WORLD_HEIGHT_MAX_YD = 100_000.0
#: Values with magnitude below this (and non-zero) are treated as denormal garbage.
DENORMAL_ABS_LIMIT = 1e-30

_BUILD_ID_RE = re.compile(r"^[0-9a-z]+(?:_[0-9a-z]+){2,3}$")
_UNSAFE_COMPONENT_RE = re.compile(r'[/\\<>:"|?*\x00-\x1f]')


class EraProfile(StrEnum):
    """The three era families the exporter decodes."""

    ALPHA_053 = "alpha-0.5.3"
    LK_MONOLITHIC = "lk-monolithic"
    CATA_SPLIT = "cata-split"


class RevisionState(StrEnum):
    STAGING = "staging"
    COMPLETE = "complete"
    FAILED = "failed"


class SignalForm(StrEnum):
    GRID = "grid"
    CHUNKGRID = "chunkgrid"
    RAGGED = "ragged"
    BLOB = "blob"
    TABLE = "table"


class VerificationState(StrEnum):
    VERIFIED = "verified"
    ABSENT = "absent"


@dataclass(frozen=True)
class ArchiveRevision:
    """One immutable publication of one build's harvest (data-model §1)."""

    build_id: str
    revision: int
    source_fingerprint: str
    rev_id: str
    patch_identity: str = ""
    harvest_run_id: str = ""
    state: RevisionState = RevisionState.STAGING
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_build_id(self.build_id)
        if not isinstance(self.revision, int) or self.revision < 1:
            raise ValueError("revision must be a positive integer")
        if not self.rev_id:
            raise ValueError("rev_id must be non-empty")
        if not self.source_fingerprint:
            raise ValueError("source_fingerprint must be non-empty")


@dataclass(frozen=True)
class RevisionRegistryEntry:
    """A known client build and the era profile its data uses."""

    build_id: str
    era_profile: EraProfile
    label: str
    build_id_pattern: bool = False


#: The seven revisions of Spec 316 FR01. The three 3.0.1 betas are separate
#: revisions because their map content differs.
REVISION_REGISTRY: tuple[RevisionRegistryEntry, ...] = (
    RevisionRegistryEntry("0_5_3_3368", EraProfile.ALPHA_053, "0.5.3 alpha"),
    RevisionRegistryEntry("2_0_1", EraProfile.LK_MONOLITHIC, "2.0.1 LK", build_id_pattern=True),
    RevisionRegistryEntry("3_0_1_8303", EraProfile.LK_MONOLITHIC, "3.0.1 beta 8303"),
    RevisionRegistryEntry("3_0_1_8334", EraProfile.LK_MONOLITHIC, "3.0.1 beta 8334"),
    RevisionRegistryEntry("3_0_1_8391", EraProfile.LK_MONOLITHIC, "3.0.1 beta 8391"),
    RevisionRegistryEntry("3_3_5", EraProfile.LK_MONOLITHIC, "3.3.5 LK", build_id_pattern=True),
    RevisionRegistryEntry("4_0_1", EraProfile.CATA_SPLIT, "4.0.1 Cataclysm", build_id_pattern=True),
    # A5: the loose original_development corpus is a known-good self-donor. It is
    # decoded as LK (root + split companions) and stored as its own revision so
    # restoration can refer to the map's own pasted bits.
    RevisionRegistryEntry(
        "development_3_3_5",
        EraProfile.LK_MONOLITHIC,
        "original_development loose corpus (self-donor)",
    ),
)


def validate_build_id(build_id: str) -> str:
    """Return the canonical build id or raise ``ValueError``."""
    if not isinstance(build_id, str) or not _BUILD_ID_RE.match(build_id):
        raise ValueError(
            f"build_id must be canonical underscore form (e.g. 3_0_1_8303), got {build_id!r}"
        )
    return build_id


def validate_component(value: str, field_name: str) -> str:
    """Validate a safe path component (map name, kind, revision id)."""
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or value.endswith(".")
        or _UNSAFE_COMPONENT_RE.search(value)
    ):
        raise ValueError(f"{field_name} must be a safe path component, got {value!r}")
    return value


def resolve_era_profile(build_id: str) -> EraProfile:
    """Resolve the era profile for a build id, longest prefix first."""
    validate_build_id(build_id)
    best: RevisionRegistryEntry | None = None
    for entry in REVISION_REGISTRY:
        if entry.build_id_pattern:
            if build_id == entry.build_id or build_id.startswith(entry.build_id + "_"):
                if best is None or len(entry.build_id) > len(best.build_id):
                    best = entry
        elif build_id == entry.build_id:
            return entry.era_profile
    if best is None:
        raise ValueError(f"unknown build id {build_id!r}; register it in REVISION_REGISTRY")
    return best.era_profile


@dataclass(frozen=True)
class SignalSpec:
    """One FR07 signal kind (data-model §13).

    ``required`` is derived from :data:`REQUIRED_KINDS` (A12): the registry stays
    the single authority and no kind is removed from ``SIGNAL_SPECS``.
    """

    kind: str
    form: SignalForm
    dtype: str
    per_tile_shape: tuple[int, ...] = ()
    per_chunk_shape: tuple[int, ...] = ()
    supported: bool = True
    era_gate: tuple[EraProfile, ...] | None = None
    derivation: str | None = None
    note: str = ""
    required: bool = False

    def __post_init__(self) -> None:
        validate_component(self.kind, "kind")
        if self.form is SignalForm.GRID and not self.per_tile_shape:
            raise ValueError(f"grid kind {self.kind} needs a per-tile shape")
        if self.form is SignalForm.CHUNKGRID and not self.per_chunk_shape:
            raise ValueError(f"chunkgrid kind {self.kind} needs a per-chunk shape")
        # REQUIRED_KINDS is defined below, before SIGNAL_SPECS is constructed.
        object.__setattr__(self, "required", self.kind in REQUIRED_KINDS)

    @property
    def is_chunk_level(self) -> bool:
        return self.form is SignalForm.CHUNKGRID

    @property
    def array_shape(self) -> tuple[int, ...]:
        """Full dense array shape for this kind."""
        if self.form is SignalForm.GRID:
            return (TILE_GRID, TILE_GRID, *self.per_tile_shape)
        if self.form is SignalForm.CHUNKGRID:
            return (TILE_GRID, TILE_GRID, CHUNKS_PER_TILE, *self.per_chunk_shape)
        raise ValueError(f"{self.kind} is {self.form.value}, not a dense array")

    @property
    def array_chunk_shape(self) -> tuple[int, ...]:
        """Zarr chunk shape: one tile (and one whole chunk row) per chunk."""
        if self.form is SignalForm.GRID:
            return (1, 1, *self.per_tile_shape)
        if self.form is SignalForm.CHUNKGRID:
            return (1, 1, CHUNKS_PER_TILE, *self.per_chunk_shape)
        raise ValueError(f"{self.kind} is {self.form.value}, not a dense array")

    @property
    def presence_shape(self) -> tuple[int, ...]:
        if self.form is SignalForm.GRID:
            return (TILE_GRID, TILE_GRID)
        if self.form is SignalForm.CHUNKGRID:
            return (TILE_GRID, TILE_GRID, CHUNKS_PER_TILE)
        if self.form is SignalForm.RAGGED:
            return (TILE_GRID, TILE_GRID)
        raise ValueError(f"{self.kind} is {self.form.value}, not a dense array")

    @property
    def presence_chunk_shape(self) -> tuple[int, ...]:
        if self.form is SignalForm.GRID:
            return (1, 1)
        if self.form is SignalForm.CHUNKGRID:
            return (1, 1, CHUNKS_PER_TILE)
        if self.form is SignalForm.RAGGED:
            return (1, 1)
        raise ValueError(f"{self.kind} is {self.form.value}, not a dense array")

    @property
    def payload_shape(self) -> tuple[int, ...]:
        """Shape of one frame payload at one address."""
        if self.form is SignalForm.GRID:
            return self.per_tile_shape
        if self.form is SignalForm.CHUNKGRID:
            return self.per_chunk_shape
        raise ValueError(f"{self.kind} is {self.form.value}, not a dense array")


def _grid(kind: str, dtype: str, shape: tuple[int, ...], **kw: Any) -> SignalSpec:
    return SignalSpec(kind, SignalForm.GRID, dtype, per_tile_shape=shape, **kw)


def _chunkgrid(kind: str, dtype: str, shape: tuple[int, ...], **kw: Any) -> SignalSpec:
    return SignalSpec(kind, SignalForm.CHUNKGRID, dtype, per_chunk_shape=shape, **kw)


def _ragged(kind: str, dtype: str, **kw: Any) -> SignalSpec:
    return SignalSpec(kind, SignalForm.RAGGED, dtype, supported=False, **kw)


def _ragged_supported(kind: str, dtype: str, **kw: Any) -> SignalSpec:
    """A ragged kind whose per-tile writer has landed (A8)."""
    return SignalSpec(kind, SignalForm.RAGGED, dtype, supported=True, **kw)


def _blob(kind: str, **kw: Any) -> SignalSpec:
    return SignalSpec(kind, SignalForm.BLOB, "bytes", supported=False, **kw)


def _blob_supported(kind: str, **kw: Any) -> SignalSpec:
    """A blob kind whose custody writer has landed (raw_* custody lane)."""
    return SignalSpec(kind, SignalForm.BLOB, "bytes", supported=True, **kw)


def _table(kind: str, **kw: Any) -> SignalSpec:
    return SignalSpec(kind, SignalForm.TABLE, "bytes", supported=False, **kw)


# --- A12 signal right-sizing -------------------------------------------------
# Binding split from contracts/signal-requirements.md. These sets are the single
# authority for what the current donor-tile restoration work harvests. Every
# registered kind stays in SIGNAL_SPECS; the tiers only classify it.

#: 33 kinds a current consumer reads or a complete tile cannot be written without.
REQUIRED_KINDS: frozenset[str] = frozenset(
    {
        # Terrain / geometry (11)
        "mcvt", "base_height", "mcnr", "height_257", "normal_xyz",
        "mcnk_flags_16", "hole_mask_16", "area_id_16", "wdt_flags",
        "mfbo_flight_bounds", "mcrf",
        # Textures / layers (7)
        "mcly_texture_ids", "mcly_layer_mask", "alpha_256", "mccv_rgb",
        "mtex_texture_paths", "mmdx", "mwmo",
        # Liquid (4)
        "liquid_present", "liquid_height", "liquid_type_256", "liquid_instances",
        # WDL (2)
        "wdl_outer_17", "wdl_inner_16",
        # Minimap (1)
        "minimap_rgb",
        # Objects / placements (2)
        "mddf", "modf",
        # PM4 (3)
        "pm4_mprr", "pm4_mprl", "pm4_provenance",
        # Custody (3)
        "raw_adt", "raw_wdl", "raw_wdt",
    }
)

#: 6 cheap, useful kinds that are not needed for a transfer.
DERIVED_OPTIONAL_KINDS: frozenset[str] = frozenset(
    {
        "mcly_tileset_ids", "mddf_mask", "modf_mask", "object_mask",
        "normal_mask", "mcnr_mask_257",
    }
)

#: 26 ML-only kinds registered for a future lane; not harvested, not a gap.
DEFERRED_KINDS: frozenset[str] = frozenset(
    {
        # Derived terrain / loss masks (7)
        "ground_intent_height_257", "signal_class", "surviving_height_levels",
        "terrain_shadow_256", "weight_257", "terrain_valid_mask_257",
        "object_presence_257",
        # Object occlusion chain / clean-signal lane (10)
        "object_filtered_mask", "object_precise_mask", "object_instance_mask",
        "object_geometry_visible_mask_257", "object_geometry_visible_source_257",
        "object_geometry_visible_instance_257", "object_contamination_mask_256",
        "object_instance_id_256", "object_roof_mask", "object_roof_confidence",
        # Minimap extras (3)
        "minimap_rgb_1024", "minimap_rgb_authored", "minimap_raw",
        # Texture artwork (1)
        "texture_png",
        # WDL presence grids (2)
        "wdl_outer_present", "wdl_inner_present",
        # Dropped by operator / redundant / alpha shadow (3)
        "mcsh", "raw_chunk", "shadow_mask",
    }
)


def validate_signal_classification() -> None:
    """Fail if the A12 tiers drift from the registry (single-authority guard)."""
    all_kinds = set(SIGNAL_SPECS)
    classified = REQUIRED_KINDS | DERIVED_OPTIONAL_KINDS | DEFERRED_KINDS
    if len(classified) != (
        len(REQUIRED_KINDS) + len(DERIVED_OPTIONAL_KINDS) + len(DEFERRED_KINDS)
    ):
        raise ValueError("A12 signal tiers overlap; each kind must be in exactly one")
    if classified != all_kinds:
        missing = sorted(all_kinds - classified)
        unknown = sorted(classified - all_kinds)
        raise ValueError(
            f"A12 signal tiers disagree with SIGNAL_SPECS: missing={missing}, unknown={unknown}"
        )


#: FR07 baseline (data-model §13). ``supported=False`` marks forms whose writer
#: lands in a later phase; they are registered now so addressing and the
#: verification gate can name them instead of guessing.
SIGNAL_SPECS: dict[str, SignalSpec] = {
    # 13.1 Terrain and geometry
    "mcvt": _chunkgrid("mcvt", "float32", (145,)),
    # MCNK +0x70 base height. MCVT is stored relative to it, so a rebuilt ADT that
    # drops this field shifts every chunk by its own base (T036 transfer fix).
    "base_height": _chunkgrid("base_height", "float32", (1,)),
    "mcnr": _chunkgrid("mcnr", "uint8", (MCNR_RAW_BYTES,)),
    "mcsh": _chunkgrid("mcsh", "uint8", (MCSH_RAW_BYTES,)),
    "height_257": _grid("height_257", "float32", (257, 257)),
    "ground_intent_height_257": _grid(
        "ground_intent_height_257", "float32", (257, 257), derivation="derived:ground-intent"
    ),
    "normal_xyz": _grid("normal_xyz", "float32", (257, 257, 3)),
    "normal_mask": _grid("normal_mask", "bool", (257, 257)),
    "mcnr_mask_257": _grid("mcnr_mask_257", "bool", (257, 257)),
    "mccv_rgb": _grid(
        "mccv_rgb",
        "uint8",
        (257, 257, 3),
        era_gate=(EraProfile.LK_MONOLITHIC, EraProfile.CATA_SPLIT),
        note="era-gated: absent pre-3.0 with reason=era_unavailable",
    ),
    "hole_mask_16": _grid("hole_mask_16", "uint16", (16, 16)),
    "mcnk_flags_16": _grid("mcnk_flags_16", "int32", (16, 16)),
    "area_id_16": _grid("area_id_16", "int32", (16, 16)),
    "wdt_flags": _grid("wdt_flags", "int32", (1,)),
    # MFBO flight bounds: two 3x3 int16 planes (min/max) stored as int32.
    "mfbo_flight_bounds": _grid("mfbo_flight_bounds", "int32", (2, 3, 3)),
    "signal_class": _grid("signal_class", "uint8", (16, 16), derivation="derived:signal-class"),
    "surviving_height_levels": _grid(
        "surviving_height_levels", "uint8", (16, 16), derivation="derived:surviving-height-levels"
    ),
    # 13.2 Textures and layers
    "mcly_texture_ids": _grid("mcly_texture_ids", "int32", (16, 16, 4)),
    "mcly_layer_mask": _grid("mcly_layer_mask", "float32", (16, 16, 4)),
    "mcly_tileset_ids": _grid("mcly_tileset_ids", "int32", (16, 16, 4)),
    "alpha_256": _grid("alpha_256", "float32", (256, 256, 4)),
    "mtex_texture_paths": _ragged_supported("mtex_texture_paths", "bytes"),
    "texture_png": _blob("texture_png"),
    # 13.3 Liquid
    "liquid_present": _chunkgrid("liquid_present", "uint8", (CELLS_PER_CHUNK,)),
    "liquid_height": _chunkgrid("liquid_height", "float32", (CELLS_PER_CHUNK,)),
    "liquid_type_256": _chunkgrid("liquid_type_256", "uint8", (CELLS_PER_CHUNK,)),
    # Multi-layer MH2O/MCLQ instances: one variable-length row per layer.
    "liquid_instances": _ragged_supported("liquid_instances", "bytes"),
    # 13.4 WDL
    "wdl_outer_17": _grid("wdl_outer_17", "float32", (17, 17)),
    "wdl_inner_16": _grid("wdl_inner_16", "float32", (16, 16)),
    "wdl_outer_present": _grid("wdl_outer_present", "bool", (17, 17)),
    "wdl_inner_present": _grid("wdl_inner_present", "bool", (16, 16)),
    # 13.5 Minimap
    "minimap_rgb": _grid("minimap_rgb", "uint8", (256, 256, 3)),
    "minimap_rgb_1024": _grid("minimap_rgb_1024", "uint8", (1024, 1024, 3)),
    "minimap_rgb_authored": _grid("minimap_rgb_authored", "uint8", (256, 256, 3)),
    "minimap_raw": _blob("minimap_raw"),
    # 13.6 Shadow and training-loss masks
    "shadow_mask": _grid("shadow_mask", "float32", (256, 256)),
    "terrain_shadow_256": _grid(
        "terrain_shadow_256", "float32", (256, 256), derivation="derived:shadow-from-mcsh"
    ),
    "weight_257": _grid("weight_257", "float32", (257, 257)),
    "terrain_valid_mask_257": _grid("terrain_valid_mask_257", "bool", (257, 257)),
    "object_presence_257": _grid("object_presence_257", "float32", (257, 257)),
    # 13.7 Objects and placements
    "mddf": _ragged_supported("mddf", "bytes"),
    "modf": _ragged_supported("modf", "bytes"),
    "mmdx": _ragged_supported("mmdx", "bytes"),
    "mwmo": _ragged_supported("mwmo", "bytes"),
    # Per-chunk MCRF refs: one variable-length row per chunk (doodad + WMO indices).
    "mcrf": _ragged_supported("mcrf", "bytes"),
    "mddf_mask": _grid("mddf_mask", "float32", (257, 257)),
    "modf_mask": _grid("modf_mask", "float32", (257, 257)),
    "object_filtered_mask": _grid("object_filtered_mask", "float32", (257, 257)),
    "object_precise_mask": _grid("object_precise_mask", "float32", (257, 257)),
    "object_mask": _grid("object_mask", "float32", (257, 257)),
    "object_instance_mask": _grid("object_instance_mask", "int32", (257, 257)),
    "object_geometry_visible_mask_257": _grid(
        "object_geometry_visible_mask_257", "float32", (257, 257)
    ),
    "object_geometry_visible_source_257": _grid(
        "object_geometry_visible_source_257", "uint8", (257, 257)
    ),
    "object_geometry_visible_instance_257": _grid(
        "object_geometry_visible_instance_257", "int32", (257, 257)
    ),
    "object_contamination_mask_256": _grid("object_contamination_mask_256", "float32", (256, 256)),
    "object_instance_id_256": _grid("object_instance_id_256", "uint16", (256, 256)),
    "object_roof_mask": _grid("object_roof_mask", "float32", (256, 256)),
    "object_roof_confidence": _grid("object_roof_confidence", "float32", (256, 256)),
    # 13.8 Era extras and raw custody
    "raw_chunk": _blob("raw_chunk"),
    # Raw custody is opt-in (an alpha WDT is ~750 MB) but the writer has landed:
    # blobs are stored as per-tile plain files under raw/<map>/<kind>/.
    "raw_adt": _blob_supported("raw_adt"),
    "raw_wdl": _blob_supported("raw_wdl"),
    "raw_wdt": _blob_supported("raw_wdt"),
    # PM4/MPRR rows: MPRL 24-byte rows, MPRR 4-byte rows (Titi's field layout).
    "pm4_mprr": _ragged_supported("pm4_mprr", "bytes"),
    "pm4_mprl": _ragged_supported("pm4_mprl", "bytes"),
    "pm4_provenance": _table("pm4_provenance"),
}

# Fail fast on registry/tier drift (A12 single-authority guard).
validate_signal_classification()

#: Kinds whose payload is a height field and therefore subject to the
#: finite/denormal/world-bound plausibility checks.
HEIGHT_KINDS: frozenset[str] = frozenset(
    {
        "mcvt",
        "base_height",
        "height_257",
        "ground_intent_height_257",
        "wdl_outer_17",
        "wdl_inner_16",
        "liquid_height",
    }
)

#: Kinds whose payload is a normal field.
NORMAL_KINDS: frozenset[str] = frozenset({"normal_xyz", "mcnr"})


def get_signal_spec(kind: str) -> SignalSpec:
    try:
        return SIGNAL_SPECS[kind]
    except KeyError as exc:
        raise KeyError(f"unknown signal kind {kind!r}; see data-model.md §13") from exc


def supported_kinds() -> tuple[str, ...]:
    return tuple(sorted(k for k, spec in SIGNAL_SPECS.items() if spec.supported))


def dtype_itemsize(dtype: str) -> int:
    import numpy as np

    return int(np.dtype(dtype).itemsize)


@dataclass(frozen=True)
class CatalogRow:
    """One stored signal object (T006 ``catalog.parquet`` row)."""

    build_id: str
    rev_id: str
    map: str
    tile_x: int
    tile_y: int
    chunk: int
    kind: str
    dtype: str
    shape: tuple[int, ...]
    payload_sha256: str
    source_path: str
    source_sha256: str
    era_profile: str
    derivation: str
    ingest_run_id: str
    present: bool = True
    area_id: int = -1
    mcnk_flags: int = -1
    liquid_type: int = -1
    absent_reason: str = ""

    def key(self) -> tuple[str, int, int, int, str]:
        return (self.map, self.tile_x, self.tile_y, self.chunk, self.kind)

    def as_dict(self) -> dict[str, Any]:
        return {
            "build_id": self.build_id,
            "rev_id": self.rev_id,
            "map": self.map,
            "tile_x": self.tile_x,
            "tile_y": self.tile_y,
            "chunk": self.chunk,
            "kind": self.kind,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "payload_sha256": self.payload_sha256,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "era_profile": self.era_profile,
            "derivation": self.derivation,
            "ingest_run_id": self.ingest_run_id,
            "present": self.present,
            "area_id": self.area_id,
            "mcnk_flags": self.mcnk_flags,
            "liquid_type": self.liquid_type,
            "absent_reason": self.absent_reason,
        }


CATALOG_COLUMNS: tuple[str, ...] = (
    "build_id",
    "rev_id",
    "map",
    "tile_x",
    "tile_y",
    "chunk",
    "kind",
    "dtype",
    "shape",
    "payload_sha256",
    "source_path",
    "source_sha256",
    "era_profile",
    "derivation",
    "ingest_run_id",
    "present",
    "area_id",
    "mcnk_flags",
    "liquid_type",
    "absent_reason",
)

REVISION_COLUMNS: tuple[str, ...] = (
    "rev_id",
    "build_id",
    "revision",
    "patch_identity",
    "client_root_fingerprint",
    "harvest_run_id",
    "state",
    "started_utc",
    "finished_utc",
    "wall_clock_s",
    "map_count",
    "tile_count",
    "chunk_count",
    "signal_kinds",
    "unavailable_signals",
    "schema_version",
)


@dataclass
class RevisionCounters:
    """In-memory accounting for one ingest run."""

    frames_read: int = 0
    objects_written: int = 0
    objects_skipped_unchanged: int = 0
    objects_failed: int = 0
    absent_recorded: int = 0
    maps: set[str] = field(default_factory=set)
    tiles: set[tuple[str, int, int]] = field(default_factory=set)
    chunks: set[tuple[str, int, int, int]] = field(default_factory=set)
    kinds: set[str] = field(default_factory=set)
    unavailable: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "frames_read": self.frames_read,
            "objects_written": self.objects_written,
            "objects_skipped_unchanged": self.objects_skipped_unchanged,
            "objects_failed": self.objects_failed,
            "absent_recorded": self.absent_recorded,
            "map_count": len(self.maps),
            "tile_count": len(self.tiles),
            "chunk_count": len(self.chunks),
            "signal_kinds": sorted(self.kinds),
            "unavailable_signals": [
                {"kind": kind, "reason": reason} for kind, reason in sorted(self.unavailable.items())
            ],
        }
