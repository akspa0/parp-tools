"""Embedding index and exact search (Spec 316 Phase 5, T022–T025).

The index is a Zarr v3 ``float32 [N, D]`` array of L2-normalized vectors plus a
Parquet row table keyed by ``(model_key, unit, address)``. Search is exact
brute-force dot product, so a cold process restart returns identical results.

The real Gemma embedding model and its fine-tune lane are operator-owned (T024).
This module ships the index/query machinery and a deterministic pattern-vector
fallback used to prove the path; the fallback is never presented as a model
embedding.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tensorstore as ts

from .contracts import SCHEMA_VERSION
from .plainfile import PlainZarrArray

UNITS = ("cell-shape", "tile-shape", "texture-descriptor", "minimap-descriptor")
DEFAULT_DIM = 256


@dataclass(frozen=True)
class EmbeddingEntry:
    row: int
    unit: str
    address: str
    model_id: str
    model_revision: str
    finetune_run_id: str
    dim: int
    pattern_sha256: str
    embed_run_id: str


def model_key(model_id: str, model_revision: str, finetune_run_id: str = "") -> str:
    """Canonical ``model@revision#finetune_run`` key."""
    if not model_id or not model_revision:
        raise ValueError("model_id and model_revision are required")
    return f"{model_id}@{model_revision}#{finetune_run_id}"


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(values))
    if norm <= 0.0:
        return values
    return (values / norm).astype(np.float32)


def pattern_vector(values: np.ndarray, dim: int = DEFAULT_DIM) -> np.ndarray:
    """Deterministic block-averaged descriptor (fallback, not a model embedding)."""
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    if flat.size == 0:
        return np.zeros(dim, dtype=np.float32)
    if flat.size >= dim:
        block = flat.size // dim
        trimmed = flat[: block * dim].reshape(dim, block).mean(axis=1)
    else:
        trimmed = np.zeros(dim, dtype=np.float32)
        trimmed[: flat.size] = flat
    return l2_normalize(trimmed)


def _safe_dir(key: str) -> str:
    """Filesystem-safe directory name for a canonical model key."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", key)


def _index_dir(archive: Path, key: str) -> Path:
    return archive / "embeddings" / _safe_dir(key)


def _open_vectors(path: Path, rows: int, dim: int) -> Any:
    spec = {
        "driver": "zarr3",
        "kvstore": {"driver": "file", "path": path.as_posix() + "/"},
        "metadata": {
            "shape": [rows, dim],
            "chunk_grid": {
                "name": "regular",
                "configuration": {"chunk_shape": [min(64, max(1, rows)), dim]},
            },
            "data_type": "float32",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": {"schema_version": SCHEMA_VERSION},
        },
    }
    return ts.open(spec, create=True, open=True).result()


def build_index(
    archive: Path | str,
    key: str,
    unit: str,
    entries: Iterable[tuple[str, np.ndarray]],
    *,
    model_id: str,
    model_revision: str,
    finetune_run_id: str = "",
    embed_run_id: str = "",
) -> dict[str, Any]:
    """Write ``embeddings/<key>/vectors`` and ``index.parquet``."""
    if unit not in UNITS:
        raise ValueError(f"unknown unit {unit!r}; expected one of {UNITS}")
    root = Path(archive).resolve()
    target = _index_dir(root, key)
    target.mkdir(parents=True, exist_ok=True)
    rows: list[EmbeddingEntry] = []
    vectors: list[np.ndarray] = []
    for address, vector in entries:
        normalized = l2_normalize(vector)
        rows.append(
            EmbeddingEntry(
                row=len(rows),
                unit=unit,
                address=address,
                model_id=model_id,
                model_revision=model_revision,
                finetune_run_id=finetune_run_id,
                dim=int(normalized.size),
                pattern_sha256=hashlib.sha256(normalized.tobytes()).hexdigest(),
                embed_run_id=embed_run_id,
            )
        )
        vectors.append(normalized)
    if not vectors:
        raise ValueError("cannot build an empty embedding index")
    dim = int(vectors[0].size)
    if any(v.size != dim for v in vectors):
        raise ValueError("all vectors must share one dimension")
    matrix = np.stack(vectors).astype(np.float32)
    array = _open_vectors(target / "vectors", matrix.shape[0], dim)
    array.write(matrix).result()

    schema = pa.schema(
        [
            ("row", pa.int32()),
            ("unit", pa.string()),
            ("address", pa.string()),
            ("model_id", pa.string()),
            ("model_revision", pa.string()),
            ("finetune_run_id", pa.string()),
            ("dim", pa.int32()),
            ("pattern_sha256", pa.string()),
            ("embed_run_id", pa.string()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist([r.__dict__ for r in rows], schema=schema),
        target / "index.parquet",
    )
    meta = {
        "model_key": key,
        "unit": unit,
        "rows": len(rows),
        "dim": dim,
        "model_id": model_id,
        "model_revision": model_revision,
        "finetune_run_id": finetune_run_id,
        "embed_run_id": embed_run_id,
        "schema_version": SCHEMA_VERSION,
    }
    (target / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_index(archive: Path | str, key: str) -> tuple[np.ndarray, list[EmbeddingEntry]]:
    target = _index_dir(Path(archive).resolve(), key)
    index_path = target / "index.parquet"
    if not index_path.exists():
        raise FileNotFoundError(f"no embedding index at {index_path}")
    rows = pq.read_table(index_path).to_pylist()
    entries = [EmbeddingEntry(**row) for row in rows]
    array = PlainZarrArray(target / "vectors")
    matrix = array.read_region((0, 0), (len(entries), entries[0].dim))
    return np.asarray(matrix, dtype=np.float32), entries


def search(
    archive: Path | str,
    key: str,
    unit: str,
    query_vector: np.ndarray,
    *,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Exact brute-force cosine search over one model space and unit."""
    matrix, entries = load_index(archive, key)
    query = l2_normalize(query_vector)
    if query.size != matrix.shape[1]:
        raise ValueError(
            f"query dim {query.size} != index dim {matrix.shape[1]}"
        )
    scores = matrix @ query
    order = np.argsort(-scores)[: max(1, top_k)]
    results = []
    for rank, index in enumerate(order, start=1):
        entry = entries[int(index)]
        if entry.unit != unit:
            continue
        results.append(
            {
                "rank": rank,
                "address": entry.address,
                "unit": entry.unit,
                "score": float(scores[int(index)]),
                "authority": "suggestion",
                "model_key": key,
            }
        )
    return results


def benchmark(
    archive: Path | str, key: str, unit: str, queries: list[np.ndarray], *, top_k: int = 20
) -> dict[str, Any]:
    """Measure warm query latency and prove cold-restart determinism (T025)."""
    latencies = []
    first = None
    for query in queries:
        started = time.perf_counter()
        result = search(archive, key, unit, query, top_k=top_k)
        latencies.append(time.perf_counter() - started)
        if first is None:
            first = result
    # Cold restart: reload the index from disk and repeat the first query.
    cold = search(archive, key, unit, queries[0], top_k=top_k)
    return {
        "queries": len(queries),
        "p95_s": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "max_s": float(max(latencies)) if latencies else 0.0,
        "cold_restart_identical": cold == first,
        "top_k": top_k,
    }
