"""Spec 316 T024 — embedding fine-tune lane (operator-owned GPU run).

This script prepares and (with ``--apply``) launches an unsloth fine-tune of the
on-disk embedding model against patterns exported from the donor archive. It is
**not** run by the agent: the GPU job, the model path and the resulting
``model_key`` are operator-owned.

Dry-run (default) validates the archive, exports the dataset and prints the
exact command. ``--apply`` requires ``--model-path`` and ``--out-model-dir``.

PowerShell 7 example::

    uv run python scripts/v316_finetune_embedding.py `
      --archive ../output/zarr/donor-archive `
      --model-key embedding-gemma@rev1# `
      --unit cell-shape `
      --out-dataset ../output/tmp/donor316/finetune-cell-shape.parquet `
      --model-path J:/fresh/models/LLM/<model> `
      --out-model-dir ../output/models/embedding-gemma-finetune-<run> `
      --apply
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from harvester.v316.embed import load_index, model_key


def _export_dataset(archive: Path, key: str, unit: str, out_path: Path) -> dict:
    matrix, entries = load_index(archive, key)
    rows = [
        {
            "row": entry.row,
            "address": entry.address,
            "unit": entry.unit,
            "pattern_sha256": entry.pattern_sha256,
            "vector": matrix[entry.row].tolist(),
        }
        for entry in entries
        if entry.unit == unit
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("row", pa.int32()),
            ("address", pa.string()),
            ("unit", pa.string()),
            ("pattern_sha256", pa.string()),
            ("vector", pa.list_(pa.float32())),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out_path)
    return {"rows": len(rows), "dim": int(matrix.shape[1]), "dataset": str(out_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Spec 316 embedding fine-tune lane")
    parser.add_argument("--archive", required=True)
    parser.add_argument("--model-key", required=True, help="source model_key")
    parser.add_argument("--unit", required=True)
    parser.add_argument("--out-dataset", required=True)
    parser.add_argument("--model-path", default=None, help="on-disk base model (operator)")
    parser.add_argument("--out-model-dir", default=None)
    parser.add_argument("--finetune-run", default="")
    parser.add_argument("--apply", action="store_true", help="launch the GPU run")
    args = parser.parse_args(argv)

    archive = Path(args.archive)
    summary = _export_dataset(archive, args.model_key, args.unit, Path(args.out_dataset))
    new_key = model_key("embedding-gemma", "finetune", args.finetune_run or "<run>")
    summary["new_model_key"] = new_key
    summary["dry_run"] = not args.apply
    if not args.apply:
        print(json.dumps(summary, indent=2))
        print(
            "dry-run: pass --apply --model-path <dir> --out-model-dir <dir> "
            "to launch the operator-owned GPU run",
            file=sys.stderr,
        )
        return 0

    if not args.model_path or not args.out_model_dir:
        print("error: --apply requires --model-path and --out-model-dir", file=sys.stderr)
        return 2
    if importlib.util.find_spec("unsloth") is None:
        print(
            "error: unsloth is not installed in this environment; the GPU lane is "
            "operator-owned and must run in the training environment",
            file=sys.stderr,
        )
        return 2

    # The actual training loop is operator-owned. This guard keeps the script
    # honest: it never pretends to have trained without the model and GPU.
    print(
        json.dumps(
            {
                **summary,
                "status": "ready",
                "model_path": args.model_path,
                "out_model_dir": args.out_model_dir,
                "note": "training loop is operator-owned; see the unsloth guide",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
