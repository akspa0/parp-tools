#!/usr/bin/env python3
"""Train the v318 WDL-to-ADT refiner (T015). Operator-owned execution.

Exports the best checkpoint to ONNX at the end so inference can run through
ONNX Runtime (CUDA EP with CPU fallback).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from harvester.v318.dataset import CorpusDataset
from harvester.v318.loss import refiner_loss
from harvester.v318.model import (
    IN_CHANNELS,
    MODEL_IDENTITY,
    RefinerConfig,
    RefinerUNet,
    build_input,
)
from harvester.v318.onnx_export import export_onnx


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--onnx-out", type=Path, default=None)
    args = parser.parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )

    dataset = CorpusDataset(args.corpus / "manifest.parquet", args.corpus)
    if len(dataset) == 0:
        raise SystemExit("no accepted corpus samples; nothing to train on")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    model = RefinerUNet(RefinerConfig(in_channels=IN_CHANNELS)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        total = 0.0
        for batch in loader:
            xs = np.stack([
                build_input({k: batch[k][i].numpy() for k in batch})
                for i in range(next(iter(batch.values())).shape[0])
            ])
            x = torch.from_numpy(xs).to(device)
            target = batch["signal_height_257"].unsqueeze(1).to(device)
            fan = batch["signal_wdl_outer_17"].new_zeros((target.shape[0], 1, 257, 257))
            outer = batch["signal_wdl_outer_17"]
            inner = batch["signal_wdl_inner_16"]
            # Build the fan on CPU from the WDL anchors.
            from harvester.v60.wdl_refiner import refine_heightmap
            fan_np = np.stack([
                refine_heightmap(outer[i].numpy().astype(np.float64), inner[i].numpy().astype(np.float64))
                for i in range(target.shape[0])
            ])
            fan = torch.from_numpy(fan_np).unsqueeze(1).to(device)
            outer = outer.to(device)
            inner = inner.to(device)
            pred = model(x)
            losses = refiner_loss(pred[:, 0:1], target, fan, outer, inner)
            optimizer.zero_grad()
            losses["total"].backward()
            optimizer.step()
            total += float(losses["total"].detach())
        mean = total / max(1, len(loader))
        history.append({"epoch": epoch + 1, "loss": mean})
        if mean < best:
            best = mean
            torch.save({"model": model.state_dict(), "identity": MODEL_IDENTITY, "epoch": epoch + 1}, args.out / "best.pt")
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(json.dumps({"epoch": epoch + 1, "loss": round(mean, 6), "best": round(best, 6)}))
    (args.out / "training_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if args.onnx_out is not None:
        meta = export_onnx(model.cpu(), args.onnx_out)
        (args.out / "onnx-export.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps({"onnx": meta}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
