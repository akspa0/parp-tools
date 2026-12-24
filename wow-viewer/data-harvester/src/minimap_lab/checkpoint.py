"""Device/AMP setup, EMA shadow weights, atomic checkpoint I/O, RNG state, and metrics history."""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

CHECKPOINT_VERSION = 1


class ModelEMA:
    """Float32 exponential moving average shadow copy with step warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.module = copy.deepcopy(model).float()
        self.module.eval()
        for param in self.module.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for ema_p, src_p in zip(self.module.parameters(), model.parameters(), strict=True):
            ema_p.mul_(d).add_(src_p.detach().float(), alpha=1.0 - d)
        for ema_b, src_b in zip(self.module.buffers(), model.buffers(), strict=True):
            ema_b.copy_(src_b.detach())

    def state_dict(self) -> dict[str, Any]:
        return self.module.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.module.load_state_dict(state_dict)


def resolve_device(device_spec: str) -> torch.device:
    """Resolve and announce target execution device; fail loudly if CUDA requested but absent."""
    spec = device_spec.lower().strip()
    if spec == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Requested --device cuda, but torch.cuda.is_available() is False. "
                f"PyTorch {torch.__version__} (CUDA build: {torch.version.cuda})."
            )
        device = torch.device("cuda")
    elif spec == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif spec == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError(f"Unsupported device={device_spec!r}; expected 'auto', 'cuda', or 'cpu'.")

    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        vram_gb = props.total_memory / (1024**3)
        print(
            f"[minimap_lab] Device: CUDA ({props.name}, {vram_gb:.1f} GB VRAM) | "
            f"PyTorch {torch.__version__} | CUDA {torch.version.cuda}"
        )
    else:
        print(
            f"[minimap_lab] Device: CPU | PyTorch {torch.__version__} | "
            f"CUDA available: {torch.cuda.is_available()}"
        )
    return device


def resolve_amp(
    device: torch.device,
    no_amp: bool,
    amp_mode: str = "auto",
) -> tuple[torch.dtype | None, torch.amp.GradScaler | None]:
    """Select AMP precision on CUDA ('auto' -> fp16+GradScaler, 'bf16', 'fp16', or 'none')."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    mode = "none" if no_amp else amp_mode.lower().strip()
    if mode == "none" or device.type != "cuda":
        return None, None
    if mode == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Requested --amp bf16, but this CUDA device does not support bfloat16.")
        return torch.bfloat16, None
    if mode in ("auto", "fp16"):
        return torch.float16, torch.amp.GradScaler("cuda")
    raise ValueError(f"Unsupported amp_mode={amp_mode!r}; expected 'auto', 'fp16', 'bf16', or 'none'.")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _as_cpu_byte_tensor(value: Any) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    return tensor.detach().to(device="cpu", dtype=torch.uint8).contiguous()


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(_as_cpu_byte_tensor(state["torch_cpu"]))
    if "torch_cuda" in state and torch.cuda.is_available():
        try:
            cuda_states = [_as_cpu_byte_tensor(s) for s in state["torch_cuda"]]
            torch.cuda.set_rng_state_all(cuda_states)
        except RuntimeError:
            pass


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def atomic_json_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    last_epoch: int = -1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup + cosine decay LR schedule supporting resume epoch extension."""
    total = max(int(total_epochs), 1)
    warmup = max(0, min(int(warmup_epochs), total - 1))

    def lr_lambda(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return 0.1 + 0.9 * (float(epoch_idx + 1) / float(warmup))
        denom = max(total - warmup, 1)
        progress = min(max(float(epoch_idx - warmup) / float(denom), 0.0), 1.0)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=last_epoch)


def load_existing_history(jsonl_path: Path, max_epoch: int) -> list[dict[str, Any]]:
    if not jsonl_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and int(row.get("epoch", 0)) <= max_epoch:
            rows.append(row)
    rows.sort(key=lambda r: int(r["epoch"]))
    return rows


def write_history(rows: list[dict[str, Any]], jsonl_path: Path, csv_path: Path) -> None:
    jsonl_tmp = jsonl_path.with_name(jsonl_path.name + ".tmp")
    jsonl_tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    os.replace(jsonl_tmp, jsonl_path)

    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    csv_tmp = csv_path.with_name(csv_path.name + ".tmp")
    with csv_tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(csv_tmp, csv_path)


def resolve_resume_path(out_dir: Path, resume: str | None) -> Path | None:
    if not resume:
        return None
    if resume == "auto":
        candidate = out_dir / "last.pt"
        return candidate if candidate.is_file() else None
    path = Path(resume)
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    return path
