"""Model identity for Spec 317 (T007).

Every estimate records which model produced it: the family, the checkpoint hash
and, for a ComfyUI workflow, the workflow hash and node class. A fine-tune adds
the dataset digest, hyperparameters and adapter hash.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class ModelIdentityError(ValueError):
    """A model identity is incomplete or inconsistent."""


class ModelFamily(StrEnum):
    DEPTH_ANYTHING_COMFYUI = "depthanything-v2-comfyui"
    DEPTH_ANYTHING_INPROCESS = "depthanything-v2-inprocess"
    SAM31_TEXT = "sam-3.1-text"
    SAM31_COMFYUI = "sam-3.1-comfyui"
    VLM_QWEN4 = "vlm-qwen4"


COMFYUI_FAMILIES = frozenset(
    {ModelFamily.DEPTH_ANYTHING_COMFYUI, ModelFamily.SAM31_COMFYUI}
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_key_for(
    model_id: str,
    revision: str = "",
    finetune_run: str = "",
) -> str:
    """Canonical ``model@revision#finetune_run`` key."""
    if not model_id.strip():
        raise ModelIdentityError("model_id must not be empty")
    key = model_id.strip()
    if revision.strip():
        key = f"{key}@{revision.strip()}"
    if finetune_run.strip():
        key = f"{key}#{finetune_run.strip()}"
    return key


@dataclass(frozen=True)
class ModelIdentity:
    model_key: str
    family: ModelFamily
    checkpoint_sha256: str
    workflow_sha256: str | None = None
    node_class: str | None = None
    dataset_digest: str | None = None
    hyperparameters: dict[str, Any] | None = field(default=None)
    adapter_sha256: str | None = None

    def validate(self) -> None:
        if not self.model_key.strip():
            raise ModelIdentityError("model_key must not be empty")
        if not self.checkpoint_sha256.strip():
            raise ModelIdentityError("checkpoint_sha256 must not be empty")
        if self.family in COMFYUI_FAMILIES:
            if not (self.workflow_sha256 or "").strip():
                raise ModelIdentityError("workflow_sha256 is required for a ComfyUI family")
            if not (self.node_class or "").strip():
                raise ModelIdentityError("node_class is required for a ComfyUI family")
        if "#" in self.model_key:
            missing = [
                name
                for name, value in (
                    ("dataset_digest", self.dataset_digest),
                    ("hyperparameters", self.hyperparameters),
                    ("adapter_sha256", self.adapter_sha256),
                )
                if not value
            ]
            if missing:
                raise ModelIdentityError(
                    "a fine-tune identity is missing " + ", ".join(missing)
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "family": str(self.family),
            "checkpoint_sha256": self.checkpoint_sha256,
            "workflow_sha256": self.workflow_sha256,
            "node_class": self.node_class,
            "dataset_digest": self.dataset_digest,
            "hyperparameters": self.hyperparameters,
            "adapter_sha256": self.adapter_sha256,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModelIdentity:
        identity = cls(
            model_key=str(payload["model_key"]),
            family=ModelFamily(str(payload["family"])),
            checkpoint_sha256=str(payload["checkpoint_sha256"]),
            workflow_sha256=payload.get("workflow_sha256"),
            node_class=payload.get("node_class"),
            dataset_digest=payload.get("dataset_digest"),
            hyperparameters=payload.get("hyperparameters"),
            adapter_sha256=payload.get("adapter_sha256"),
        )
        identity.validate()
        return identity
