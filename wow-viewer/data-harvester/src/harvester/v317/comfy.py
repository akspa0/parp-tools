"""ComfyUI adapter for Spec 317 (T013).

A thin layer over :class:`harvester.v60.comfyui_orchestrator.ComfyUIOrchestrator`: it loads a versioned
workflow JSON, substitutes typed placeholders, uploads the minimap, runs the prompt and returns the
output images as numpy arrays. Connection and execution failures become :class:`ComfyUnavailableError` so
the caller can record ``depth_unavailable`` instead of fabricating a field.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from harvester.v60.comfyui_orchestrator import (
    ComfyUIConnectionError,
    ComfyUIError,
    ComfyUIOrchestrator,
)

PLACEHOLDER = re.compile(r"^\{\{([A-Za-z0-9_]+)\}\}$")
EMBEDDED = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")


class ComfyUnavailableError(RuntimeError):
    """The ComfyUI endpoint is unreachable or the workflow failed."""


@dataclass(frozen=True)
class ComfyRun:
    prompt_id: str
    images: list[np.ndarray]


def load_workflow(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"workflow is empty or not an object: {path}")
    return payload


def substitute(workflow: dict[str, Any], mapping: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy the workflow and replace ``{{key}}`` placeholders.

    A value that is exactly ``{{key}}`` is replaced by the mapped value with its type preserved
    (so an INT input stays an int). Embedded placeholders are replaced as strings.
    """

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: walk(item) for key, item in value.items()}
        if isinstance(value, list):
            return [walk(item) for item in value]
        if isinstance(value, str):
            exact = PLACEHOLDER.match(value)
            if exact:
                key = exact.group(1)
                if key not in mapping:
                    raise KeyError(f"workflow placeholder {{{{{key}}}}} has no value")
                return mapping[key]
            return EMBEDDED.sub(
                lambda match: str(mapping.get(match.group(1), match.group(0))), value
            )
        return value

    return walk(copy.deepcopy(workflow))


class ComfyClient:
    """Run a workflow and return its images."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 180.0,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._orchestrator = ComfyUIOrchestrator(self.base_url)

    def health(self) -> dict[str, Any]:
        try:
            return self._orchestrator.check_health()
        except ComfyUIConnectionError as error:
            raise ComfyUnavailableError(str(error)) from error

    def object_info(self, node_class: str | None = None) -> dict[str, Any]:
        try:
            return self._orchestrator.get_object_info(node_class)
        except ComfyUIConnectionError as error:
            raise ComfyUnavailableError(str(error)) from error

    def run(
        self,
        workflow: dict[str, Any],
        *,
        image_path: str | Path | None = None,
        mapping: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> ComfyRun:
        values: dict[str, Any] = dict(mapping or {})
        if image_path is not None:
            try:
                values["image"] = self._orchestrator.upload_image(image_path)
            except (ComfyUIConnectionError, FileNotFoundError) as error:
                raise ComfyUnavailableError(str(error)) from error
        prompt = substitute(workflow, values)
        try:
            prompt_id = self._orchestrator.queue_prompt(prompt)
            history = self._orchestrator.wait_for_completion(
                prompt_id, timeout_seconds=timeout or self.timeout
            )
        except (ComfyUIConnectionError, ComfyUIError, TimeoutError) as error:
            raise ComfyUnavailableError(str(error)) from error

        images: list[np.ndarray] = []
        for node_output in (history.get("outputs") or {}).values():
            for image in node_output.get("images", []) or []:
                raw = self._orchestrator.get_output_image(
                    image["filename"],
                    image.get("subfolder", ""),
                    image.get("type", "output"),
                )
                images.append(np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")))
        return ComfyRun(prompt_id, images)

    def depth_map(
        self,
        minimap_path: str | Path,
        workflow: dict[str, Any],
        *,
        ckpt_name: str,
        resolution: int,
        timeout: float | None = None,
    ) -> np.ndarray:
        """Run the depth workflow and return a float32 grayscale map in ``[0, 1]``.

        With ``cache_dir`` set, the map is cached by (minimap bytes, checkpoint, resolution,
        workflow) so the WDL stage and the height stage - and any re-run - pay for the GPU once.
        """
        cache_path = self._depth_cache_path(minimap_path, workflow, ckpt_name, resolution)
        if cache_path is not None and cache_path.exists():
            return np.load(cache_path, allow_pickle=False)

        run = self.run(
            workflow,
            image_path=minimap_path,
            mapping={"ckpt_name": ckpt_name, "resolution": int(resolution)},
            timeout=timeout,
        )
        if not run.images:
            raise ComfyUnavailableError("depth workflow produced no image")
        rgb = run.images[0].astype(np.float32) / 255.0
        depth = np.ascontiguousarray(rgb.mean(axis=2), dtype=np.float32)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, depth)
        return depth

    def _depth_cache_path(
        self,
        minimap_path: str | Path,
        workflow: dict[str, Any],
        ckpt_name: str,
        resolution: int,
    ) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256()
        digest.update(Path(minimap_path).read_bytes())
        digest.update(str(ckpt_name).encode("utf-8"))
        digest.update(str(int(resolution)).encode("utf-8"))
        digest.update(json.dumps(workflow, sort_keys=True).encode("utf-8"))
        return self.cache_dir / f"{digest.hexdigest()[:32]}.npy"

    def inpaint(
        self,
        image_path: str | Path,
        mask_path: str | Path,
        workflow: dict[str, Any],
        *,
        prompt: str,
        timeout: float | None = None,
    ) -> np.ndarray:
        """Run an edit-model inpaint workflow and return the composited RGB image.

        The workflow uploads both the image and the mask, edits the image with the
        edit model, and composites the result back through the mask
        (``ImageCompositeMasked``). The first output image is returned as ``HxWx3``
        uint8-valued float32.
        """
        try:
            values = {
                "image": self._orchestrator.upload_image(image_path),
                "mask": self._orchestrator.upload_image(mask_path),
                "prompt": prompt,
            }
        except (ComfyUIConnectionError, FileNotFoundError) as error:
            raise ComfyUnavailableError(str(error)) from error
        prompt_graph = substitute(workflow, values)
        try:
            prompt_id = self._orchestrator.queue_prompt(prompt_graph)
            history = self._orchestrator.wait_for_completion(
                prompt_id, timeout_seconds=timeout or self.timeout
            )
        except (ComfyUIConnectionError, ComfyUIError, TimeoutError) as error:
            raise ComfyUnavailableError(str(error)) from error

        for node_output in (history.get("outputs") or {}).values():
            for image in node_output.get("images", []) or []:
                raw = self._orchestrator.get_output_image(
                    image["filename"],
                    image.get("subfolder", ""),
                    image.get("type", "output"),
                )
                return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.float32)
        raise ComfyUnavailableError("inpaint workflow produced no image")
