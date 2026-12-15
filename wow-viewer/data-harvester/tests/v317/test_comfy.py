"""T013 ComfyUI adapter tests (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from harvester.v317.comfy import (
    ComfyClient,
    ComfyUnavailableError,
    load_workflow,
    substitute,
)

WORKFLOW = Path(__file__).resolve().parents[2] / "workflows" / "depthanything_v2.json"


def test_substitute_preserves_types_and_embedded_strings():
    workflow = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "{{image}}"}},
        "2": {
            "class_type": "DepthAnythingV2Preprocessor",
            "inputs": {"image": ["1", 0], "ckpt_name": "{{ckpt_name}}", "resolution": "{{resolution}}"},
        },
        "3": {"class_type": "SaveImage", "inputs": {"filename_prefix": "spec317_{{tag}}"}},
    }
    result = substitute(
        workflow,
        {"image": "uploaded.png", "ckpt_name": "depth_anything_v2_vitl.pth", "resolution": 512, "tag": "a"},
    )
    assert result["1"]["inputs"]["image"] == "uploaded.png"
    assert result["2"]["inputs"]["resolution"] == 512
    assert isinstance(result["2"]["inputs"]["resolution"], int)
    assert result["3"]["inputs"]["filename_prefix"] == "spec317_a"
    # the source workflow is untouched
    assert workflow["2"]["inputs"]["resolution"] == "{{resolution}}"


def test_substitute_rejects_a_missing_placeholder():
    with pytest.raises(KeyError, match="ckpt_name"):
        substitute({"1": {"inputs": {"ckpt_name": "{{ckpt_name}}"}}}, {})


def test_repo_workflow_loads_and_uses_the_verified_node():
    workflow = load_workflow(WORKFLOW)
    classes = {node["class_type"] for node in workflow.values()}
    assert "DepthAnythingV2Preprocessor" in classes
    assert "LoadImage" in classes
    assert "SaveImage" in classes


def test_qwen_image_2_1_inpaint_workflow_loads():
    path = Path(__file__).resolve().parents[2] / "workflows" / "qwen_image_2_1_inpaint.json"
    workflow = load_workflow(path)
    classes = {node["class_type"] for node in workflow.values()}
    assert "TextEncodeQwenImage21" in classes
    assert "QwenImage21Cache" in classes
    assert "ImageCompositeMasked" in classes
    assert "qwen_image_2.1_int8_convrot.safetensors" in str(workflow)
    assert "qwen_image_edit" not in str(workflow)
    filled = substitute(workflow, {"image": "a.png", "mask": "m.png", "prompt": "fill"})
    assert filled["4"]["inputs"]["image"] == "a.png"
    assert filled["5"]["inputs"]["image"] == "m.png"
    assert filled["9"]["inputs"]["prompt"] == "fill"


def test_unreachable_endpoint_raises_comfy_unavailable():
    client = ComfyClient("http://localhost:1", timeout=1.0)
    with pytest.raises(ComfyUnavailableError):
        client.health()


def test_depth_map_cache_avoids_a_second_gpu_call(tmp_path):
    import numpy as np
    from PIL import Image

    from harvester.v317.comfy import ComfyRun

    minimap = tmp_path / "development_0_0.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(minimap)
    workflow = {"1": {"class_type": "LoadImage", "inputs": {"image": "{{image}}"}}}
    client = ComfyClient("http://localhost:1", cache_dir=tmp_path / "cache")
    calls: list[object] = []

    def fake_run(workflow, *, image_path=None, mapping=None, timeout=None):
        calls.append(image_path)
        return ComfyRun("prompt", [np.full((4, 4, 3), 128, dtype=np.uint8)])

    client.run = fake_run  # type: ignore[method-assign]
    first = client.depth_map(minimap, workflow, ckpt_name="c.pth", resolution=512)
    second = client.depth_map(minimap, workflow, ckpt_name="c.pth", resolution=512)

    assert len(calls) == 1
    assert first.dtype == np.float32
    assert np.array_equal(first, second)
