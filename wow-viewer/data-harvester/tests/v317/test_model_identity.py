"""T007 model-identity tests."""

from __future__ import annotations

import pytest

from harvester.v317.model_identity import (
    ModelFamily,
    ModelIdentity,
    ModelIdentityError,
    file_sha256,
    model_key_for,
)


def test_model_key_format():
    assert model_key_for("depthanything-v2", "vitl") == "depthanything-v2@vitl"
    assert model_key_for("depthanything-v2", "vitl", "run7") == "depthanything-v2@vitl#run7"
    with pytest.raises(ModelIdentityError):
        model_key_for("   ")


def test_comfyui_family_requires_workflow_and_node():
    identity = ModelIdentity(
        model_key="depthanything-v2-comfyui@vitl",
        family=ModelFamily.DEPTH_ANYTHING_COMFYUI,
        checkpoint_sha256="a" * 64,
    )
    with pytest.raises(ModelIdentityError, match="workflow_sha256"):
        identity.validate()
    identity = ModelIdentity(
        model_key="depthanything-v2-comfyui@vitl",
        family=ModelFamily.DEPTH_ANYTHING_COMFYUI,
        checkpoint_sha256="a" * 64,
        workflow_sha256="b" * 64,
        node_class="DepthAnythingV2Preprocessor",
    )
    identity.validate()


def test_finetune_requires_dataset_hyperparameters_and_adapter():
    identity = ModelIdentity(
        model_key="depthanything-v2-comfyui@vitl#run7",
        family=ModelFamily.DEPTH_ANYTHING_COMFYUI,
        checkpoint_sha256="a" * 64,
        workflow_sha256="b" * 64,
        node_class="DepthAnythingV2Preprocessor",
    )
    with pytest.raises(ModelIdentityError, match="dataset_digest"):
        identity.validate()


def test_round_trip_dict():
    identity = ModelIdentity(
        model_key="sam-3.1-text@multiplex",
        family=ModelFamily.SAM31_TEXT,
        checkpoint_sha256="c" * 64,
    )
    identity.validate()
    assert ModelIdentity.from_dict(identity.to_dict()) == identity


def test_file_sha256(tmp_path):
    path = tmp_path / "checkpoint.bin"
    path.write_bytes(b"spec317")
    assert file_sha256(path) == file_sha256(path)
    assert len(file_sha256(path)) == 64
