import importlib.util

import pytest

from safetensorstomlx.errors import RemoteCodeError, UnsupportedModelError
from safetensorstomlx.routing import Backend, choose_route

HAS_VLM = importlib.util.find_spec("mlx_vlm") is not None
needs_vlm = pytest.mark.skipif(not HAS_VLM, reason="mlx-vlm not installed")


def test_llama_goes_to_mlx_lm():
    route = choose_route({"model_type": "llama"})
    assert route.backend is Backend.LM
    assert not route.multimodal and not route.text_only and route.note is None


def test_remapped_type_goes_to_mlx_lm():
    assert choose_route({"model_type": "mistral"}).backend is Backend.LM


def test_model_type_is_case_insensitive():
    assert choose_route({"model_type": "LLaMA"}).model_type == "llama"


def test_unknown_type():
    with pytest.raises(UnsupportedModelError, match="not supported"):
        choose_route({"model_type": "no_such_model_xyz"})


def test_omni_names_qwen3_omni():
    with pytest.raises(UnsupportedModelError, match="Qwen3-Omni"):
        choose_route({"model_type": "qwen2_5_omni"})


@pytest.mark.parametrize("config", [{}, {"model_type": ""}])
def test_missing_model_type(config):
    with pytest.raises(UnsupportedModelError, match="no model_type"):
        choose_route(config)


def test_model_file_refused_without_trust():
    with pytest.raises(RemoteCodeError, match="--trust-remote-code"):
        choose_route({"model_type": "llama", "model_file": "modeling.py"})


def test_model_file_allowed_with_trust():
    route = choose_route(
        {"model_type": "llama", "model_file": "modeling.py"}, trust_remote_code=True
    )
    assert route.backend is Backend.LM


def test_invalid_requested():
    with pytest.raises(ValueError, match="requested must be"):
        choose_route({"model_type": "llama"}, "bogus")


def test_lm_unsupported_requested():
    with pytest.raises(UnsupportedModelError, match="mlx-lm"):
        choose_route({"model_type": "no_such_model_xyz"}, "lm")


@needs_vlm
def test_multimodal_goes_to_vlm_in_auto():
    route = choose_route({"model_type": "qwen2_5_vl", "vision_config": {}})
    assert route.backend is Backend.VLM
    assert route.multimodal and not route.text_only


@needs_vlm
def test_multimodal_text_only_route_with_lm_requested():
    route = choose_route({"model_type": "qwen2_5_vl", "vision_config": {}}, "lm")
    assert route.backend is Backend.LM
    assert route.multimodal and route.text_only
    assert route.note and "text part" in route.note


@needs_vlm
def test_vlm_requested_unsupported():
    with pytest.raises(UnsupportedModelError, match="mlx-vlm"):
        choose_route({"model_type": "no_such_model_xyz"}, "vlm")


def test_vlm_requested_when_not_installed(monkeypatch):
    monkeypatch.setattr("safetensorstomlx.routing.mlx_vlm_installed", lambda: False)
    with pytest.raises(UnsupportedModelError, match="not installed"):
        choose_route({"model_type": "llama"}, "vlm")


def test_multimodal_without_vlm_falls_back_to_text_only(monkeypatch):
    monkeypatch.setattr("safetensorstomlx.routing.mlx_vlm_installed", lambda: False)
    route = choose_route({"model_type": "llama", "vision_config": {}})
    assert route.backend is Backend.LM
    assert route.text_only
    assert route.note and "not installed" in route.note


def test_dotted_model_type_is_not_imported():
    from safetensorstomlx.routing import mlx_lm_supports, mlx_vlm_supports

    config = {"model_type": "llama.evil"}
    assert mlx_lm_supports(config) is False
    assert mlx_vlm_supports(config) is False
