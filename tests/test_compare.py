import json

import pytest

import safetensorstomlx.compare as compare_mod
from safetensorstomlx.compare import compare, comparison_json, render_comparison
from safetensorstomlx.errors import OutputExistsError

FAST = {"seq_len": 32, "prompt_tokens": 16, "generation_tokens": 4}


@pytest.fixture(scope="module")
def eval_small(eval_file, tmp_path_factory):
    f = tmp_path_factory.mktemp("cmp-eval") / "small.txt"
    f.write_text(eval_file.read_text()[:1500])
    return f


@pytest.fixture(scope="module")
def full_run(tiny_model, eval_small, tmp_path_factory):
    out = tmp_path_factory.mktemp("cmp-out")
    result = compare(str(tiny_model), out, ["none", "q4"], eval_text=eval_small, **FAST)
    return out, result


def test_reports_written(full_run):
    out, result = full_run
    md = (out / "report.md").read_text()
    data = json.loads((out / "report.json").read_text())
    assert "| none |" in md and "| q4 |" in md
    assert "baseline" in md
    assert data["source"] == result.source
    assert [o["preset"] for o in data["outcomes"]] == ["none", "q4"]
    assert all(o["status"] == "measured" for o in data["outcomes"])
    assert data["outcomes"][0]["measurement"]["perplexity"] > 1
    assert data["settings"] == FAST
    assert data["eval_text"] == "small.txt"


def test_models_kept_by_default(full_run):
    out, result = full_run
    assert (out / "none" / "model.safetensors").exists()
    assert (out / "q4" / "model.safetensors").exists()
    assert result.baseline is not None
    assert len(result.measured) == 2


def test_quantised_smaller_than_baseline(full_run):
    _, result = full_run
    sizes = {o.preset.name: o.measurement.nbytes for o in result.measured}
    assert sizes["q4"] < sizes["none"]


def test_estimates_match_converted_total_size(full_run):
    out, result = full_run
    for o in result.measured:
        index = json.loads((out / o.preset.name / "model.safetensors.index.json").read_text())
        assert o.estimate.nbytes == index["metadata"]["total_size"]


def test_render_and_json_roundtrip(full_run):
    _, result = full_run
    assert render_comparison(result).startswith("# Quantisation comparison")
    json.dumps(comparison_json(result))


def test_skipped_when_memory_budget_tiny(tiny_model, tmp_path, eval_small, monkeypatch):
    monkeypatch.setattr(compare_mod, "memory_budget", lambda: (1000, 2000))
    result = compare(str(tiny_model), tmp_path, ["none"], eval_text=eval_small, **FAST)
    (o,) = result.outcomes
    assert o.status == "skipped"
    assert "working set" in o.reason
    assert not (tmp_path / "none").exists()
    assert "No preset was measured" in (tmp_path / "report.md").read_text()
    data = json.loads((tmp_path / "report.json").read_text())
    assert data["outcomes"][0]["status"] == "skipped"


def test_check_memory_off_still_runs(tiny_model, tmp_path, eval_small, monkeypatch):
    monkeypatch.setattr(compare_mod, "memory_budget", lambda: (1000, 2000))
    result = compare(
        str(tiny_model), tmp_path, ["q4"], eval_text=eval_small, check_memory=False, **FAST
    )
    assert result.outcomes[0].status == "measured"


def test_one_preset_failing_is_recorded(tiny_model, tmp_path, eval_small, monkeypatch):
    real = compare_mod.measure

    def flaky(destination, preset, *args, **kwargs):
        if preset == "q4":
            raise RuntimeError("kaboom")
        return real(destination, preset, *args, **kwargs)

    monkeypatch.setattr(compare_mod, "measure", flaky)
    result = compare(str(tiny_model), tmp_path, ["none", "q4", "q8"], eval_text=eval_small, **FAST)
    status = {o.preset.name: o.status for o in result.outcomes}
    assert status == {"none": "measured", "q4": "failed", "q8": "measured"}
    failed = result.outcomes[1]
    assert "RuntimeError: kaboom" in failed.reason
    assert "q4: failed" in (tmp_path / "report.md").read_text()


def test_convert_failure_recorded_and_cleaned_when_discarding(
    tiny_model, tmp_path, eval_small, monkeypatch
):
    def boom(*args, **kwargs):
        raise RuntimeError("no convert")

    monkeypatch.setattr(compare_mod, "convert", boom)
    result = compare(str(tiny_model), tmp_path, ["q4"], eval_text=eval_small, keep=False, **FAST)
    assert result.outcomes[0].status == "failed"
    assert not (tmp_path / "q4").exists()


def test_existing_results_without_force(tiny_model, tmp_path, eval_small, monkeypatch):
    (tmp_path / "q4").mkdir()
    (tmp_path / "q4" / "old.txt").write_text("old")

    def no_work(*args, **kwargs):
        raise AssertionError("work started before the existing-results check")

    monkeypatch.setattr(compare_mod, "estimate_exact", no_work)
    with pytest.raises(OutputExistsError, match="already holds q4"):
        compare(str(tiny_model), tmp_path, ["none", "q4"], eval_text=eval_small, **FAST)
    assert (tmp_path / "q4" / "old.txt").exists()
    assert not (tmp_path / "report.md").exists()


def test_force_replaces_existing(tiny_model, tmp_path, eval_small):
    (tmp_path / "q4").mkdir()
    (tmp_path / "q4" / "config.json").write_text("{}")
    (tmp_path / "q4" / "old.txt").write_text("old")
    result = compare(str(tiny_model), tmp_path, ["q4"], eval_text=eval_small, force=True, **FAST)
    assert result.outcomes[0].status == "measured"
    assert not (tmp_path / "q4" / "old.txt").exists()


def test_keep_false_deletes_models(tiny_model, tmp_path, eval_small):
    result = compare(str(tiny_model), tmp_path, ["q8"], eval_text=eval_small, keep=False, **FAST)
    assert result.outcomes[0].status == "measured"
    assert result.outcomes[0].output is None
    assert not (tmp_path / "q8").exists()
    assert (tmp_path / "report.md").exists()


def test_duplicate_presets_collapsed(tiny_model, tmp_path, eval_small):
    result = compare(str(tiny_model), tmp_path, ["q8", "q8"], eval_text=eval_small, **FAST)
    assert len(result.outcomes) == 1


def test_unknown_preset(tiny_model, tmp_path):
    from safetensorstomlx.errors import PresetError

    with pytest.raises(PresetError):
        compare(str(tiny_model), tmp_path, ["q99"])


def test_discard_never_deletes_the_source(tiny_model, tmp_path, eval_small):
    # The source model sits where the q4 results would go.
    import shutil

    source = tmp_path / "q4"
    shutil.copytree(tiny_model, source)
    with pytest.raises(OutputExistsError, match="source"):
        compare(str(source), tmp_path, ["q4"], eval_text=eval_small, keep=False, force=True, **FAST)
    assert (source / "model.safetensors").exists()


def test_discard_never_deletes_an_unrelated_directory(tiny_model, tmp_path, eval_small):
    stuff = tmp_path / "q4"
    stuff.mkdir()
    (stuff / "notes.txt").write_text("mine")
    with pytest.raises(OutputExistsError, match="does not look like a model"):
        compare(
            str(tiny_model), tmp_path, ["q4"], eval_text=eval_small, keep=False, force=True, **FAST
        )
    assert (stuff / "notes.txt").read_text() == "mine"


def test_rerun_with_discard_needs_force_for_reports(tiny_model, tmp_path, eval_small):
    compare(str(tiny_model), tmp_path, ["q4"], eval_text=eval_small, keep=False, **FAST)
    assert (tmp_path / "report.md").exists()
    with pytest.raises(OutputExistsError, match=r"report\.md"):
        compare(str(tiny_model), tmp_path, ["q4"], eval_text=eval_small, keep=False, **FAST)


def test_any_estimate_failure_skips_the_preset(tiny_model, tmp_path, eval_small, monkeypatch):
    real = compare_mod.estimate_exact

    def flaky(path, preset, *args, **kwargs):
        if preset.name == "q8":
            raise RuntimeError("cannot build")
        return real(path, preset, *args, **kwargs)

    monkeypatch.setattr(compare_mod, "estimate_exact", flaky)
    result = compare(str(tiny_model), tmp_path, ["q8", "q4"], eval_text=eval_small, **FAST)
    status = {o.preset.name: (o.status, o.reason) for o in result.outcomes}
    assert status["q8"][0] == "skipped" and "cannot build" in status["q8"][1]
    assert status["q4"][0] == "measured"


def test_trust_remote_code_reaches_measure(tiny_model, tmp_path, eval_small, monkeypatch):
    seen = {}
    real = compare_mod.measure

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(compare_mod, "measure", spy)
    compare(str(tiny_model), tmp_path, ["q4"], eval_text=eval_small, trust_remote_code=True, **FAST)
    assert seen["trust_remote_code"] is True


def test_download_failure_is_a_checkpoint_error(monkeypatch):
    import huggingface_hub

    from safetensorstomlx.errors import CheckpointError

    def offline(*args, **kwargs):
        raise ConnectionError("no network")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", offline)
    with pytest.raises(CheckpointError, match="Could not download"):
        compare_mod._download("owner/model", None)


def test_download_keeps_repo_id_as_source(tiny_model, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(tiny_model))
    ckpt = compare_mod._download("owner/model", None)
    assert ckpt.source == "owner/model"
    assert ckpt.local_path == tiny_model
