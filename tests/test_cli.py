import json

import pytest

from safetensorstomlx import __version__
from safetensorstomlx.cli import main


def test_presets(capsys):
    assert main(["presets"]) == 0
    out = capsys.readouterr().out
    assert "mixed_3_6" in out and "nvfp4" in out


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_inspect_json(tiny_model, capsys):
    assert main(["inspect", str(tiny_model), "--json", "--presets", "none,q4"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["exact"] is True
    assert data["backend"] == "mlx-lm"
    assert data["model_type"] == "llama"
    assert [p["name"] for p in data["presets"]] == ["none", "q4"]
    assert data["presets"][1]["bytes"] < data["presets"][0]["bytes"]
    assert data["presets"][0]["fit"] == "fits"


def test_inspect_table_and_headers_only(tiny_model, capsys):
    assert main(["inspect", str(tiny_model), "--headers-only", "--presets", "all"]) == 0
    out = capsys.readouterr().out
    assert "approximate" in out
    assert "mixed_2_6" in out


def test_inspect_headers_only_json(tiny_model, capsys):
    assert main(["inspect", str(tiny_model), "--headers-only", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["exact"] is False


def test_convert_missing_path(tmp_path, capsys):
    assert main(["convert", str(tmp_path / "nope"), "-o", str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("st2mlx: error:")
    assert len([ln for ln in err.splitlines() if ln.startswith("st2mlx: error:")]) == 1
    assert "Traceback" not in err


def test_convert_success(tiny_model, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["convert", str(tiny_model), "-o", str(out), "-p", "q4"]) == 0
    stdout = capsys.readouterr().out
    assert "Wrote" in stdout and "mlx_lm.generate" in stdout
    assert (out / "model.safetensors").exists()


def test_convert_existing_output_returns_1(tiny_model, tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    assert main(["convert", str(tiny_model), "-o", str(out)]) == 1
    assert "--force" in capsys.readouterr().err


def test_convert_override_error(tiny_model, tmp_path, capsys):
    argv = ["convert", str(tiny_model), "-o", str(tmp_path / "o"), "-p", "mxfp4", "--q-bits", "3"]
    assert main(argv) == 1
    assert "fixed format" in capsys.readouterr().err


def test_unknown_preset_is_argparse_error(tiny_model, capsys):
    with pytest.raises(SystemExit) as e:
        main(["inspect", str(tiny_model), "--presets", "q4,bogus"])
    assert e.value.code == 2
    assert "unknown preset" in capsys.readouterr().err


def test_no_command_is_argparse_error():
    with pytest.raises(SystemExit) as e:
        main([])
    assert e.value.code == 2


def test_compare_end_to_end(tiny_model, tmp_path, eval_file, capsys):
    out = tmp_path / "cmp"
    argv = [
        "compare", str(tiny_model), "-o", str(out), "--presets", "none,q4",
        "--eval-text", str(eval_file), "--seq-len", "32", "--prompt-tokens", "16",
        "--gen-tokens", "4", "--discard",
    ]  # fmt: skip
    assert main(argv) == 0
    assert "Report written" in capsys.readouterr().out
    assert (out / "report.md").exists()
    assert not (out / "q4").exists()


def test_inspect_reports_a_failing_preset_as_a_row(tiny_model, capsys, monkeypatch):
    import json

    import safetensorstomlx.plan as plan_mod

    real = plan_mod.estimate_exact

    def flaky(path, preset, *args, **kwargs):
        if preset.name == "q8":
            raise RuntimeError("cannot build")
        return real(path, preset, *args, **kwargs)

    monkeypatch.setattr(plan_mod, "estimate_exact", flaky)
    assert main(["inspect", str(tiny_model), "--presets", "q8,q4", "--json"]) == 0
    rows = {r["name"]: r for r in json.loads(capsys.readouterr().out)["presets"]}
    assert "cannot build" in rows["q8"]["error"]
    assert rows["q4"]["bytes"] > 0


def test_os_error_is_a_one_line_error(tiny_model, tmp_path, capsys, monkeypatch):
    import safetensorstomlx.convert as convert_mod

    def denied(*args, **kwargs):
        raise PermissionError("permission denied: /somewhere")

    monkeypatch.setattr(convert_mod, "_call_backend", denied)
    assert main(["convert", str(tiny_model), "-o", str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert "st2mlx: error: permission denied" in err
    assert "Traceback" not in err
