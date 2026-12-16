"""Repository layout checks: experiment log, versioned configs, CI workflow.

These tests read files only. They make no network or paid API calls.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RUN_IDS = ["smoke", "pilot-train", "eval-20", "eval-60", "high-check", "pw3n-qwen-20"]


def test_experiment_log_lists_every_run_separately() -> None:
    text = (ROOT / "EXPERIMENTS.md").read_text(encoding="utf-8")
    for run_id in RUN_IDS:
        assert f"`{run_id}`" in text, run_id
    for column in ["Date", "Model", "Backend", "Settings", "Manifest", "Score", "Cost", "Decision"]:
        assert column in text, column
    assert "do not average" in text.lower()
    assert "23/60" in text and "27/60" in text and "8/20" in text


def test_readme_is_short_and_points_to_the_log() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 70
    assert "EXPERIMENTS.md" in text
    assert "configs/" in text


def test_rl_presets_file_matches_runtime_presets() -> None:
    from pingi.run_configs import load_config
    from pingi.train_rl import _CUSTOM_DEFAULTS, PRESETS

    data = load_config("rl_presets.v1.json")
    assert data["schema_version"] == 1
    assert data["presets"] == PRESETS
    assert data["custom_defaults"] == _CUSTOM_DEFAULTS


def test_eval_config_file_matches_eval_defaults() -> None:
    from pingi.eval import PingiEvalConfig
    from pingi.run_configs import load_config

    data = load_config("eval.v1.json")
    assert data["schema_version"] == 1
    defaults = {name: getattr(PingiEvalConfig(), name) for name in data["defaults"]}
    for key, value in data["defaults"].items():
        assert defaults[key] == value, key
    assert data["defaults"]["temperature"] == 0.0
    assert data["defaults"]["max_turns"] == 25


def test_versioned_config_files_are_valid_json() -> None:
    for name in ["rl_presets.v1.json", "eval.v1.json"]:
        json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_ci_workflow_is_small_pinned_and_secret_free() -> None:
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    runners = re.findall(r"runs-on:\s*(\S+)", text)
    assert runners == ["ubuntu-24.04"]
    assert "timeout-minutes:" in text
    assert "cancel-in-progress: true" in text
    assert "pytest" in text and "ruff check" in text
    assert "secrets." not in text
    assert not re.search(r"(TINKER|RIVER|MODAL|HF|WANDB)_API_KEY|MODAL_TOKEN", text)
    assert "permissions:" in text


def test_pyproject_still_declares_dev_tools() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dev = " ".join(data["project"]["optional-dependencies"]["dev"])
    assert "pytest" in dev and "ruff" in dev
