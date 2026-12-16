"""Repository layout checks: experiment log, versioned configs, CI workflow.

These tests read repository files and make no paid API calls.
The action-pin check also reads public GitHub tags with git ls-remote.
"""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_DEFAULT_KEYS = {
    "model_name",
    "lora_rank",
    "learning_rate",
    "temperature",
    "max_tokens",
    "max_trajectory_tokens",
    "thinking_mode",
    "loss_fn",
    "seed",
}

RUN_IDS = ["smoke", "pilot-train", "eval-20", "eval-60", "high-check", "pw3n-qwen-20"]


def test_experiment_log_lists_every_run_separately() -> None:
    text = (ROOT / "EXPERIMENTS.md").read_text(encoding="utf-8")
    for run_id in RUN_IDS:
        assert f"`{run_id}`" in text, run_id
    for column in ["Date", "Model", "Backend", "Settings", "Manifest", "Score", "Cost", "Decision"]:
        assert column in text, column
    assert "do not average" in text.lower()
    smoke = next(line for line in text.splitlines() if line.startswith("| `smoke` |"))
    assert "~$0.25" not in smoke and "not recorded" in smoke
    assert "23/60" in text and "27/60" in text and "8/20" in text


def test_readme_is_short_and_points_to_the_log() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 70
    assert "EXPERIMENTS.md" in text
    assert "configs/" in text


def test_rl_presets_file_matches_runtime_presets() -> None:
    from pingi.run_configs import load_config
    from pingi.train_rl import _CUSTOM_DEFAULTS, PRESETS, PingiRLConfig

    data = load_config("rl_presets.v1.json")
    assert data["schema_version"] == 1
    assert data["presets"] == PRESETS
    config = PingiRLConfig()
    model_defaults = {name: getattr(config, name) for name in data["model_defaults"]}
    assert data["model_defaults"] == model_defaults
    assert set(data["model_defaults"]) == MODEL_DEFAULT_KEYS
    assert data["custom_defaults"] == _CUSTOM_DEFAULTS


def test_eval_config_file_matches_eval_defaults() -> None:
    from pingi.eval import PingiEvalConfig
    from pingi.run_configs import load_config

    data = load_config("eval.v1.json")
    assert data["schema_version"] == 1
    config = PingiEvalConfig()
    # Two-way: every recorded default must match, and every eval field must be recorded.
    assert set(data["defaults"]) == set(PingiEvalConfig.__annotations__)
    defaults = {name: getattr(config, name) for name in PingiEvalConfig.__annotations__ if name in data["defaults"]}
    assert data["defaults"] == defaults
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
    uses = re.findall(r"uses:\s*([^\s#]+)", text)
    assert uses
    for ref in uses:
        action, _, tag = ref.partition("@")
        assert tag, f"{ref} is not pinned to a tag"
        repo = "/".join(action.split("/")[:2])
        listed = subprocess.run(
            ["git", "ls-remote", "--tags", f"https://github.com/{repo}", f"refs/tags/{tag}"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout
        assert f"refs/tags/{tag}" in listed.split(), f"{ref}: tag does not exist"


def test_pyproject_still_declares_dev_tools() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dev = " ".join(data["project"]["optional-dependencies"]["dev"])
    assert "pytest" in dev and "ruff" in dev


def test_docs_describe_network_use_honestly() -> None:
    """The pin check runs git ls-remote, so no doc may claim the tests run offline."""
    files = [ROOT / "README.md", ROOT / "EXPERIMENTS.md", *sorted((ROOT / "tests").glob("*.py"))]
    for path in files:
        claim = "no " + "network"
        assert claim not in path.read_text(encoding="utf-8").lower(), path.name
