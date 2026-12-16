"""Load the versioned run-config files in ``configs/``.

The JSON files are the readable record of the schedules and eval settings.
Tests check that the runtime values still match them, so a settings change
that is not recorded in the file fails CI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Only works from a source checkout: an installed package has no configs/ two levels up.
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_config(name: str, config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    """Return a versioned config file, e.g. ``rl_presets.v1.json``."""
    if not name.endswith(".json") or "/" in name or "\\" in name:
        raise ValueError(f"not a config file name: {name!r}")
    data = json.loads((config_dir / name).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"{name} is not schema_version 1")
    return data
