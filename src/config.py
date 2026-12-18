from pathlib import Path

import yaml


def load_config(path: Path = Path("config.yaml")) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
