import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def load_config(path: str = "config/config.yaml") -> dict:
    with open(ROOT / path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def resolve(rel_path: str) -> Path:
    return ROOT / rel_path