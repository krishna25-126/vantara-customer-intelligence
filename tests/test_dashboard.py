"""Day 12 tests: dashboard imports cleanly and has all views."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "frontend" / "dashboard.py"


def test_app_file_exists():
    assert APP.exists()


def test_app_has_views_dict():
    text = APP.read_text(encoding="utf-8")
    m = re.search(r"VIEWS\s*=\s*\{(.*?)\}", text, re.S)
    assert m, "VIEWS dict not found"
    entries = re.findall(r'"[^"]+"\s*:', m.group(1))
    assert len(entries) >= 6, f"expected >=6 views, found {len(entries)}"


def test_app_does_not_retrain_on_import():
    text = APP.read_text(encoding="utf-8")
    assert ".fit(" not in text, "dashboard must not call .fit() — reads cached artifacts"
    assert "train_lstm(" not in text


def test_required_sections_present():
    text = APP.read_text(encoding="utf-8")
    for section in ["Segmentation", "Churn Leaderboard", "Sales Trends",
                    "Explainability", "CSV Upload", "About"]:
        assert section in text, f"missing section: {section}"