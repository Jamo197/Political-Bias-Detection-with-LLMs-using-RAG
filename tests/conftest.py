"""Shared pytest setup: puts the repository root and src/ on sys.path and registers markers."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# src/ goes LAST: src/datasets/ would otherwise shadow Hugging Face's `datasets` package,
# which sentence-transformers imports.
if str(ROOT / "src") not in sys.path:
    sys.path.append(str(ROOT / "src"))


def pytest_configure(config):
    config.addinivalue_line("markers", "network: needs internet and API keys from .env.local")
    config.addinivalue_line("markers", "slow: downloads or loads a model from Hugging Face")
