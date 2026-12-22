"""Save and load results, so tables, plots, the report and the deck share one source.

What it is: small JSON files in outputs/.
Why it exists in a voice agent: a number nobody can trace back to a run is a
number nobody should trust.
"""
from __future__ import annotations

import json
from pathlib import Path

from p05_seqprob import OUTPUT_DIR


def save(name: str, data) -> Path:
    path = OUTPUT_DIR / f"{name}.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path


def load(name: str):
    path = OUTPUT_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing; run: ./vl -m p05_seqprob all")
    return json.loads(path.read_text())
