"""Read the local dataset manifest used to build the visualization."""
import json
from pathlib import Path

MODEL = "Qwen/Qwen3-Embedding-0.6B"
SPACE = r"[[:space:]\p{Z}\x{0085}\x{001C}-\x{001F}]+"
MANIFEST = Path(__file__).with_name("datasets.json")


def load_sources():
    rows = json.loads(MANIFEST.read_text())
    sources = {}
    for row in rows:
        name = row["dataset"]
        if not name or name in (".", "..") or "/" in name or "\\" in name or name in sources:
            raise ValueError(f"Invalid or repeated dataset name: {name!r}")
        sources[name] = (MANIFEST.parent / row["source"]).resolve()
    if not 1 <= len(sources) <= 16:
        raise ValueError("Configure 1–16 datasets for this viewer")
    return sources
