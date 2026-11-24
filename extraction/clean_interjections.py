#!/usr/bin/env python3
"""Step 2 of the extraction: replace inline interjections by placeholders.

``bundestag_api.py`` writes ``<date>_<id>_speeches.json`` in which interjections
are inlined as ``[(Beifall bei der SPD)]`` (comments) and ``[Name::]`` (speaker
changes). For retrieval they are removed from the text, replaced by numbered
placeholders ``[I-1]``, ``[I-2]`` ... (numbered per speech in order of
appearance) and stored in an ``interjections`` list. The chunker
(``rag/ingest/chunker.py``) reads the resulting ``*_speeches_cleaned.json``.

Usage (from the repository root):
    python extraction/clean_interjections.py
    python extraction/clean_interjections.py --data-dir extraction/datasets/bundestag_data
    python extraction/clean_interjections.py --check     # compare with existing *_cleaned.json
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# [(comment text)]  or  [Speaker name::] / [Speaker name:]
# The comment pattern is deliberately simple (first ")]" ends it); it is the rule the
# thesis corpus was cleaned with. A handful of malformed protocol passages
# (a missing ")") therefore swallow some text into one interjection.
INTERJECTION_RE = re.compile(r"\[\((.*?)\)\]|\[([^\[\]]*?):{1,2}\]", re.S)
WHITESPACE_RE = re.compile(r"\s+")


def clean_speech(text: str) -> Tuple[str, List[Dict]]:
    """Return (text with ``[I-n]`` placeholders, list of interjection dicts)."""
    interjections: List[Dict] = []

    def _replace(m: re.Match) -> str:
        idx = len(interjections) + 1
        is_comment = m.group(1) is not None
        interjections.append(
            {
                "id": idx,
                "text": (m.group(1) if is_comment else m.group(2)).strip(),
                "type": "kommentar" if is_comment else "name",
                "original": m.group(0),
            }
        )
        return f"[I-{idx}]"

    cleaned = INTERJECTION_RE.sub(_replace, text)
    return WHITESPACE_RE.sub(" ", cleaned).strip(), interjections


def clean_file(path: Path) -> List[dict]:
    out = []
    for entry in json.loads(path.read_text(encoding="utf-8")):
        text, interjections = clean_speech(entry.get("text", "") or "")
        out.append({"text": text, "interjections": interjections, "metadata": entry.get("metadata", {})})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("extraction/datasets/bundestag_data"))
    ap.add_argument("--check", action="store_true", help="do not write; compare with existing *_cleaned.json")
    args = ap.parse_args()

    files = sorted(args.data_dir.rglob("speeches/*_speeches.json"))
    if not files:
        print(f"No *_speeches.json files under {args.data_dir}", file=sys.stderr)
        return 1
    mismatches = 0
    for f in files:
        out_path = f.with_name(f.name.replace("_speeches.json", "_speeches_cleaned.json"))
        cleaned = clean_file(f)
        if args.check:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            mismatches += sum(
                (a["text"], a["interjections"]) != (b["text"], b["interjections"]) for a, b in zip(cleaned, old)
            )
        else:
            out_path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(files)} files" + (f", {mismatches} speeches differ from the existing cleaned files" if args.check else " written"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
