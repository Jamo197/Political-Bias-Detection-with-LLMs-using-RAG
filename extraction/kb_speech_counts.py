#!/usr/bin/env python3
"""Count speeches per party in the downloaded corpus and write
extraction/datasets/knowledge_base/kb_speech_counts.csv (read by src/why_rag_analysis.py).

Party spellings are merged (``Die Linke`` -> ``DIE LINKE``, ``fraktionslos`` -> ``Fraktionslos``).

Usage: python extraction/kb_speech_counts.py
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

MERGE = {"Die Linke": "DIE LINKE", "fraktionslos": "Fraktionslos"}


def count_speeches(data_dir: Path) -> Counter:
    counts: Counter = Counter()
    for f in data_dir.rglob("speeches/*_speeches.json"):
        for entry in json.loads(f.read_text(encoding="utf-8")):
            party = (entry.get("metadata", {}).get("party") or "UNKNOWN").replace("\xa0", " ").strip()
            counts[MERGE.get(party, party)] += 1
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("extraction/datasets/bundestag_data"))
    ap.add_argument("--out", type=Path, default=Path("extraction/datasets/knowledge_base/kb_speech_counts.csv"))
    args = ap.parse_args()
    counts = count_speeches(args.data_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["party", "speeches"])
        w.writerows(counts.most_common())
    print(f"{sum(counts.values())} speeches -> {args.out}")
