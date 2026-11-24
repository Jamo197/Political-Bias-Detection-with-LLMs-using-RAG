# extraction: knowledge base (Bundestag speeches)

Builds the RAG corpus: plenary protocols of the 19th-21st Bundestag (2020-01-15 to 2026-04-15, 385 protocols,
45,499 speeches).

| Script | Does | Output |
|---|---|---|
| `bundestag_api.py` | Downloads protocols from the DIP API, splits them into speeches (party from the XML or the DIP person lookup) | `datasets/bundestag_data/WP_*/<yyyy-mm>/{metadata,raw_xml,speeches}/` |
| `clean_interjections.py` | Replaces interjections by `[I-n]` placeholders and stores them separately (chunker input) | `*_speeches_cleaned.json` next to each `*_speeches.json` |
| `kb_speech_counts.py` | Speeches per party | `datasets/knowledge_base/kb_speech_counts.csv` |

```bash
# needs BUNDESTAG_DIP_API_KEY in .env.local (request one at https://dip.bundestag.de/)
python extraction/bundestag_api.py                # whole thesis period; --limit 2 for a smoke test
python extraction/clean_interjections.py          # --check compares with the shipped cleaned files
python extraction/kb_speech_counts.py
```

Notes: `clean_interjections.py` reproduces the shipped cleaned files for all but 15 of 45,499 speeches (malformed
interjection brackets in the source). Party names in the cleaned files contain a non-breaking space in
"BÜNDNIS 90/DIE GRÜNEN"; analyses normalise this. The shipped corpus (about 800 MB) is part of the repository.
