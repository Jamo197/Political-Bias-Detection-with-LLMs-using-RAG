# rag: chunking, embedding, retrieval, prediction

| File | Role |
|---|---|
| `ingest/config.py` | Central config: four embedders (`e5`, `bge`, `jina`, `qwen3`, all stored at 1024 dim), chunk sizes, Qdrant collections |
| `ingest/chunker.py` | Stage 1: chunk the cleaned speeches once (semantic breakpoints, max 2000 characters, recursive fallback) |
| `ingest/embedders.py`, `ingest/schema.py`, `ingest/ingest.py` | Stage 2: embed with one model and upsert into its Qdrant collection |
| `ingest/_semantic_chunker.py` | Vendored SemanticChunker (MIT licence, header kept) |
| `retrieval.py` | Retrieval strategies: `simple` (dense), `hyde`, `twostage` (rerank), each optionally `hybrid` (bge dense + sparse) |
| `evaluator.py` | `BiasPredictor`: prompt and JSON output (`bias_score`, then `justification`) for any OpenAI-compatible server |
| `eval_chunker.py` | Chunking pilot metrics (size, fallback rate, boundary coherence); results in `results/chunking_pilot/report.json` |

```bash
# from the repository root (these are the commands the slurm jobs run, see ../slurm/README.md)
python -m rag.ingest.chunker                      # -> rag/ingest/artifacts/{chunks,full_speeches}.jsonl
python -m rag.ingest.ingest --model e5 --reset    # needs a running Qdrant (QDRANT URL via --qdrant-url)
python -m rag.eval_chunker --chunks D=path/to/chunks.jsonl --output report.json
```

The pilot configurations A-F of the thesis (chapter 3) were produced with earlier parameter settings of the
chunker; only the chosen production configuration (D) is in `config.py`.
