# tests

```bash
pytest                 # offline tests only (default)
pytest -m network      # real DIP API call (needs BUNDESTAG_DIP_API_KEY)
pytest -m slow         # loads the e5-small chunking model from Hugging Face
```

| File | Covers |
|---|---|
| `test_extraction.py` | Protocol XML parsing, interjection cleaning, one live DIP download (network) |
| `test_chunking_config.py` | Embedder config, deterministic chunk ids, Qdrant collections (in memory), chunk length (slow) |
| `test_evaluator.py` | Prompt construction and JSON parsing with a mocked LLM |
| `test_run_batch_and_data.py` | LLM registry, strategies, 775-post dataset, CHES rescaling, party-label script, thesis outputs present |
| `test_evaluate_metrics.py` | Metrics, bootstrap and mixed models on synthetic data |
