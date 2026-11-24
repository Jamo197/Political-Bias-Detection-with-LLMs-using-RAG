# scripts

| Script | Role |
|---|---|
| `update_ground_truth_to_party_labels.py` | **Required after every prediction run.** Writes `party_label_*.jsonl` next to each raw run log with the CHES 2024 party scores as ground truth. All analyses read these files. `--base-dir` selects the folder (default `logs/batch_runs`). |
| `dump_example_prompts.py` (`python -m scripts.dump_example_prompts`) | Writes the exact no-RAG and RAG prompt of one post (no LLM call) to `--out_dir` (default `results/example_prompts/<timestamp>/`); see `slurm/25_dump_prompts.sbatch`. |
