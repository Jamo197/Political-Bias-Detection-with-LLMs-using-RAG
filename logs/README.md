# logs

* `batch_runs/<date>_<run_id>/`: one folder per SLURM/batch run. `party_label_<model>_<condition>_evaluation_logs.jsonl`
  holds one JSON record per post: input metadata, retrieved chunks, model score and justification, ground truth.
  `logs_info.md` documents the run parameters; `tests_completed.md` lists all runs.
* `chunk_ablation/`: logs of the random-chunk and relevant-only controls.

The raw logs (without `party_label_`) were removed from the release; they differ only in the ground-truth
columns, which `scripts/update_ground_truth_to_party_labels.py` rewrites. Loader rule: runs are de-duplicated by
(model, condition, post) and the latest batch folder wins; superseded runs are listed in
`src/retrieval_config_analysis.py` (`SUPERSEDED_RUNS`). Only runs from 2026-10-12 onwards are comparable.
