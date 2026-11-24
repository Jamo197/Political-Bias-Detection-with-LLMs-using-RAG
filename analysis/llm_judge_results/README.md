# llm_judge_results

* `families/<model>/`: final judge run per predictor model (`llm_judge_annotations.jsonl`), the human review
  (`reviewed_annotations.jsonl` for three models) and the merged `final_annotations.jsonl`. `review_summary.json` summarises them.
* Dated folders (`2026-10-*`): calibration-era judge runs referenced by `llm_calibration/`.
