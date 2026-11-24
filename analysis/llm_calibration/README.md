# llm_calibration

History of how the LLM judge was calibrated (question sets v0-v5, ablation arms, post-hoc cut points).
Read `HOW_THE_LLM_JUDGE_WORKS.md` first, then `judge_calibration/CALIBRATION_LOG.md`.

* `judge_calibration/`: `calibrate.py` (agreement of a run with the human consensus), `compare_arms.py`,
  `build_examples_questions.py`, the question-set JSONs and posthoc cut points.
* `runs/`: output of each calibration arm. `range_restriction_*`, `r_ideo_rescale/`, `QWK_tuning.py`: side diagnostics.

This folder documents the process; the final judge labels do not need it to be re-run.
