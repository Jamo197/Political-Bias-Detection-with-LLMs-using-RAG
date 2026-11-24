# human_annotations

* `{Awsam,Jannes,Neda}_qualitative_annotations.jsonl`: independent first-round ratings (25 posts x 5 chunks each).
* `revised/`: disagreement table and the consensus reference labels (`consensus_reference_annotations.jsonl`) used
  to calibrate the judge. `..._ARCHIVED_before_e58fb1c.csv` is the state the thesis reports (read by
  `src/why_rag_analysis.py judge`).
* `compare_human_annotations.py`: agreement (Krippendorff alpha, kappa, QWK); `python analysis/human_annotations/compare_human_annotations.py`.
* `human_agreement_report*.json`: its outputs; the module is also imported by other scripts.
