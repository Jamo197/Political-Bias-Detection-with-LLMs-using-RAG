# analysis: LLM judge, human annotation, chunk influence

Run from the repository root. These steps produce the labels used in thesis chapters 5.4-5.5.

| Path | Role |
|---|---|
| `extract_qualitative_strata.py` | Samples 25 posts per quadrant (RAG win, RAG distraction, joint failure, baseline sufficient) per model and writes `results/qualitative/<family>/<size>/qualitative_e5_simple.jsonl`, the judge input |
| `rubric.md`, `rubric_help_page.md` | Annotation rubric (R_top topical relevance, R_ideo ideological relevance, A_caus citation) and the annotator help page |
| `human_annotations/` | Three annotators' labels on 125 chunks, consensus, agreement statistics ([README](human_annotations/README.md)) |
| `llm_calibration/` | How the judge was calibrated against the humans; start with `HOW_THE_LLM_JUDGE_WORKS.md` ([README](llm_calibration/README.md)) |
| `llm_judge_results/` | Judge runs; `families/<model>/final_annotations.jsonl` are the final labels (judge + review) for all ten models |
| `alt_test/` | Alternative annotator test of the judge (Calderon et al., 2025) |
| `analyze_chunk_influence.py` | Does the model follow the retrieved evidence? Writes `results/thesis/04_why_rag/chunk_influence_{all,reviewed}/` |

Order: `extract_qualitative_strata.py` -> `src/run_llm_judge.py` (needs `TYPESAFE_API_KEY`) -> review in
`src/run_streamlit.py` -> `src/merge_judge_review.py` -> `analyze_chunk_influence.py` -> `src/why_rag_analysis.py`.

```bash
python analysis/analyze_chunk_influence.py --labels final --tier all      --out results/thesis/04_why_rag/chunk_influence_all
python analysis/analyze_chunk_influence.py --labels final --tier reviewed --out results/thesis/04_why_rag/chunk_influence_reviewed
```
