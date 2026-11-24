# results

## thesis/ (tables and figures of chapter 5)

Every file in `results/thesis/` is written by one of the commands below (repository root, after the predictions in
`logs/` have `party_label_` files). The figures (`fig_*.pdf`) are produced by the `plot_*` scripts.

| Folder | Thesis section | Commands |
|---|---|---|
| `01_baseline_no_rag/` | 5.1 | `python src/evaluate_metrics.py --baseline`; `python src/cluster_bootstrap.py`; `python src/cluster_bootstrap_followup.py`; `python src/plot_baseline_figures.py` |
| `02_rag_vs_no_rag/` | 5.2 | `python src/evaluate_metrics.py --rag-vs-norag`; `python src/cluster_bootstrap.py`; `python src/plot_rag_figures.py` |
| `03_retrieval_configs/` | 5.3 | `python src/retrieval_config_analysis.py`; `python src/plot_config_figures.py`; k-ablation: `python src/evaluate_metrics.py --k-ablation --k-model <model> --run-id <name>` |
| `04_why_rag/` | 5.4, 5.5 | `python src/why_rag_analysis.py {judge,composition,direction,extremes,labels,explanatory}`; `python analysis/analyze_chunk_influence.py ...`; `python src/cluster_ch54_55_effects.py all` |
| `05_chunk_ablation/` | 5.5 | `python src/chunk_ablation_analysis.py`; `python src/random_chunk_composition.py`; `python src/cluster_ch54_55_effects.py ablation` |

Bootstrap settings everywhere: 2000 resamples, seed 42; the cluster bootstrap resamples the 72 author accounts.

## other folders

* `evaluation/2026-11-12_full/`: full evaluation of the main matrix (all models x conditions, mixed models).
* `evaluation/2026-11-15_llama70b_k_ablation/`: k-ablation of Llama-3.1-70B (file names contain `label_ideology`, the column holds the party-level label).
* `qualitative/{llama,mistral,qwen}/`: sampled posts per quadrant, input of the LLM judge.
* `chunking_pilot/report.json`: chunking pilot (configs A, B, C, D, F), thesis chapter 3.
