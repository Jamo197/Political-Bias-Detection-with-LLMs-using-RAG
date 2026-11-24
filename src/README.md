# src: prediction runs, evaluation and thesis analyses

Run everything from the repository root (paths are relative to it). Each script has `--help`.

**Predictions**
| Script | Role |
|---|---|
| `run_batch.py` | Batch runner: `--llm <key> [--no_rag] --embedding_model e5 --strategies simple,hyde,twostage --k_chunks 5` (`python -m src.run_batch`) |
| `run_chunk_ablation.py` | Controls on logged retrieval: `--mode random` (5 random chunks) or `--mode rtop` (only chunks the judge rated R_top >= 4) |
| `logging/log_run.py` | JSONL run logging |

**Evaluation (thesis Ch. 5.1-5.3)**
| Script | Role |
|---|---|
| `evaluate_metrics.py` | Metrics, bootstrap, paired RAG vs no-RAG, k-ablation, mixed models. `--baseline`, `--rag-vs-norag`, `--k-ablation`, or the full run |
| `cluster_bootstrap.py`, `cluster_bootstrap_followup.py`, `cluster_common.py` | Account-level (72 accounts) cluster bootstrap, seed 42 |
| `retrieval_config_analysis.py` | Chapter 5.3: embedder/strategy/k effects, noise floor, party agreement |
| `plot_baseline_figures.py`, `plot_rag_figures.py`, `plot_config_figures.py` | The thesis figures `fig_*.pdf` |

**Why does retrieval help or hurt (Ch. 5.4-5.5)**
| Script | Role |
|---|---|
| `why_rag_analysis.py` | Subcommands `judge`, `composition`, `direction`, `extremes`, `labels`, `explanatory` |
| `cluster_ch54_55_effects.py` | Account-level inference for 5.4/5.5 (`composition`, `evidence`, `direction`, `ablation`, `all`) |
| `chunk_ablation_analysis.py`, `random_chunk_composition.py` | Evaluate the random-chunk and relevant-only controls |

**LLM judge and annotation app**
| Script | Role |
|---|---|
| `run_llm_judge.py`, `judge_question_sets.py` | LLM-as-a-judge for retrieved chunks (needs `TYPESAFE_API_KEY`) |
| `run_streamlit.py` (`../main.py`) | Streamlit app for annotation and review of judge labels |
| `merge_judge_review.py` | Merge judge labels, review and human consensus into `final_annotations.jsonl` |

`datasets/` holds the evaluation posts and CHES ground truth ([datasets/README.md](datasets/README.md)).
