# Political bias detection with LLMs and retrieval-augmented generation

Code, data and results of the master thesis *Political Bias Detection with Large Language Models using
Retrieval-Augmented Generation* (Jannes Lampe, TU Berlin).

An LLM reads a German politician's social-media post and returns a left-right score (1-7). We test whether
grounding the prediction in Bundestag speeches (RAG, each speech linked to the speaker's party) improves the
score compared with no retrieval, and analyse *why* it helps or hurts. Ground truth is the CHES 2024 `lrgen`
score of the author's party, rescaled to 1-7.

## Pipeline and folders

| Step | What happens | Folder |
|---|---|---|
| 1 | Download Bundestag protocols (DIP API), split into speeches, replace interjections | [extraction/](extraction/) |
| 2 | Chunk the speeches, embed with four embedders, load into Qdrant (HPC) | [rag/](rag/), [slurm/](slurm/) |
| 3 | Predict scores: 10 LLMs x (no RAG + embedder x retrieval strategy) on 775 posts | [src/run_batch.py](src/run_batch.py), [slurm/](slurm/) |
| 4 | Add party-level ground truth to the run logs | [scripts/](scripts/) |
| 5 | Metrics, tests, figures and tables of the thesis chapters 5.1-5.5 | [src/](src/), results in [results/thesis/](results/thesis/) |
| 6 | LLM judge, human annotation, chunk influence (chapters 5.4-5.5) | [analysis/](analysis/), [src/](src/) |
| 7 | Chunk-ablation controls (random and relevant-only chunks) | [src/](src/), [slurm/](slurm/) |

Other folders: [tests/](tests/) (unit tests), [logs/](logs/) (predictions), [results/](results/) (outputs),
[docs/](docs/) (experiment overview, HPC how-to, example prompts).

## Setup

```bash
uv sync                                  # or: python -m venv .venv && pip install -r requirements.txt   (Python >= 3.12)
cp .env.example .env.local               # add the API keys you need
pytest                                   # offline unit tests; `pytest -m network` and `-m slow` for the rest
```

GPU steps (chunking, ingestion, vLLM servers) ran on the TU Berlin HPC with Singularity; see
[slurm/README.md](slurm/README.md) and [docs/HOWTO_HPC.md](docs/HOWTO_HPC.md).

## Reproducing the thesis results

Steps 1-4 produce what is already shipped (corpus in `extraction/datasets/`, predictions in `logs/`), so the
thesis numbers can be reproduced starting at step 5 without a GPU:

```bash
python src/evaluate_metrics.py --baseline            # 5.1  -> results/thesis/01_baseline_no_rag
python src/evaluate_metrics.py --rag-vs-norag        # 5.2  -> results/thesis/02_rag_vs_no_rag
python src/retrieval_config_analysis.py              # 5.3  -> results/thesis/03_retrieval_configs
python src/why_rag_analysis.py composition           # 5.4/5.5 -> results/thesis/04_why_rag (more subcommands, see src/README.md)
```

The full list of commands per output folder is in [results/README.md](results/README.md).

## What is not (fully) reproducible from this repository

* **LLM judge:** `src/run_llm_judge.py` needs a TypeSafe account (`TYPESAFE_API_KEY`). The judged and reviewed
  labels are shipped in `analysis/llm_judge_results/families/`, so all downstream analyses run without it.
* **Predictions:** re-running step 3 needs GPUs and the model weights (gated for Llama). Greedy decoding on vLLM
  is not bit-identical between runs (noise floor in thesis Ch. 5.3).
* **Cluster paths:** slurm scripts expect Singularity images in `$HPC_IMAGE_DIR` (default `~/hpc-images`) and
  cluster-specific partition names; adapt them to your cluster.

## Data notes

* The evaluation set `src/datasets/political_bias_articles_dataset.csv` contains social-media posts with account
  handles of public politicians, see [src/datasets/DATASET_DOCUMENTATION.md](src/datasets/DATASET_DOCUMENTATION.md).
* Bundestag protocols are public documents of the German Bundestag (DIP). Party positions: Chapel Hill Expert Survey (CHES), citation in the thesis.
* Code is under the licence in [LICENSE](LICENSE).
