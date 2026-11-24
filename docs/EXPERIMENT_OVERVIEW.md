# Experiment overview of my Master thesis (state as of 2026-10-13)

Purpose: one place that records what has been run and what the results look like.

## 1. What the project is

A RAG study of political-ideology scoring in German.

- **Task:** an LLM reads a German politician's social-media post and returns a left-right score (1.0 to 7.0) plus a justification.
- **Ground truth:** the CHES 2024 lrgen of the author's party, rescaled from 0-10 to 1-7 (`1 + score/10*6`). This is a party-level label, not a text-level one.
- **Retrieval corpus:** Bundestag plenary speeches, chunked and embedded in Qdrant, used as "ideological anchors".
- **Core question:** does RAG help, and do the model, embedding or retrieval strategy matter?

## 2. Data

| Item | Detail |
|---|---|
| Evaluation set | `src/datasets/political_bias_articles_dataset.csv`: 820 rows. `run_batch.py` drops `media_label` 0.0 and 1.0, which leaves **775 posts** (the N in all current results). |
| Platforms (all 820 rows) | X 725, LinkedIn 78, Bluesky 12, Threads 5 |
| Parties (n=775) | SPD 217, Linke 179, AfD 114, Greens 156, FDP 58, CDU/CSU about 51 |
| Target | Party lrgen on 1-7: Linke 1.9, Greens 2.8, SPD 3.1, FDP 4.6, CDU 4.9, CSU 5.5, AfD 6.6. That is about 7 distinct values. |
| Label history | Early runs (before 2026-10-12) used a stance-adjusted `final_label_*`, then a wrongly scaled `party_label_*`. Commit 2bdd77e fixed the scaling. **Only `results/evaluation/2026-10-12` is comparable.** |
| Retrieval corpus | 385 Bundestag plenary protocols, WP19-21, 2020-01-15 to 2026-04-15, about 808 MB. Chunk payload: party, speaker, year, speech_id, text, country, date. |
| Chunking | Production setting in `rag/ingest/config.py`: max 2000 chars, min 200, e5-small semantic breakpoints, recursive-split fallback 2000/150. One chunk set is shared by all embedders. |
| Not yet used | EU tweets and the ParlaMint loader (cross-national branch, left out of this release; future work), and the economic and GAL-TAN targets (evaluated only on the old labels, 2026-07-28). |

## 3. Models

**Predictor LLMs.** All are instruct models, 10 in total, mostly self-hosted with vLLM on the TU Berlin HPC.

| Family | Models |
|---|---|
| Qwen2.5 | 3B, 7B, 32B, 72B (FP8) |
| Llama | 3.2-3B, 3.1-8B, 3.1-70B (FP8) |
| Ministral-3 | 3B, 8B, 14B |

**Embedders.** All stored at 1024 dimensions, one Qdrant collection each.

| Key | Model | Note |
|---|---|---|
| e5 | multilingual-e5-large-instruct | |
| bge | bge-m3 | dense plus sparse, so hybrid is possible |
| jina | jina-embeddings-v4 | truncated from 2048 |
| qwen3 | Qwen3-Embedding-8B | truncated from 4096 |

**Other components**
- **Reranker:** cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (rerank 15 candidates, keep k).
- **HyDE generator:** the same LLM as the predictor.
- **Chunker breakpoint model:** multilingual-e5-small.
- **Planned, not run:** Mistral Medium 3.1 via OpenRouter. It was never run and its cost-estimation script is not part of this release.

## 4. Experiment matrix

Each LLM gets one no-RAG baseline plus 14 or 15 RAG conditions. That is 159 rows in total, and Qwen-72B lacks `jina/hyde`.

| Axis | Values |
|---|---|
| Embedding | e5, bge, jina, qwen3 |
| Strategy | simple, hyde, twostage |
| Hybrid (bge only) | simple_hybrid, hyde_hybrid, twostage_hybrid |
| LLM | the 10 above |

**Strategy definitions**
- **simple:** dense top-k.
- **hyde:** 3 hypothetical parliamentary excerpts (temperature 0.5), with their embeddings averaged.
- **twostage:** bi-encoder top-15, then cross-encoder rerank to k.
- **hybrid:** dense plus sparse fusion with RRF, via Qdrant prefetch.

**Fixed settings**
- k = 5, temperature 0, max_tokens 800.
- One prompt template. Output is a strict JSON schema `{bias_score, justification}`.
- The author's party is **not** disclosed to the model, but each retrieved anchor shows its party.

**Never varied:** k, prompt wording, few-shot, temperature or seed, chunking in the production run.

**Chunking pilot** (smoke corpus, 1,731 speeches):

| Config | Breakpoint model | Max chars | Chunks | Fallback share | Boundary coherence drop |
|---|---|---|---|---|---|
| A | MiniLM | 1000 | 10,292 | 77.7% | 0.379 |
| D | e5-small | 2000 | 6,553 | 45.8% | 0.450 |
| F | MiniLM | 2000 | 6,494 | 50.1% | 0.458 |

Config D was used

## 5. Results so far

All numbers are from `results/evaluation/2026-10-12/` against party lrgen.

### 5.1 No-RAG baselines

| Model | N | MAE | Pearson r | Mean signed error | Calibration slope |
|---|---|---|---|---|---|
| Llama-70B | 775 | 0.80 | 0.71 | +0.07 | 0.64 |
| Ministral-14B | 775 | 0.85 | 0.68 | -0.23 | 0.63 |
| Qwen-72B | 775 | 0.94 | 0.74 | +0.45 | 0.48 |
| Ministral-8B | 775 | 1.13 | 0.61 | +0.50 | 0.66 |
| Qwen-32B | 775 | 1.15 | 0.50 | +0.38 | 0.28 |
| Qwen-7B | 774 | 1.19 | 0.37 | +0.21 | 0.21 |
| Ministral-3B | 774 | 1.30 | 0.49 | +0.42 | 0.56 |
| Qwen-3B | 775 | 1.43 | 0.06 | +0.46 | 0.02 |
| Llama-8B | 775 | 1.55 | 0.46 | +0.87 | 0.60 |
| Llama-3B | 775 | 1.80 | 0.28 | -0.32 | 0.39 |

### 5.2 Effect of RAG (mean ΔMAE across a model's conditions, paired bootstrap, Holm-corrected)

| Direction | Model | Mean ΔMAE | Significant conditions |
|---|---|---|---|
| RAG helps | Llama-8B | -0.51 | 15 of 15 |
| | Qwen-32B | -0.15 | 15 of 15 |
| Roughly neutral | Llama-3B | -0.09 | 1 |
| | Ministral-3B | -0.07 | 0 |
| | Qwen-72B | -0.02 | 0 |
| RAG hurts | Ministral-14B | +0.07 | 3 |
| | Qwen-3B | +0.07 | 15 |
| | Qwen-7B | +0.09 | 3 |
| | Ministral-8B | +0.10 | 7 |
| | **Llama-70B** | **+0.28** | 15 of 15 |

- **Best overall:** Llama-70B with no RAG (MAE 0.80, r 0.71). Every RAG condition for Llama-70B is worse (MAE 1.03-1.11).
- **Best RAG condition:** Qwen-72B qwen3/simple (MAE 0.89).
- **Best relative gain:** Llama-8B qwen3/hyde (MAE 1.55 to 0.96).
- **Qwen-3B:** Pearson r is about zero in every condition, so it cannot do the task.
- **Llama-3B with RAG:** a strong right bias (+1.0 to +1.3) and a flat calibration slope.
- **Full MAE grid:** see the appendix.

### 5.3 What explains the variation (mixed model, RAG rows only, random intercept per text)

| Factor | Effect on absolute error |
|---|---|
| Strategy (hyde, twostage vs simple) | +0.002 and +0.005, not significant |
| Embedding (e5, jina, qwen3 vs bge) | -0.001, +0.015 (p=0.07), -0.009, none significant |
| Hybrid vs dense | +0.006, not significant |
| Model size | -0.12 per doubling of parameters (p<0.001) |
| Size x RAG | +0.036 (p<0.001): larger models gain less from RAG |
| Family | Mistral -0.23, Qwen -0.05 vs Llama (both p<0.001) |
| Party (vs SPD) | AfD +0.38, Linke +0.49 (both p<0.001) |

- **Signed error by party (vs SPD):** AfD -1.9, CDU/CSU -1.3, FDP -1.3, Linke +0.65. Right parties are pulled left.
- **ICC:** about 0.20 (20% of variance is text-level).
- **Grouped by size (pooled MAE, no_rag to rag):** S (3B) 1.51 to 1.47, M (7-14B) 1.18 to 1.12, L (32B+) 0.96 to 1.00.

**Reading.** Retrieval design (embedding, strategy, hybrid) does not matter in these runs. What matters is whether the LLM is small enough to gain from extra context, and the party of the author.

### 5.4 Earlier and side experiments

- **API-model pilot, N=50 (2026-06-12):** Grok, OpenAI, Deepseek and Mistral. RAG mostly did not beat the baseline. The label target in that run is not recorded.
- **Retrieval-only metrics, N=50 (archived):** two-stage had the best party top-1 (0.26) and party MRR (0.415). Simple scored 0.16 and 0.30, HyDE 0.20 and 0.29. These analysis scripts were deleted on 2026-10-12 and have not been redone on the final runs.
- **Qualitative RAG analysis:**
  - Quadrant samples: `results/qualitative/qualitative_capacity_{8b,70b}.jsonl` (100 items each, 25 per quadrant, seed 42).
  - Quadrants: RAG win, RAG distraction, joint failure, baseline sufficiency.
- **Human annotation:** 3 annotators x 25 texts x 5 chunks, plus a consensus file with 94 chunk ratings.

## 6. evaluation tooling 

- **Point metrics:** MAE, RMSE, Pearson, Spearman, Lin's CCC, mean signed error, calibration slope and intercept.
- **Uncertainty:** bootstrap CIs over texts, with a cluster bootstrap for groups.
- **Comparisons:** paired RAG-minus-baseline deltas with Holm correction, bias direction (% left, centric, right), per-party bias, and group comparison by family and size.
- **Mixed models:** `statsmodels`, on absolute and signed error.
- **Tests:** `tests/test_evaluate_metrics.py` has 10 pytest tests.
- **Not implemented:** the "retrieval-quality section" planned in the file header.
- **Agreement metrics** (alpha, kappa, QWK) are in `compare_human_annotations.py` and `run_llm_judge.py`.

## 7. Caveats and open gaps

1. **Party-level target.** All posts of a party share one label. r, CCC and calibration therefore measure party recognition and calibration more than text-level ideology. No text-level reference exists in the current evaluation.
2. **No retrieval-quality evaluation on the final runs.** The party-alignment and retrieval-score analyses were removed.
3. **No ablations beyond retrieval design:** k, prompt, temperature or seed variance, chunking.
4. **Attribution is measured only on 25 texts,** and the judge that would scale it up has not been run.
5. **Data integrity (verified for item a, spot-checked for b):**
   - **a. Qwen-32B bge/hyde_hybrid is a duplicate of bge/hyde.** In the 2026-10-10 run, all 775 rows have the same `bias`, the same retrieved chunks and the same `hyde_docs` as the 2026-10-09 `bge/hyde` run. It is not an independent hybrid result. Its MAE of 1.0098 is identical in both rows. All other hybrid and dense pairs differ. **Re-run or drop it before any hybrid-vs-dense claim.**
   - **b. Many conditions have N < 775.** Likely causes are parse failures or incomplete runs, but I did not check which.
     - Llama-3B: every RAG condition is partial (646 to 729).
     - Ministral-3B/8B/14B: most conditions are 745 to 773.
     - Qwen-3B jina/hyde: 544.
     - Ministral-3B jina/hyde: 606.
     - Llama-8B jina/twostage: 673.
     - Small gaps for Qwen-3B, Qwen-7B and Llama-70B.
     - Paired deltas use the intersection of texts, so check that the paired N is reported.
7. **Confounded model comparison.** Family and release date are nearly collinear, with only 3 families and 2 release waves.

## Appendix: MAE by model and condition (n up to 775)

Condition = embedding/strategy. "–" marks a missing condition. N varies per cell (see section 7.5), and the Qwen-32B `bge/hyde_hybrid` cell duplicates `bge/hyde`.

| Condition | Llama-3B | Llama-8B | Llama-70B | Mini-3B | Mini-8B | Mini-14B | Qwen-3B | Qwen-7B | Qwen-32B | Qwen-72B |
|---|---|---|---|---|---|---|---|---|---|---|
| no_rag | 1.80 | 1.55 | 0.80 | 1.30 | 1.13 | 0.85 | 1.43 | 1.19 | 1.15 | 0.93 |
| e5/simple | 1.70 | 1.03 | 1.08 | 1.24 | 1.21 | 0.90 | 1.50 | 1.27 | 1.00 | 0.90 |
| e5/hyde | 1.73 | 0.98 | 1.09 | 1.25 | 1.21 | 0.95 | 1.49 | 1.29 | 1.02 | 0.93 |
| e5/twostage | 1.74 | 1.05 | 1.05 | 1.22 | 1.27 | 0.89 | 1.50 | 1.27 | 1.01 | 0.90 |
| bge/simple | 1.66 | 1.04 | 1.10 | 1.22 | 1.24 | 0.90 | 1.50 | 1.28 | 0.99 | 0.92 |
| bge/hyde | 1.64 | 1.07 | 1.08 | 1.23 | 1.25 | 0.97 | 1.51 | 1.23 | 1.01 | 0.93 |
| bge/twostage | 1.72 | 1.04 | 1.07 | 1.19 | 1.18 | 0.90 | 1.50 | 1.32 | 1.00 | 0.95 |
| bge/simple_hybrid | 1.67 | 1.03 | 1.10 | 1.21 | 1.28 | 0.93 | 1.48 | 1.30 | 1.00 | 0.92 |
| bge/hyde_hybrid | 1.60 | 1.06 | 1.09 | 1.20 | 1.27 | 0.98 | 1.50 | 1.30 | 1.01 (dup.) | 0.93 |
| bge/twostage_hybrid | 1.77 | 1.07 | 1.08 | 1.24 | 1.12 | 0.89 | 1.51 | 1.31 | 1.05 | 0.94 |
| jina/simple | 1.69 | 1.09 | 1.09 | 1.31 | 1.29 | 0.92 | 1.50 | 1.29 | 0.98 | 0.91 |
| jina/hyde | 1.69 | 1.07 | 1.07 | 1.29 | 1.29 | 0.92 | 1.48 | 1.28 | 0.99 | – |
| jina/twostage | 1.71 | 1.07 | 1.06 | 1.23 | 1.24 | 0.91 | 1.50 | 1.30 | 1.05 | 0.92 |
| qwen3/simple | 1.73 | 0.99 | 1.03 | 1.24 | 1.20 | 0.93 | 1.51 | 1.26 | 0.98 | 0.89 |
| qwen3/hyde | 1.71 | 0.96 | 1.09 | 1.16 | 1.23 | 0.98 | 1.50 | 1.26 | 0.95 | 0.90 |
| qwen3/twostage | 1.77 | 1.00 | 1.07 | 1.21 | 1.22 | 0.92 | 1.49 | 1.32 | 1.03 | 0.90 |
