# slurm: HPC jobs (TU Berlin, Singularity)

Run from the repository root. Partition names, `$HPC_IMAGE_DIR` (default `~/hpc-images`, must hold `vllm.sif`
and `qdrant.sif`) and `$HF_TOKEN` (gated models) are cluster/user specific. Details: [../docs/HOWTO_HPC.md](../docs/HOWTO_HPC.md).

| Order | Script | Purpose |
|---|---|---|
| 0 | `setup_venv.sh` | One-time: `.venv-hpc` with CUDA torch (login node) |
| 1 | `00_chunk.sbatch` | Chunk the corpus once |
| 2 | `01_qdrant.sbatch` | Qdrant server (started automatically by `qdrant_ensure.sh`) |
| 3 | `10_ingest_e5`, `11_ingest_bge`, `12_ingest_jina.sbatch` | Embed and upload, one collection per embedder |
| 3 | `02_vllm_qwen3.sbatch` + `13_ingest_qwen3.sbatch` | Qwen3-Embedding-8B via vLLM, then upload |
| 4 | `vllm_server.sh <hf-model-id>` | vLLM server for one predictor LLM (writes `logs/slurm/vllm_active_host.txt`) |
| 5 | `run_all_embeddings.sh` | Evaluation matrix for the served LLM: no-RAG + every embedder x strategy |
| 6 | `30_chunk_ablation.sbatch` | Random-chunk and relevant-only controls (starts its own vLLM) |
| - | `25_dump_prompts.sbatch` | Writes the exact prompts of one example post to `results/example_prompts/` |

```bash
sbatch slurm/vllm_server.sh meta-llama/Llama-3.1-8B-Instruct      # wait until healthy
LLM_KEY=llama-8B sbatch slurm/run_all_embeddings.sh               # keys: see LLM_REGISTRY in src/run_batch.py
# subsets: EMBEDDING_MODELS="e5 bge" RUN_NORAG=0 K_CHUNKS=10 STRATEGIES_OVERRIDE=simple ...
```

Run logs land in `logs/batch_runs/<date>_<run_id>/`. Afterwards run `scripts/update_ground_truth_to_party_labels.py`.
