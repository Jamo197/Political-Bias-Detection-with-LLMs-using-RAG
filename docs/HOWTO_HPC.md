# HOWTO: Run the Multi-Model Qdrant Ingestion on the TU Berlin HPC Cluster

This guide walks you through reinitialising your Qdrant vector store on the
cluster with four embedding models:

| Key     | Model                                   | Native dim | Stored dim | Backend            | Collection      |
|---------|-----------------------------------------|-----------:|-----------:|--------------------|-----------------|
| `e5`    | `intfloat/multilingual-e5-large-instruct` | 1024     | 1024       | SentenceTransformers | `chunks_e5`     |
| `bge`   | `BAAI/bge-m3`                           | 1024       | 1024       | FlagEmbedding (dense+sparse) | `chunks_bge` |
| `jina`  | `jinaai/jina-embeddings-v4`             | 2048       | 1024 (MRL) | SentenceTransformers | `chunks_jina`   |
| `qwen3` | `Qwen/Qwen3-Embedding-8B`               | 4096       | 1024 (MRL) | vLLM server        | `chunks_qwen3`  |

Qwen3 and Jina are truncated to 1024 dims (Matryoshka) and L2-renormalized so
cosine similarity stays comparable across all four models.

You have already transferred two Singularity images to the cluster:
`qdrant.sif` (the vector DB) and `vllm.sif` (the Python + vLLM + torch runtime).
**All Python in this pipeline runs *inside* `vllm.sif`** — you do **not** need a
host virtualenv.

---

## 0. Prerequisites checklist

- [ ] SSH access: `ssh user@gateway.hpc.tu-berlin.de`
- [ ] `qdrant.sif` and `vllm.sif` copied to the cluster (see Step 2).
- [ ] Your repo (this project) copied to the cluster.
- [ ] Your dataset present at `extraction/datasets/bundestag_data/`.
- [ ] An `.env.local` with `HF_TOKEN` (or `HF_TOKEN`) if any model needs gated access.

> **Important:** `vllm.sif` must contain the Python deps in `requirements-hpc.txt`
> (`vllm`, `FlagEmbedding`, `sentence-transformers`, `qdrant-client`, `openai`,
> `langchain-experimental`, `langchain-huggingface`, `langchain-text-splitters`,
> `numpy`, `tqdm`, `python-dotenv`). Build the image **on your local machine**
> (the cluster forbids `singularity build`) and verify with:
> ```bash
> singularity exec vllm.sif python -c "import vllm, FlagEmbedding, sentence_transformers, qdrant_client; print('ok')"
> ```
> If anything is missing, rebuild the `.sif` locally and re-transfer it.

---

## 1. Connect and pick a working location

```bash
ssh user@gateway.hpc.tu-berlin.de
```

Decide where the project lives. Per the cluster storage rules:

- **Home** (`/beegfs/home/users/<you>`) — final results (almost full, 120 TB shared).
- **Scratch** (`/beegfs/scratch/<you>`) — reproducible work/datasets. **Use this**
  for the repo, the `.sif` files, the dataset, the HF cache, and `qdrant_storage`.

```bash
export PROJECT_ROOT=/beegfs/scratch/$USER/political-bias-detection
mkdir -p "$PROJECT_ROOT"
cd "$PROJECT_ROOT"
```

> Tip: BeeGFS dislikes huge numbers of tiny files. Keep the dataset and the
> `chunks.jsonl` artifact (a few large files) rather than millions of small ones.

---

## 2. Transfer files (run these on your LOCAL machine)

```bash
# From your local project root:
PROJ=/beegfs/scratch/$USER/political-bias-detection
DEST=user@gateway.hpc.tu-berlin.de:$PROJ

# Code (excluding local venv/caches)
rsync -av --exclude '.venv' --exclude '.venv-hpc' --exclude '__pycache__' \
      --exclude 'qdrant_storage' --exclude '.hf_cache' \
      ./ "$DEST/"

# The two Singularity images (large — transfer once)
scp qdrant.sif vllm.sif "$DEST/"

# The dataset, if not already there
rsync -av extraction/datasets/bundestag_data "$DEST/extraction/datasets/"
```

---

## 3. Load the Singularity module

```bash
module avail            # see what is offered
module load singularity # or: module load apptainer
```

If you ever switch versions, `module unload singularity` first.

All SLURM scripts already try `module load singularity || module load apptainer`,
so this manual step is mainly for interactive testing.

---

## 4. One-time smoke test (interactive)

Grab a short interactive allocation and verify the container sees your code:

```bash
cd "$PROJECT_ROOT"
salloc --partition=standard --cpus-per-task=4 --mem=8G --time=00:30:00

module load singularity
singularity exec --bind "$PWD:$PWD" --pwd "$PWD" ../hpc-images/vllm.sif \
    python -c "import rag.ingest.config as c; print(sorted(c.MODELS))"
# expected: ['bge', 'e5', 'jina', 'qwen3']

exit   # release the allocation
```

---

## 5. Adjust the SLURM scripts to your cluster

Open the files in `slurm/` and set the lines marked `# <-- ADJUST`:

- `#SBATCH --partition=...`   → your real CPU / GPU partition names.
- `#SBATCH --account=...`     → add this line if your cluster requires an account.
- `#SBATCH --gres=gpu:1`      → adjust GPU type/count if needed.

The scripts honor these environment variables (override as needed):

| Variable        | Default                | Meaning                                  |
|-----------------|------------------------|------------------------------------------|
| `PROJECT_ROOT`  | current dir            | Repo root on the cluster.                |
| `VLLM_SIF`      | `$PWD/vllm.sif`        | Path to the vLLM image.                  |
| `QDRANT_SIF`    | `$PWD/qdrant.sif`      | Path to the Qdrant image.                |
| `QDRANT_STORAGE`| `$PWD/qdrant_storage`  | Persistent DB storage (use scratch).     |
| `QDRANT_URL`    | auto from host file    | e.g. `http://node042:6333`.              |
| `VLLM_BASE_URL` | auto from host file    | e.g. `http://node055:8000/v1`.           |
| `HF_HOME`       | `$PWD/.hf_cache`       | Cache for downloaded model weights.      |

Always export `PROJECT_ROOT` before submitting so jobs land in the right place:

```bash
cd "$PROJECT_ROOT"
export PROJECT_ROOT="$PWD"
```

---

## 6. Run the pipeline (the actual order)

The pipeline has two stages: **chunk once**, then **embed 4× into 4 collections**.
Qdrant must be running for all ingest jobs; the Qwen3 ingest also needs the vLLM
server running.

### Step 6.1 — Chunk the corpus ONCE (CPU)

```bash
sbatch slurm/00_chunk.sbatch
```

Produces `rag/ingest/artifacts/chunks.jsonl` and `full_speeches.jsonl`.
Wait for it to finish before ingesting:

```bash
squeue --me
ls -lh rag/ingest/artifacts/
```

### Step 6.2 — Start the Qdrant server (keep running)

```bash
sbatch slurm/01_qdrant.sbatch
```

It writes its host to `logs/slurm/qdrant_host.txt`. Confirm it is up:

```bash
cat logs/slurm/qdrant_host.txt          # e.g. node042:6333
curl -s "http://$(cat logs/slurm/qdrant_host.txt)/readyz" && echo OK
```

The ingest jobs auto-read this file, so you usually don't set `QDRANT_URL`
manually. Leave this job running for the whole campaign.

### Step 6.3 — Ingest the three encoder models (GPU)

These each read the same `chunks.jsonl` and write to their own collection.
The first one uploads the parent (full-speech) collection; the rest skip it.

```bash
sbatch slurm/10_ingest_e5.sbatch     # uploads parents + chunks_e5
sbatch slurm/11_ingest_bge.sbatch    # chunks_bge (dense + sparse)
sbatch slurm/12_ingest_jina.sbatch   # chunks_jina (MRL 1024)
```

You can submit all three at once if you have GPU quota; they are independent.

### Step 6.4 — Ingest Qwen3 via vLLM (GPU server + light client)

Start the vLLM embedding server first (holds 1 GPU), wait until healthy, then
run the client job:

```bash
sbatch slurm/02_vllm_qwen3.sbatch     # GPU: serves Qwen3-Embedding-8B

# wait until the server is healthy:
cat logs/slurm/vllm_qwen3_host.txt     # e.g. node055:8000
curl -s "http://$(cat logs/slurm/vllm_qwen3_host.txt)/health" && echo UP

sbatch slurm/13_ingest_qwen3.sbatch    # client: slices 4096->1024 + L2 renorm
```

The client job already polls `/health` for ~5 minutes, so a small head start is
fine. When `13` finishes, you may `scancel` the `02` vLLM job to free the GPU.

---

## 7. Verify the result

From an interactive shell (or any node that can reach Qdrant):

```bash
QURL="http://$(cat logs/slurm/qdrant_host.txt)"
curl -s "$QURL/collections" | python3 -m json.tool
# Expect: chunks_e5, chunks_bge, chunks_jina, chunks_qwen3, bundestag_speeches

for c in chunks_e5 chunks_bge chunks_jina chunks_qwen3 bundestag_speeches; do
  echo -n "$c: "
  curl -s "$QURL/collections/$c" | python3 -c "import sys,json;d=json.load(sys.stdin);print(d['result']['points_count'],'points')"
done
```

All four chunk collections should report the **same** number of points (identical
chunk set), and `chunks_bge` should additionally expose a `sparse` vector.

---

## 8. Re-running / fixing a single model

Because chunk IDs are deterministic, re-running is safe (upserts overwrite).
Each ingest script passes `--reset`, which drops+recreates **only that model's
collection** before loading — so you can rebuild one model without touching the
others:

```bash
sbatch slurm/12_ingest_jina.sbatch   # rebuild ONLY chunks_jina
```

To re-chunk from scratch, re-run `00_chunk.sbatch` (overwrites the artifacts),
then re-run the ingest jobs.

---

## 9. Monitoring & cleanup

```bash
squeue --me                 # your jobs
scancel <JobID>             # cancel a stuck job
tail -f logs/slurm/ingest_e5_*.out   # live log

# When the whole campaign is done, stop the long-running servers:
scancel <qdrant_jobid> <vllm_jobid>
```

Your collections persist in `qdrant_storage/` (BeeGFS), so stopping the Qdrant
job does not lose data — restarting `01_qdrant.sbatch` re-attaches the same
storage.

---

## 10. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `singularity: command not found` | Run `module load singularity` (or `apptainer`). |
| Container can't see your files | Ensure you launched from `$PROJECT_ROOT` and the `--bind "$PWD:$PWD"` path matches. |
| `CUDA`/GPU not found in container | Confirm the job is on a GPU partition and the script uses `singularity exec --nv`. |
| vLLM OOM on Qwen3-8B | Use a GPU with ≥24 GB, or add `--gpu-memory-utilization 0.9` / `--max-model-len` to `02_vllm_qwen3.sbatch`. |
| Ingest can't reach Qdrant | Check `logs/slurm/qdrant_host.txt` and that the Qdrant job is still `R` in `squeue --me`. Some clusters firewall inter-node ports — if so, run Qdrant and the ingest job on the same node or via an allocation. |
| Model download fails (gated) | Put `HF_TOKEN` in `.env.local`; it is read automatically. `HF_HOME` caches weights on scratch. |
| BeeGFS slow / metadata warnings | Avoid creating many tiny files; keep artifacts as the few large `.jsonl` files this pipeline produces. |

---

## What the pipeline does (1-paragraph recap)

`00_chunk` semantically chunks every speech **once** into `chunks.jsonl` with
deterministic IDs. Each `1x_ingest_*` job loads that same file, embeds it with
one model (handling its quirks — e5 `passage:` prefix, bge dense+sparse, jina
`prompt_name="passage"` + MRL truncate, Qwen3 via vLLM + slice-to-1024 + L2
renorm), and upserts into that model's own Qdrant collection. Query-side
encoding is a separate follow-up (see the `TODO(retrieval)` note in
`rag/retrieval.py`).
