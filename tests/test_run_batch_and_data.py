"""run_batch registry/strategies, evaluation data and the party-label conversion script."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_llm_registry_has_the_ten_thesis_models():
    from src import run_batch

    assert len(run_batch.LLM_REGISTRY) == 10
    families = {k.split("-")[0] for k in run_batch.LLM_REGISTRY}
    assert families == {"qwen", "llama", "mistral"}


def test_strategies_exclude_invalid_hyde_hybrid():
    from src import run_batch

    assert set(run_batch.STRATEGY_MAP) == {"simple", "simple_hybrid", "hyde", "twostage", "twostage_hybrid"}


def test_evaluation_dataset_is_775_posts_after_filter():
    from src import run_batch

    raw = pd.read_csv(run_batch.DATA_PATH)
    assert len(raw) == 820
    assert len(run_batch.load_and_prepare_data()) == 775


def test_ches_2024_covers_all_parties():
    ches = pd.read_csv(ROOT / "src/datasets/ground_truth/ches_germany_1999-2024.csv")
    parties = set(ches[ches["year"] == 2024]["std_party"])
    assert {"AfD", "CDU", "CSU", "FDP", "SPD", "DIE LINKE", "BÜNDNIS 90/DIE GRÜNEN"} <= parties


def _load_script():
    spec = importlib.util.spec_from_file_location("upd", ROOT / "scripts/update_ground_truth_to_party_labels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rescale_endpoints():
    m = _load_script()
    assert m.rescale(0) == 1.0 and m.rescale(10) == 7.0 and m.rescale(5) == 4.0


def test_party_label_file_written(tmp_path):
    m = _load_script()
    lookup = m.load_ches_lookup(ROOT / "src/datasets/ground_truth/ches_germany_1999-2024.csv")
    src = tmp_path / "x_evaluation_logs.jsonl"
    src.write_text(json.dumps({"input_metadata": {"party": "AfD"}, "ground_truth": {}}) + "\n")
    out = m.process_jsonl(src, lookup)
    assert out.name == "party_label_x_evaluation_logs.jsonl"
    gt = json.loads(out.read_text())["ground_truth"]
    assert 6.0 < gt["label_ideology"] <= 7.0  # AfD is far right


def test_thesis_outputs_present():
    for sub in ("01_baseline_no_rag", "02_rag_vs_no_rag", "03_retrieval_configs", "04_why_rag", "05_chunk_ablation"):
        assert any((ROOT / "results/thesis" / sub).glob("*.csv")), sub
