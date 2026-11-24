"""BiasPredictor: prompt construction and JSON parsing with a mocked LLM client (no network)."""

from types import SimpleNamespace

from rag.evaluator import BiasPredictor


def _predictor(reply: str):
    pred = BiasPredictor(base_url="http://localhost:9/v1", api_key="EMPTY")
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    pred.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return pred, captured


def test_parses_plain_and_fenced_json():
    pred, _ = _predictor('{"bias_score": 6.5, "justification": "x"}')
    assert pred.predict_bias("t", "m", is_rag_mode=False)["bias_score"] == 6.5
    pred, _ = _predictor('```json\n{"bias_score": 2.0, "justification": "y"}\n```')
    assert pred.predict_bias("t", "m", is_rag_mode=False)["bias_score"] == 2.0


def test_rag_prompt_contains_anchors_and_no_rag_does_not():
    chunks = [{"party": "AfD", "speaker": "A B", "date": "2024-01-01", "text": "Rede", "country": "Germany"}]
    pred, sent = _predictor('{"bias_score": 4, "justification": "z"}')
    pred.predict_bias("Post", "m", context_chunks=chunks, is_rag_mode=True)
    user = sent["messages"][1]["content"]
    assert "[1] Reference Anchor" in user and "Party: AfD" in user
    pred.predict_bias("Post", "m", is_rag_mode=False)
    assert "Reference Anchor" not in sent["messages"][1]["content"]


def test_score_comes_before_justification_in_schema():
    pred, sent = _predictor('{"bias_score": 4, "justification": "z"}')
    pred.predict_bias("Post", "m", is_rag_mode=False)
    props = sent["response_format"]["json_schema"]["schema"]["properties"]
    assert list(props) == ["bias_score", "justification"]
    assert sent["temperature"] == 0.0


def test_invalid_output_returns_none_score():
    pred, _ = _predictor("not json")
    out = pred.predict_bias("t", "m", is_rag_mode=False)
    assert out["bias_score"] is None
