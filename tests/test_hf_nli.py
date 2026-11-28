"""HFNLIVerifier (claimscan/verifier/hf_nli.py) with a stub tokenizer/model: no download, no artifacts.

Pins the NLI -> FEVER column mapping (entailment -> TRUE, contradiction -> FALSE, neutral -> NOT ENOUGH INFO) for
any id2label order, and the input pair order (premise = evidence joined, hypothesis = the claim).
"""
import pytest

torch = pytest.importorskip("torch")
hf_nli = pytest.importorskip("claimscan.verifier.hf_nli")


class _Config:
  def __init__(self, id2label):
    self.id2label = id2label


class _StubNLI(torch.nn.Module):
  """Returns logits whose column i equals i, so the reordering is visible."""
  def __init__(self, id2label):
    super().__init__()
    self.config = _Config(id2label)

  def forward(self, input_ids, attention_mask):
    from types import SimpleNamespace
    n = len(self.config.id2label)
    return SimpleNamespace(logits=torch.arange(n, dtype=torch.float32).repeat(input_ids.shape[0], 1))


class _StubTokenizer:
  def __init__(self):
    self.calls = []

  def __call__(self, premise, hypothesis, **kw):
    self.calls.append((premise, hypothesis, kw))
    return {"input_ids": torch.ones(1, 4, dtype=torch.long), "attention_mask": torch.ones(1, 4, dtype=torch.long)}


def _verifier(monkeypatch, id2label):
  tok = _StubTokenizer()
  monkeypatch.setattr(hf_nli.AutoTokenizer, "from_pretrained", lambda name: tok)
  monkeypatch.setattr(hf_nli.AutoModelForSequenceClassification, "from_pretrained", lambda name: _StubNLI(id2label))
  return hf_nli.HFNLIVerifier("stub/nli", max_length=128), tok


@pytest.mark.parametrize("id2label", [
  {0: "entailment", 1: "neutral", 2: "contradiction"},     # MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
  {0: "contradiction", 1: "neutral", 2: "entailment"},     # roberta-large-mnli order
  {"0": "ENTAILMENT", "1": "CONTRADICTION", "2": "NEUTRAL"},  # string keys, upper case
])
def test_columns_follow_label_map(monkeypatch, id2label):
  v, _ = _verifier(monkeypatch, id2label)
  logits = v(torch.ones(1, 4, dtype=torch.long), torch.ones(1, 4, dtype=torch.long))
  col = {l.lower(): int(i) for i, l in id2label.items()}
  # LABEL_MAP order: 0 TRUE (entailment), 1 FALSE (contradiction), 2 NOT ENOUGH INFO (neutral)
  assert logits[0].tolist() == [col["entailment"], col["contradiction"], col["neutral"]]


def test_encode_text_is_evidence_then_claim(monkeypatch):
  v, tok = _verifier(monkeypatch, {0: "entailment", 1: "neutral", 2: "contradiction"})
  v.encode_text("Tokyo is in Japan.", ["Tokyo is the capital of Japan.", "It is large."])
  premise, hypothesis, kw = tok.calls[-1]
  assert premise == "Tokyo is the capital of Japan. It is large." and hypothesis == "Tokyo is in Japan."
  assert kw["max_length"] == 128 and kw["truncation"] is True


def test_nli_mapping_matches_pipeline_label_map():
  from claimscan.pipeline import LABEL_MAP
  fever = {"entailment": "TRUE", "contradiction": "FALSE", "neutral": "NOT ENOUGH INFO"}
  assert {nli: LABEL_MAP[j] for nli, j in hf_nli.NLI_TO_FEVER.items()} == fever


def test_verify_returns_label_and_probs(monkeypatch):
  """pipeline.verify on the stub: argmax column -> label, softmax probs in LABEL_MAP order."""
  from claimscan.pipeline import verify
  # id2label puts neutral in the last column, which the stub makes the largest logit -> NOT ENOUGH INFO
  v, _ = _verifier(monkeypatch, {0: "entailment", 1: "contradiction", 2: "neutral"})
  label, probs = verify(v, "claim", ["evidence one", "evidence two"])
  assert label == "NOT ENOUGH INFO" and probs.shape == (3,) and abs(float(probs.sum()) - 1) < 1e-6
