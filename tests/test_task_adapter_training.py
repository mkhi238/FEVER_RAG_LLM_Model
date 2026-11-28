"""Task-adapter data prep and training helpers (claimscan/verifier/task_data.py, train_task_adapter.py) on stubs:
no hub downloads, no base model, CPU only."""
import json
import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from claimscan.verifier import task_data as TD
from claimscan.verifier import train_task_adapter as TA


def test_med_pairs_split_and_write(tmp_path):
  pd = pytest.importorskip("pandas")
  df = pd.DataFrame({"sentence1": ["a", "b", "c"], "sentence2": ["x", "y", "z"], "genre": ["g"] * 3,
                     "gold_label": ["entailment", "neutral", "unknown"]})
  rows = TD.med_pairs(df, None)
  assert [r["label"] for r in rows] == ["entailment", "neutral"] and rows[0]["source"] == "med:g"
  assert len(TD.med_pairs(df, 1)) == 1
  train, dev = TD._split([{"i": i} for i in range(20)], random.Random(0))
  assert len(train) == 18 and len(dev) == 2 and not {r["i"] for r in train} & {r["i"] for r in dev}
  assert TD._split([{"i": 0}], random.Random(0)) == ([{"i": 0}], [])
  TD.write(rows, tmp_path / "t" / "train.jsonl")
  assert TA.read_jsonl(tmp_path / "t" / "train.jsonl") == rows
  assert TA.read_jsonl(tmp_path / "t" / "train.jsonl", limit=1) == rows[:1]


def test_task_data_dir_and_unknown_task():
  cfg = SimpleNamespace(artifacts_root="/mnt/d/x", natlog={"task_data_dir": "natlog/td"})
  assert str(TD.task_data_dir(cfg)) == "/mnt/d/x/natlog/td"
  with pytest.raises(ValueError, match="verify uses the FEVER verifier"):
    TD.build("verify")


def test_label_ids():
  ok = SimpleNamespace(id2label={0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"})
  assert TA.label_ids(ok) == {"entailment": 0, "neutral": 1, "contradiction": 2}
  with pytest.raises(ValueError, match="neutral"):
    TA.label_ids(SimpleNamespace(id2label={0: "entailment", 1: "contradiction"}))


class TinyTokenizer:
  def __call__(self, premises, hyps, truncation, max_length, padding, return_tensors):
    n = len(premises)
    return {"input_ids": torch.ones(n, 4, dtype=torch.long), "attention_mask": torch.ones(n, 4, dtype=torch.long),
            "token_type_ids": torch.zeros(n, 4, dtype=torch.long)}


class TinyClassifier(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.emb = torch.nn.Embedding(8, 3)

  def forward(self, input_ids, attention_mask, labels):
    logits = self.emb(input_ids).mean(1)
    return SimpleNamespace(loss=torch.nn.functional.cross_entropy(logits, labels))


def test_batches_and_train_loop_on_cpu():
  rows = [{"premise": f"p{i}", "hypothesis": f"h{i}", "label": ["entailment", "neutral", "contradiction"][i % 3]}
          for i in range(5)]
  lab = {"entailment": 0, "neutral": 1, "contradiction": 2}
  batches = TA.batches_from(rows, TinyTokenizer(), lab, batch_size=2, max_length=8, seed=0)
  b = next(batches)
  assert set(b) == {"input_ids", "attention_mask", "labels"} and b["labels"].shape == (2,)   # token_type_ids dropped
  torch.manual_seed(0)
  log = TA.train_loop(TinyClassifier(), batches, max_steps=4, lr=0.1, device="cpu", log_every=2, fp16=True)
  assert [r["step"] for r in log] == [2, 4] and all(r["loss"] > 0 for r in log)
  json.dumps(log)
