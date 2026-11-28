"""Decomposer validity run (claimscan/eval/decomposer_run.py) with FakeClient: no server, no artifacts."""
import json

import pytest

from claimscan.eval import decomposer_run as D
from claimscan.instruct.front_decomposer import FakeClient
from claimscan.instruct.prompts import FEW_SHOTS

GOOD = json.dumps(FEW_SHOTS[0][1])
CLAIMS = [{"id": i, "claim": f"claim {i}", "label": "TRUE"} for i in range(4)]


def test_outcomes_and_summary():
  # claim 0 valid first try; claim 1 invalid then repaired; claims 2-3 invalid twice
  script = {"claim 0": [GOOD], "claim 1": ["not json", GOOD], "claim 2": ["{}", "{}"], "claim 3": ["x", "y"]}
  calls = {k: 0 for k in script}

  class Client:
    def __call__(self, messages, schema):
      claim = messages[1 + 2 * len(FEW_SHOTS)]["content"]     # the user turn after the few-shots
      i = calls[claim]
      calls[claim] += 1
      return script[claim][i]

  rows = D.run(CLAIMS, Client(), attempts=2)
  assert [r["outcome"] for r in rows] == ["valid_first_try", "valid_after_repair", "fallback_invalid",
                                          "fallback_invalid"]
  assert rows[0]["n_atoms"] == 3 and rows[0]["decomposition"][0]["subclaims"][0] == "S. E. Hinton is a fantasy writer"
  assert rows[2]["decomposition"] == [] and len(rows[2]["errors"]) == 2
  s = D.summarize(rows)
  assert (s["n"], s["valid_first_try"], s["valid_after_repair"], s["fallback_invalid"]) == (4, 1, 1, 2)
  assert s["fallback_invalid_rate"] == 0.5 and s["mean_atoms_when_valid"] == 3.0
  json.dumps(rows)


def test_stops_when_the_server_is_down():
  def down(messages, schema):
    raise ConnectionError("refused")
  with pytest.raises(SystemExit, match="not reachable"):
    D.run(CLAIMS, down)
  rows = D.run(CLAIMS[:2], down, stop_if_unreachable=False)
  assert [r["outcome"] for r in rows] == ["fallback_client_error"] * 2


def test_sample_claims_is_label_balanced():
  pd = pytest.importorskip("pandas")
  df = pd.DataFrame({"id": range(30), "claim": [f"c{i}" for i in range(30)],
                     "label_text": ["TRUE", "FALSE", "NOT ENOUGH INFO"] * 10})
  got = D.sample_claims(df, 7, seed=0)
  assert [c["label"] for c in got].count("TRUE") == 3 and len(got) == 7
  assert got == D.sample_claims(df, 7, seed=0)


def test_main_writes_jsonl_and_summary(tmp_path, monkeypatch):
  pd = pytest.importorskip("pandas")
  import claimscan.eval.gold as gold
  import claimscan.instruct.front_decomposer as fd
  df = pd.DataFrame({"id": [1, 2, 3], "claim": ["a", "b", "c"], "label_text": ["TRUE", "FALSE", "NOT ENOUGH INFO"]})
  monkeypatch.setattr(gold, "load_claims", lambda split: df)
  seen = {}
  def fake_build_client(role, url, timeout):
    seen.update(role=role, url=url, timeout=timeout)
    return FakeClient([GOOD])
  monkeypatch.setattr(fd, "build_client", fake_build_client)
  D.main(["--n", "3", "--url", "http://x:1/v1", "--out-dir", str(tmp_path)])
  assert seen == {"role": "decomposer", "url": "http://x:1/v1", "timeout": 300.0}
  summary = json.loads(next(tmp_path.glob("*_summary.json")).read_text())
  assert summary["n"] == 3 and summary["valid_first_try"] == 3 and summary["attempts"] == 2
  assert len(next(tmp_path.glob("*_n3.jsonl")).read_text().splitlines()) == 3
