"""Decomposer validity eval (claimscan/eval/decomposer_validity.py) with a fake client: no model server, no artifacts."""
import json

from claimscan.eval import decomposer_validity as dv
from claimscan.instruct.front_decomposer import FakeClient
from claimscan.instruct.prompts import FEW_SHOTS

GOOD = json.dumps(FEW_SHOTS[0][1])
BAD = '{"claims": [{"claim": "x", "entities": {}, "fol": {"op": "atom", "pred": "p", "args": ["y"]}, "queries": []}]}'


def test_counts_first_try_repair_and_fallback(tmp_path, monkeypatch):
  claims = [{"id": i, "claim": f"claim {i}", "label": "SUPPORTS"} for i in range(3)]
  # calls in order: claim 0 valid; claim 1 invalid then repaired; claim 2 invalid twice (the last reply repeats)
  client = FakeClient([GOOD, BAD, GOOD, "nonsense"])

  monkeypatch.setattr(dv, "sample_claims", lambda n, seed=0: claims)
  monkeypatch.setattr(dv, "build_client", lambda role, base_url, timeout: client)
  s = dv.run(n=3, out_dir=tmp_path)
  assert s["claims"] == 3
  assert abs(s["valid_first_try"] - 1 / 3) < 1e-9 and abs(s["valid_after_repair"] - 2 / 3) < 1e-9
  assert abs(s["fallback"] - 1 / 3) < 1e-9 and s["mean_atoms"] == 3
  out = list(tmp_path.glob("*.jsonl"))
  assert len(out) == 1 and len(out[0].read_text().splitlines()) == 3
