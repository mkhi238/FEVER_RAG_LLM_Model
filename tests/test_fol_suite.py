"""FOL mode of the FEVER suite (claimscan/eval/fol_suite.py) on stubs: no models, no artifacts, no LLM server."""
import json

import pytest

pd = pytest.importorskip("pandas")
torch = pytest.importorskip("torch")

from claimscan.eval import benchmark as B
from claimscan.eval.fol_suite import FOLDecider, combine, summary
from claimscan.instruct.front_decomposer import FakeClient
from claimscan.neurosymbolic_layer.fol.check import UnitCheck
from claimscan.neurosymbolic_layer.fol.decomposition import fallback, parse_output
from claimscan.pipeline import Services, Verdict


class WordModel:
  """HFNLIVerifier's interface. Premise has 'yes' -> TRUE 0.9; 'maybe' -> TRUE 0.7 / NEI 0.25 (NEI under the
  config's nei_prob_threshold 0.2); else NEI."""
  def encode_text(self, claim, evidence):
    return {"input_ids": (" ".join(evidence), claim), "attention_mask": None}

  def __call__(self, input_ids, attention_mask):
    premise, _ = input_ids
    probs = [0.9, 0.05, 0.05] if "yes" in premise else [0.7, 0.05, 0.25] if "maybe" in premise else [0.1, 0.1, 0.8]
    return torch.log(torch.tensor([probs]))


def hits(*docids):
  return [{"id": d.split("#")[0], "line": int(d.split("#")[1]), "score": float(i)} for i, d in enumerate(docids)]


def test_fallback_mode_equals_plain_verifier_through_e2e_stage(tmp_path):
  pytest.importorskip("evaluate")
  from claimscan.eval.fever_eval import to_reference
  from claimscan.evidence.select import index_corpus
  corpus = index_corpus(pd.DataFrame({"id": ["A", "M", "N"], "line": [0, 0, 0],
                                      "text": ["A yes fact", "M maybe fact", "noise text"]}))
  claims = pd.DataFrame({"id": [1, 2, 3], "claim": ["claim about A", "claim about M", "unverifiable"],
                         "label_text": ["TRUE", "TRUE", "NOT ENOUGH INFO"]})
  gold = {1: [["A#0"]], 2: [["M#0"]]}
  hits_by = {"h": {1: hits("A#0"), 2: hits("M#0"), 3: hits("N#0")}}
  model = WordModel()
  factory = lambda r: Services(model=model, retriever=r, corpus_df=corpus)
  plain = B.e2e_stage(claims, hits_by, tmp_path / "plain.json", k=30, conf_threshold=0.5, threads=1, gold=gold,
                      services_factory=factory)["h"]
  decider = FOLDecider(model)
  fol = B.e2e_stage(claims, hits_by, tmp_path / "fol.json", k=30, conf_threshold=0.5, threads=1, gold=gold,
                    services_factory=factory, decider=decider)["h"]
  assert {k: v for k, v in plain.items() if k != "ms_per_claim"} == {k: v for k, v in fol.items() if k != "ms_per_claim"}
  assert [r["plain_label"] for r in decider.rows] == [r["fol_label"] for r in decider.rows]
  refs = [to_reference(c.label_text, gold.get(int(c.id), [])) for c in claims.itertuples()]
  s = summary(decider.rows, refs)
  assert s["plain"] == s["fol"] and s["labels_differ"] == 0
  assert s["decomposer_fallback_rate"] == 1.0 and s["decomposer_repaired"] == 0
  json.dumps(decider.rows)                               # rows go to fol_rows_n<N>.jsonl


TWO_PARTS = json.dumps({"claims": [{"claim": "Rex is a black poodle.", "entities": {"rex": "Rex"}, "queries": ["Rex"],
  "fol": {"op": "and", "args": [
    {"op": "atom", "pred": "poodle", "args": ["rex"], "text": "Rex is a poodle"},
    {"op": "atom", "pred": "black", "args": ["rex"], "text": "Rex is black"}]}}]})


def table_checker(table):
  return lambda hyp, evidence: UnitCheck(table.get(hyp, ("NOT ENOUGH INFO", None))[0], "#",
                                         table.get(hyp, (None, None))[1])


def verdict(label="TRUE"):
  return Verdict(label, 0.9, None, [("Rex is a poodle.", "Rex#0"), ("Rex is white.", "Rex#1")])


def test_llm_decomposition_can_change_the_label():
  client = FakeClient([TWO_PARTS])
  d = FOLDecider(None, client=client,
                 checker=table_checker({"Rex is a poodle": ("TRUE", 0), "Rex is black": ("FALSE", 1)}))
  label, ev = d("Rex is a black poodle.", verdict())
  assert (label, ev) == ("FALSE", ["Rex#0", "Rex#1"])            # FOL label, the verifier's evidence ids
  row = d.rows[0]
  assert row["plain_label"] == "TRUE" and not row["fallback"] and row["attempts"] == 1
  assert row["used"] == ["Rex#1"] and [u["hypothesis"] for u in row["units"]] == ["Rex is a poodle", "Rex is black"]


def test_repair_and_fallback_are_counted():
  pytest.importorskip("evaluate")
  check = table_checker({"Rex is a poodle": ("TRUE", 0), "Rex is black": ("TRUE", 0)})
  d = FOLDecider(None, client=FakeClient(["not json", TWO_PARTS]), checker=check)
  d("Rex is a black poodle.", verdict())
  d.client = FakeClient(["not json"])
  d("Rex is a black poodle.", verdict())
  assert [r["attempts"] for r in d.rows] == [2, 2] and [r["fallback"] for r in d.rows] == [False, True]
  refs = [{"label": "SUPPORTS", "evidence_sets": [["Rex#0"]]}] * 2
  s = summary(d.rows, refs)
  assert s["decomposer_fallbacks"] == 1 and s["decomposer_fallback_rate"] == 0.5 and s["decomposer_repaired"] == 1


def test_combine_joins_several_claims_with_and():
  a, b = parse_output(TWO_PARTS)[0], fallback("Rex lives in Paris.")
  assert combine("x", [a]) is a
  c = combine("x", [a, b])
  assert c.claim == "x" and len(c.formula.args) == 2 and c.fallback and c.entities == {"rex": "Rex"}
  assert c.queries == ["Rex", "Rex lives in Paris."]
