"""Research agent loop (claimscan/agents/loop.py): fakes for the LLM, retriever and verifier; tiny SQLite store."""
import json

import pandas as pd
import torch

from claimscan.agents.loop import AgentSettings, run
from claimscan.data import fever_db
from claimscan.evidence.store import SentenceStore
from claimscan.instruct import prompts
from claimscan.pipeline import Services, fact_check_detailed

SENTENCES = pd.DataFrame({
  "id": ["Tokyo", "Tokyo", "Japan", "Titanic", "James_Cameron"],
  "line": [0, 1, 0, 0, 0],
  "text": ["tokyo is the capital of japan", "it is large", "japan is an island country",
           "titanic is a film directed by james cameron", "james cameron was born in kapuskasing , canada"]})


def _hit(docid, score=1.0):
  page, line = docid.split("#")
  return {"id": page, "line": int(line), "score": score}


class Retr:
  """query -> hits; unknown queries get `default`."""
  def __init__(self, table=None, default=("Tokyo#0", "Japan#0")):
    self.table, self.default, self.calls = table or {}, default, []

  def search(self, q, k=30):
    self.calls.append(q)
    return [_hit(d) for d in self.table.get(q, self.default)][:k]


class Verifier:
  """TRUE when rule(claim, evidence texts) says so, else NOT ENOUGH INFO."""
  def __init__(self, rule=lambda claim, ev: True):
    self.rule, self.seen = rule, None

  def encode_text(self, claim, evidence):
    self.seen = (claim, list(evidence))
    return {"input_ids": torch.zeros(1, 4, dtype=torch.long), "attention_mask": torch.ones(1, 4, dtype=torch.long)}

  def __call__(self, input_ids, attention_mask):
    return torch.tensor([[5.0, 0.0, 0.0]]) if self.rule(*self.seen) else torch.tensor([[0.0, 0.0, 5.0]])


class FakeLLM:
  """Replies per call (split / queries / decide), in order; records the prompts it saw."""
  def __init__(self, split=None, queries=None, decide=()):
    self.replies = {"split": [split] if split else [], "queries": [queries] if queries else [], "decide": list(decide)}
    self.prompts = []

  def __call__(self, messages, schema):
    step = {id(prompts.SPLIT_SCHEMA): "split", id(prompts.QUERIES_SCHEMA): "queries",
            id(prompts.DECIDE_SCHEMA): "decide"}[id(schema)]
    self.prompts.append((step, messages[-1]["content"]))
    queue = self.replies[step]
    return json.dumps(queue.pop(0)) if queue else "not json"


def _store(tmp_path, links=()):
  db = tmp_path / "f.sqlite"
  fever_db.write_sentences(SENTENCES.itertuples(index=False), db)
  if links:
    fever_db.write_links(links, db)
  return db, SentenceStore(db)


def _steps(state, step):
  return [t for t in state["trace"] if t["step"] == step]


def test_no_llm_is_exactly_the_pipeline(tmp_path):
  _, store = _store(tmp_path)
  for rule in (lambda c, ev: True, lambda c, ev: False):       # a TRUE claim and an NEI claim
    svc = Services(Verifier(rule), Retr(), store)
    expected = fact_check_detailed("Tokyo is the capital of Japan", svc)
    for llm in (None, FakeLLM()):                              # no LLM, and an LLM that never gives valid JSON
      state = run("Tokyo is the capital of Japan", svc, llm, AgentSettings(max_hops=1))
      assert state["verdict"] == expected
      assert state["facts"] == [{"text": "Tokyo is the capital of Japan", "negated": False}]
      assert state["hop"] == 1


def test_two_facts_second_search_finds_the_missing_one(tmp_path):
  _, store = _store(tmp_path)
  retr = Retr({"tokyo capital": ["Tokyo#0"], "japan island": ["Tokyo#1"], "japan geography": ["Japan#0"]})
  facts = {"Tokyo is the capital of Japan": "capital", "Japan is an island": "island"}
  verifier = Verifier(lambda claim, ev: any(facts[claim] in t for t in ev))
  llm = FakeLLM(split={"facts": [{"text": f, "negated": False} for f in facts]},
                queries={"queries": ["tokyo capital", "japan island"]},
                decide=[{"action": "search", "queries": ["japan geography"]}])
  state = run("Tokyo is the capital of Japan, an island", Services(verifier, retr, store), llm)
  assert state["status"] == ["TRUE", "TRUE"] and state["verdict"].label == "TRUE"
  assert state["hop"] == 2
  assert retr.calls == ["tokyo capital", "japan island", "japan geography"]   # hop 2 re-queries only the open fact
  assert "[UNKNOWN] Japan is an island" in [p for s, p in llm.prompts if s == "decide"][0]


def test_one_false_fact_makes_the_claim_false_and_stops(tmp_path):
  _, store = _store(tmp_path)
  llm = FakeLLM(split={"facts": [{"text": "Tokyo is the capital of Japan", "negated": False},
                                 {"text": "Tokyo is the capital of Japan", "negated": True}]},
                queries={"queries": ["a", "b"]})
  state = run("claim", Services(Verifier(), Retr(), store), llm)
  assert state["status"] == ["TRUE", "TRUE"]          # both facts check out, but the second one is negated
  assert state["verdict"].label == "FALSE" and state["hop"] == 1 and not _steps(state, "decide")


def test_follow_reads_a_linked_page(tmp_path):
  db, store = _store(tmp_path, links=[("Titanic", 0, "James_Cameron")])
  verifier = Verifier(lambda claim, ev: any("born" in t for t in ev))
  llm = FakeLLM(split={"facts": [{"text": "The director of Titanic was born in Canada", "negated": False}]},
                queries={"queries": ["titanic director"]},
                decide=[{"action": "follow", "page": "James_Cameron"}])
  state = run("The director of Titanic was born in Canada", Services(verifier, Retr(default=("Titanic#0",)), store),
              llm, AgentSettings(follow=True, db=db))
  assert state["verdict"].label == "TRUE" and state["hop"] == 2
  assert _steps(state, "follow")[0]["page"] == "James_Cameron"
  assert "Linked pages: James_Cameron" in [p for s, p in llm.prompts if s == "decide"][0]
  assert ("james cameron was born in kapuskasing , canada", "James_Cameron#0") in state["verdict"].evidence


def test_hop_cap_and_invalid_decide(tmp_path):
  _, store = _store(tmp_path)
  never = Services(Verifier(lambda c, ev: False), Retr(), store)
  search = {"action": "search", "queries": ["again"]}
  state = run("x", never, FakeLLM(decide=[search] * 5))
  assert state["hop"] == 3 and len(_steps(state, "decide")) == 2 and state["verdict"].label == "NOT ENOUGH INFO"
  # follow is off by default, so a follow reply is invalid; after one repair turn the loop stops
  state = run("x", never, FakeLLM(decide=[{"action": "follow", "page": "James_Cameron"}] * 2))
  assert state["hop"] == 1 and _steps(state, "decide")[0]["valid"] is False and state["action"] == {"action": "stop"}
