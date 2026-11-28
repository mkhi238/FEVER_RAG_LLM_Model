"""Research agent: the per-claim LangGraph loop, at most `max_hops` retrieval hops (default 3).

    START -> split -> queries -> retrieve -> verify --(decided | hop cap | no LLM)--> explain -> END
                                    ^           |
                                    |        decide --stop--> explain
                                    +--search---+
                                           follow -> follow_page -> verify

The decomposer LLM (Qwen3-4B on llama.cpp) makes three short calls, each answered with schema-checked JSON
(prompts.py): split (claim -> facts joined by and/not), queries (one per fact), decide (search | follow | stop).
Everything else is the pipeline's own code: each fact is checked with pipeline.verdict_from_hits on that fact's
pool of hits (the same rerank -> get_evidence -> DeBERTa -> NEI rule as fact_check_detailed). Python combines the
facts (Kleene AND: one FALSE makes the claim FALSE, all TRUE make it TRUE, else NEI) and enforces the hop cap.

With no LLM (llm=None), or an LLM whose replies never validate, the claim is one fact searched with itself, so
run(...) gives exactly fact_check_detailed's verdict (tests/test_agent_loop.py checks this).

`follow` (off by default) reads a page linked from the evidence found so far; it needs the links table
(python -m claimscan.data.fever_db links wiki-pages.zip). The trace records every LLM call, query, hit list and
per-fact verdict: the trajectory a GRPO reward is computed from.

    llm(messages, schema) -> str     messages: [{"role", "content"}], schema: the JSON schema the reply must match.
                                     The llama.cpp client (claimscan/llm/client.py) is the user's to write.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from claimscan.data import fever_db
from claimscan.instruct import prompts
from claimscan.pipeline import Services, Verdict, search_k, verdict_from_hits

log = logging.getLogger(__name__)

LLM = Callable[[list, dict], str]
STATUS = {"TRUE": "TRUE", "FALSE": "FALSE", "NOT ENOUGH INFO": "UNKNOWN"}
FLIP = {"TRUE": "FALSE", "FALSE": "TRUE", "UNKNOWN": "UNKNOWN"}
LABEL = {"TRUE": "TRUE", "FALSE": "FALSE", "UNKNOWN": "NOT ENOUGH INFO"}


@dataclass
class AgentSettings:
  max_hops: int = 3
  follow: bool = False            # offer "follow" (needs the links table)
  max_linked_pages: int = 10      # linked pages shown to decide
  max_follow_lines: int = 50      # sentences read from a followed page
  k: int = 30
  conf_threshold: float = 0.5
  db: str | None = None           # fever_db SQLite (sentences + links); None = config.sentence_store


class State(TypedDict, total=False):
  claim: str
  facts: list          # [{"text", "negated"}]
  queries: list        # this hop's query per open fact, in open-fact order
  pools: list          # per fact: every hit gathered so far, newest hop first
  tried: list          # per fact: queries already run
  verdicts: list       # per fact: Verdict (None until checked)
  status: list         # per fact: TRUE | FALSE | UNKNOWN
  linked: list         # pages linked from the open facts' evidence
  action: dict         # decide's last reply
  hop: int
  verdict: Verdict     # the claim's combined verdict
  explanation: str | None
  trace: list


# ---------- LLM calls: validate, one repair turn, then None (the caller falls back) ----------

def _ask(llm, system, user, schema, validate, trace, step, hop):
  messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
  for attempt in (1, 2):
    reply = None
    try:
      reply = llm(messages, schema)
      out = validate(json.loads(reply))
      trace.append({"hop": hop, "step": step, "reply": reply, "valid": True, "attempts": attempt})
      return out
    except Exception as e:   # bad JSON, failed validation, or the server is down
      err = f"{type(e).__name__}: {e}"
      messages = messages + [{"role": "assistant", "content": reply or ""},
                             {"role": "user", "content": f"Not valid ({err}). Reply again with JSON only, in the format asked."}]
  trace.append({"hop": hop, "step": step, "reply": reply, "valid": False, "attempts": 2, "error": err})
  return None


def _check(ok, why):
  if not ok:
    raise ValueError(why)


def _valid_split(d):
  facts = d["facts"]
  _check(isinstance(facts, list) and 1 <= len(facts) <= 4, "facts must be a list of 1-4 items")
  for f in facts:
    _check(isinstance(f.get("text"), str) and f["text"].strip(), "each fact needs a non-empty text")
    _check(isinstance(f.get("negated"), bool), "each fact needs negated true/false")
  return [{"text": f["text"].strip(), "negated": f["negated"]} for f in facts]


def _valid_queries(n):
  def check(d):
    q = d["queries"]
    _check(isinstance(q, list) and len(q) == n, f"need exactly {n} queries")
    _check(all(isinstance(s, str) and s.strip() for s in q), "queries must be non-empty strings")
    return [s.strip() for s in q]
  return check


def _valid_decide(n, linked, follow_on):
  def check(d):
    action = d["action"]
    if action == "search":
      return {"action": "search", "queries": _valid_queries(n)(d)}
    if action == "follow":
      _check(follow_on, "follow is not available")
      _check(d.get("page") in linked, "page must be one of the linked pages")
      return {"action": "follow", "page": d["page"]}
    _check(action == "stop", "action must be search, follow or stop")
    return {"action": "stop"}
  return check


# ---------- helpers ----------

def _open(state):
  return [i for i, s in enumerate(state["status"]) if s == "UNKNOWN"]


def _merge(new, old):
  """New hits first, then the old ones, each (id, line) once."""
  seen, out = set(), []
  for h in list(new) + list(old):
    key = (h["id"], int(h["line"]))
    if key not in seen:
      seen.add(key)
      out.append(h)
  return out


def combine(facts, verdicts, status) -> Verdict:
  """The claim's verdict from its facts. One plain fact = that fact's Verdict unchanged."""
  if len(facts) == 1 and not facts[0]["negated"]:
    return verdicts[0]
  values = [FLIP[s] if f["negated"] else s for f, s in zip(facts, status)]
  label = "FALSE" if "FALSE" in values else "TRUE" if all(v == "TRUE" for v in values) else "UNKNOWN"
  checked = [v for v in verdicts if v is not None]
  evidence = list(dict.fromkeys(e for v in checked for e in v.evidence))
  hits = [h for v in checked for h in v.hits]
  return Verdict(LABEL[label], min((v.confidence for v in checked), default=0.0), None, evidence,
                 any(v.downgraded for v in checked), hits=hits)


def _evidence_lines(v, n=3):
  return "\n".join(f"  - {text}" for text, _ in (v.evidence if v else [])[:n]) or "  (nothing found)"


# ---------- the graph ----------

def build_graph(services: Services, llm: LLM | None = None, settings: AgentSettings | None = None,
                explain: Callable[[str, Verdict], str] | None = None):
  """Compiled LangGraph for one claim at a time. explain(claim, verdict) -> text is optional (the Gemma rear)."""
  s = settings or AgentSettings()

  def split(state):
    claim, trace = state["claim"], list(state.get("trace", []))
    facts = None
    if llm is not None:
      facts = _ask(llm, prompts.SPLIT_SYSTEM, f"Claim: {claim}", prompts.SPLIT_SCHEMA, _valid_split, trace, "split", 0)
    facts = facts or [{"text": claim, "negated": False}]
    n = len(facts)
    return {"facts": facts, "pools": [[] for _ in range(n)], "tried": [[] for _ in range(n)],
            "verdicts": [None] * n, "status": ["UNKNOWN"] * n, "linked": [], "hop": 0, "trace": trace}

  def queries(state):
    facts, trace = state["facts"], list(state["trace"])
    qs = None
    if llm is not None:
      listing = "\n".join(f"{i + 1}. {f['text']}" for i, f in enumerate(facts))
      qs = _ask(llm, prompts.QUERIES_SYSTEM, f"Facts:\n{listing}", prompts.QUERIES_SCHEMA,
                _valid_queries(len(facts)), trace, "queries", 0)
    return {"queries": qs or [f["text"] for f in facts], "trace": trace}

  def retrieve(state):
    hop, trace = state["hop"] + 1, list(state["trace"])
    pools, tried = list(state["pools"]), [list(t) for t in state["tried"]]
    for i, q in zip(_open(state), state["queries"]):
      new = services.retriever.search(q, k=search_k(services, s.k))
      pools[i] = _merge(new, pools[i])
      tried[i].append(q)
      trace.append({"hop": hop, "step": "retrieve", "fact": i, "query": q,
                    "hits": [f"{h['id']}#{h['line']}" for h in new[:10]]})
    return {"pools": pools, "tried": tried, "hop": hop, "trace": trace}

  def follow_page(state):
    hop, trace, page = state["hop"] + 1, list(state["trace"]), state["action"]["page"]
    rows = fever_db.sentences([page], db=s.db).sort_values("line").head(s.max_follow_lines)
    new = [{"id": page, "line": int(line), "score": 0.0} for line in rows["line"]]
    pools = list(state["pools"])
    for i in _open(state):
      pools[i] = _merge(new, pools[i])
    trace.append({"hop": hop, "step": "follow", "page": page, "lines": len(new)})
    return {"pools": pools, "hop": hop, "trace": trace}

  def verify(state):
    trace = list(state["trace"])
    verdicts, status = list(state["verdicts"]), list(state["status"])
    for i in _open(state):
      v = verdict_from_hits(state["facts"][i]["text"], state["pools"][i], services, s.k, s.conf_threshold)
      verdicts[i], status[i] = v, STATUS[v.label]
      trace.append({"hop": state["hop"], "step": "verify", "fact": i, "label": v.label,
                    "confidence": v.confidence, "evidence": [d for _, d in v.evidence]})
    linked = []
    if s.follow:
      top = [h for i, st in enumerate(status) if st == "UNKNOWN" for h in verdicts[i].hits[:5]]
      linked = fever_db.linked_pages(top, limit=s.max_linked_pages, db=s.db)
    return {"verdicts": verdicts, "status": status, "linked": linked,
            "verdict": combine(state["facts"], verdicts, status), "trace": trace}

  def after_verify(state):
    done = state["verdict"].label != "NOT ENOUGH INFO" or not _open(state)
    return "explain" if done or state["hop"] >= s.max_hops or llm is None else "decide"

  def decide(state):
    trace, open_ = list(state["trace"]), _open(state)
    lines = [f"Claim: {state['claim']}", "Facts:"]
    for i, f in enumerate(state["facts"]):
      lines.append(f"{i + 1}. [{state['status'][i]}] {f['text']}")
    lines.append("UNKNOWN facts, the queries tried and the best sentences found:")
    for i in open_:
      lines += [f"* {state['facts'][i]['text']}", f"  tried: {state['tried'][i]}", _evidence_lines(state["verdicts"][i])]
    if s.follow and state["linked"]:
      lines.append("Linked pages: " + ", ".join(state["linked"]))
    lines.append(f"Hop {state['hop']} of {s.max_hops}.")
    action = _ask(llm, prompts.DECIDE_SYSTEM, "\n".join(lines), prompts.DECIDE_SCHEMA,
                  _valid_decide(len(open_), state["linked"], s.follow), trace, "decide", state["hop"])
    action = action or {"action": "stop"}
    out = {"action": action, "trace": trace}
    if action["action"] == "search":
      out["queries"] = action["queries"]
    return out

  def after_decide(state):
    return {"search": "retrieve", "follow": "follow_page"}.get(state["action"]["action"], "explain")

  def explain_node(state):
    text = None
    if explain is not None:
      try:
        text = explain(state["claim"], state["verdict"])
      except Exception as e:   # fails open, like the rear aggregator
        log.warning("explain failed: %r", e)
    return {"explanation": text}

  g = StateGraph(State)
  for name, fn in [("split", split), ("queries", queries), ("retrieve", retrieve), ("follow_page", follow_page),
                   ("verify", verify), ("decide", decide), ("explain", explain_node)]:
    g.add_node(name, fn)
  g.add_edge(START, "split")
  g.add_edge("split", "queries")
  g.add_edge("queries", "retrieve")
  g.add_edge("retrieve", "verify")
  g.add_edge("follow_page", "verify")
  g.add_conditional_edges("verify", after_verify, ["decide", "explain"])
  g.add_conditional_edges("decide", after_decide, ["retrieve", "follow_page", "explain"])
  g.add_edge("explain", END)
  return g.compile()


def run(claim: str, services: Services, llm: LLM | None = None, settings: AgentSettings | None = None,
        explain=None, graph=None) -> dict:
  """One claim through the loop. Returns the final state: verdict, facts, status, hop, trace, explanation."""
  graph = graph or build_graph(services, llm, settings, explain)
  return graph.invoke({"claim": claim, "trace": []}, {"recursion_limit": 50})
