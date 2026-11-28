"""FOL mode of the FEVER claim suite (tests/test_fever_suite.py --fol fallback|llm): verify_fol next to the plain verifier.

The suite's decider hook (benchmark.e2e_stage(decider=...)) hands FOLDecider each claim's pipeline Verdict, so both
modes see the same retrieval, rerank, k and evidence sentences. For each claim it
  1. decomposes the claim: with a client (the decomposer on llama-server, front_decomposer.build_client) through
     front_decomposer.decompose (repair turn, then fallback), or with no client the fallback (whole claim = one atom);
  2. runs verify_fol on the Verdict's evidence sentences with the config's checker (natlog.checker);
  3. returns the FOL label with the Verdict's evidence ids: the metric sees the same predicted evidence, so only the
     label differs. With the fallback decomposition the FOL label equals the plain one (tests check this).
summary() scores the plain and the FOL labels with the vendored FEVER metric (claimscan/eval/fever_eval.py: label
accuracy, FEVER score, evidence precision / recall / F1) and counts the decomposer fallbacks.
"""
from __future__ import annotations

from claimscan.neurosymbolic_layer.fol.decomposition import Decomposition, fallback
from claimscan.neurosymbolic_layer.fol.formula import And, to_json
from claimscan.neurosymbolic_layer.fol.verify import build_checker, settings, verify_fol


def combine(text: str, claims: list[Decomposition]) -> Decomposition:
  """One decomposition for the whole text: the decomposer may split it into several claims, which all must hold."""
  if len(claims) == 1:
    return claims[0]
  entities = {}
  for d in claims:
    entities.update(d.entities)
  return Decomposition(text, And(tuple(d.formula for d in claims)), entities,
                       [q for d in claims for q in d.queries], any(d.fallback for d in claims))


class FOLDecider:
  """decider(claim, verdict) -> (FOL label, the verdict's evidence ids); one row per claim in ``rows``.

  model   the pipeline's verifier (services.model); checker = natlog.checker in default.yaml
  client  a decomposer client (front_decomposer: client(messages, schema) -> str), None = the fallback decomposition
  """

  def __init__(self, model, cfg=None, client=None, encode=None, checker=None):
    self.s = settings(cfg)
    self.checker = checker or build_checker(model, cfg, encode)
    self.client, self.rows = client, []

  def _decompose(self, claim: str):
    if self.client is None:
      return fallback(claim), 0, []
    from claimscan.instruct.front_decomposer import decompose
    r = decompose(claim, self.client, int(self.s["decomposer_attempts"]))
    return combine(claim, r.claims), r.attempts, r.errors

  def __call__(self, claim: str, verdict):
    d, attempts, errors = self._decompose(claim)
    evidence = [t for t, _ in verdict.evidence]
    ids = [docid for _, docid in verdict.evidence]
    v = verify_fol(claim, evidence, self.checker, d, self.s["quantifier_mode"])
    self.rows.append({"claim": claim, "plain_label": verdict.label, "fol_label": v.label, "reason": v.reason,
                      "formula": v.formula, "fol": to_json(d.formula), "fallback": d.fallback,
                      "attempts": attempts, "errors": errors, "used": [ids[i] for i in v.used if i < len(ids)],
                      "units": [{"formula": u.formula, "hypothesis": u.hypothesis, "label": u.label, "op": u.op,
                                 "evidence_idx": u.evidence_idx} for u in v.units],
                      "evidence": ids})
    return v.label, ids


def summary(rows: list[dict], references: list[dict], metric=None) -> dict:
  """Plain vs FOL on the same claims (rows from FOLDecider, references from fever_eval.to_reference, same order)."""
  from claimscan.eval.fever_eval import fever_scores, load_fever_metric, to_prediction
  metric = metric or load_fever_metric()
  score = lambda key: fever_scores([to_prediction(r[key], r["evidence"]) for r in rows], references, metric)
  n = len(rows)
  return {"n_claims": n, "plain": score("plain_label"), "fol": score("fol_label"),
          "labels_differ": sum(r["plain_label"] != r["fol_label"] for r in rows),
          "decomposer_fallbacks": sum(r["fallback"] for r in rows),
          "decomposer_fallback_rate": round(sum(r["fallback"] for r in rows) / n, 4) if n else None,
          "decomposer_repaired": sum(r["attempts"] > 1 and not r["fallback"] for r in rows)}
