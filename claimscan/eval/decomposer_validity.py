"""Decomposer validity: how often the Qwen decomposer's output parses into a valid FOL decomposition.

    python -m claimscan.eval.decomposer_validity --n 100 --base-url http://127.0.0.1:8085/v1

The eval the user approved (2026-11-28): on N FEVER validation claims (a fixed random sample), the share of claims whose
reply is valid on the first try, the share valid after the one repair turn, and the share that fell back to the whole
claim as one atom. A reply is valid when fol/decomposition.parse_output accepts it (JSON schema + FOL checks).
Needs a llama-server for the decomposer (roles.yaml: decomposer shares front_facer's port).
Per-claim records: <artifacts>/eval/decomposer_validity/<run>.jsonl, summary in <run>.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from datetime import datetime

from claimscan.config import config
from claimscan.instruct.front_decomposer import build_client, decompose


def sample_claims(n: int, seed: int = 0):
  from claimscan.eval.gold import load_claims
  df = load_claims("validation")
  return (df.sample(n=min(n, len(df)), random_state=seed).rename(columns={"label_text": "label"})
          [["id", "claim", "label"]].to_dict("records"))


def summarize(records):
  n = len(records)
  first = sum(r["attempts"] == 1 and not r["fallback"] for r in records)
  valid = sum(not r["fallback"] for r in records)
  kinds = collections.Counter(e.split(":", 1)[0][:60] for r in records for e in r["errors"])
  return {"claims": n, "valid_first_try": first / n, "valid_after_repair": valid / n, "fallback": 1 - valid / n,
          "mean_atoms": sum(r["atoms"] for r in records if not r["fallback"]) / max(valid, 1),
          "sec_per_claim": sum(r["sec"] for r in records) / n, "error_kinds": kinds.most_common(10)}


def run(n=100, base_url=None, attempts=2, seed=0, timeout=120.0, out_dir=None):
  client = build_client("decomposer", base_url, timeout)
  out_dir = out_dir or config.artifacts_root / "eval" / "decomposer_validity"
  out_dir.mkdir(parents=True, exist_ok=True)
  name = datetime.now().strftime("%Y%m%d-%H%M%S") + f"_n{n}"
  records = []
  with open(out_dir / f"{name}.jsonl", "w") as f:
    for i, c in enumerate(sample_claims(n, seed), 1):
      t = time.perf_counter()
      res = decompose(c["claim"], client, attempts)
      rec = {"id": int(c["id"]), "claim": c["claim"], "label": c["label"], "attempts": res.attempts,
             "fallback": res.fallback, "errors": res.errors, "sec": round(time.perf_counter() - t, 2),
             "atoms": sum(len(d.subclaims) for d in res.claims),
             "decomposition": [d.to_json() for d in res.claims]}
      records.append(rec)
      f.write(json.dumps(rec) + "\n")
      if i % 10 == 0:
        s = summarize(records)
        print(f"{i}/{n}  first {s['valid_first_try']:.2f}  after repair {s['valid_after_repair']:.2f}  "
              f"{s['sec_per_claim']:.1f} s/claim", flush=True)
  summary = summarize(records)
  (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2))
  print(json.dumps(summary, indent=2))
  return summary


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("--n", type=int, default=100)
  ap.add_argument("--base-url", default=None, help="llama-server /v1 URL (default: the decomposer role in roles.yaml)")
  ap.add_argument("--attempts", type=int, default=2)
  ap.add_argument("--seed", type=int, default=0)
  a = ap.parse_args()
  run(a.n, a.base_url, a.attempts, a.seed)
