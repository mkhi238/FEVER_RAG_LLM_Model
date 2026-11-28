"""Run the decomposer (claimscan/instruct/front_decomposer.py) on N FEVER claims and count how often its output is valid.

For the real Qwen3-4B on llama-server (the user starts it). Per claim it records whether the reply was valid on the
first try, valid after the repair turn, or fell back (whole claim = one atom), plus the formula, the sub-claims,
the queries and the validator / client errors. No retrieval, no verifier.

    python -m claimscan.eval.decomposer_run --n 20                                # URL from llamacpp/roles.yaml
    python -m claimscan.eval.decomposer_run --n 20 --url http://127.0.0.1:8084/v1

Claims: a label-balanced sample of FEVER validation claims (seed 0) from the SQLite store. Output (on D:):
<artifacts>/natlog/decomposer_runs/<timestamp>_n<N>.jsonl (one row per claim) and ..._summary.json. If the first claim
cannot reach the server, the run stops instead of writing N fallbacks.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from claimscan.neurosymbolic_layer.fol.formula import atoms, to_string

LABELS = ("TRUE", "FALSE", "NOT ENOUGH INFO")


def sample_claims(claims, n: int, seed: int = 0) -> list[dict]:
  """n claims, a third per label (as the FEVER suite's slices), shuffled with ``seed``. claims: DataFrame
  with id, claim, label_text."""
  shuffled = claims.sample(frac=1, random_state=seed)
  per = {lab: n // 3 + (1 if i < n % 3 else 0) for i, lab in enumerate(LABELS)}
  out = []
  for lab in LABELS:
    out += shuffled[shuffled["label_text"] == lab].head(per[lab]).to_dict("records")
  return [{"id": int(r["id"]), "claim": r["claim"], "label": r["label_text"]} for r in out]


def outcome(r) -> str:
  """valid_first_try | valid_after_repair | fallback_invalid | fallback_client_error."""
  if r.fallback:
    return "fallback_client_error" if r.errors and r.errors[-1].startswith("client:") else "fallback_invalid"
  return "valid_first_try" if r.attempts == 1 else "valid_after_repair"


def run(claims: list[dict], client, attempts: int = 2, stop_if_unreachable: bool = True) -> list[dict]:
  from claimscan.instruct.front_decomposer import decompose
  rows = []
  for c in claims:
    t = time.perf_counter()
    r = decompose(c["claim"], client, attempts)
    row = {**c, "outcome": outcome(r), "attempts": r.attempts, "errors": r.errors,
           "seconds": round(time.perf_counter() - t, 2), "n_claims": len(r.claims),
           "n_atoms": sum(len(atoms(d.formula)) for d in r.claims),
           "decomposition": [{**d.to_json(), "formula": to_string(d.formula), "subclaims": d.subclaims}
                             for d in r.claims if not d.fallback]}
    rows.append(row)
    if stop_if_unreachable and len(rows) == 1 and row["outcome"] == "fallback_client_error":
      raise SystemExit(f"decomposer server not reachable: {r.errors[-1]} (start llama-server, or pass --url)")
  return rows


def summarize(rows: list[dict]) -> dict:
  n = len(rows)
  counts = {k: sum(r["outcome"] == k for r in rows)
            for k in ("valid_first_try", "valid_after_repair", "fallback_invalid", "fallback_client_error")}
  valid = [r for r in rows if not r["outcome"].startswith("fallback")]
  return {"n": n, **counts, **{f"{k}_rate": round(v / n, 4) if n else None for k, v in counts.items()},
          "mean_atoms_when_valid": round(sum(r["n_atoms"] for r in valid) / len(valid), 2) if valid else None,
          "mean_seconds": round(sum(r["seconds"] for r in rows) / n, 2) if n else None}


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--n", type=int, default=20)
  ap.add_argument("--url", default=None, help="llama-server base URL, e.g. http://127.0.0.1:8083/v1 "
                                              "(default: the decomposer role in llamacpp/roles.yaml)")
  ap.add_argument("--attempts", type=int, default=None, help="first try + repairs (default natlog.decomposer_attempts)")
  ap.add_argument("--timeout", type=float, default=300.0, help="seconds per model call")
  ap.add_argument("--split", default="validation")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out-dir", default=None, help="default <artifacts>/natlog/decomposer_runs")
  a = ap.parse_args(argv)

  from claimscan.config import config as cfg
  from claimscan.eval.gold import load_claims
  from claimscan.instruct.front_decomposer import build_client
  from claimscan.neurosymbolic_layer.fol.verify import settings

  attempts = a.attempts or int(settings(cfg)["decomposer_attempts"])
  claims = sample_claims(load_claims(a.split), a.n, a.seed)
  out_dir = Path(a.out_dir or Path(cfg.artifacts_root) / "natlog" / "decomposer_runs")
  out_dir.mkdir(parents=True, exist_ok=True)
  stem = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}_n{len(claims)}"

  t = time.perf_counter()
  rows = run(claims, build_client("decomposer", a.url, a.timeout), attempts)
  with open(f"{stem}.jsonl", "w") as f:
    for r in rows:
      f.write(json.dumps(r, ensure_ascii=False) + "\n")
  s = {"timestamp": datetime.now().isoformat(timespec="seconds"), "url": a.url or "roles.yaml decomposer",
       "attempts": attempts, "split": a.split, "seed": a.seed, **summarize(rows),
       "wall_clock_s": round(time.perf_counter() - t, 1), "rows": f"{stem}.jsonl"}
  Path(f"{stem}_summary.json").write_text(json.dumps(s, indent=2))
  print(json.dumps(s, indent=2))


if __name__ == "__main__":
  main()
