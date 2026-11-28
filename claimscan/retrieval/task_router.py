"""Route each paper-helper task to its corpora and merge the hits.

Each task searches the FAISS index of every corpus it lists (claimscan/retrieval/corpus_index.py), keeps only the
chunk types it wants, and merges the per-corpus rankings with reciprocal rank fusion (RRF, k=60, as the hybrid
FEVER retriever does). Corpora whose index isn't built yet are skipped and named in `missing`.
Verify is NOT routed here: it keeps the FEVER pipeline exactly as it is (pipeline.fact_check_detailed); SciFact
is listed as its second source for scientific claims, used only when asked for (`extra_verify=True`).

    python -m claimscan.retrieval.task_router define "overfitting"
"""
import argparse

from claimscan.data import corpus_db
from claimscan.retrieval import corpus_index

RRF_K = 60

# task -> [(corpus, subset or None, allowed chunk_types or None = all)]
ROUTES = {
  "define": [("definitions", None, {"definition"}), ("arxiv_abstracts", None, None),
             ("pwc", None, None), ("acronyms", None, {"definition"})],
  "explain": [("lay_summaries", None, {"lay_summary", "article"}), ("arxiv_fulltext", "mlnlp", None),
              ("qasper", None, None), ("definitions", None, {"definition"}), ("scitldr", None, None),
              ("pwc", None, None)],
  "question": [("qasper", None, None), ("qasa", None, None), ("arxiv_fulltext", "mlnlp", None)],
  "example": [("definitions", None, {"example"}), ("arxiv_fulltext", "mlnlp", None),
              ("acronyms", None, {"example"})],
  # extra sources only; FEVER stays in the main pipeline
  "verify": [("scifact", None, None), ("climate_fever", None, None)],
}

# Exact term lookup before the dense search (task -> [(corpus, allowed chunk_types or None)]). Short dictionary
# entries all look alike to bge-small ("overfitting" ~ "oversize", "plural of overfitting"), so for Define the
# entry whose title IS the highlighted term goes first; the dense hits (arXiv abstracts for the ML sense) follow.
EXACT = {
  "define": [("definitions", {"definition"}), ("pwc", None)],
}
EXACT_MAX = 3  # exact entries per corpus (a word can have 20+ senses)


def available(corpus, subset=None):
  try:
    return (corpus_index.index_dir(corpus, subset) / "index.faiss").exists()
  except RuntimeError:
    return False


def rrf_merge(rankings, k=RRF_K, top=10):
  """rankings: {source: [hit dicts in rank order]} -> merged hits with `rrf` and `source`, best first."""
  scores, best = {}, {}
  for source, hits in rankings.items():
    for rank, h in enumerate(hits, 1):
      cid = h["chunk_id"]
      scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
      best.setdefault(cid, {**h, "source": source})
  order = sorted(scores, key=lambda c: -scores[c])[:top]
  return [{**best[c], "rrf": scores[c]} for c in order]


def has_store(corpus):
  try:
    return corpus_db.db_path(corpus).exists()
  except RuntimeError:
    return False


def route(task, query, k=10, search=None, has_index=None, extra_verify=False, lookup=None):
  """{"task", "hits", "searched", "missing", "exact"}. Exact title matches (EXACT) come first, marked
  source "<corpus>:exact"; then the RRF-merged dense hits, without duplicates, up to k in all.
  `search(corpus, [query], k, subset)`, `has_index(corpus, subset)` and `lookup(corpus, term, types)` default to
  the real FAISS indexes and SQLite stores; tests pass fakes."""
  task = task.lower()
  if task not in ROUTES:
    raise ValueError(f"unknown task {task!r}; one of {sorted(ROUTES)}")
  if task == "verify" and not extra_verify:
    return {"task": task, "hits": [], "searched": [], "missing": [],
            "note": "Verify uses the FEVER pipeline (pipeline.fact_check_detailed); pass extra_verify=True for SciFact."}
  search = search or (lambda c, qs, kk, sub: corpus_index.search(c, qs, kk, sub))
  has_index = has_index or available
  if lookup is None:
    def lookup(c, term, types):
      return corpus_db.lookup_title(term, c, types=types, limit=EXACT_MAX) if has_store(c) else []
  exact = []
  for corpus, types in EXACT.get(task, []):
    exact += [{**h, "source": f"{corpus}:exact", "rrf": None} for h in lookup(corpus, query, types)[:EXACT_MAX]]
  rankings, searched, missing = {}, [], []
  for corpus, subset, types in ROUTES[task]:
    name = f"{corpus}_{subset}" if subset else corpus
    if not has_index(corpus, subset):
      missing.append(name)
      continue
    fetch = k * 4 if types else k  # over-fetch when filtering by chunk type
    hits = search(corpus, [query], fetch, subset)[0]
    if types:
      hits = [h for h in hits if h.get("chunk_type") in types]
    rankings[name] = hits[:k]
    searched.append(name)
  exact = exact[:k - k // 2]  # at most ~half the slots, so the dense hits (the ML sense from arXiv) still show
  seen = {h["chunk_id"] for h in exact}
  dense = [h for h in rrf_merge(rankings, top=k + len(exact)) if h["chunk_id"] not in seen]
  return {"task": task, "hits": (exact + dense)[:k], "searched": searched, "missing": missing, "exact": len(exact)}


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("task", choices=sorted(ROUTES))
  ap.add_argument("query")
  ap.add_argument("-k", type=int, default=5)
  a = ap.parse_args(argv)
  r = route(a.task, a.query, a.k, extra_verify=True)
  print(f"searched {r['searched']}  missing {r['missing']}")
  for h in r["hits"]:
    rrf = "exact " if h["rrf"] is None else f"{h['rrf']:.4f}"
    print(f"{rrf} [{h['source']}] {h['chunk_id']}  {h.get('title') or ''}\n       {h['text'][:200]}")


if __name__ == "__main__":
  main()
