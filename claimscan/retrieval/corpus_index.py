"""Dense (FAISS) indexes for the paper-helper corpora in claimscan/data/corpus_db.py.

Same embedding model and prefixes as FEVER (BAAI/bge-small-en-v1.5, "passage: " / "query: ", normalized), so one
query vector works across FEVER and these corpora. Unlike the FEVER index (L2, lower = better), these use
**inner product (cosine, higher = better)**.

Layout: <artifacts>/dense/corpora/<name>/   name = corpus, or corpus_<subset> (e.g. arxiv_fulltext_mlnlp)
  emb_00000.npy (float16, N x 384), ids_00000.npy (int64 chunks.rowid)   resumable shards
  index.faiss                                                           IndexIDMap2(Flat IP) or IVF-PQ (IP)
FAISS ids are chunks.rowid, so hits map back to text with corpus_db.chunks_by_rowid (no id list in RAM).

    python -m claimscan.retrieval.corpus_index embed definitions
    python -m claimscan.retrieval.corpus_index embed arxiv_fulltext --subset mlnlp
    python -m claimscan.retrieval.corpus_index index definitions
    python -m claimscan.retrieval.corpus_index search definitions "overfitting" -k 5
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from claimscan.config import config
from claimscan.data import corpus_db

MODEL = "BAAI/bge-small-en-v1.5"
DIM = 384
SHARD = 200_000
ENCODE_CHUNK = 8192     # texts handed to encode() at once (it sorts them by length inside)
FLAT_MAX = 1_500_000    # up to this many vectors: exact flat index (1.5M x 1.5 KB = 2.3 GB RAM); above: IVF-PQ
PQ_M = 96               # 96 bytes/vector, as faiss_index_pq96 for FEVER
NPROBE = 32

# Subsets: SQL on docs.meta (JSON text). ML/NLP = any of cs.CL, cs.LG, cs.AI, stat.ML.
SUBSETS = {
  "mlnlp": " OR ".join(f"d.meta LIKE '%\"{c}\"%'" for c in corpus_db.ML_NLP),
  "cs": "d.meta LIKE '%\"cs.%'",
}


def index_dir(corpus, subset=None, root=None):
  name = f"{corpus}_{subset}" if subset else corpus
  return corpus_db._safe(Path(root or config.artifacts_root) / "dense" / "corpora" / name)


def _where(subset):
  if not subset:
    return ""
  return f"AND c.doc_id IN (SELECT d.doc_id FROM docs d WHERE {SUBSETS[subset]})"


def load_model(device=None):
  import torch
  from sentence_transformers import SentenceTransformer
  device = device or ("cuda" if torch.cuda.is_available() else "cpu")
  model = SentenceTransformer(MODEL, device=device)
  if device == "cuda":
    model = model.half()
  model.max_seq_length = 512  # chunks are up to ~1000 chars (~250 tokens); bge-small's limit is 512
  return model


# ---------- embed ----------

def embed(corpus, subset=None, batch_size=128, db=None, out=None, model=None):
  out = Path(out or index_dir(corpus, subset))
  out.mkdir(parents=True, exist_ok=True)
  done = sorted(out.glob("ids_*.npy"))
  skip = sum(len(np.load(p, mmap_mode="r")) for p in done)
  shard = len(done)
  print(f"embedding {corpus} {subset or ''} -> {out} (resuming after {skip:,} chunks)", flush=True)
  model = model or load_model()
  t0, n, seen = time.time(), 0, 0
  buf_ids, buf_txt = [], []

  def flush_shard(ids, vecs):
    nonlocal shard
    np.save(out / f"emb_{shard:05d}.npy", vecs.astype(np.float16))
    np.save(out / f"ids_{shard:05d}.npy", np.asarray(ids, dtype=np.int64))  # ids last = shard complete
    shard += 1

  pending_ids, pending_vecs = [], []
  for rowid, text in corpus_db.iter_chunks(corpus, db, where=_where(subset)):
    seen += 1
    if seen <= skip:
      continue
    buf_ids.append(rowid)
    buf_txt.append("passage: " + text)
    if len(buf_txt) >= ENCODE_CHUNK:
      pending_vecs.append(model.encode(buf_txt, batch_size=batch_size, normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=False))
      pending_ids.extend(buf_ids)
      n += len(buf_ids)
      buf_ids, buf_txt = [], []
      if len(pending_ids) >= SHARD:
        flush_shard(pending_ids, np.vstack(pending_vecs))
        pending_ids, pending_vecs = [], []
        print(f"  {skip + n:,} chunks, {n / (time.time() - t0):.0f}/s", flush=True)
  if buf_txt:
    pending_vecs.append(model.encode(buf_txt, batch_size=batch_size, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False))
    pending_ids.extend(buf_ids)
    n += len(buf_ids)
  if pending_ids:
    flush_shard(pending_ids, np.vstack(pending_vecs))
  dt = time.time() - t0
  print(f"embedded {n:,} new chunks in {dt:.0f}s ({n / max(dt, 1e-9):.0f}/s); total {skip + n:,}", flush=True)
  return skip + n


# ---------- index ----------

def _shards(d):
  ids = sorted(Path(d).glob("ids_*.npy"))
  return [(Path(d) / p.name.replace("ids_", "emb_"), p) for p in ids]


def build_from_arrays(chunks, n_total, kind=None, train_sample=None, seed=0):
  """chunks: iterable factory of (X float32, ids int64). Flat IP up to FLAT_MAX vectors, IVF-PQ (IP) above."""
  import faiss
  kind = kind or ("flat" if n_total <= FLAT_MAX else "ivfpq")
  if kind == "flat":
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(DIM))
  else:
    nlist = int(min(16384, max(64, 4 * math.sqrt(n_total))))
    quant = faiss.IndexFlatIP(DIM)
    index = faiss.IndexIVFPQ(quant, DIM, nlist, PQ_M, 8, faiss.METRIC_INNER_PRODUCT)
    train_sample = train_sample or max(200_000, 40 * nlist)  # FAISS wants >= 39 points per centroid
    rng = np.random.default_rng(seed)
    sample = []
    for X, _ in chunks():
      take = max(1, int(len(X) * min(1.0, train_sample / n_total)))
      sample.append(X[rng.choice(len(X), size=min(take, len(X)), replace=False)])
    S = np.vstack(sample).astype(np.float32)
    print(f"  training IVF{nlist},PQ{PQ_M} on {len(S):,} vectors", flush=True)
    index.train(S)
    index.nprobe = NPROBE
  for X, ids in chunks():
    index.add_with_ids(np.ascontiguousarray(X, dtype=np.float32), ids)
  return index


def build_index(corpus, subset=None, kind=None, out=None):
  import faiss
  d = Path(out or index_dir(corpus, subset))
  shards = _shards(d)
  if not shards:
    raise SystemExit(f"no embeddings in {d}; run embed first")
  n_total = sum(len(np.load(i, mmap_mode="r")) for _, i in shards)

  def chunks():
    for e, i in shards:
      yield np.load(e).astype(np.float32), np.load(i)

  t0 = time.time()
  index = build_from_arrays(chunks, n_total, kind)
  faiss.write_index(index, str(d / "index.faiss"))
  meta = {"corpus": corpus, "subset": subset, "n": n_total, "kind": type(index).__name__, "metric": "inner_product",
          "model": MODEL, "built_s": round(time.time() - t0)}
  (d / "index.json").write_text(json.dumps(meta, indent=1))
  print(json.dumps(meta), flush=True)
  return d / "index.faiss"


# ---------- search ----------

_CACHE = {}


def load_index(corpus, subset=None):
  import faiss
  key = (corpus, subset)
  if key not in _CACHE:
    index = faiss.read_index(str(index_dir(corpus, subset) / "index.faiss"))
    if hasattr(index, "nprobe"):
      index.nprobe = NPROBE
    else:
      try:
        faiss.extract_index_ivf(index).nprobe = NPROBE
      except RuntimeError:
        pass
    _CACHE[key] = index
  return _CACHE[key]


def search(corpus, queries, k=5, subset=None, model=None):
  """[[{chunk_id, doc_id, title, text, chunk_type, score}]] per query (score = cosine, higher = better)."""
  if model is None:
    if "model" not in _CACHE:  # not setdefault(..., load_model()): that reloads the model on every call
      _CACHE["model"] = load_model()
    model = _CACHE["model"]
  q = model.encode([f"query: {x}" for x in queries], normalize_embeddings=True, convert_to_numpy=True)
  D, I = load_index(corpus, subset).search(q.astype(np.float32), k)
  rows = corpus_db.chunks_by_rowid([i for r in I for i in r if i >= 0], corpus)
  out = []
  for dr, ir in zip(D, I):
    hits = []
    for s, i in zip(dr, ir):
      if i >= 0 and int(i) in rows:
        chunk_id, doc_id, title, text, chunk_type = rows[int(i)]
        hits.append({"chunk_id": chunk_id, "doc_id": doc_id, "title": title, "text": text, "chunk_type": chunk_type,
                     "score": float(s)})
    out.append(hits)
  return out


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("cmd", choices=["embed", "index", "search"])
  ap.add_argument("corpus", choices=sorted(corpus_db.CORPORA))
  ap.add_argument("query", nargs="?")
  ap.add_argument("--subset", choices=sorted(SUBSETS))
  ap.add_argument("--kind", choices=["flat", "ivfpq"])
  ap.add_argument("-k", type=int, default=5)
  a = ap.parse_args(argv)
  if a.cmd == "embed":
    embed(a.corpus, a.subset)
  elif a.cmd == "index":
    build_index(a.corpus, a.subset, a.kind)
  else:
    for h in search(a.corpus, [a.query], a.k, a.subset)[0]:
      print(f"{h['score']:.3f}  {h['chunk_id']}  {h['title']}\n       {h['text'][:200]}")


if __name__ == "__main__":
  main()
