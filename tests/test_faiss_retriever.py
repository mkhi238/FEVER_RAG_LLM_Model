"""FAISSRetriever (claimscan/retrieval/faiss_retriever.py) on a tiny IVF index with a stub encoder.

No model download, no artifacts. Covers: loading index + docids CSV, the size check, search / batch search
returning {"id", "line", "score"} with Page#line split, -1 padding skipped, and eval_retriever.faiss_pages
on the retriever's docids.
"""
import numpy as np
import pandas as pd
import pytest

faiss = pytest.importorskip("faiss")
pytest.importorskip("sentence_transformers")
fr = pytest.importorskip("claimscan.retrieval.faiss_retriever")

DIM = 16
IDS = [f"Page_{i // 4}#{i % 4}" for i in range(200)] + ["No_Line_Page", "Bad_Line#x"]


class _StubEncoder:
  """encode(["query: <i>"]) -> the stored vector of doc i (so doc i must come back first)."""
  def __init__(self, X):
    self.X = X

  def encode(self, texts, **kw):
    return np.stack([self.X[int(t.split(": ", 1)[1])] for t in texts])


@pytest.fixture
def retriever(tmp_path, monkeypatch):
  rng = np.random.default_rng(0)
  X = rng.standard_normal((len(IDS), DIM)).astype(np.float32)
  X /= np.linalg.norm(X, axis=1, keepdims=True)
  quant = faiss.IndexFlatL2(DIM)
  index = faiss.IndexIVFFlat(quant, DIM, 4)   # exact within a list, so doc i is its own top hit (PQ: test_faiss_pq.py)
  index.train(X)
  index.add(X)
  faiss.write_index(index, str(tmp_path / "idx.bin"))
  pd.DataFrame({"docid": IDS}).to_csv(tmp_path / "ids.csv", index=False)
  monkeypatch.setattr(fr, "SentenceTransformer", lambda name, device=None: _StubEncoder(X))
  return fr.FAISSRetriever(tmp_path, index_file="idx.bin", docids_file="ids.csv", nprobe=4)


def test_search_returns_page_line_score(retriever):
  hits = retriever.search("7", k=5)
  assert 1 <= len(hits) <= 5 and set(hits[0]) == {"id", "line", "score"}
  assert {"id": "Page_1", "line": 3} == {k: hits[0][k] for k in ("id", "line")}   # doc 7 = Page_1#3
  assert all(isinstance(h["line"], int) and isinstance(h["score"], float) for h in hits)
  scores = [h["score"] for h in hits]
  assert scores == sorted(scores)   # L2: lower = better, in order


def test_ids_without_or_with_bad_line(retriever):
  ids = {(h["id"], h["line"]) for h in retriever.search("200", k=50) + retriever.search("201", k=50)}
  assert ("No_Line_Page", -1) in ids and ("Bad_Line", -1) in ids


def test_batch_matches_single(retriever):
  batch = retriever.batch_multiple_queries(["3", "42"], k=5)
  for q, hits in zip(["3", "42"], batch):
    single = retriever.search(q, k=5)
    assert [(h["id"], h["line"]) for h in hits] == [(h["id"], h["line"]) for h in single]


def test_k_larger_than_probed_lists_skips_padding(retriever):
  retriever.index.nprobe = 1
  hits = retriever.search("0", k=len(IDS))
  assert len(hits) < len(IDS)   # FAISS pads with -1, which search drops


def test_docid_count_must_match_index(tmp_path, monkeypatch):
  X = np.eye(DIM, dtype=np.float32)
  index = faiss.IndexFlatL2(DIM)
  index.add(X)
  faiss.write_index(index, str(tmp_path / "idx.bin"))
  pd.DataFrame({"docid": ["A#0"] * (DIM - 1)}).to_csv(tmp_path / "ids.csv", index=False)
  monkeypatch.setattr(fr, "SentenceTransformer", lambda name, device=None: _StubEncoder(X))
  with pytest.raises(ValueError, match="Mismatch"):
    fr.FAISSRetriever(tmp_path, index_file="idx.bin", docids_file="ids.csv")


def test_missing_files_raise(tmp_path, monkeypatch):
  monkeypatch.setattr(fr, "SentenceTransformer", lambda name, device=None: None)
  with pytest.raises(FileNotFoundError):
    fr.FAISSRetriever(tmp_path, index_file="nope.bin", docids_file="nope.csv")


def test_faiss_pages_on_retriever(retriever):
  """eval_retriever.faiss_pages: the normalized page titles the index covers, read from the retriever's docids."""
  er = pytest.importorskip("claimscan.eval.eval_retriever")
  from claimscan.eval.gold import norm_title
  expected = {norm_title(d.rsplit("#", 1)[0]) for d in IDS}
  assert er.faiss_pages(retriever) == expected
