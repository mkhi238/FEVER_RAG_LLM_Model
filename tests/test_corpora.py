"""Paper-helper corpora: the fixed-size chunker, the per-corpus SQLite store and the FAISS index builder.
Offline, no artifacts: tiny in-memory inputs and a tmp SQLite file."""
import json

import numpy as np
import pytest

from claimscan.data import chunking, corpus_db


# ---------- chunking (the user's fixed-size splitter) ----------

def test_short_document_is_one_chunk():
  docs = chunking.perform_fixed_size_chunking("one paragraph only", verbose=False)
  assert len(docs) == 1
  assert docs[0].page_content == "one paragraph only"
  assert docs[0].metadata == {"chunk_id": 0, "total_chunks": 1, "chunk_size": 18, "chunk_type": "fixed-size"}


def test_paragraphs_merge_up_to_chunk_size_with_overlap():
  paras = [f"p{i} " + "x" * 145 for i in range(10)]  # 10 paragraphs of 149 chars
  docs = chunking.perform_fixed_size_chunking("\n\n".join(paras), chunk_size=500, chunk_overlap=200, verbose=False)
  assert len(docs) > 1
  assert all(d.metadata["total_chunks"] == len(docs) for d in docs)
  assert all(len(d.page_content) <= 500 for d in docs)
  # overlap is whole paragraphs: the last paragraph of chunk i opens chunk i+1
  first, second = docs[0].page_content.split("\n\n"), docs[1].page_content.split("\n\n")
  assert first[-1] == second[0]
  # every paragraph survives
  joined = "\n\n".join(d.page_content for d in docs)
  assert all(p in joined for p in paras)


def test_long_paragraph_is_not_cut():
  long = "y" * 2500
  docs = chunking.perform_fixed_size_chunking(long, verbose=False)
  assert [d.page_content for d in docs] == [long]


def test_chunk_texts_matches_documents():
  text = "a" * 600 + "\n\n" + "b" * 600
  assert chunking.chunk_texts(text) == [d.page_content for d in chunking.perform_fixed_size_chunking(text, verbose=False)]


def test_verbose_prints(capsys):
  chunking.perform_fixed_size_chunking("hi")
  assert "Document split into 1 chunks" in capsys.readouterr().out


# ---------- corpus_db ----------

def test_safe_refuses_paths_outside_d_and_e():
  with pytest.raises(RuntimeError):
    corpus_db._safe("/home/someone/x.sqlite")
  with pytest.raises(RuntimeError):
    corpus_db._safe("/tmp/x.sqlite")


def test_abstract_doc_is_one_chunk_with_title():
  rec = {"id": "2301.01234", "title": "A  Title\n here", "abstract": "Line one\nline two.", "categories": "cs.CL cs.LG",
         "authors": "A. B", "license": None, "doi": None, "versions": [{"version": "v1", "created": "Mon, 2 Jan 2023"}]}
  (doc_id, title, meta), chunks = corpus_db.abstract_doc(rec)
  assert doc_id == "arxiv:2301.01234"
  assert title == "A Title here"
  assert chunks == ["A Title here. Line one line two."]
  assert meta["categories"] == ["cs.CL", "cs.LG"] and meta["date"] == "Mon, 2 Jan 2023"


def test_qasper_text_has_paragraph_breaks():
  rec = {"title": "T", "abstract": "Abs.", "full_text": {"section_name": ["Intro", None],
                                                         "paragraphs": [["p1", "p2"], ["p3"]]}}
  assert corpus_db.qasper_text(rec) == "# T\n\nAbs.\n\n## Intro\n\np1\n\np2\n\np3"


def test_fulltext_title():
  assert corpus_db.fulltext_title("intro\n# The Paper  Title\n\nbody") == "The Paper Title"


def test_writer_and_reads(tmp_path):
  db = tmp_path / "c.sqlite"
  w = corpus_db.Writer("x", db=db)
  w.add("doc:a", "A", {"categories": ["cs.CL"]}, ["chunk a0", "chunk a1"], "fixed-size")
  w.add("doc:b", "B", {"categories": ["math.RT"]}, ["chunk b0"], "fixed-size", [("doc:b", "q1", "why?", "[]")])
  path = w.close()
  assert path == db and db.exists() and not db.with_suffix(".building.sqlite").exists()
  s = corpus_db.stats("x", db=db)
  assert (s["docs"], s["chunks"], s["questions"]) == (2, 3, 1)
  rows = list(corpus_db.iter_chunks(db=db, batch=2))
  assert [t for _, t in rows] == ["chunk a0", "chunk a1", "chunk b0"]
  got = corpus_db.chunks_by_rowid([r for r, _ in rows], db=db)
  assert got[rows[1][0]] == ("doc:a#1", "doc:a", "A", "chunk a1", "fixed-size")
  # the subset filter used by corpus_index
  from claimscan.retrieval import corpus_index
  ml = list(corpus_db.iter_chunks(db=db, where=corpus_index._where("mlnlp")))
  assert [t for _, t in ml] == ["chunk a0", "chunk a1"]
  with corpus_db.connect(db=db) as con:
    assert json.loads(con.execute("SELECT meta FROM docs WHERE doc_id='doc:a'").fetchone()[0]) == {"categories": ["cs.CL"]}


# ---------- FAISS index builder ----------

@pytest.mark.parametrize("kind", ["flat", "ivfpq"])
def test_build_from_arrays_returns_rowids(kind):
  pytest.importorskip("faiss")
  from claimscan.retrieval import corpus_index
  rng = np.random.default_rng(0)
  X = rng.normal(size=(3000, corpus_index.DIM)).astype(np.float32)
  X /= np.linalg.norm(X, axis=1, keepdims=True)
  ids = np.arange(1000, 4000, dtype=np.int64)

  def chunks():
    for i in range(0, 3000, 1000):
      yield X[i:i + 1000], ids[i:i + 1000]

  index = corpus_index.build_from_arrays(chunks, 3000, kind=kind, train_sample=3000)
  if kind == "ivfpq":
    index.nprobe = index.nlist  # exhaustive, so the test checks ids, not recall
  D, I = index.search(X[:5], 3)
  assert list(I[:, 0]) == list(ids[:5])
  assert np.all(D[:, 0] >= D[:, 1])  # inner product: higher = better


# ---------- added: long-paragraph pre-step, Wiktionary parser, per-chunk types ----------

def test_split_long_paragraphs_packs_sentences():
  sents = [f"Sentence number {i} is here and it is long enough to matter." for i in range(40)]  # ~2.4k chars
  text = "Short intro.\n\n" + " ".join(sents)
  plain = chunking.chunk_texts(text)
  split = chunking.chunk_texts(text, split_long=True)
  assert max(len(c) for c in plain) > 2000          # the splitter alone leaves one oversized chunk
  assert len(split) > 2 and all(len(c) <= 1000 for c in split)
  assert all(s in "\n\n".join(split) for s in sents)  # nothing lost


def test_split_long_paragraphs_leaves_short_text():
  text = "One. Two.\n\nThree."
  assert chunking.split_long_paragraphs(text) == text


def test_parse_wiktionary():
  entry = ("Word: dictionary\n\nPart of Speech: noun\n\nDefinition 1:  A reference work with a list of words.\n"
           "Examples:\n  - I looked it up in the dictionary.\n\nDefinition 2:  A data structure.\n\n"
           "Related Words: lexicon")
  word, pos, defs, exs = corpus_db.parse_wiktionary(entry)
  assert (word, pos) == ("dictionary", "noun")
  assert defs == ["A reference work with a list of words.", "A data structure."]
  assert exs == ["I looked it up in the dictionary."]


def test_writer_per_chunk_types(tmp_path):
  db = tmp_path / "d.sqlite"
  w = corpus_db.Writer("x", db=db)
  w.add("def:w", "w", {}, ["w: a def", "w, example: an ex"], ["definition", "example"])
  w.close()
  with corpus_db.connect(db=db) as con:
    assert con.execute("SELECT chunk_type FROM chunks ORDER BY rowid").fetchall() == [("definition",), ("example",)]


# ---------- task router ----------

def _hit(cid, ctype="definition"):
  return {"chunk_id": cid, "doc_id": cid.split("#")[0], "title": cid, "text": cid, "chunk_type": ctype, "score": 1.0}


def test_router_filters_types_merges_and_reports_missing():
  from claimscan.retrieval import task_router
  calls = []

  def search(corpus, queries, k, subset):
    calls.append((corpus, subset, k))
    if corpus == "definitions":
      return [[_hit("def:a#0", "example"), _hit("def:a#1", "definition"), _hit("def:b#0", "definition")]]
    return [[_hit("arxiv:1#0", "abstract"), _hit("def:a#1", "definition")]]

  r = task_router.route("define", "x", k=3, search=search, has_index=lambda c, s: True, lookup=lambda *a: [])
  assert r["searched"] == ["definitions", "arxiv_abstracts", "pwc", "acronyms"] and r["missing"] == []
  ids = [h["chunk_id"] for h in r["hits"]]
  assert "def:a#0" not in ids              # an example chunk is filtered out for Define
  assert ids[0] == "def:a#1"               # found by both corpora -> highest RRF
  assert calls[0] == ("definitions", None, 12)  # over-fetch when filtering

  r = task_router.route("question", "x", search=search, has_index=lambda c, s: c == "qasper")
  assert r["searched"] == ["qasper"] and r["missing"] == ["qasa", "arxiv_fulltext_mlnlp"]


def test_router_leaves_verify_to_the_fever_pipeline():
  from claimscan.retrieval import task_router
  r = task_router.route("verify", "x", search=lambda *a: 1 / 0, has_index=lambda c, s: True)
  assert r["hits"] == [] and "FEVER pipeline" in r["note"]
  with pytest.raises(ValueError):
    task_router.route("summarise", "x")


# ---------- pwc spam filter, acronym pairs ----------

def test_pwc_spam_filter():
  assert corpus_db.pwc_spam("ReLU", "How Do I Communicate to Expedia? Call +1-(888) 829 (0881) for Live Support")
  assert corpus_db.pwc_spam("{Urgente~Teléfono}¿Cómo hablo con una persona?", "")
  assert not corpus_db.pwc_spam("Dropout", "**Dropout** is a regularization technique with probability $p=0.5$.")
  assert not corpus_db.pwc_spam("ATIS", "The **ATIS** (Airline Travel Information Systems) dataset has 17 intents.")
  assert corpus_db.strip_md("**MNIST** [site](http://x.y) data") == "MNIST site data"


def test_acronym_pairs_from_bio_labels():
  toks = ["What", "is", "called", "controlled", "natural", "language", "(", "CNL", ")", "here", "."]
  labs = [4, 4, 4, 0, 2, 2, 4, 1, 4, 4, 4]
  assert corpus_db.acronym_pairs(toks, labs) == [("CNL", "controlled natural language")]
  assert corpus_db.acronym_pairs(["the", "CNN", "is"], [4, 1, 4]) == []  # no long form in the sentence
  assert corpus_db.detok(["a", "(", "CNL", ")", "."]) == "a (CNL)."
  assert corpus_db.acronym_matches("LSTM", "Long Short - Term Memory")
  assert not corpus_db.acronym_matches("NLI", "mean squared error")
  assert not corpus_db.acronym_matches("CNN", "Recurrent Neural Network")


# ---------- Define: exact term lookup first; pwc placeholders ----------

def test_lookup_title_ignores_case_and_puts_human_sources_first(tmp_path):
  db = tmp_path / "defs.sqlite"
  w = corpus_db.Writer("x", db=db)
  w.add("def:generated:bleu", "bleu", {}, ["Bleu is a metric.", "Bleu is cheese."], "definition")
  w.add("def:wiktionary:BLEU:noun", "BLEU", {}, ["BLEU (noun): bilingual evaluation understudy", "BLEU, example: x"],
        ["definition", "example"])
  w.add("def:wiktionary:blue:adj", "blue", {}, ["blue (adj): a colour"], "definition")
  w.close()
  hits = corpus_db.lookup_title(" bleu ", db=db, types={"definition"})
  assert [h["chunk_id"] for h in hits] == ["def:wiktionary:BLEU:noun#0", "def:generated:bleu#0", "def:generated:bleu#1"]
  assert corpus_db.lookup_title("", db=db) == [] and corpus_db.lookup_title("bleus", db=db) == []


def test_router_puts_exact_matches_first_and_keeps_dense_slots():
  from claimscan.retrieval import task_router

  def lookup(corpus, term, types):
    return [_hit(f"{corpus}:{term}#{i}") for i in range(5)] if corpus == "definitions" else []

  def search(corpus, queries, k, subset):
    return [[_hit("def:x:{}#0".format(corpus)), _hit("definitions:overfitting#0")]]

  r = task_router.route("define", "overfitting", k=5, search=search, has_index=lambda c, s: True, lookup=lookup)
  ids = [h["chunk_id"] for h in r["hits"]]
  assert r["exact"] == 3 and ids[:3] == [f"definitions:overfitting#{i}" for i in range(3)]
  assert all(h["source"] == "definitions:exact" and h["rrf"] is None for h in r["hits"][:3])
  assert len(ids) == 5 and len(set(ids)) == 5            # dense hits fill the rest, no duplicates
  assert task_router.route("question", "x", search=search, has_index=lambda c, s: True,
                           lookup=lambda *a: 1 / 0)["exact"] == 0  # no exact step outside Define


def test_pwc_placeholder():
  assert corpus_db.pwc_placeholder("Please enter a description about the method here")
  assert corpus_db.pwc_placeholder("See the description in the github repository")
  assert corpus_db.pwc_placeholder("For a detailed description, we refer to Section 3 in our research article.")
  assert not corpus_db.pwc_placeholder("**Dropout** is a regularization technique that randomly zeroes activations.")
  assert not corpus_db.pwc_placeholder("A dataset of 10k images. " * 10 + "See the paper for details.")  # long = real
