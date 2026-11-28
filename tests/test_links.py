"""fever_db links table: built from a tiny fake wiki-pages zip, looked up with linked_pages()."""
import json
import zipfile

from claimscan.data import fever_db

PAGES = [
  {"id": "Titanic_-LRB-1997_film-RRB-", "lines":
    "0\tTitanic is a 1997 film directed by James Cameron .\tJames Cameron\tJames Cameron\tepic\tEpic film\n"
    "1\tIt stars Leonardo DiCaprio .\tLeonardo DiCaprio\tLeonardo DiCaprio\n"
    "2\tNo links here ."},
  {"id": "James_Cameron", "lines":
    "0\tJames Cameron is a Canadian filmmaker .\tAliens\tAliens (film)\tTitanic\tTitanic (1997 film)"},
]


def _zip(tmp_path):
  path = tmp_path / "wiki-pages.zip"
  with zipfile.ZipFile(path, "w") as z:
    z.writestr("wiki-pages/wiki-001.jsonl", "\n".join(json.dumps(p) for p in PAGES) + "\n")
  return path


def test_page_id_matches_fever_ids():
  assert fever_db.page_id("Aliens (film)") == "Aliens_-LRB-film-RRB-"
  assert fever_db.page_id("James Cameron") == "James_Cameron"


def test_build_links_and_lookup(tmp_path):
  db = tmp_path / "f.sqlite"
  fever_db.build_links(_zip(tmp_path), db)
  assert fever_db.linked_pages([("Titanic_-LRB-1997_film-RRB-", 0)], db=db) == ["Epic_film", "James_Cameron"]
  hits = [{"id": "Titanic_-LRB-1997_film-RRB-", "line": 0}, {"id": "Titanic_-LRB-1997_film-RRB-", "line": 1},
          {"id": "James_Cameron", "line": 0}]
  # deduplicated, the hit pages themselves excluded, first-seen order, capped
  assert fever_db.linked_pages(hits, db=db) == ["Epic_film", "Leonardo_DiCaprio", "Aliens_-LRB-film-RRB-"]
  assert fever_db.linked_pages(hits, limit=2, db=db) == ["Epic_film", "Leonardo_DiCaprio"]
  assert fever_db.linked_pages([("Titanic_-LRB-1997_film-RRB-", 2)], db=db) == []


def test_build_links_is_idempotent(tmp_path):
  db = tmp_path / "f.sqlite"
  fever_db.build_links(_zip(tmp_path), db)
  fever_db.build_links(_zip(tmp_path), db)
  with fever_db.connect(db) as con:
    assert con.execute("SELECT COUNT(*) FROM links").fetchone()[0] == 5


def test_no_links_table_gives_empty(tmp_path):
  db = tmp_path / "f.sqlite"
  fever_db.write_sentences([("A", 0, "a")], db)
  assert fever_db.linked_pages([("A", 0)], db=db) == []
