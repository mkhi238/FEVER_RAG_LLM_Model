"""Fixed-size chunking for the paper-helper corpora (arXiv abstracts, arXiv full text, QASPER).

`perform_fixed_size_chunking` is the user's algorithm, unchanged except for `verbose`
(the per-document print is off during bulk ingestion; it would print once per paper).

How CharacterTextSplitter behaves here (worth knowing when reading the chunks):
- It first splits on the separator ("\n\n" = paragraph breaks), then greedily merges paragraphs into chunks
  of at most `chunk_size` characters.
- Overlap is made of whole paragraphs: it carries the last paragraphs of a chunk into the next one, up to
  `chunk_overlap` characters. A paragraph longer than the overlap is never repeated.
- A single paragraph longer than `chunk_size` is NOT cut; it becomes one oversized chunk (LangChain logs a
  warning, silenced below). arXiv abstracts have no blank lines, so each abstract stays one chunk.
- For full-text papers, chunk_texts(split_long=True) first puts blank lines between the sentences of any paragraph
  longer than chunk_size (split_long_paragraphs), so the same splitter packs sentences into <= chunk_size chunks.
"""
import logging
import re

from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

# "Created a chunk of size 1234, which is longer than the specified 1000" for every long paragraph.
logging.getLogger("langchain_text_splitters.base").setLevel(logging.ERROR)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def perform_fixed_size_chunking(document, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, verbose=True):
  """
  Performs fixed-size chunking on a document with specified overlap.

  Args:
      document (str): The text document to process
      chunk_size (int): The target size of each chunk in characters
      chunk_overlap (int): The number of characters of overlap between chunks
      verbose (bool): print the number of chunks (the original behaviour)

  Returns:
      list: The chunked documents with metadata
  """
  # Create the text splitter with optimal parameters
  text_splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    length_function=len,
  )

  # Split the text into chunks
  chunks = text_splitter.split_text(document)
  if verbose:
    print(f"Document split into {len(chunks)} chunks")

  # Convert to Document objects with metadata
  documents = []
  for i, chunk in enumerate(chunks):
    doc = Document(
      page_content=chunk,
      metadata={
        "chunk_id": i,
        "total_chunks": len(chunks),
        "chunk_size": len(chunk),
        "chunk_type": "fixed-size",
      },
    )
    documents.append(doc)

  return documents


_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")


def split_long_paragraphs(document, chunk_size=CHUNK_SIZE):
  """Pre-step (opt-in): a paragraph longer than chunk_size gets blank lines between its sentences, so the splitter
  above can pack those sentences into chunks of at most chunk_size (with its normal overlap) instead of leaving one
  oversized chunk. Short paragraphs and the paragraph breaks themselves are left as they are."""
  out = []
  for para in document.split("\n\n"):
    out.append("\n\n".join(_SENT_END.split(para)) if len(para) > chunk_size else para)
  return "\n\n".join(out)


def chunk_texts(document, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, split_long=False):
  """Just the chunk strings, for bulk ingestion (same splitter, no Document objects).
  split_long=True runs split_long_paragraphs first (full-text papers); False keeps the splitter's plain behaviour."""
  if split_long:
    document = split_long_paragraphs(document, chunk_size)
  return [d.page_content for d in perform_fixed_size_chunking(document, chunk_size, chunk_overlap, verbose=False)]
