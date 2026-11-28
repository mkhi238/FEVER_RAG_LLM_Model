import importlib

import pytest

MODULES = [
  "claimscan.config",
  "claimscan.data.fever_db",
  "claimscan.data.posttrain_store",
  "claimscan.neurosymbolic_layer",
  "claimscan.neurosymbolic_layer.score",
  "claimscan.neurosymbolic_layer.rules",
  "claimscan.neurosymbolic_layer.text",
  "claimscan.evidence.store",
  "claimscan.evidence.select",
  "claimscan.retrieval.hybrid_retriever",
  "claimscan.retrieval.faiss_batch",
  "claimscan.retrieval.bm25_retriever",
  "claimscan.retrieval.bm25_index",
  "claimscan.eval",
  "claimscan.eval.gold",
  "claimscan.eval.fever_eval",
  "claimscan.verifier.hf_nli",
  "claimscan.pipeline",
  "claimscan.api.schemas",
  "claimscan.api.deps",
  "claimscan.api.main",
  "claimscan.aggregation",
  "claimscan.instruct.schemas",
  "claimscan.instruct.chat_clients",
  "claimscan.instruct.rear_aggregator",
  "claimscan.instruct.front_decomposer",
  "claimscan.instruct.prompts",
  "claimscan.llm",
  "claimscan.llm.client",
  "claimscan.agents",
  "claimscan.agents.loop",
  "claimscan.graph",
  "claimscan.rerank",
  "claimscan.rerank.base",
  "claimscan.rerank.cohere",
  "claimscan.rerank.openai_llm",
  "claimscan.rerank.cross_encoder",
  "claimscan.serve",
  # natlog branch: FOL + natural-logic layer, per-task verifiers, decomposer, FOL eval mode
  "claimscan.neurosymbolic_layer.fol",
  "claimscan.neurosymbolic_layer.fol.formula",
  "claimscan.neurosymbolic_layer.fol.decomposition",
  "claimscan.neurosymbolic_layer.fol.hypothesis",
  "claimscan.neurosymbolic_layer.fol.check",
  "claimscan.neurosymbolic_layer.fol.compose",
  "claimscan.neurosymbolic_layer.fol.verify",
  "claimscan.neurosymbolic_layer.fol.reward",
  "claimscan.neurosymbolic_layer.fol.sft_data",
  "claimscan.neurosymbolic_layer.natlog",
  "claimscan.neurosymbolic_layer.natlog.automaton",
  "claimscan.neurosymbolic_layer.natlog.ops",
  "claimscan.neurosymbolic_layer.natlog.spans",
  "claimscan.neurosymbolic_layer.natlog.align",
  "claimscan.neurosymbolic_layer.natlog.verify",
  "claimscan.verifier.tasks",
  "claimscan.verifier.task_data",
  "claimscan.verifier.train_task_adapter",
  "claimscan.instruct.prompts",
  "claimscan.instruct.front_decomposer",
  "claimscan.eval.fol_suite",
  "claimscan.eval.decomposer_validity",
]
NEEDS_FAISS = [
  "claimscan.retrieval.faiss_retriever",
  "claimscan.retrieval.faiss_indexer",
  "claimscan.retrieval.faiss_embeddings",
  "claimscan.eval.eval_retriever",
  "claimscan.eval.benchmark",
  "claimscan.tracking",
  "claimscan.retrieval.faiss_extend",
  "claimscan.retrieval.faiss_pq",
  "claimscan.graph.make_graphs",
  "claimscan.graph.retriever_recall",
]
# Not imported on purpose: claimscan.instruct.posttraining (a training script: it loads Gemma and trains at import).


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
  importlib.import_module(name)


@pytest.mark.parametrize("name", NEEDS_FAISS)
def test_import_retrieval(name):
  pytest.importorskip("faiss")
  pytest.importorskip("sentence_transformers")
  importlib.import_module(name)
