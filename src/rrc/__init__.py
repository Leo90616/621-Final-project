"""rrc: Retrieval-augmented Repository Context experiments on RepoBench-Python.

Modules
-------
data        load / sample RepoBench v1.1 and build retrieval queries
codetok     lightweight code tokenizers (lexical baselines, BM25) and token counters
retrievers  random, Jaccard, edit-similarity, BM25, dense, hybrid (RRF)
prompts     token-budgeted prompt construction
controls    the different-repository control condition
llm         generation backends (Ollama, Hugging Face, mock) with a disk cache
metrics     Hit@K, MRR, exact match, edit similarity, paired significance tests
"""

__version__ = "0.3.0"
