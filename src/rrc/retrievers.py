"""Retrievers that rank a task's candidate snippets for a query.

Every retriever returns a full ranking: a permutation of candidate indices, best first.
Ties keep the original candidate order (Python's stable sort), as in the RepoBench code.

Baselines (from RepoBench-R):  random, jaccard, edit, dense with CodeBERT / UniXcoder
Methods under study:           bm25 (sparse), dense (UniXcoder), hybrid (RRF of bm25 + dense)
"""

from __future__ import annotations

import hashlib
import math
import random
from abc import ABC, abstractmethod
from collections import Counter
from difflib import SequenceMatcher
from typing import Callable, Sequence

import numpy as np

from .codetok import bm25_terms, code_tokens

Tokenizer = Callable[[str], list[str]]


def _rank_by_scores(scores: Sequence[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def stable_seed(*parts) -> int:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:16], 16)


class Retriever(ABC):
    name: str = "base"

    @abstractmethod
    def scores(self, query: str, candidates: list[str]) -> list[float]:
        """Higher = more relevant. One score per candidate."""

    def rank(self, query: str, candidates: list[str], key: str = "") -> list[int]:
        if not candidates:
            return []
        return _rank_by_scores(self.scores(query, candidates))


# ------------------------------------------------------------------ baselines

class RandomRetriever(Retriever):
    """Uniformly random ranking, deterministic per (seed, sample key)."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def scores(self, query, candidates):  # pragma: no cover - rank() is overridden
        raise NotImplementedError

    def rank(self, query, candidates, key=""):
        order = list(range(len(candidates)))
        random.Random(stable_seed(self.seed, key)).shuffle(order)
        return order


class JaccardRetriever(Retriever):
    """|A ∩ B| / |A ∪ B| over token sets (RepoBench lexical baseline)."""

    name = "jaccard"

    def __init__(self, tokenizer: Tokenizer = code_tokens):
        self.tok = tokenizer

    def scores(self, query, candidates):
        q = set(self.tok(query))
        out = []
        for c in candidates:
            s = set(self.tok(c))
            u = q | s
            out.append(len(q & s) / len(u) if u else 0.0)
        return out


class EditSimRetriever(Retriever):
    """difflib SequenceMatcher ratio over token sequences (RepoBench lexical baseline)."""

    name = "edit"

    def __init__(self, tokenizer: Tokenizer = code_tokens):
        self.tok = tokenizer

    def scores(self, query, candidates):
        q = self.tok(query)
        return [SequenceMatcher(None, q, self.tok(c)).ratio() for c in candidates]


# ----------------------------------------------------------------------- BM25

class BM25Retriever(Retriever):
    """Okapi BM25 over the task's candidate pool (Robertson & Zaragoza, 2009).

    IDF uses the Lucene form log(1 + (N - n + 0.5) / (n + 0.5)), which stays positive on
    the small per-task pools RepoBench provides (5-60 snippets).
    """

    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75, tokenizer: Tokenizer = bm25_terms):
        self.k1, self.b, self.tok = k1, b, tokenizer

    def scores(self, query, candidates):
        docs = [self.tok(c) for c in candidates]
        n_docs = len(docs)
        lens = [len(d) for d in docs]
        avgdl = (sum(lens) / n_docs) if n_docs else 0.0
        if avgdl == 0:
            return [0.0] * n_docs
        df = Counter()
        for d in docs:
            df.update(set(d))
        tfs = [Counter(d) for d in docs]
        q_terms = self.tok(query)
        out = []
        for tf, dl in zip(tfs, lens):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * dl / avgdl)
            for t in q_terms:  # repeated query terms count repeatedly, as in classic BM25
                f = tf.get(t, 0)
                if f:
                    idf = math.log(1 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
                    s += idf * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out


# ---------------------------------------------------------------------- dense

class Encoder(ABC):
    name: str = "encoder"

    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised embeddings, shape (len(texts), dim). Empty text -> zeros."""


class CachedEncoder(Encoder):
    """Memoises embeddings by text; RepoBench repeats the same snippets across tasks."""

    def __init__(self, inner: Encoder, max_items: int = 500_000):
        self.inner, self.name = inner, inner.name
        self._cache: dict[str, np.ndarray] = {}
        self.max_items = max_items

    def encode(self, texts):
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            vecs = self.inner.encode(missing)
            if len(self._cache) + len(missing) > self.max_items:
                self._cache.clear()
            for t, v in zip(missing, vecs):
                self._cache[t] = v
        return np.stack([self._cache[t] for t in texts]) if texts else np.zeros((0, 0))


class HFEncoder(Encoder):
    """Mean-pooled transformer encoder (UniXcoder, CodeBERT, or any BERT-style model).

    UniXcoder inputs follow its encoder-only format: <s> <encoder-only> </s> tokens </s>.
    Other models use the tokenizer's default special tokens. Embeddings are the mean of the
    last hidden states over non-padding tokens, then L2-normalised, so the dot product is
    the cosine similarity used by RepoBench.
    """

    def __init__(self, model_name: str = "microsoft/unixcoder-base", device: str | None = None,
                 max_length: int = 512, batch_size: int = 32, tokenizer=None, model=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.name = model_name.split("/")[-1]
        self.device = device or pick_device()
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.model = (model or AutoModel.from_pretrained(model_name)).to(self.device).eval()
        self.max_length = max_length
        self.batch_size = batch_size
        self.unixcoder = "unixcoder" in model_name.lower()
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

    def _ids(self, text: str) -> list[int]:
        tok = self.tokenizer
        if self.unixcoder:
            toks = tok.tokenize(text)[: self.max_length - 4]
            toks = [tok.cls_token, "<encoder-only>", tok.sep_token] + toks + [tok.sep_token]
            return tok.convert_tokens_to_ids(toks)
        return tok(text, truncation=True, max_length=self.max_length)["input_ids"]

    def encode(self, texts):
        torch = self.torch
        hidden = self.model.config.hidden_size
        out = np.zeros((len(texts), hidden), dtype=np.float32)
        todo = [i for i, t in enumerate(texts) if t.strip()]
        # sort by length so each batch pads as little as possible
        todo.sort(key=lambda i: len(texts[i]))
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start: start + self.batch_size]
            ids = [self._ids(texts[i]) for i in batch]
            width = max(len(x) for x in ids)
            input_ids = torch.full((len(ids), width), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(ids), width), dtype=torch.long)
            for r, x in enumerate(ids):
                input_ids[r, : len(x)] = torch.tensor(x, dtype=torch.long)
                mask[r, : len(x)] = 1
            input_ids, mask = input_ids.to(self.device), mask.to(self.device)
            with torch.no_grad():
                h = self.model(input_ids=input_ids, attention_mask=mask)[0]
                m = mask.unsqueeze(-1).to(h.dtype)
                emb = (h * m).sum(1) / m.sum(1).clamp(min=1)
                emb = torch.nn.functional.normalize(emb.float(), dim=-1)
            out[batch] = emb.cpu().numpy()
        return out


class HashingEncoder(Encoder):
    """Bag-of-tokens hashing vectors. For offline smoke tests only, not a real baseline."""

    name = "hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in bm25_terms(t):
                out[i, stable_seed(tok) % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


class DenseRetriever(Retriever):
    """Cosine similarity between query and candidate embeddings."""

    def __init__(self, encoder: Encoder, name: str | None = None):
        self.encoder = encoder
        self.name = name or "dense"

    def scores(self, query, candidates):
        vecs = self.encoder.encode([query] + list(candidates))
        return (vecs[1:] @ vecs[0]).tolist()


# --------------------------------------------------------------------- hybrid

def rrf_fuse(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None) -> list[int]:
    """Reciprocal rank fusion (Cormack et al., 2009): score(d) = Σ w / (k + rank_d).

    Ties are broken by the first ranking.
    """
    weights = weights or [1.0] * len(rankings)
    n = len(rankings[0])
    score = [0.0] * n
    for w, r in zip(weights, rankings):
        for pos, d in enumerate(r):
            score[d] += w / (k + pos + 1)
    first_pos = {d: p for p, d in enumerate(rankings[0])}
    return sorted(range(n), key=lambda d: (-score[d], first_pos[d]))


class HybridRetriever(Retriever):
    """RRF fusion of a sparse and a dense ranking."""

    def __init__(self, sparse: Retriever, dense: Retriever, k: int = 60,
                 weights: tuple[float, float] = (1.0, 1.0), name: str = "hybrid"):
        self.sparse, self.dense, self.k, self.weights, self.name = sparse, dense, k, list(weights), name

    def scores(self, query, candidates):  # pragma: no cover - rank() is overridden
        raise NotImplementedError

    def rank(self, query, candidates, key=""):
        if not candidates:
            return []
        return rrf_fuse([self.sparse.rank(query, candidates, key),
                         self.dense.rank(query, candidates, key)], self.k, self.weights)


# -------------------------------------------------------------------- helpers

def pick_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


DENSE_MODELS = {
    "unixcoder": "microsoft/unixcoder-base",
    "codebert": "microsoft/codebert-base",
}


def build_retrievers(methods: list[str], *, seed: int = 0, dense_model: str = "unixcoder",
                     encoder: Encoder | None = None, lexical_tokenizer: Tokenizer | None = None,
                     rrf_k: int = 60, device: str | None = None) -> dict[str, Retriever]:
    """Create retrievers by name.

    Names: random, jaccard, edit, bm25, dense (uses `dense_model`), dense-<alias or HF id>
    (extra dense baselines, e.g. dense-codebert), hybrid (bm25 + `dense_model`).
    """
    lex = lexical_tokenizer or code_tokens
    encoders: dict[str, Encoder] = {}

    def get_encoder(alias: str) -> Encoder:
        if encoder is not None:
            return encoder
        if alias not in encoders:
            hf_id = DENSE_MODELS.get(alias, alias)
            encoders[alias] = CachedEncoder(HFEncoder(hf_id, device=device))
        return encoders[alias]

    out: dict[str, Retriever] = {}
    for m in methods:
        if m == "random":
            out[m] = RandomRetriever(seed)
        elif m == "jaccard":
            out[m] = JaccardRetriever(lex)
        elif m == "edit":
            out[m] = EditSimRetriever(lex)
        elif m == "bm25":
            out[m] = BM25Retriever()
        elif m == "dense":
            out[m] = DenseRetriever(get_encoder(dense_model), name="dense")
        elif m.startswith("dense-"):
            out[m] = DenseRetriever(get_encoder(m[len("dense-"):]), name=m)
        elif m == "hybrid":
            out[m] = HybridRetriever(BM25Retriever(),
                                     DenseRetriever(get_encoder(dense_model)), k=rrf_k)
        else:
            raise ValueError(f"unknown retrieval method {m!r}")
    return out
