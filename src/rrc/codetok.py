"""Code tokenization for lexical retrieval, and token counting for prompt budgets."""

from __future__ import annotations

import re
from functools import lru_cache

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|\S")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def code_tokens(text: str) -> list[str]:
    """Identifiers, numbers and single punctuation characters, case preserved.

    Used by the Jaccard and edit-similarity baselines. (The original RepoBench-R used the
    CodeGen BPE tokenizer; pass --lexical-tokenizer to scripts/run_retrieval.py to match it.)
    """
    return _TOKEN_RE.findall(text)


def split_identifier(ident: str) -> list[str]:
    """`getUserName` / `get_user_name` -> ['get', 'user', 'name'] (lower-cased)."""
    parts = []
    for chunk in ident.split("_"):
        if chunk:
            parts.extend(p.lower() for p in _CAMEL_RE.findall(chunk))
    return parts


def bm25_terms(text: str) -> list[str]:
    """Terms for BM25: each identifier (lower-cased) plus its sub-words when it has several.

    Punctuation is dropped. Keeping the whole identifier rewards exact symbol matches
    (`build_vision_tower`), while sub-words give partial credit (`vision`, `tower`).
    """
    terms: list[str] = []
    for ident in _IDENT_RE.findall(text):
        low = ident.lower()
        terms.append(low)
        parts = split_identifier(ident)
        if len(parts) > 1:
            terms.extend(parts)
    return terms


class HFLexicalTokenizer:
    """Wrap a Hugging Face tokenizer (e.g. Salesforce/codegen-350M-multi) for lexical baselines."""

    def __init__(self, name: str):
        from transformers import AutoTokenizer
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)

    def __call__(self, text: str) -> list[str]:
        return self.tok.tokenize(text)


# --------------------------------------------------------------------- budgets

class TokenCounter:
    """Counts prompt tokens for the context budget.

    Default: GPT-4's cl100k_base via tiktoken, the same unit RepoBench uses to define its
    length levels. If tiktoken's encoding file cannot be loaded (offline), falls back to a
    regex approximation and records that in `self.kind` so runs are not silently mixed.
    """

    def __init__(self, kind: str = "tiktoken"):
        self.kind = kind
        self._enc = None
        if kind == "tiktoken":
            try:
                import tiktoken
                self._enc = tiktoken.get_encoding("cl100k_base")
            except Exception as e:  # noqa: BLE001 - offline / missing package
                print(f"[TokenCounter] tiktoken unavailable ({type(e).__name__}); "
                      "using regex approximation")
                self.kind = "approx"
        elif kind != "approx":
            raise ValueError(f"unknown token counter {kind!r}")

    @lru_cache(maxsize=200_000)
    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._enc is not None:
            return len(self._enc.encode(text, disallowed_special=()))
        # ~1 token per identifier/number/punctuation char, +1 per newline.
        return len(_TOKEN_RE.findall(text)) + text.count("\n")
