"""Control conditions that change *which* code is in the prompt, not how it is ranked.

different-repository control (`other_repo`)
    The prompt gets snippets from tasks in *other* repositories instead of the task's own
    candidates, with the same amount of cross-file text as the `random` condition for that task.
    Prompt format, length and in-file code stay the same; only repository-specific information
    is removed. Compared with `random` (the task's own candidates in random order), it separates
    "code from this repository helps" from "any extra code in the prompt helps".
"""

from __future__ import annotations

import random

from .codetok import TokenCounter
from .prompts import snippet_block


def _stable_seed(*parts) -> int:
    import hashlib

    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16)


def donor_context(sample: dict, pool: list[dict], counter: TokenCounter, min_tokens: int,
                  seed: int = 0, max_donors: int = 50) -> tuple[list[dict], list[str]]:
    """Candidate snippets from tasks in other repositories, enough for `min_tokens` tokens.

    Donor tasks are visited in a pseudo-random order that depends only on (seed, task id) and
    the donors' ids, never on file order, so the choice is reproducible and the same task gets
    the same donors in any run that has the same pool. Each donor's snippets are taken in its
    own order until the snippet blocks hold at least `min_tokens` tokens. Returns the snippets
    and the ids of the donor tasks used.
    """
    if min_tokens <= 0:
        return [], []
    repo = sample.get("repo_name")
    donors = sorted((d for d in pool if d.get("repo_name") != repo and d.get("context")),
                    key=lambda d: d["id"])
    random.Random(_stable_seed(seed, "other_repo", sample["id"])).shuffle(donors)

    picked: list[dict] = []
    used: list[str] = []
    total = 0
    for d in donors[:max_donors]:
        used.append(d["id"])
        for c in d["context"]:
            picked.append({"identifier": c.get("identifier", ""), "path": c.get("path", ""),
                           "snippet": c.get("snippet") or ""})
            total += counter.count(snippet_block(picked[-1]))
            if total >= min_tokens:
                return picked, used
    return picked, used
