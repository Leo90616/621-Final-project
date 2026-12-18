"""Token-budgeted prompt construction for next-line completion.

Prompt layout (RepoBench's official format, Python comments as separators):

    # Repo Name: <repo>
    # Path: <cross-file snippet path>        <- retrieved snippets, as many as fit
    <snippet>

    # Path: <current file>
    <import statements>
    <in-file code up to the target line>

Budget rules (identical for every retrieval condition, so only the ranking differs):
  * total prompt <= `budget` tokens (cl100k by default, the unit of RepoBench's levels)
  * in-file part <= `infile_max` tokens: imports keep their first lines (<= 25% of it),
    code keeps its last lines
  * the remaining tokens hold retrieved snippets in rank order (optionally capped at
    `top_k`); the snippet that crosses the limit is cut at a line boundary, then stop
  * `order="most_relevant_last"` puts the top-ranked snippet next to the in-file code
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .codetok import TokenCounter


@dataclass
class BuiltPrompt:
    text: str
    n_tokens: int
    infile_tokens: int
    crossfile_tokens: int
    included: list[int] = field(default_factory=list)  # candidate ids in the prompt, rank order
    last_truncated: bool = False
    budget_binds: bool = False  # True if not every candidate fits in the cross-file budget


def _take_lines(lines: list[str], limit: int, counter: TokenCounter, from_end: bool) -> list[str]:
    """Greedily keep whole lines (from the start or the end) within `limit` tokens."""
    kept, used = [], 0
    seq = reversed(lines) if from_end else lines
    for ln in seq:
        t = counter.count(ln + "\n")
        if used + t > limit:
            break
        kept.append(ln)
        used += t
    return kept[::-1] if from_end else kept


def build_infile(sample: dict, counter: TokenCounter, infile_max: int) -> str:
    header = f"# Path: {sample['file_path']}\n"
    imports = sample.get("import_statement", "").rstrip("\n")
    code = sample["cropped_code"].rstrip("\n")
    full = header + (imports + "\n" if imports else "") + code + "\n"
    if counter.count(full) <= infile_max:
        return full
    room = infile_max - counter.count(header)
    imp_lines = _take_lines(imports.split("\n"), room // 4, counter, from_end=False) if imports else []
    room -= sum(counter.count(ln + "\n") for ln in imp_lines)
    code_lines = _take_lines(code.split("\n"), max(room, 0), counter, from_end=True)
    body = imp_lines + code_lines
    return header + "\n".join(body) + "\n"


def snippet_block(cand: dict) -> str:
    return f"# Path: {cand.get('path', '')}\n{(cand.get('snippet') or '').rstrip()}\n\n"


def build_prompt(sample: dict, ranking: list[int] | None, counter: TokenCounter, *,
                 budget: int = 2048, infile_max: int = 1024, top_k: int | None = None,
                 order: str = "most_relevant_last", min_partial_tokens: int = 24,
                 max_crossfile_tokens: int | None = None) -> BuiltPrompt:
    """Build the prompt for one task. `ranking=None` (or []) gives the no-retrieval baseline.

    `max_crossfile_tokens` caps the snippet part below what the budget allows; the
    different-repository control uses it to match the `random` condition's amount of context.
    """
    head = f"# Repo Name: {sample['repo_name']}\n"
    infile = build_infile(sample, counter, infile_max)
    infile_tokens = counter.count(infile)
    room = budget - counter.count(head) - infile_tokens
    if max_crossfile_tokens is not None:
        room = min(room, max_crossfile_tokens)

    cands = sample["context"]
    blocks = [snippet_block(c) for c in cands]
    all_tokens = sum(counter.count(b) for b in blocks)
    budget_binds = all_tokens > max(room, 0)

    chosen: list[tuple[int, str]] = []
    truncated = False
    if ranking:
        ids = ranking[:top_k] if top_k else ranking
        for i in ids:
            t = counter.count(blocks[i])
            if t <= room:
                chosen.append((i, blocks[i]))
                room -= t
                continue
            if room >= min_partial_tokens:
                lines = blocks[i].rstrip("\n").split("\n")
                kept = _take_lines(lines, room - 1, counter, from_end=False)
                if len(kept) > 1:  # more than the "# Path:" header line
                    part = "\n".join(kept) + "\n\n"
                    chosen.append((i, part))
                    room -= counter.count(part)
                    truncated = True
            break

    def assemble(ch):
        seq = ch[::-1] if order == "most_relevant_last" else ch
        c = "".join(b for _, b in seq)
        return c, head + c + infile

    cross, text = assemble(chosen)
    # BPE counts of the joined text can differ slightly from the sum of the parts; drop the
    # lowest-ranked snippet until the joined prompt is within budget.
    while chosen and counter.count(text) > budget:
        chosen.pop()
        truncated = False
        cross, text = assemble(chosen)
    return BuiltPrompt(
        text=text,
        n_tokens=counter.count(text),
        infile_tokens=infile_tokens,
        crossfile_tokens=counter.count(cross),
        included=[i for i, _ in chosen],
        last_truncated=truncated,
        budget_binds=budget_binds,
    )
