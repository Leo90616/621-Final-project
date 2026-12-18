import pytest

from rrc.codetok import TokenCounter
from rrc.prompts import build_prompt
from rrc.retrievers import BM25Retriever
from rrc.data import candidate_texts, make_query

from fixture_data import make_samples

COUNTER = TokenCounter("approx")
SAMPLES = [s for rows in make_samples(10, seed=1).values() for s in rows]


@pytest.mark.parametrize("budget,infile", [(120, 60), (200, 100), (400, 200), (2048, 1024)])
def test_budget_is_never_exceeded(budget, infile):
    for s in SAMPLES:
        ranking = BM25Retriever().rank(make_query(s), candidate_texts(s))
        p = build_prompt(s, ranking, COUNTER, budget=budget, infile_max=infile)
        assert p.n_tokens <= budget, (s["id"], p.n_tokens)
        assert p.infile_tokens <= infile
        assert len(set(p.included)) == len(p.included)


def test_no_retrieval_has_no_snippets():
    s = SAMPLES[0]
    p = build_prompt(s, None, COUNTER, budget=400, infile_max=200)
    assert p.included == [] and p.crossfile_tokens == 0
    assert p.text.startswith(f"# Repo Name: {s['repo_name']}\n# Path: {s['file_path']}")


def test_order_and_top_k():
    s = max(SAMPLES, key=lambda x: len(x["context"]))
    ranking = list(range(len(s["context"])))[::-1]
    p = build_prompt(s, ranking, COUNTER, budget=4000, infile_max=500, top_k=2)
    assert p.included == ranking[:2]
    top = s["context"][ranking[0]]["snippet"]
    second = s["context"][ranking[1]]["snippet"]
    # most relevant snippet sits right before the in-file code
    assert p.text.index(second) < p.text.index(top) < p.text.index(f"# Path: {s['file_path']}")
    p2 = build_prompt(s, ranking, COUNTER, budget=4000, infile_max=500, top_k=2,
                      order="most_relevant_first")
    assert p2.text.index(top) < p2.text.index(second)


def test_infile_truncation_keeps_the_lines_before_the_target():
    s = dict(SAMPLES[0])
    s["cropped_code"] = "\n".join(f"v{i} = {i}" for i in range(500)) + "\n"
    p = build_prompt(s, None, COUNTER, budget=300, infile_max=150)
    assert p.text.rstrip().endswith("v499 = 499")
    assert p.infile_tokens <= 150


def test_same_ranking_same_prompt():
    s = SAMPLES[3]
    r = BM25Retriever().rank(make_query(s), candidate_texts(s))
    a = build_prompt(s, r, COUNTER, budget=300, infile_max=150)
    b = build_prompt(s, r, COUNTER, budget=300, infile_max=150)
    assert a.text == b.text
