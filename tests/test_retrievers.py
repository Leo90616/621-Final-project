import pytest

from rrc.codetok import bm25_terms, split_identifier
from rrc.data import make_query, stratified_sample
from rrc.retrievers import (BM25Retriever, HashingEncoder, build_retrievers, rrf_fuse)

CANDS = [
    "def render_page(html):\n    return html",
    "def load_config(path):\n    return json.load(open(path))",
    "class ConfigLoader:\n    def read(self): ...",
    "",
]
QUERY = "def main(config_path):\n    cfg_path = os.path.abspath(config_path)\n"


@pytest.mark.parametrize("method", ["random", "jaccard", "edit", "bm25", "dense", "hybrid"])
def test_every_method_returns_a_permutation(method):
    r = build_retrievers([method], encoder=HashingEncoder())[method]
    ranking = r.rank(QUERY, CANDS, key="t1")
    assert sorted(ranking) == list(range(len(CANDS)))
    assert r.rank(QUERY, [], key="t1") == []


def test_bm25_prefers_shared_identifiers():
    ranking = BM25Retriever().rank("x = load_config(config_path)", CANDS)
    assert ranking[0] == 1


def test_bm25_empty_pool_and_empty_docs():
    assert BM25Retriever().scores("q", ["", ""]) == [0.0, 0.0]


def test_random_is_deterministic_per_key():
    r = build_retrievers(["random"], seed=3)["random"]
    assert r.rank("", list("abcdefgh"), key="a") == r.rank("", list("abcdefgh"), key="a")
    assert any(r.rank("", list("abcdefgh"), key=f"k{i}") != r.rank("", list("abcdefgh"), key="a")
               for i in range(5))


def test_rrf_hand_example():
    # scores: d0 = 1/61 + 1/62, d2 = 1/63 + 1/61, d1 = 1/62 + 1/63
    assert rrf_fuse([[0, 1, 2], [2, 0, 1]], k=60) == [0, 2, 1]
    # exact tie between d0 and d1 is broken by the first (sparse) ranking
    assert rrf_fuse([[0, 1, 2], [1, 0, 2]], k=60) == [0, 1, 2]
    assert rrf_fuse([[1, 0, 2], [0, 1, 2]], k=60) == [1, 0, 2]


def test_identifier_splitting():
    assert split_identifier("getHTTPResponse_code") == ["get", "http", "response", "code"]
    terms = bm25_terms("self.build_vision_tower(cfg)")
    assert "build_vision_tower" in terms and "vision" in terms and "cfg" in terms


def test_query_is_last_lines():
    s = {"cropped_code": "a\nb\nc\nd\n\n"}
    assert make_query(s, 3) == "b\nc\nd"  # trailing blank lines are not counted


def test_stratified_sample_balances_levels():
    levels = ["4k"] * 100 + ["8k"] * 100 + ["2k"] * 100
    idx = stratified_sample(levels, 20, ["4k", "8k"], seed=0)
    chosen = [levels[i] for i in idx]
    assert len(idx) == 20 and chosen.count("4k") == 10 and chosen.count("8k") == 10
    assert stratified_sample(levels, 20, ["4k"], seed=0) == stratified_sample(levels, 20, ["4k"], seed=0)
    assert len(stratified_sample(levels, None, ["8k"], seed=0)) == 100
