"""Exercise the transformers code paths with tiny randomly initialised models (no downloads)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from rrc.codetok import code_tokens  # noqa: E402
from rrc.retrievers import CachedEncoder, DenseRetriever, HFEncoder  # noqa: E402

SPECIAL = ["<pad>", "<s>", "</s>", "<unk>", "<encoder-only>"]
TEXTS = ["def load_config(path): return path", "class Foo: pass", "x = load_config(p)", ""]


def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(SPECIAL)}
    for t in sorted({tok for s in TEXTS for tok in code_tokens(s)}):
        vocab.setdefault(t, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Split(r"[A-Za-z_][A-Za-z0-9_]*|\d+|\S", behavior="isolated")
    return PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", bos_token="<s>",
                                   eos_token="</s>", cls_token="<s>", sep_token="</s>",
                                   unk_token="<unk>")


@pytest.mark.parametrize("name", ["microsoft/unixcoder-base", "microsoft/codebert-base"])
def test_hf_encoder_shapes_and_cosine(name):
    tok = tiny_tokenizer()
    cfg = transformers.RobertaConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=1,
                                     num_attention_heads=2, intermediate_size=64,
                                     max_position_embeddings=64, pad_token_id=tok.pad_token_id)
    model = transformers.RobertaModel(cfg)
    enc = HFEncoder(name, device="cpu", max_length=32, batch_size=2, tokenizer=tok, model=model)
    if "unixcoder" in name:
        ids = enc._ids("x = 1")
        assert ids[:3] == tok.convert_tokens_to_ids(["<s>", "<encoder-only>", "</s>"])
    v = CachedEncoder(enc).encode(TEXTS)
    assert v.shape == (4, 32)
    assert np.allclose(np.linalg.norm(v[:3], axis=1), 1, atol=1e-5)
    assert np.allclose(v[3], 0)  # empty text -> zero vector, as in RepoBench
    # batching must not change embeddings (padding is masked out)
    single = np.stack([enc.encode([t])[0] for t in TEXTS])
    assert np.allclose(v, single, atol=1e-5)
    ranking = DenseRetriever(enc).rank(TEXTS[2], TEXTS[:2])
    assert sorted(ranking) == [0, 1]


def test_hf_generator_runs():
    from rrc.llm import HFGenerator

    tok = tiny_tokenizer()
    cfg = transformers.GPT2Config(vocab_size=len(tok), n_embd=32, n_layer=1, n_head=2, n_positions=128,
                                  bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    model = transformers.GPT2LMHeadModel(cfg)
    gen = HFGenerator("tiny", max_new_tokens=5, device="cpu", model=model, tokenizer=tok)
    res = gen.generate("def load_config(path):")
    assert isinstance(res.text, str) and res.completion_tokens <= 5 and res.prompt_tokens > 0


# --------------------------------------------------------------- batching + early stop

def bpe_tokenizer():
    """A small byte-level BPE tokenizer trained on fixture code (keeps spaces and newlines)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    from fixture_data import make_samples

    corpus = [s["cropped_code"] + s["next_line"] + "\n" + c["snippet"]
              for rows in make_samples(10, seed=3).values() for s in rows for c in s["context"]]
    tk = Tokenizer(models.BPE(unk_token=None))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<s>", "</s>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>")


def tiny_llama(vocab_size):
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=vocab_size, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                                   max_position_embeddings=512, initializer_range=0.3)
    return transformers.LlamaForCausalLM(cfg)


PROMPTS = ["def load_config(path):\n    return", "import os\n\nx = 1\n",
           "class Foo:\n    def bar(self):\n        return self.baz()\n\n    def qux(self):\n"]


def test_batched_generation_matches_one_at_a_time():
    from rrc.llm import HFGenerator

    tok = bpe_tokenizer()
    gen = HFGenerator("tiny", max_new_tokens=12, device="cpu", model=tiny_llama(len(tok)),
                      tokenizer=tok, early_stop=False)
    single = [gen.generate(p).text for p in PROMPTS]
    batched = [r.text for r in gen.generate_batch(PROMPTS)]
    assert batched == single
    assert tok.padding_side == "left" and tok.pad_token_id is not None


def test_early_stop_keeps_predictions_and_saves_tokens():
    from rrc.llm import HFGenerator
    from rrc.metrics import first_code_line

    tok = bpe_tokenizer()
    model = tiny_llama(len(tok))
    full = HFGenerator("tiny", max_new_tokens=24, device="cpu", model=model, tokenizer=tok,
                       early_stop=False).generate_batch(PROMPTS)
    fast = HFGenerator("tiny", max_new_tokens=24, device="cpu", model=model, tokenizer=tok,
                       early_stop=True).generate_batch(PROMPTS)
    for a, b in zip(full, fast):
        assert first_code_line(a.text) == first_code_line(b.text)
        assert b.completion_tokens <= a.completion_tokens


def test_first_line_stop_criterion_per_row():
    from rrc.llm import FirstLineStop

    tok = bpe_tokenizer()
    prompt = tok("x = 1\n")["input_ids"]
    rows = ["    y = f(x)\n    z", "# comment\n", "    y = f(x", '"""doc"""\n    w = 2\n']
    gen = [tok(r)["input_ids"] for r in rows]
    width = max(map(len, gen))
    # as in generate(): same prompt length for every row, finished rows padded on the right
    batch = torch.tensor([prompt + g + [tok.eos_token_id] * (width - len(g)) for g in gen])
    done = FirstLineStop(tok, prompt_len=len(prompt))(batch, None).tolist()
    assert done == [True, False, False, True]


def scripted_llama(tok, prompts, target):
    """A Llama whose greedy output is `target` after any of `prompts` (a hard-wired bigram map).

    All attention / MLP output projections are zero, so the last hidden state is the (normed)
    embedding of the last token; with one-hot embeddings, lm_head becomes a successor table.
    """
    V = len(tok)
    cfg = transformers.LlamaConfig(vocab_size=V, hidden_size=V, intermediate_size=8,
                                   num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
                                   max_position_embeddings=512, tie_word_embeddings=False)
    m = transformers.LlamaForCausalLM(cfg)
    seq = tok(target, add_special_tokens=False)["input_ids"]
    assert len(set(seq)) == len(seq), "target tokens must be unique for a bigram script"
    with torch.no_grad():
        for layer in m.model.layers:
            layer.self_attn.o_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
        m.model.embed_tokens.weight.copy_(torch.eye(V))
        m.lm_head.weight.zero_()
        for p in prompts:
            last = tok(p)["input_ids"][-1]
            assert last not in seq
            m.lm_head.weight[seq[0], last] = 10.0
        for a, b in zip(seq, seq[1:]):
            m.lm_head.weight[b, a] = 10.0
        m.lm_head.weight[seq[-1], seq[-1]] = 10.0  # then repeat the last token forever
    return m, len(seq)


def test_early_stop_really_stops_and_batches_stay_aligned():
    from rrc.llm import HFGenerator
    from rrc.metrics import first_code_line

    tok = bpe_tokenizer()
    prompts = ["def load_config(path):\n    return", "x = 1\nclass Foo:"]
    target = "\n    yv = fn(xa)\n#q"
    model, n = scripted_llama(tok, prompts, target)
    full = HFGenerator("tiny", max_new_tokens=20, device="cpu", model=model, tokenizer=tok,
                       early_stop=False).generate_batch(prompts)
    fast = HFGenerator("tiny", max_new_tokens=20, device="cpu", model=model, tokenizer=tok,
                       early_stop=True).generate_batch(prompts)
    for a, b in zip(full, fast):
        assert first_code_line(a.text) == first_code_line(b.text) == "    yv = fn(xa)"
        assert a.completion_tokens == 20
        assert b.completion_tokens < n  # stopped at the newline, before "#q"
