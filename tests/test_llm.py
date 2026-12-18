import requests

from rrc.llm import CachedGenerator, OllamaGenerator, build_generator


class FakeResponse:
    def __init__(self, js):
        self.js = js

    def raise_for_status(self):
        pass

    def json(self):
        return self.js


def test_ollama_request_and_cache(monkeypatch, tmp_path):
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json))
        return FakeResponse({"response": "    x = f(y)\n", "prompt_eval_count": 12, "eval_count": 5})

    monkeypatch.setattr(requests, "post", fake_post)
    gen = build_generator("ollama", None, budget=2048, num_predict=64)
    assert isinstance(gen, OllamaGenerator) and gen.num_ctx == 2 * 2048 + 64
    cached = CachedGenerator(gen, tmp_path / "c.sqlite")

    r1 = cached.generate("def f(y):\n")
    r2 = cached.generate("def f(y):\n")
    assert len(calls) == 1 and not r1.cached and r2.cached and r2.text == r1.text
    url, payload = calls[0]
    assert url.endswith("/api/generate")
    assert payload["raw"] is True and payload["stream"] is False
    assert payload["model"] == "deepseek-coder:1.3b-base"
    assert payload["options"]["temperature"] == 0 and payload["options"]["num_predict"] == 64

    # a different model config must not reuse the cached answer
    other = CachedGenerator(OllamaGenerator("other:tag"), tmp_path / "c.sqlite")
    other.generate("def f(y):\n")
    assert len(calls) == 2
