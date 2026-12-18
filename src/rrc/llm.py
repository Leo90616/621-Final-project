"""Generation backends for next-line completion, with a SQLite response cache.

RepoBench is meant for *base* (not instruction-tuned) models, so prompts are sent as raw
text continuation: Ollama's `raw: true` mode, or plain `generate()` in transformers.
Decoding is greedy (temperature 0) so a single sample per task gives Pass@1 = exact match.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class GenResult:
    text: str
    prompt_tokens: int | None = None      # as counted by the model's own tokenizer
    completion_tokens: int | None = None
    latency_s: float | None = None
    cached: bool = False


class Generator(ABC):
    name: str

    @abstractmethod
    def generate(self, prompt: str) -> GenResult: ...

    def generate_batch(self, prompts: list[str]) -> list[GenResult]:
        """Generate for several prompts. Backends that can batch (HF on a GPU) override this."""
        return [self.generate(p) for p in prompts]

    def config(self) -> dict:
        """Everything that changes the output; part of the cache key."""
        return {"name": self.name}


# ---------------------------------------------------------------------- Ollama

class OllamaGenerator(Generator):
    def __init__(self, model: str = "deepseek-coder:1.3b-base", host: str = "http://localhost:11434",
                 num_ctx: int = 4096, num_predict: int = 64, temperature: float = 0.0,
                 seed: int = 0, timeout: float = 300):
        self.model, self.host = model, host.rstrip("/")
        self.num_ctx, self.num_predict = num_ctx, num_predict
        self.temperature, self.seed, self.timeout = temperature, seed, timeout
        self.name = f"ollama:{model}"

    def config(self):
        return {"backend": "ollama", "model": self.model, "num_ctx": self.num_ctx,
                "num_predict": self.num_predict, "temperature": self.temperature, "seed": self.seed}

    def generate(self, prompt):
        import requests

        payload = {
            "model": self.model,
            "prompt": prompt,
            "raw": True,          # no chat template: base-model continuation
            "stream": False,
            "keep_alive": "30m",
            "options": {"num_ctx": self.num_ctx, "num_predict": self.num_predict,
                        "temperature": self.temperature, "seed": self.seed, "top_k": 1},
        }
        t0 = time.time()
        r = requests.post(f"{self.host}/api/generate", json=payload, timeout=self.timeout)
        r.raise_for_status()
        js = r.json()
        return GenResult(text=js.get("response", ""), prompt_tokens=js.get("prompt_eval_count"),
                         completion_tokens=js.get("eval_count"), latency_s=time.time() - t0)


# ------------------------------------------------------------------ transformers

class FirstLineStop:
    """Stopping criterion: stop each sequence once its first code line is complete.

    Works per row, so in a batch finished rows stop while the others continue.
    """

    def __init__(self, tokenizer, prompt_len: int):
        self.tok, self.prompt_len = tokenizer, prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        import torch

        from .metrics import has_complete_code_line

        done = [has_complete_code_line(self.tok.decode(row[self.prompt_len:], skip_special_tokens=True))
                for row in input_ids]
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


class HFGenerator(Generator):
    """Local Hugging Face causal LM: CUDA (Colab T4), Apple MPS, or CPU.

    * fp16 on GPU, fp32 on CPU
    * batches prompts with left padding (`generate_batch`); on CUDA out-of-memory the batch is
      split in half and retried
    * `early_stop=True` stops each sequence once its first code line is complete, which gives
      the same prediction as generating all `max_new_tokens` (greedy decoding), just faster
    """

    def __init__(self, model_name: str = "deepseek-ai/deepseek-coder-1.3b-base",
                 max_new_tokens: int = 64, device: str | None = None, model=None, tokenizer=None,
                 early_stop: bool = True):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .retrievers import pick_device

        self.torch = torch
        self.model_name, self.max_new_tokens, self.early_stop = model_name, max_new_tokens, early_stop
        self.device = device or pick_device()
        self.dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if model is None:
            major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
            key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
            model = AutoModelForCausalLM.from_pretrained(model_name, **{key: self.dtype})
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        self.name = f"hf:{model_name}"

    def config(self):
        return {"backend": "hf", "model": self.model_name, "max_new_tokens": self.max_new_tokens,
                "greedy": True, "early_stop": self.early_stop, "dtype": str(self.dtype)}

    def generate(self, prompt):
        return self.generate_batch([prompt])[0]

    def generate_batch(self, prompts):
        torch = self.torch
        try:
            return self._generate(prompts)
        except torch.cuda.OutOfMemoryError:
            if len(prompts) == 1:
                raise
            torch.cuda.empty_cache()
            half = len(prompts) // 2
            return self.generate_batch(prompts[:half]) + self.generate_batch(prompts[half:])

    def _generate(self, prompts):
        torch = self.torch
        from transformers import StoppingCriteriaList

        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        prompt_len = enc["input_ids"].shape[1]
        stops = StoppingCriteriaList([FirstLineStop(self.tokenizer, prompt_len)]) if self.early_stop else None
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.pad_token_id,
                                      stopping_criteria=stops)
        per_item = (time.time() - t0) / len(prompts)
        results = []
        pad = self.tokenizer.pad_token_id
        for i in range(len(prompts)):
            new = out[i, prompt_len:]
            n_new = int((new != pad).sum())
            results.append(GenResult(text=self.tokenizer.decode(new, skip_special_tokens=True),
                                     prompt_tokens=int(enc["attention_mask"][i].sum()),
                                     completion_tokens=n_new, latency_s=per_item))
        return results


# ------------------------------------------------------------------------ mock

class MockGenerator(Generator):
    """Deterministic stand-in for pipeline tests (no model needed).

    Calls the function defined in the cross-file snippet nearest the in-file code, in the
    pattern the synthetic test fixture uses: `noun = verb_noun(noun_path)`. On the fixture it
    is right exactly when the nearest snippet is the gold one, which lets tests check the
    ranking -> prompt -> scoring wiring. Its scores mean nothing on real data.
    """

    name = "mock"

    def generate(self, prompt):
        import re
        blocks = prompt.split("# Path: ")
        guess = "pass"
        for b in blocks[-2:0:-1]:  # cross-file blocks, nearest first (skip repo header)
            m = re.search(r"def ((\w+?)_(\w+))\(", b)
            if m:
                fn, noun = m.group(1), m.group(3)
                guess = f"    {noun} = {fn}({noun}_path)"
                break
        return GenResult(text="\n" + guess + "\n", prompt_tokens=None, completion_tokens=None,
                         latency_s=0.0)


# ----------------------------------------------------------------------- cache

class CachedGenerator(Generator):
    """Caches responses on disk keyed by (generator config, prompt). Safe to interrupt."""

    def __init__(self, inner: Generator, path: str | Path):
        self.inner, self.name = inner, inner.name
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS gen (k TEXT PRIMARY KEY, v TEXT)")
        self._cfg = json.dumps(inner.config(), sort_keys=True)

    def config(self):
        return self.inner.config()

    def _key(self, prompt: str) -> str:
        return hashlib.sha256((self._cfg + "\x00" + prompt).encode()).hexdigest()

    def _get(self, k):
        row = self.db.execute("SELECT v FROM gen WHERE k=?", (k,)).fetchone()
        if not row:
            return None
        res = GenResult(**json.loads(row[0]))
        res.cached = True
        return res

    def generate(self, prompt):
        return self.generate_batch([prompt])[0]

    def generate_batch(self, prompts):
        keys = [self._key(p) for p in prompts]
        out = [self._get(k) for k in keys]
        todo = [i for i, r in enumerate(out) if r is None]
        if todo:
            fresh = self.inner.generate_batch([prompts[i] for i in todo])
            for i, res in zip(todo, fresh):
                out[i] = res
                self.db.execute("INSERT OR REPLACE INTO gen VALUES (?, ?)",
                                (keys[i], json.dumps(asdict(res))))
            self.db.commit()
        return out


def build_generator(backend: str, model: str | None, *, budget: int, num_predict: int,
                    host: str = "http://localhost:11434", early_stop: bool = True) -> Generator:
    if backend == "ollama":
        # Leave room for tokenizer differences (budget is counted in cl100k tokens).
        num_ctx = 2 * budget + num_predict
        return OllamaGenerator(model or "deepseek-coder:1.3b-base", host=host,
                               num_ctx=num_ctx, num_predict=num_predict)
    if backend == "hf":
        return HFGenerator(model or "deepseek-ai/deepseek-coder-1.3b-base",
                           max_new_tokens=num_predict, early_stop=early_stop)
    if backend == "mock":
        return MockGenerator()
    raise ValueError(f"unknown backend {backend!r}")
