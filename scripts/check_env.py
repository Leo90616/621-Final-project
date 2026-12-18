"""Check that this machine is ready to run the experiments. Prints a fix for each problem."""

from __future__ import annotations

import importlib
import platform
import sys

OK, BAD, WARN = "  [ok]  ", "  [!!]  ", "  [--]  "
problems = 0


def report(ok: bool, msg: str, fix: str = "", warn_only: bool = False):
    global problems
    if ok:
        print(OK + msg)
    else:
        print((WARN if warn_only else BAD) + msg + (f"\n          fix: {fix}" if fix else ""))
        problems += 0 if warn_only else 1


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", default="ollama", choices=["ollama", "hf"],
                    help="hf = transformers on this machine (e.g. Google Colab); skips Ollama checks")
    args = ap.parse_args()
    print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
    report(sys.version_info >= (3, 10), "Python >= 3.10", "install Python 3.11 (e.g. `brew install python@3.11`)")

    for mod in ("numpy", "pandas", "scipy", "rapidfuzz", "matplotlib", "requests", "tqdm",
                "tabulate", "rrc", "datasets", "torch", "transformers"):
        try:
            importlib.import_module(mod)
            report(True, f"import {mod}")
        except ImportError:
            report(False, f"import {mod}", 'pip install -e ".[data,dense,dev]"')

    try:
        import tiktoken
        tiktoken.get_encoding("cl100k_base").encode("x = 1")
        report(True, "tiktoken cl100k_base (prompt budget unit)")
    except Exception as e:  # noqa: BLE001
        report(False, f"tiktoken cl100k_base: {type(e).__name__}",
               "needs internet once to download the encoding file")

    try:
        import torch
        mps = getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        report(bool(mps) or torch.cuda.is_available(), f"torch {torch.__version__} accelerator "
               f"(mps={bool(mps)}, cuda={torch.cuda.is_available()})",
               "dense retrieval will run on CPU (slower but fine for a pilot)", warn_only=True)
    except ImportError:
        pass

    try:
        from huggingface_hub import HfApi
        HfApi().dataset_info("tianyang/repobench_python_v1.1")
        report(True, "Hugging Face reachable (RepoBench-Python v1.1)")
    except Exception as e:  # noqa: BLE001
        report(False, f"Hugging Face dataset lookup failed: {type(e).__name__}",
               "check your internet connection / proxy")

    if args.backend == "hf":
        try:
            import torch
            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                mem = torch.cuda.get_device_properties(0).total_memory / 2**30
                report(True, f"GPU: {name} ({mem:.0f} GB)")
            else:
                report(False, "no CUDA GPU: expect about 30-60 s per model call",
                       "Colab: Runtime > Change runtime type > T4 GPU", warn_only=True)
        except ImportError:
            pass
        print("\nAll set." if problems == 0 else f"\n{problems} problem(s) to fix first.")
        sys.exit(1 if problems else 0)

    host = "http://localhost:11434"
    try:
        import requests
        tags = requests.get(f"{host}/api/tags", timeout=3).json().get("models", [])
        names = [m["name"] for m in tags]
        report(True, f"Ollama running at {host} ({len(names)} models)")
        want = "deepseek-coder:1.3b-base"
        report(want in names, f"model {want} pulled", f"ollama pull {want}")
    except Exception:  # noqa: BLE001
        report(False, f"Ollama not reachable at {host}",
               "install from https://ollama.com/download (or `brew install ollama`), "
               "then open the app or run `ollama serve`")

    print("\nAll set." if problems == 0 else f"\n{problems} problem(s) to fix first.")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
