"""
Prepares every model once, so Studio opens with all models ready (no manual training, no files to copy).

    python bootstrap_models.py

RUN.bat / run.sh call this before starting the app. It trains only what is missing, on the dataset that is bundled in the
project (liver/, liver_tumour/), and benchmarks the models. Re-running it later does nothing if everything exists.
Roughly 20-60 minutes on a normal laptop CPU for the first run (estimate), a few minutes with an NVIDIA GPU.
"""
import os
import sys
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

from extensions.studio import bootstrap  # noqa: E402


def main() -> int:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("[models] PyTorch is not installed yet; run RUN.bat (it installs everything).")
        return 1
    todo = bootstrap.todo()
    if not todo:
        print("[models] all models are ready.")
        return 0
    print(f"[models] preparing {len(todo)} model(s) on the bundled dataset. This is a one-time step; keep this window open.")
    print("[models] " + ", ".join(s["label"] for s in todo))
    t0 = time.time()
    st = bootstrap.run_all(echo=lambda line: print("   " + line, flush=True))
    print(f"[models] {st['message']}  ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
