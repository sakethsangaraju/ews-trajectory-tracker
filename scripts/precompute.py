"""Warm the on-disk SHAP cache so the dashboard opens instantly.

    python scripts/precompute.py            # week 8 (default)
    python scripts/precompute.py 4 6 8 12   # several weeks
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ews.services.pipeline import EWSService  # noqa: E402

if __name__ == "__main__":
    weeks = [int(w) for w in sys.argv[1:]] or [8]
    dataset = "simulated"
    svc = EWSService.load(dataset)
    for w in weeks:
        t = time.time()
        svc.shap(w)
        print(f"week {w}: cohort SHAP ready in {time.time() - t:.0f}s", flush=True)
