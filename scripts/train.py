"""Train the (unchanged) calibrated Random Forest and save it.

    python scripts/train.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ews import config as C  # noqa: E402
from ews.data.loader import ensure_sim_dataset, load_students  # noqa: E402
from ews.model.train import save_bundle, train_model  # noqa: E402

if __name__ == "__main__":
    path = ensure_sim_dataset()
    print(f"Training data: {path}")
    bundle = train_model(load_students(path))
    m = bundle.metrics
    print(f"Validation  acc={m['accuracy']:.3f}  prec={m['precision_macro']:.3f}  "
          f"rec={m['recall_macro']:.3f}  f1={m['f1_macro']:.3f}  (n_val={m['n_val']})")
    print("Saved:", save_bundle(bundle, C.MODEL_PATH))
