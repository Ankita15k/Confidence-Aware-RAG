"""
Reproducibility check script (Handbook §17.5 / SRS NFR-07).

Verifies Python environment, core ML/API packages, experiment configuration,
and dataset/checksum files without downloading models.
"""

from pathlib import Path
import importlib
import sys
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PACKAGES = [
    "torch",
    "sentence_transformers",
    "faiss",
    "transformers",
    "fastapi",
    "pydantic",
    "pymupdf",
    "sklearn",
    "yaml",
    "pytest",
]

REQUIRED_FILES = [
    "experiments/configs/base.yaml",
    "requirements-lock.txt",
    "reports/checksums/raw_datasets.sha256",
    "reports/dataset_summary.md",
]


def main() -> int:
    ok = True
    print(f"Python: {sys.version.split()[0]}")

    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
            print(f"[OK] package: {pkg}")
        except ImportError:
            print(f"[MISSING] package: {pkg}")
            ok = False

    for rel in REQUIRED_FILES:
        path = PROJECT_ROOT / rel
        if path.exists():
            print(f"[OK] file: {rel}")
        else:
            print(f"[MISSING] file: {rel}")
            ok = False

    cfg_path = PROJECT_ROOT / "experiments/configs/base.yaml"
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        weights = cfg.get("confidence_weights", {})
        weight_sum = sum(float(v) for v in weights.values()) if weights else 0.0
        if abs(weight_sum - 1.0) < 1e-6:
            print(f"[OK] confidence_weights sum = {weight_sum:.4f}")
        else:
            print(f"[ERROR] confidence_weights sum = {weight_sum:.4f} (expected 1.0)")
            ok = False

    print("REPRODUCIBILITY CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
