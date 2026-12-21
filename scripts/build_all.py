"""Generate the synthetic multimodal dataset (CSVs, images, SQLite, embeddings) and train all models.

Usage:
    python scripts/build_all.py              # dataset + models
    python scripts/build_all.py --data-only  # skip model training
    python scripts/build_all.py --seed 7     # different synthetic dataset (also overrides settings)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import build_dataset, train_models  # noqa: E402
from src.utils.config import load_settings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-only", action="store_true", help="only generate data, do not train models")
    ap.add_argument("--seed", type=int, help="override generator seed")
    ap.add_argument("--no-backup", action="store_true", help="skip backing up existing data")
    args = ap.parse_args()
    settings = load_settings()
    if args.seed is not None:
        settings["generator"]["seed"] = args.seed
    last = {"m": ""}

    def prog(p: float, m: str) -> None:
        if m != last["m"]:
            print(f"[{p:6.1%}] {m}", flush=True)
            last["m"] = m

    d = build_dataset(settings, progress=prog, backup=not args.no_backup)
    print("Dataset version:", d["manifest"]["dataset_version"], "| rows:", d["row_counts"])
    print("Embeddings:", d["embedding"])
    if not args.data_only:
        t = train_models(settings, progress=prog)
        print(f"Models trained in {t['seconds']}s. Report: research/research_results.md")


if __name__ == "__main__":
    main()
