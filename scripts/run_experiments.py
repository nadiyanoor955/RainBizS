"""Re-run every experiment on the existing dataset and regenerate models + research/research_results.md."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import train_models  # noqa: E402


def main() -> None:
    last = {"m": ""}

    def prog(p: float, m: str) -> None:
        if m != last["m"]:
            print(f"[{p:6.1%}] {m}", flush=True)
            last["m"] = m

    t = train_models(progress=prog)
    print(f"Done in {t['seconds']}s | dataset {t['meta']['dataset_version']} | encoder {t['meta']['encoder']}")
    print("Results: research/research_results.md and research/results/*.csv")


if __name__ == "__main__":
    main()
