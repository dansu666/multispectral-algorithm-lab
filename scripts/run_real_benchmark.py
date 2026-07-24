"""CLI for the real infrared-visible fusion benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multispectral_lab.real_experiment import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--encoder-weights", type=Path, required=True)
    parser.add_argument("--decoder-weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "real_benchmark")
    parser.add_argument("--dataset-name", default="FLIR-test")
    parser.add_argument("--max-pairs", type=int)
    args = parser.parse_args()
    result = run_benchmark(**vars(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
