from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multispectral_lab.data import SyntheticMultispectralDataset
from multispectral_lab.engine import (
    count_parameters,
    evaluate,
    export_and_benchmark,
    set_seed,
    train_model,
)
from multispectral_lab.models import GatedFusionNet, SingleModalityNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reproducible multispectral ablations")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--samples", type=int, default=480)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    dataset = SyntheticMultispectralDataset(args.samples, seed=args.seed)
    validation_size = max(3, args.samples // 4)
    training_size = args.samples - validation_size
    train_set, validation_set = random_split(
        dataset,
        [training_size, validation_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_set, batch_size=args.batch_size)

    factories = {
        "rgb_only": lambda: SingleModalityNet("rgb"),
        "thermal_only": lambda: SingleModalityNet("thermal"),
        "gated_fusion": GatedFusionNet,
    }
    summary = {
        "experiment": {
            "seed": args.seed,
            "samples": args.samples,
            "epochs": args.epochs,
            "split": {"train": training_size, "validation": validation_size},
            "label_order": ["normal", "visible_defect", "thermal_anomaly"],
            "data_scope": "deterministic synthetic verification data",
        },
        "models": {},
    }
    fusion_model = None
    for name, factory in factories.items():
        set_seed(args.seed)
        model = factory()
        losses = train_model(model, train_loader, epochs=args.epochs)
        metrics = evaluate(model, validation_loader)
        metrics["parameters"] = count_parameters(model)
        metrics["final_train_loss"] = losses[-1]
        summary["models"][name] = metrics
        print(f"{name:14s} acc={metrics['accuracy']:.3f} macro_f1={metrics['macro_f1']:.3f}")
        if name == "gated_fusion":
            fusion_model = model

    args.output.mkdir(parents=True, exist_ok=True)
    assert fusion_model is not None
    example = (torch.rand(1, 3, 32, 32), torch.rand(1, 1, 32, 32))
    summary["deployment"] = export_and_benchmark(
        fusion_model, example, args.output / "gated_fusion.pt"
    )
    summary_path = args.output / "experiment_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
