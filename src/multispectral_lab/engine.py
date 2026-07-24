from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def train_model(
    model: nn.Module,
    train_loader: Iterable,
    epochs: int = 8,
    learning_rate: float = 3e-3,
) -> List[float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    losses: List[float] = []
    model.train()
    for _ in range(epochs):
        running = 0.0
        seen = 0
        for rgb, thermal, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(rgb, thermal)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * labels.shape[0]
            seen += labels.shape[0]
        losses.append(running / seen)
    return losses


@torch.no_grad()
def evaluate(model: nn.Module, data_loader: Iterable, classes: int = 3) -> Dict[str, object]:
    model.eval()
    matrix = np.zeros((classes, classes), dtype=np.int64)
    for rgb, thermal, labels in data_loader:
        predictions = model(rgb, thermal).argmax(dim=1)
        for truth, prediction in zip(labels.tolist(), predictions.tolist()):
            matrix[truth, prediction] += 1

    accuracy = float(np.trace(matrix) / matrix.sum())
    f1_scores = []
    recalls = []
    for class_id in range(classes):
        tp = matrix[class_id, class_id]
        fp = matrix[:, class_id].sum() - tp
        fn = matrix[class_id, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1_scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        recalls.append(float(recall))
    return {
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1_scores)),
        "per_class_recall": recalls,
        "confusion_matrix": matrix.tolist(),
    }


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


@torch.no_grad()
def export_and_benchmark(
    model: nn.Module,
    example: Tuple[torch.Tensor, torch.Tensor],
    output_path: Path,
    warmup: int = 20,
    repetitions: int = 120,
) -> Dict[str, float]:
    model.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    traced = torch.jit.trace(model, example)
    traced = torch.jit.freeze(traced)
    traced.save(str(output_path))

    eager_output = model(*example)
    traced_output = traced(*example)
    max_error = float(torch.max(torch.abs(eager_output - traced_output)).item())

    for _ in range(warmup):
        traced(*example)
    start = time.perf_counter()
    for _ in range(repetitions):
        traced(*example)
    latency_ms = (time.perf_counter() - start) * 1000.0 / repetitions
    return {
        "torchscript_latency_ms_batch1": latency_ms,
        "torchscript_size_mb": output_path.stat().st_size / (1024**2),
        "max_abs_error": max_error,
    }
