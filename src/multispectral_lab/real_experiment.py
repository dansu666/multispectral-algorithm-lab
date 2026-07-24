"""Reproducible real-data benchmark for classical and DIDFuse strategies."""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image, ImageFilter

from .fusion_metrics import evaluate_fusion
from .paper_model import fuse_features, load_paper_checkpoint
from .real_data import aligned_pair, as_tensor, degrade_pair, discover_flat_pairs


METHODS = (
    "pixel_average",
    "pixel_max",
    "didfuse_sum",
    "didfuse_average",
    "didfuse_l1",
    "didfuse_l1_detail",
)
CONDITIONS = ("clean", "low_light_visible", "noisy_infrared")


def _fuse_classical(infrared: np.ndarray, visible: np.ndarray, method: str) -> np.ndarray:
    if method == "pixel_average":
        return (infrared + visible) * 0.5
    if method == "pixel_max":
        return np.maximum(infrared, visible)
    raise ValueError(method)


def _detail_compensation(
    fused: np.ndarray, infrared: np.ndarray, visible: np.ndarray, strength: float = 0.35
) -> np.ndarray:
    """Inject locally stronger source detail without changing the network weights."""
    ir_gy, ir_gx = np.gradient(infrared)
    vi_gy, vi_gx = np.gradient(visible)
    choose_ir = (ir_gx * ir_gx + ir_gy * ir_gy) >= (vi_gx * vi_gx + vi_gy * vi_gy)
    detail_source = np.where(choose_ir, infrared, visible)
    source_u8 = np.round(np.clip(detail_source, 0, 1) * 255).astype(np.uint8)
    smooth = np.asarray(Image.fromarray(source_u8).filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32) / 255.0
    return np.clip(fused + strength * (detail_source - smooth), 0.0, 1.0)


def _save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)).save(path)


def _mean_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["condition"], row["method"])
        for metric, value in row.items():
            if metric not in {"dataset", "pair", "condition", "method"}:
                grouped[key][metric].append(float(value))
    summary = []
    for (condition, method), values in grouped.items():
        item: Dict[str, object] = {"condition": condition, "method": method, "pairs": len(next(iter(values.values())))}
        item.update({metric: float(np.mean(series)) for metric, series in values.items()})
        summary.append(item)
    return sorted(summary, key=lambda x: (str(x["condition"]), str(x["method"])))


def run_benchmark(
    data_root: Path,
    encoder_weights: Path,
    decoder_weights: Path,
    output_dir: Path,
    dataset_name: str = "FLIR-test",
    max_pairs: Optional[int] = None,
) -> Dict[str, object]:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, decoder = load_paper_checkpoint(encoder_weights, decoder_weights, device)
    pairs = list(discover_flat_pairs(data_root))
    if max_pairs is not None:
        pairs = pairs[:max_pairs]
    if not pairs:
        raise ValueError(f"No IR/VIS pairs found in {data_root}")

    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    latencies = defaultdict(list)
    for pair_index, (pair_id, ir_path, vi_path) in enumerate(pairs):
        raw_ir, raw_vi = aligned_pair(ir_path, vi_path)
        for condition in CONDITIONS:
            infrared, visible = degrade_pair(raw_ir, raw_vi, condition, seed=42 + pair_index)
            for method in METHODS:
                start = time.perf_counter()
                if method.startswith("pixel_"):
                    fused = _fuse_classical(infrared, visible, method)
                else:
                    strategy = "l1" if method == "didfuse_l1_detail" else method.replace("didfuse_", "")
                    tensor = fuse_features(
                        encoder,
                        decoder,
                        as_tensor(infrared, device),
                        as_tensor(visible, device),
                        strategy,
                    )
                    fused = tensor[0, 0].cpu().numpy()
                    if method == "didfuse_l1_detail":
                        fused = _detail_compensation(fused, infrared, visible)
                latencies[(condition, method)].append((time.perf_counter() - start) * 1000.0)
                metrics = evaluate_fusion(infrared, visible, fused)
                rows.append(
                    {"dataset": dataset_name, "pair": pair_id, "condition": condition, "method": method, **metrics}
                )
                if pair_index < 3 and condition in {"clean", "low_light_visible"}:
                    _save_image(output_dir / "samples" / condition / f"{pair_id}_{method}.png", fused)

    summary = _mean_rows(rows)
    for item in summary:
        series = latencies[(item["condition"], item["method"])]
        item["latency_ms_median"] = float(np.median(series))
        item["latency_ms_p95"] = float(np.percentile(series, 95))

    with (output_dir / "per_image_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    payload: Dict[str, object] = {
        "experiment": "DIDFuse real-data reproduction and robustness benchmark",
        "dataset": dataset_name,
        "pair_count": len(pairs),
        "device": str(device),
        "seed": 42,
        "conditions": list(CONDITIONS),
        "methods": list(METHODS),
        "metric_note": "Reference-free metrics are diagnostic; they are not detection accuracy.",
        "summary": summary,
    }
    (output_dir / "benchmark_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload
