#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Running this file as a script puts tools/ on sys.path, where tools/tokenizers.py
# would shadow the HuggingFace `tokenizers` package; use the repository root instead.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from tools.cxas_regions import CXAS_REGION_NAMES, cxas_region_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create CXAS region coverage maps for router distillation."
    )
    parser.add_argument("--ann_path", required=True)
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--target_size", type=int, default=37)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def iter_image_paths(annotation: dict, splits: list[str]):
    seen = set()
    for split in splits:
        if split not in annotation:
            raise KeyError(f"split {split!r} is absent from the annotation")
        for item in annotation[split]:
            anchor = item.get("anchor_scan") or {}
            current_paths = anchor.get("image_path") or []
            if isinstance(current_paths, str):
                current_paths = [current_paths]
            candidates = list(current_paths[:1])
            latest = (item.get("prior_study") or {}).get("latest_study") or {}
            if latest.get("image_path"):
                candidates.append(latest["image_path"])
            for path in candidates:
                normalized = str(Path(path))
                if normalized not in seen:
                    seen.add(normalized)
                    yield normalized


def target_path(output_dir: Path, relative_image_path: str) -> Path:
    relative = Path(relative_image_path)
    if relative.is_absolute():
        relative = Path(*relative.parts[1:])
    return (output_dir / relative).with_suffix(".npz")


def compact_targets(segmentation: torch.Tensor, label_names: list[str], size: int) -> np.ndarray:
    segmentation = segmentation.float().cpu()
    regions = torch.zeros(len(CXAS_REGION_NAMES), *segmentation.shape[-2:])
    for label_id, label_name in enumerate(label_names):
        region_id = cxas_region_index(label_name)
        if region_id is None:
            continue
        regions[region_id] = torch.maximum(regions[region_id], segmentation[label_id])

    pooled = F.adaptive_avg_pool2d(regions.unsqueeze(0), (size, size)).squeeze(0)
    return pooled.numpy().astype(np.float16)


def main() -> None:
    args = parse_args()
    if args.target_size <= 0:
        raise ValueError("target_size must be positive")

    if "CXAS_PATH" not in os.environ:
        raise EnvironmentError("set CXAS_PATH to a local ChestXRayAnatomySegmentation checkout")
    os.environ.setdefault("CXAS_NO_WELCOME", "1")
    from cxas import CXAS
    from cxas.label_mapper import id2label_dict

    annotation = json.loads(Path(args.ann_path).read_text())
    paths = list(iter_image_paths(annotation, args.splits))
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    if args.num_shards > 1:
        paths = paths[args.shard_index :: args.num_shards]
    label_names = [id2label_dict[str(index)] for index in range(len(id2label_dict))]
    model = CXAS(model_name="UNet_ResNet50_default", gpus=args.gpus)
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)

    written = skipped = failed = 0
    for index, relative_path in enumerate(paths, start=1):
        destination = target_path(output_dir, relative_path)
        if destination.exists() and not args.overwrite:
            skipped += 1
            continue
        source = images_dir / relative_path
        try:
            prediction = model.process_file(str(source), do_store=False)
            target = compact_targets(prediction["segmentation_preds"][0], label_names, args.target_size)
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                destination,
                region_targets=target,
                schema_version=np.int16(3),
                source_label_count=np.int16(len(label_names)),
            )
            written += 1
        except Exception as exc:
            failed += 1
            print(f"[{index}/{len(paths)}] failed {source}: {exc}", file=sys.stderr)
        if index % 100 == 0 or index == len(paths):
            print(f"[{index}/{len(paths)}] written={written} skipped={skipped} failed={failed}")

    if failed:
        raise RuntimeError(f"CXAS preprocessing failed for {failed} image(s)")


if __name__ == "__main__":
    main()
