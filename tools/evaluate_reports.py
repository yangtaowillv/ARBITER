#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Running this file as a script puts tools/ on sys.path, where tools/tokenizers.py
# would shadow the HuggingFace `tokenizers` package; use the repository root instead.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from tools.metrics.chexbert import F1CheXbertMetrics, RadGraphMetrics
from tools.metrics.coco import COCOCaptionMetrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--reference-col", default="reference_report")
    parser.add_argument("--prediction-col", default="generated_report")
    parser.add_argument("--id-col", default="dicom_id")
    parser.add_argument(
        "--ckpt-zoo-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "checkpoints",
    )
    parser.add_argument("--chexbert-path", default="chexbert.pth")
    parser.add_argument("--bert-path", default="google-bert/bert-base-uncased")
    parser.add_argument("--radgraph-path", default="radgraph")
    parser.add_argument("--mbatch-size", type=int, default=16)
    return parser.parse_args()


def clean_texts(series: pd.Series) -> list[str]:
    return series.fillna("").astype(str).str.strip().tolist()


def resolve_path(root: Path, path: str) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    return str(root / candidate)


def main() -> None:
    args = parse_args()
    if not args.input_csv.exists():
        raise FileNotFoundError(args.input_csv)

    df = pd.read_csv(args.input_csv)
    required = [args.id_col, args.reference_col, args.prediction_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}; available columns: {df.columns.tolist()}")

    df = df.drop_duplicates(subset=[args.id_col]).copy()
    ids = clean_texts(df[args.id_col])
    refs = clean_texts(df[args.reference_col])
    hyps = clean_texts(df[args.prediction_col])

    coco = COCOCaptionMetrics(metrics=["bleu", "cider", "rouge", "meteor"])
    coco.update(hyps, refs, ids=ids)
    scores = coco.compute()
    coco.reset()

    f1chexbert = F1CheXbertMetrics(
        chexbert_path=resolve_path(args.ckpt_zoo_dir, args.chexbert_path),
        model_path=resolve_path(args.ckpt_zoo_dir, args.bert_path),
        mbatch_size=args.mbatch_size,
    )
    f1chexbert.update(hyps, refs, ids=ids)
    scores.update(f1chexbert.compute())
    f1chexbert.reset()

    radgraph = RadGraphMetrics(
        radgraph_path=resolve_path(args.ckpt_zoo_dir, args.radgraph_path),
        mbatch_size=args.mbatch_size,
    )
    radgraph.update(hyps, refs, ids=ids)
    scores.update(radgraph.compute())
    radgraph.reset()

    output_dir = args.output_dir or (args.input_csv.parent / "metrics")
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"{args.input_csv.stem}_metrics.json"
    summary_path = output_dir / f"{args.input_csv.stem}_metrics.csv"

    payload = {
        "input_csv": str(args.input_csv),
        "num_examples": len(df),
        "reference_col": args.reference_col,
        "prediction_col": args.prediction_col,
        "id_col": args.id_col,
        "scores": {key: float(value) for key, value in scores.items()},
    }
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame([payload["scores"]]).to_csv(summary_path, index=False)

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Saved metrics JSON: {metrics_path}")
    print(f"Saved metrics CSV: {summary_path}")


if __name__ == "__main__":
    main()
