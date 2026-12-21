#!/usr/bin/env python
"""Merge GREEN shards written by tools/evaluate_green.py and check them against the input CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--id-col", default="dicom_id")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("shards", type=Path, nargs="+", help="*_green_results.csv files in row order")
    args = parser.parse_args()

    source = pd.read_csv(args.input_csv)
    merged = pd.concat([pd.read_csv(p) for p in args.shards], ignore_index=True)
    if merged[args.id_col].astype(str).tolist() != source[args.id_col].astype(str).tolist():
        raise ValueError("merged shards do not cover the input CSV row by row; check shard order and ranges")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_csv = args.output_dir / f"{args.input_csv.stem}_green_results.csv"
    summary_json = args.output_dir / f"{args.input_csv.stem}_green_scores.json"
    merged.to_csv(result_csv, index=False)

    scores = merged["green_score"].astype(float)
    summary = {
        "input_csv": str(args.input_csv),
        "num_examples": len(merged),
        "green_mean": float(scores.mean()),
        "green_std": float(scores.std(ddof=0)),
        "result_csv": str(result_csv),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
