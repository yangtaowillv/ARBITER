#!/usr/bin/env python
"""Score a generated-report CSV with GREEN (StanfordAIMI/GREEN-RadLlama2-7b).

Rows can be split across GPUs with --start-index/--end-index and merged
afterwards with tools/merge_green.py (see scripts/eval_green.sh).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Running this file as a script puts tools/ on sys.path, where tools/tokenizers.py
# would shadow the HuggingFace `tokenizers` package; use the repository root instead.
sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model", default="StanfordAIMI/GREEN-RadLlama2-7b",
                        help="Hub id or local path of the GREEN model")
    parser.add_argument("--reference-col", default="reference_report")
    parser.add_argument("--prediction-col", default="generated_report")
    parser.add_argument("--id-col", default="dicom_id")
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--start-index", type=int, default=0, help="first row (0-based, inclusive)")
    parser.add_argument("--end-index", type=int, default=None, help="last row (exclusive)")
    parser.add_argument("--save-every", type=int, default=48,
                        help="save results after every N rows so an interrupted run can --resume")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def texts(series: pd.Series) -> list[str]:
    return series.fillna("").astype(str).str.strip().tolist()


def write_summary(path: Path, args: argparse.Namespace, results: pd.DataFrame, result_csv: Path) -> None:
    scores = results["green_score"].astype(float)
    path.write_text(json.dumps({
        "input_csv": str(args.input_csv),
        "model": args.model,
        "rows": [args.start_index, args.start_index + len(results)],
        "num_examples": len(results),
        "green_mean": float(scores.mean()),
        "green_std": float(scores.std(ddof=0)),
        "result_csv": str(result_csv),
    }, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input_csv)
    missing = [c for c in (args.id_col, args.reference_col, args.prediction_col) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}; available columns: {df.columns.tolist()}")

    end = len(df) if args.end_index is None else args.end_index
    if not 0 <= args.start_index <= end <= len(df):
        raise ValueError(f"invalid row range {args.start_index}:{end} for {len(df)} rows")
    df = df.iloc[args.start_index:end].reset_index(drop=True)

    output_dir = args.output_dir or (args.input_csv.parent / "green")
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.input_csv.stem}_{args.start_index}-{end}"
    result_csv = output_dir / f"{stem}_green_results.csv"
    summary_json = output_dir / f"{stem}_green_scores.json"

    parts, done = [], 0
    if args.resume and result_csv.exists():
        parts.append(pd.read_csv(result_csv))
        done = len(parts[0])
        print(f"Resuming after {done} scored rows")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from green_score import GREEN  # pip install git+https://github.com/Stanford-AIMI/GREEN.git

    scorer = GREEN(model_name=args.model, output_dir=str(output_dir), cpu=False, compute_summary_stats=False)
    scorer.batch_size = args.batch_size

    step = args.save_every if args.save_every > 0 else len(df)
    for lo in range(done, len(df), step):
        chunk = df.iloc[lo:lo + step]
        _, _, _, _, result = scorer(texts(chunk[args.reference_col]), texts(chunk[args.prediction_col]))
        result.insert(0, args.id_col, chunk[args.id_col].values)
        parts.append(result)
        merged = pd.concat(parts, ignore_index=True)
        merged.to_csv(result_csv, index=False)
        write_summary(summary_json, args, merged, result_csv)
        print(f"Scored {len(merged)}/{len(df)} rows", flush=True)

    merged = pd.concat(parts, ignore_index=True)
    write_summary(summary_json, args, merged, result_csv)
    print(f"GREEN mean: {merged['green_score'].astype(float).mean():.6f} over {len(merged)} rows")
    print(f"Saved: {result_csv}")


if __name__ == "__main__":
    main()
