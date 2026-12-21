#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_text(text) -> str:
    return " ".join(str(text or "").split())


def image_id_from_path(path: str) -> str:
    return Path(path).stem


def first_image_path(item: dict) -> str | None:
    anchor = item.get("anchor_scan") or {}
    paths = anchor.get("image_path") or item.get("image_path") or []
    return paths[0] if paths else None


def load_metadata(metadata_path: Path) -> dict[str, dict]:
    metadata = pd.read_csv(
        metadata_path,
        usecols=["dicom_id", "subject_id", "study_id", "ViewPosition", "StudyDate", "StudyTime"],
    )
    metadata["StudyTime"] = metadata["StudyTime"].fillna(0)
    metadata["ViewPosition"] = metadata["ViewPosition"].fillna("UNKNOWN")
    metadata["study_sort_key"] = list(zip(metadata["StudyDate"], metadata["StudyTime"]))
    return metadata.set_index("dicom_id").to_dict("index")


def build_base_index(base_ann: dict) -> tuple[dict[str, dict], dict[tuple[str, str], list[str]]]:
    by_id = {}
    study_to_ids = defaultdict(list)
    for split_items in base_ann.values():
        for item in split_items:
            dicom_id = str(item["id"])
            subject_id = str(item["subject_id"])
            study_id = str(item["study_id"])
            by_id[dicom_id] = item
            study_to_ids[(subject_id, study_id)].append(dicom_id)
    return by_id, study_to_ids


def choose_frontal_item(dicom_ids: list[str], by_id: dict[str, dict], metadata: dict[str, dict]) -> dict | None:
    if not dicom_ids:
        return None

    def score(dicom_id: str) -> tuple[int, str]:
        item = by_id[dicom_id]
        anchor = item.get("anchor_scan") or {}
        view_positions = anchor.get("view_position") or []
        view = view_positions[0] if view_positions else metadata.get(dicom_id, {}).get("ViewPosition", "")
        view = str(view or "").upper()
        priority = {"PA": 0, "AP": 1, "AP AXIAL": 2, "LATERAL": 3}.get(view, 4)
        return priority, dicom_id

    return by_id[sorted(dicom_ids, key=score)[0]]


def build_study_order(by_id: dict[str, dict], metadata: dict[str, dict]):
    studies = {}
    for dicom_id, item in by_id.items():
        meta = metadata.get(dicom_id)
        if meta is None:
            continue
        subject_id = str(item["subject_id"])
        study_id = str(item["study_id"])
        key = (subject_id, study_id)
        sort_key = tuple(meta["study_sort_key"])
        if key not in studies or sort_key < studies[key]["sort_key"]:
            studies[key] = {"subject_id": subject_id, "study_id": study_id, "sort_key": sort_key}

    by_subject = defaultdict(list)
    for study in studies.values():
        by_subject[study["subject_id"]].append(study)

    prior_by_study = {}
    for subject_id, subject_studies in by_subject.items():
        subject_studies.sort(key=lambda x: (x["sort_key"], x["study_id"]))
        previous = None
        for study in subject_studies:
            key = (subject_id, study["study_id"])
            prior_by_study[key] = previous
            previous = study
    return prior_by_study


def make_prior_payload(prior_item: dict | None) -> dict | None:
    if prior_item is None:
        return None
    path = first_image_path(prior_item)
    anchor = prior_item.get("anchor_scan") or {}
    view_positions = anchor.get("view_position") or []
    if not path or not view_positions:
        return None
    return {
        "latest_study": {
            "image_path": path,
            "view_position": view_positions[0],
            "findings": normalize_text(prior_item.get("findings", "")),
            "findings_factual_serialization": prior_item.get("findings_factual_serialization", []),
            "labels": prior_item.get("labels"),
            "impression": normalize_text(prior_item.get("impression", "")),
            "indication_pure": normalize_text(prior_item.get("indication_pure", "")),
        }
    }


def enrich_item(item: dict, metadata: dict[str, dict], prior_payload: dict | None) -> dict:
    dicom_id = str(item["id"])
    out = dict(item)
    out["subject_id"] = str(out["subject_id"])
    out["study_id"] = str(out["study_id"])
    out["findings"] = normalize_text(out.get("findings", ""))
    out["indication_pure"] = normalize_text(out.get("indication_pure", ""))
    out["history_pure"] = normalize_text(out.get("history_pure", ""))
    out.setdefault("labels", [0] * 18)

    anchor = dict(out.get("anchor_scan") or {})
    path = first_image_path(out)
    if path:
        anchor["image_path"] = [path]
    if not anchor.get("view_position"):
        view = metadata.get(dicom_id, {}).get("ViewPosition", "UNKNOWN")
        anchor["view_position"] = [str(view or "UNKNOWN")]
    out["anchor_scan"] = anchor
    out["prior_study"] = prior_payload
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ann", type=Path, required=True,
                        help="MIMIC-CXR annotation with train/val/test splits and four-state labels")
    parser.add_argument("--metadata", type=Path, required=True, help="mimic-cxr-2.0.0-metadata.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base_ann = load_json(args.base_ann)
    metadata = load_metadata(args.metadata)
    by_id, study_to_ids = build_base_index(base_ann)
    prior_by_study = build_study_order(by_id, metadata)

    output = {}
    stats = {}
    for split, items in base_ann.items():
        converted = []
        with_prior = 0
        for item in items:
            subject_id = str(item["subject_id"])
            study_id = str(item["study_id"])
            prior_study = prior_by_study.get((subject_id, study_id))
            prior_item = None
            if prior_study is not None:
                prior_ids = study_to_ids.get((subject_id, prior_study["study_id"]), [])
                prior_item = choose_frontal_item(prior_ids, by_id, metadata)
            prior_payload = make_prior_payload(prior_item)
            if prior_payload is not None:
                with_prior += 1
            converted.append(enrich_item(item, metadata, prior_payload))
        output[split] = converted
        stats[split] = {"total": len(converted), "with_prior": with_prior, "without_prior": len(converted) - with_prior}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)

    print(f"Wrote {args.output}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
