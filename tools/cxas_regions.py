from __future__ import annotations


CXAS_REGION_NAMES = (
    "lungs",
    "heart",
    "mediastinum",
    "diaphragm",
)


def cxas_region_index(label: str) -> int | None:
    name = label.strip().lower()
    if name == "lung":
        return 0
    if name == "heart" or name.startswith("heart "):
        return 1
    if "mediastinum" in name or "cardiomediastinum" in name:
        return 2
    if "diaphragm" in name:
        return 3
    return None
