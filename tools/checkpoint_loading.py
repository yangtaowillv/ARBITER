from __future__ import annotations

from pathlib import Path

import torch


def resolve_checkpoint_file(checkpoint_path):
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    if path.is_file():
        return path

    direct_candidates = (
        path / "pytorch_model.bin",
        path / "mp_rank_00_model_states.pt",
        path / "checkpoint" / "mp_rank_00_model_states.pt",
        path / "best_model.ckpt" / "pytorch_model.bin",
        path / "best_model.ckpt" / "checkpoint" / "mp_rank_00_model_states.pt",
        path / "last.ckpt" / "pytorch_model.bin",
        path / "last.ckpt" / "checkpoint" / "mp_rank_00_model_states.pt",
    )
    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate

    latest = path / "latest"
    if latest.is_file():
        tag = latest.read_text(encoding="utf-8").strip()
        for filename in ("mp_rank_00_model_states.pt", "pytorch_model.bin"):
            candidate = path / tag / filename
            if candidate.is_file():
                return candidate

    candidates = sorted(path.rglob("mp_rank_00_model_states.pt"))
    if not candidates:
        candidates = sorted(path.rglob("pytorch_model.bin"))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        preferred = [candidate for candidate in candidates if "best_model.ckpt" in candidate.parts]
        if len(preferred) == 1:
            return preferred[0]
        choices = "\n  ".join(str(candidate) for candidate in candidates)
        raise ValueError(f"checkpoint folder is ambiguous; choose one of:\n  {choices}")
    raise FileNotFoundError(f"no model state file found under checkpoint folder: {path}")


def load_checkpoint_payload(checkpoint_path, map_location="cpu"):
    resolved = resolve_checkpoint_file(checkpoint_path)
    try:
        payload = torch.load(
            resolved, map_location=map_location, weights_only=False, mmap=True
        )
    except (TypeError, RuntimeError):
        payload = torch.load(resolved, map_location=map_location)
    return payload, resolved
