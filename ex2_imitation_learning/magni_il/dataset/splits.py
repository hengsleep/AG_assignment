"""Task 2 - training / validation / test splits without leakage.

* **test**: the evaluation splits of ``configs/env.yaml`` (``test_id``,
  ``test_multi``, ``recovery``, ``test_ood``). Their layouts come from seed
  streams that are disjoint from the recordable ones, and nothing may ever be
  recorded on them - so the test data never touches training at all.
* **train / val**: both come from your recordings. Consecutive frames of one
  episode are nearly identical and every start pose of one layout shows the
  same obstacles and goals, so the split is made per **layout**
  (``layout_id``), never per frame or per episode.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .episodes import EpisodeRecord


class LeakageError(ValueError):
    """Training and validation (or test) data share a layout, or an episode is misplaced."""


def split_by_layout(episodes: Sequence[EpisodeRecord], val_fraction: float, seed: int = 0
                    ) -> dict[str, list[int]]:
    """Assign whole layouts to ``"train"`` or ``"val"``, stratified by recording split.

    For every recording split ``s`` (``EpisodeRecord.split``, e.g. ``train`` and
    ``train_multi``) separately: take the sorted unique ``layout_id`` values of
    its episodes, shuffle them with ``np.random.default_rng(seed).permutation``
    (one fresh generator per split, created from ``seed`` and the split's
    position in the sorted list of split names: ``default_rng([seed, i])``), and
    put the first ``n_val = round(val_fraction * n_layouts)`` layouts into val -
    but at least one if ``val_fraction > 0`` and the split has at least two
    layouts, and never all of them.

    Returns ``{"train": [...], "val": [...]}`` with sorted episode indices; every
    episode appears exactly once.  ``val_fraction`` must be in ``[0, 1)``
    (``ValueError`` otherwise).
    """
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be in [0, 1)")
    result = {"train": [], "val": []}
    for i, split in enumerate(sorted({e.split for e in episodes})):
        selected = [e for e in episodes if e.split == split]
        layouts = sorted({e.layout_id for e in selected})
        count = round(val_fraction * len(layouts))
        if val_fraction > 0 and len(layouts) >= 2:
            count = max(1, count)
        count = min(count, max(0, len(layouts) - 1))
        validation = set(np.random.default_rng([seed, i]).permutation(layouts)[:count])
        for e in selected:
            result["val" if e.layout_id in validation else "train"].append(e.episode_index)
    return {key: sorted(values) for key, values in result.items()}


def check_no_leakage(splits: dict[str, Sequence[int]], episodes: Sequence[EpisodeRecord],
                     recordable_splits: Sequence[str]) -> None:
    """Raise :class:`LeakageError` unless ``splits`` is a clean partition.

    Conditions: ``splits`` has exactly the keys ``"train"`` and ``"val"``; every
    index refers to an episode of ``episodes`` and appears exactly once over both
    lists; no ``layout_id`` occurs in both; every episode in either list was
    recorded on one of ``recordable_splits`` (data from evaluation splits must
    never be used).  Episodes of ``episodes`` that are in neither list are allowed
    (e.g. filtered failures).  The message names the first problem found.
    """
    if set(splits) != {"train", "val"}:
        raise LeakageError("expected train and val keys")
    table = {e.episode_index: e for e in episodes}
    seen = set()
    layouts = {}
    for part, indices in splits.items():
        for index in indices:
            if index not in table or index in seen:
                raise LeakageError(f"unknown or repeated episode {index}")
            seen.add(index)
            e = table[index]
            if e.split not in recordable_splits:
                raise LeakageError(f"episode {index}: evaluation split")
            if layouts.get(e.layout_id, part) != part:
                raise LeakageError(f"shared layout {e.layout_id}")
            layouts[e.layout_id] = part


def save_splits(path: str | Path, splits: dict[str, Sequence[int]], meta: dict[str, Any] | None = None) -> None:
    """Write the splits (and how they were made) as JSON (provided)."""
    data = {"train": [int(i) for i in splits["train"]], "val": [int(i) for i in splits["val"]],
            "meta": meta or {}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")


def load_splits(path: str | Path) -> dict[str, list[int]]:
    """Read splits written by :func:`save_splits` (provided)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"train": [int(i) for i in data["train"]], "val": [int(i) for i in data["val"]]}
