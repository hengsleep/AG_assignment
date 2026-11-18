#!/usr/bin/env python3
"""Tasks 1-2 - check your work and pack submission.zip.

    python scripts/export_submission.py                       # code + configs + notes + data/magni_demos
    python scripts/export_submission.py --no-data             # dataset metadata only (no frames / videos)

The script validates the dataset (it refuses to pack a dataset with errors),
checks that your splits are free of leakage and that design_notes.md exists,
and writes submission.zip with:

    the files you implement (ASSIGNMENT.md, "What you implement")
    configs/sensors.yaml  configs/teleop.yaml  configs/dataset.yaml
    design_notes.md
    dataset/...           the LeRobotDataset incl. meta/magni_episodes.jsonl and splits.json
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magni_il.config import EnvConfig  # noqa: E402
from magni_il.dataset.episodes import load_episode_table  # noqa: E402
from magni_il.dataset.splits import check_no_leakage, load_splits  # noqa: E402
from magni_il.dataset.validate import validate_dataset  # noqa: E402
from magni_il.paths import DEFAULT_DATASET_ROOT, PROJECT_ROOT  # noqa: E402

CODE_FILES = [
    "magni_il/teleop/controller.py", "magni_il/teleop/session.py", "magni_il/data/frames.py",
    "magni_il/data/instructions.py", "magni_il/data/recorder.py",
    "magni_il/dataset/episodes.py", "magni_il/dataset/validate.py", "magni_il/dataset/splits.py",
    "magni_il/dataset/normalization.py", "magni_il/dataset/transforms.py", "magni_il/dataset/loaders.py",
    "configs/sensors.yaml", "configs/teleop.yaml", "configs/dataset.yaml", "design_notes.md",
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_DATASET_ROOT, help="dataset directory")
    p.add_argument("--no-data", action="store_true", help="pack only the dataset metadata")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "submission.zip")
    args = p.parse_args()
    missing = [f for f in CODE_FILES if not (PROJECT_ROOT / f).is_file()]
    if missing:
        print(f"missing files: {missing}")
        return 1
    report = validate_dataset(args.root, EnvConfig.from_yaml())
    print(report.summary())
    if not report.ok:
        print("the dataset has errors - fix or remove those episodes first")
        return 1
    splits_file = args.root / "splits.json"
    if not splits_file.is_file():
        print(f"{splits_file} not found - run scripts/make_splits.py")
        return 1
    table = load_episode_table(args.root)
    check_no_leakage(load_splits(splits_file), table, EnvConfig.from_yaml().recordable_splits)
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in CODE_FILES:
            zf.write(PROJECT_ROOT / f, f)
        n = 0
        for path in sorted(args.root.rglob("*")):
            rel = path.relative_to(args.root)
            if not path.is_file() or rel.parts[0] == "plots":
                continue
            if args.no_data and rel.parts[0] in ("data", "videos", "images"):
                continue
            zf.write(path, Path("dataset") / rel)
            n += 1
    print(f"wrote {args.out}: {len(CODE_FILES)} code/config files, {n} dataset files, "
          f"{len(table)} episodes, {args.out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
