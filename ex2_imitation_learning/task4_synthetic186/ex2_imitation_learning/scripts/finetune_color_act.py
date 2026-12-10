"""Fine-tune K=20 ACT on deduplicated team demonstrations. Run inside Exercise 2."""
import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import sys

import pyarrow.parquet as pq
import torch

# 本次颜色微调的主程序。负责准备数据、加载原模型、构建新模型、训练、验证和保存权重

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from magni_il.dataset.loaders import NavChunkDataset, collate_batch
from magni_il.policies.act.checkpoint import load_act_checkpoint, save_act_checkpoint
from magni_il.policies.act.goals import GOAL_COLORS, color_index
from magni_il.policies.act.model import ACTModel, act_loss
from magni_il.policies.act.checkpoint import MODEL_KWARGS

BASE = Path("final_artifacts/data/magni_demos")
SOURCES = [BASE, Path("data/st202817_demos_53"), Path("data/st201179_restdemos"),
           Path("data/magni_demos"), Path("data/personal_synthetic")]


def readable_root(root):
    """LeRobot opens a whole dataset, so check its shards before choosing it."""
    shards = sorted((root / "data").glob("*/*.parquet"))
    try:
        info = json.loads((root / "meta/info.json").read_text())
        count = sum(pq.ParquetFile(path).metadata.num_rows for path in shards)
        meta_count = sum(pq.ParquetFile(path).metadata.num_rows for path in
                         (root / "meta/episodes").glob("*/*.parquet"))
        return count == info["total_frames"] and meta_count == info["total_episodes"]
    except (OSError, ValueError):
        return False


def inventory():
    layouts = {}
    split = json.loads((BASE / "splits.json").read_text())
    base_train = set(split["train"])
    episodes = {}
    recovered = Path("outputs/act/color_data/st201179_recovered")
    roots = SOURCES + ([recovered] if (recovered / "meta/magni_episodes.jsonl").is_file() else [])
    for root in roots:
        readable = readable_root(root)
        with (root / "meta/magni_episodes.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                i = row["episode_index"]
                layout = row["layout_id"]
                if root == BASE:
                    partition = "train" if i in base_train else "val"
                    if layouts.setdefault(layout, partition) != partition:
                        raise ValueError(f"Layout leakage: {layout}")
                color = row["scenario"]["target_color"]
                assert GOAL_COLORS[color_index(row["instruction"])] == color
                key = hashlib.sha256(json.dumps([layout, row["pose"], row["sim_time"]]).encode()).hexdigest()
                entry = episodes.setdefault(key, dict(operator=row["operator"], color=color, layout=layout,
                    scene=row["split"], length=row["length"], sources=[], outcome=row["outcome"]))
                if entry["color"] != color or entry["length"] != row["length"]:
                    raise ValueError(f"Inconsistent copies of episode {key}")
                entry["sources"].append([str(root), i])
                if readable and "frames" not in entry:
                    entry["frames"] = [str(root), i]
    for entry in episodes.values():
        layout = entry["layout"]
        bucket = int(hashlib.sha256(layout.encode()).hexdigest()[:8], 16) % 100
        entry["partition"] = layouts.get(layout, "val" if bucket < 15 else "train")
        if "frames" not in entry:
            if entry["operator"] != "Sandra":
                raise ValueError(f"Missing frame source: {entry}")
            entry["use"] = "excluded_missing_frames"
        else:
            entry["use"] = entry["partition"]
    return list(episodes.values())


def validation_sources(entries):
    sources = defaultdict(list)
    for entry in entries:
        if entry["use"] == "val":
            root, i = entry.get("frames", entry["sources"][0])
            sources[root].append(i)
    return dict(sources)


def make_windows(entries, partition, ckpt, rng, count):
    """Sample across each episode's timeline; chunks are bounded by LeRobot."""
    groups = defaultdict(list)
    for entry in entries:
        if entry["use"] == partition:
            groups[entry["frames"][0]].append(entry)
    windows = []
    for root, group in groups.items():
        group.sort(key=lambda e: e["frames"][1])
        ids = [e["frames"][1] for e in group]
        dataset = NavChunkDataset(root, ids, ckpt.preprocessor, ckpt.model.chunk_size)
        offset = 0
        for e in group:
            n = e["length"]
            blocks = min(n, count)
            for block in range(blocks):
                width, remainder = divmod(n, blocks)
                begin = block * width + min(block, remainder)
                frame = rng.randrange(begin, begin + width + int(block < remainder))
                sample = dataset[offset + frame]
                if (sample["episode_index"], sample["frame_index"]) != (e["frames"][1], frame):
                    raise ValueError(f"Frame index mismatch: {e}")
                sample["goal_color"] = color_index(sample["task"])
                if GOAL_COLORS[sample["goal_color"]] != e["color"]:
                    raise ValueError(f"Task mismatch: {e}")
                windows.append(sample)
            offset += n
        assert offset == len(dataset)
    return windows


def run(args):
    if min(args.windows, args.validation_windows, args.epochs, args.batch_size, args.threads) < 1:
        raise ValueError("Epoch, batch, thread and window counts must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    entries = inventory()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    (out / "episodes.json").write_text(json.dumps(entries, indent=2))
    ckpt = load_act_checkpoint(args.checkpoint)
    base = ckpt.model
    cfg = replace(base.cfg, goal_color_input=True, goal_image_normalization=ckpt.preprocessor.image.normalization)
    model = ACTModel(cfg, **{k: getattr(base, k) for k in MODEL_KWARGS})
    weights = base.state_dict()
    if not base.cfg.goal_color_input:
        weights["goal_embedding.weight"] = torch.zeros_like(model.goal_embedding.weight)
    model.load_state_dict(weights)
    model.to(args.device)
    # Keep visual features stable on a small demonstration set.
    model.image_encoder.requires_grad_(False)
    optimizer = torch.optim.AdamW([
        {"params": model.goal_embedding.parameters(), "lr": 1e-3},
        {"params": [v for k, v in model.named_parameters() if v.requires_grad and not k.startswith("goal_embedding.")],
         "lr": 1e-5}])
    val = make_windows(entries, "val", ckpt, random.Random(args.seed), args.validation_windows)
    val_sources = validation_sources(entries)
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        train = make_windows(entries, "train", ckpt, rng, args.windows)
        rng.shuffle(train)
        model.train()
        for start in range(0, len(train), args.batch_size):
            b = collate_batch(train[start:start+args.batch_size])
            inputs = {k: b[k].to(args.device) for k in ("image", "lidar", "state", "goal_color", "actions", "action_is_pad")}
            loss = act_loss(model(**inputs), inputs["actions"], inputs["action_is_pad"], 10.)["loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
        del train
        model.eval()
        error, positions = 0., 0
        with torch.no_grad():
            for start in range(0, len(val), args.batch_size):
                b = collate_batch(val[start:start+args.batch_size])
                inputs = {k: b[k].to(args.device) for k in ("image", "lidar", "state", "goal_color")}
                diff = (model(**inputs).actions.cpu() - b["actions"]).abs()[~b["action_is_pad"]]
                error += diff.sum().item()
                positions += diff.numel()
        score = error / positions
        history.append(dict(epoch=epoch, val_l1=score))
        (out / "history.json").write_text(json.dumps(history, indent=2))
        metadata = dict(parent=str(args.checkpoint), epoch=epoch, val_l1=score,
                        manifest=str(out / "episodes.json"), val_sources=val_sources, seed=args.seed, windows=args.windows)
        for name in (["last", "best"] if score < best else ["last"]):
            save_act_checkpoint(out / (name + ".pt"), model, preprocessor=ckpt.preprocessor,
                                execution=ckpt.execution, env_cfg=ckpt.env_config(), metadata=metadata)
        best = min(best, score)
        print(f"epoch {epoch}: validation L1 {score:.5f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("final_artifacts/outputs/act/k20_full_20000/best.pt"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--windows", type=int, default=4)
    p.add_argument("--validation-windows", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--seed", type=int, default=17)
    run(p.parse_args())
