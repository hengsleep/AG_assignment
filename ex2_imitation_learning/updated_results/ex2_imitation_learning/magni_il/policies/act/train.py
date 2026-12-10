"""Task 3 - training ACT on your demonstrations.

``scripts/train_act.py`` calls :func:`train_act`, which ties together your
Task 2 data pipeline (splits, preprocessor, ``"act"`` loaders), the model, the
optimiser, offline and closed-loop validation and checkpointing.  The smaller
functions are specified separately so they can be checked on their own.

Offline validation uses the validation episodes of ``splits.json``;
closed-loop validation drives the policy in the **held-out layouts of your own
recordings** (:func:`magni_il.eval.validation_scenarios`).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from ...config import ACTConfig, ACTModelConfig, ACTTrainConfig, DatasetConfig, EnvConfig
from ...data.schema import read_sidecar
from ...dataset.episodes import env_config_for_dataset
from ...dataset.loaders import make_dataloaders
from ...dataset.normalization import Preprocessor
from ...dataset.splits import load_splits
from ...paths import DEFAULT_REPO_ID
from .checkpoint import save_act_checkpoint
from .layers import resolve_device, set_seed
from .model import ACTModel, act_loss


@dataclass
class TrainResult:
    best_checkpoint: Path
    last_checkpoint: Path
    history: list[dict[str, Any]] = field(default_factory=list)


def select_episodes(root: str | Path, splits: dict[str, Sequence[int]], episode_splits: Sequence[str]
                    ) -> dict[str, list[int]]:
    """Restrict ``splits`` (``{"train": [...], "val": [...]}``, episode indices) to
    episodes recorded on one of ``episode_splits`` (the sidecar field ``split``,
    e.g. ``("train",)`` for single-goal episodes only).

    Returns ``{"train": [...], "val": [...]}`` in the original order.  Indices
    without a sidecar record are dropped.  ``ValueError`` if no training episode
    is left.
    """

    allowed = {int(r["episode_index"]) for r in read_sidecar(root) if r.get("split") in episode_splits}
    selected = {k: [int(i) for i in splits.get(k, []) if int(i) in allowed] for k in ("train", "val")}
    if not selected["train"]:
        raise ValueError("no training episodes for the requested recording splits")
    return selected

def build_model(cfg: ACTModelConfig, preprocessor: Preprocessor, env_cfg: EnvConfig, chunk_size: int) -> ACTModel:
    """An :class:`ACTModel` for the data the preprocessor produces.

    ``image_size`` = the preprocessor's image ``(height, width)``;
    ``lidar_beams`` = ``preprocessor.lidar.num_outputs``; ``lidar_circular`` =
    ``env_cfg.lidar.fov_deg >= 360``.
    """

    return ACTModel(cfg, chunk_size=chunk_size, image_size=(preprocessor.image.height, preprocessor.image.width),
                    lidar_beams=preprocessor.lidar.num_outputs, lidar_circular=env_cfg.lidar.fov_deg >= 360)


def make_optimizer(model: ACTModel, cfg: ACTTrainConfig) -> torch.optim.AdamW:
    """``AdamW`` with two parameter groups, in this order:

    1. every trainable parameter **outside** ``model.image_encoder.backbone``, learning rate ``cfg.lr``;
    2. the trainable parameters of ``model.image_encoder.backbone``, learning rate ``cfg.lr_backbone``.

    Both use ``weight_decay=cfg.weight_decay``.  Parameters with
    ``requires_grad=False`` are left out.
    """

    backbone = [p for p in model.image_encoder.backbone.parameters() if p.requires_grad]
    ids = {id(p) for p in backbone}
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    return torch.optim.AdamW([{"params": other, "lr": cfg.lr}, {"params": backbone, "lr": cfg.lr_backbone}], weight_decay=cfg.weight_decay)

def lr_factor(step: int, cfg: ACTTrainConfig) -> float:
    """Learning-rate multiplier for optimiser step ``step`` (0-based): a linear warm-up
    ``min(1, (step + 1) / cfg.warmup_steps)``, then ``1``; always ``1`` if
    ``cfg.warmup_steps == 0``.  (Use it with ``torch.optim.lr_scheduler.LambdaLR``.)"""

    return min(1., (step + 1) / cfg.warmup_steps) if cfg.warmup_steps else 1.

def goal_input(model, batch, device):
    if not model.cfg.goal_color_input:
        return {}
    from .goals import color_index
    return {"goal_color": torch.tensor([color_index(task) for task in batch["task"]], device=device)}


def train_step(model: ACTModel, batch: dict[str, Any], optimizer: torch.optim.Optimizer, cfg: ACTTrainConfig,
               device: torch.device | str) -> dict[str, float]:
    """One optimisation step on an ``"act"`` batch.

    ``model.train()``; move ``image``, ``lidar``, ``state``, ``actions`` and
    ``action_is_pad`` to ``device``; forward **with** the target actions (CVAE
    posterior); :func:`act_loss` with ``cfg.kl_weight``; ``optimizer.zero_grad()``,
    ``backward()``, clip the gradient norm to ``cfg.grad_clip``
    (``torch.nn.utils.clip_grad_norm_``), ``optimizer.step()``.

    Returns plain floats ``{"loss", "l1", "kl", "grad_norm"}`` (``grad_norm``:
    the total norm before clipping).
    """

    model.train()
    b = {k: batch[k].to(device) for k in ("image", "lidar", "state", "actions", "action_is_pad")}
    optimizer.zero_grad(set_to_none=True)
    losses = act_loss(model(**b, **goal_input(model, batch, device)), b["actions"], b["action_is_pad"], cfg.kl_weight)
    losses["loss"].backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    return {**{k: float(v.detach()) for k, v in losses.items()}, "grad_norm": float(norm)}

    return {
        "loss": float(losses["loss"].detach()),
        "l1": float(losses["l1"].detach()),
        "kl": float(losses["kl"].detach()),
        "grad_norm": grad_norm,
    }

@torch.no_grad()
def validate(model: ACTModel, loader, device: torch.device | str, max_batches: int | None = None
             ) -> dict[str, float]:
    """Offline validation as deployed: ``model.eval()``, predict with ``z = 0`` (no
    target actions given) and measure the L1 error to the targets.

    Returns ``{"val_l1": ...}``: the mean absolute error over **all non-padded**
    ``(sample, k)`` positions and both action dimensions of the first
    ``max_batches`` batches (all if ``None``), every position weighted equally
    (not a mean of per-batch means).  The model is left in evaluation mode.
    """

    model.eval()
    total, count = 0., 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        b = {k: batch[k].to(device) for k in ("image", "lidar", "state", "actions", "action_is_pad")}
        pred = model(b["image"], b["lidar"], b["state"], **goal_input(model, batch, device)).actions
        valid = ~b["action_is_pad"].bool()
        total += float((pred[valid] - b["actions"][valid]).abs().sum())
        count += int(valid.sum()) * pred.shape[-1]
    return {"val_l1": total / count if count else 0.}

    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        image = batch["image"].to(device)
        lidar = batch["lidar"].to(device)
        state = batch["state"].to(device)
        target = batch["actions"].to(device)
        action_is_pad = batch["action_is_pad"].to(device).bool()

        out = model(image, lidar, state)
        valid = (~action_is_pad).unsqueeze(-1)
        total_abs_err += float(((out.actions - target).abs() * valid).sum())
        total_elements += int(valid.sum()) * target.shape[-1]

    val_l1 = total_abs_err / max(1, total_elements)
    return {"val_l1": float(val_l1)}

def train_act(root: str | Path, out_dir: str | Path, act_cfg: ACTConfig, ds_cfg: DatasetConfig, *,
              splits: dict[str, Sequence[int]] | None = None, env_cfg: EnvConfig | None = None,
              repo_id: str = DEFAULT_REPO_ID, device: str | None = None,
              log: Callable[[str], None] = print) -> TrainResult:
    """Train ACT on the dataset at ``root`` and write checkpoints to ``out_dir``.

    1. ``set_seed(act_cfg.train.seed)``; ``device = resolve_device(device or act_cfg.train.device)``;
       ``env_cfg`` defaults to ``env_config_for_dataset(root)`` and ``splits`` to
       ``load_splits(root / "splits.json")``; keep only ``act_cfg.train.episode_splits``
       (:func:`select_episodes`).
    2. Your Task 2 loaders: ``make_dataloaders(root, ds_cfg, ..., fmt="act", env_cfg=env_cfg,
       seed=act_cfg.train.seed, repo_id=repo_id)``; the chunk length is ``ds_cfg.chunk_size``.
    3. :func:`build_model` on ``device``, :func:`make_optimizer`, ``LambdaLR`` with :func:`lr_factor`.
    4. ``act_cfg.train.steps`` calls of :func:`train_step` (restart the training loader
       whenever it is exhausted; step the scheduler after every step).  Every
       ``log_every`` steps append ``{"step", "loss", "l1", "kl", "grad_norm", "lr"}``
       (means since the previous entry, ``lr`` of the first group) to the history and
       ``log`` a line.
    5. **Validation** (only if there are validation episodes), every ``val_every``
       steps and after the last step: :func:`validate` (``val_batches``) ->
       history entry ``{"step", "val_l1"}``.  **Closed loop**, if
       ``closed_loop_every > 0``: every ``closed_loop_every`` steps and after the last
       step, run an :class:`~magni_il.policies.act.policy.ACTPolicy` around the
       model (``act_cfg.execution``) with :class:`~magni_il.eval.runner.Evaluator`
       ``(env_cfg)`` on the first ``closed_loop_episodes`` of
       ``validation_scenarios(root, val_episodes, splits=episode_splits, env_cfg=env_cfg)``
       -> history entry ``{"step", "cl_success_rate", "cl_collision_rate"}`` (also
       compute ``val_l1`` at these steps).  Return the model to training mode afterwards.
    6. **Checkpoints** with :func:`~magni_il.policies.act.checkpoint.save_act_checkpoint`
       (``preprocessor``, ``act_cfg.execution``, ``env_cfg``; metadata at least
       ``step``, the latest validation results, ``root``, the training and
       validation episode lists, ``act_cfg.to_dict()``, ``ds_cfg.to_dict()``):
       ``out_dir/last.pt`` every ``checkpoint_every`` steps and after the last step;
       ``out_dir/best.pt`` whenever the selection score improves - with closed-loop
       validation the pair (``cl_success_rate`` higher, then ``val_l1`` lower) after
       each closed-loop run, otherwise ``val_l1`` (lower) after each validation.
       Without validation episodes ``best.pt`` is the final model.
    7. Write the history to ``out_dir/history.jsonl`` (one JSON object per line).

    Returns :class:`TrainResult`.
    """

    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = act_cfg.train
    set_seed(cfg.seed)
    device = resolve_device(device or cfg.device)
    env_cfg = env_cfg or env_config_for_dataset(root)
    splits = select_episodes(root, splits if splits is not None else load_splits(root / "splits.json"), cfg.episode_splits)
    train_loader, val_loader, pre = make_dataloaders(root, ds_cfg, splits, fmt="act", env_cfg=env_cfg, seed=cfg.seed, repo_id=repo_id)
    if len(train_loader) == 0:
        raise ValueError("empty training loader")
    model = build_model(act_cfg.model, pre, env_cfg, ds_cfg.chunk_size).to(device)
    optimizer = make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, cfg))
    history, pending, latest = [], [], {}
    best_score = None
    best, last = out_dir / "best.pt", out_dir / "last.pt"
    iterator = iter(train_loader)
    scenarios = []
    if val_loader is not None and cfg.closed_loop_every > 0:
        from ...eval import Evaluator, validation_scenarios
        scenarios = validation_scenarios(root, splits["val"], splits=cfg.episode_splits, env_cfg=env_cfg)[:cfg.closed_loop_episodes]
        if not scenarios:
            raise ValueError("closed-loop validation requested but no scenarios available")
    def save(path, step):
        save_act_checkpoint(path, model, preprocessor=pre, execution=act_cfg.execution, env_cfg=env_cfg,
                            metadata={"step": step, **latest, "root": str(root), "train_episodes": splits["train"],
                                      "val_episodes": splits["val"], "act": act_cfg.to_dict(), "dataset": ds_cfg.to_dict(), "act_cfg": act_cfg.to_dict(), "ds_cfg": ds_cfg.to_dict()})
    (out_dir / "config.json").write_text(json.dumps({"act": act_cfg.to_dict(), "dataset": ds_cfg.to_dict()}, indent=2), encoding="utf-8")
    for step in range(1, cfg.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        pending.append(train_step(model, batch, optimizer, cfg, device))
        scheduler.step()
        if step % cfg.log_every == 0 or step == cfg.steps:
            entry = {"step": step, **{k: sum(x[k] for x in pending)/len(pending) for k in pending[0]}, "lr": optimizer.param_groups[0]["lr"]}
            history.append(entry); pending.clear()
            log(f"step {step}: loss={entry['loss']:.5f} l1={entry['l1']:.5f}")
        do_cl = bool(scenarios) and (step % cfg.closed_loop_every == 0 or step == cfg.steps)
        do_val = val_loader is not None and (step % cfg.val_every == 0 or step == cfg.steps or do_cl)
        if do_val:
            latest.update(validate(model, val_loader, device, cfg.val_batches))
            history.append({"step": step, "val_l1": latest["val_l1"]})
        if do_cl:
            from .policy import ACTPolicy
            from ...actions import ActionSpec
            spec = ActionSpec.from_control(env_cfg.control)
            policy = ACTPolicy(model, pre, spec.low, spec.high, act_cfg.execution, device)
            evaluator = Evaluator(env_cfg)
            try:
                results = evaluator.evaluate(policy, scenarios)
            finally:
                evaluator.close()
            latest.update(cl_success_rate=sum(r.success for r in results)/len(results),
                          cl_collision_rate=sum(r.collision for r in results)/len(results))
            history.append({"step": step, "cl_success_rate": latest["cl_success_rate"], "cl_collision_rate": latest["cl_collision_rate"]})
        if do_cl or (do_val and not scenarios):
            score = (latest["cl_success_rate"], -latest["val_l1"]) if scenarios else (-latest["val_l1"],)
            if best_score is None or score > best_score:
                best_score = score
                save(best, step)
        if step % cfg.checkpoint_every == 0 or step == cfg.steps:
            save(last, step)
        model.train()
        (out_dir / "history.jsonl").write_text("".join(json.dumps(e) + "\n" for e in history), encoding="utf-8")
    if val_loader is None:
        save(best, cfg.steps)
    return TrainResult(best, last, history)

    return TrainResult(best_checkpoint=best_path, last_checkpoint=last_path, history=history)