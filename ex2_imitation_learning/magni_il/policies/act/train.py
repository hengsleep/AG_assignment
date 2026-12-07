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
    # filter by recording split
    sidecar_list = read_sidecar(root)
    by_idx = {
        int(rec.get("episode_index", i)): rec
        for i, rec in enumerate(sidecar_list)
    }
    allowed = set(episode_splits)
    selected = {
        part: [
            int(idx) for idx in splits.get(part, ())
            if int(idx) in by_idx and by_idx[int(idx)].get("split") in allowed
        ]
        for part in ("train", "val")
    }
    if not selected["train"]:
        raise ValueError("no training episodes left after filtering by episode_splits")
    return selected

def build_model(cfg: ACTModelConfig, preprocessor: Preprocessor, env_cfg: EnvConfig, chunk_size: int) -> ACTModel:
    """An :class:`ACTModel` for the data the preprocessor produces.

    ``image_size`` = the preprocessor's image ``(height, width)``;
    ``lidar_beams`` = ``preprocessor.lidar.num_outputs``; ``lidar_circular`` =
    ``env_cfg.lidar.fov_deg >= 360``.
    """
    # derive the input sizes
    return ACTModel(
        cfg,
        chunk_size=chunk_size,
        image_size=(preprocessor.image.height, preprocessor.image.width),
        lidar_beams=preprocessor.lidar.num_outputs,
        lidar_circular=env_cfg.lidar.fov_deg >= 360,
    )

def make_optimizer(model: ACTModel, cfg: ACTTrainConfig) -> torch.optim.AdamW:
    """``AdamW`` with two parameter groups, in this order:

    1. every trainable parameter **outside** ``model.image_encoder.backbone``, learning rate ``cfg.lr``;
    2. the trainable parameters of ``model.image_encoder.backbone``, learning rate ``cfg.lr_backbone``.

    Both use ``weight_decay=cfg.weight_decay``.  Parameters with
    ``requires_grad=False`` are left out.
    """
    # two parameter groups
    backbone_ids = {id(p) for p in model.image_encoder.backbone.parameters()}
    rest_params = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    backbone_params = [p for p in model.image_encoder.backbone.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        [
            {"params": rest_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
            {"params": backbone_params, "lr": cfg.lr_backbone, "weight_decay": cfg.weight_decay},
        ]
    )

def lr_factor(step: int, cfg: ACTTrainConfig) -> float:
    """Learning-rate multiplier for optimiser step ``step`` (0-based): a linear warm-up
    ``min(1, (step + 1) / cfg.warmup_steps)``, then ``1``; always ``1`` if
    ``cfg.warmup_steps == 0``.  (Use it with ``torch.optim.lr_scheduler.LambdaLR``.)"""
    # linear warm-up
    if cfg.warmup_steps == 0:
        return 1.0
    return float(min(1.0, (step + 1) / cfg.warmup_steps))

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
    # forward, loss, backward, clip, step
    model.train()
    image = batch["image"].to(device)
    lidar = batch["lidar"].to(device)
    state = batch["state"].to(device)
    actions = batch["actions"].to(device)
    action_is_pad = batch["action_is_pad"].to(device)

    out = model(image, lidar, state, actions=actions, action_is_pad=action_is_pad)
    losses = act_loss(out, actions, action_is_pad, cfg.kl_weight)

    optimizer.zero_grad()
    losses["loss"].backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
    optimizer.step()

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
    # weighted mean over valid positions
    model.eval()
    total_abs_err = 0.0
    total_elements = 0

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
    #  the training loop
    from ...actions import ActionSpec
    from ...eval import validation_scenarios
    from ...eval.runner import Evaluator
    from .policy import ACTPolicy

    root = Path(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tcfg = act_cfg.train
    set_seed(tcfg.seed)
    torch_device = resolve_device(device or tcfg.device)
    env_cfg = env_cfg or env_config_for_dataset(root)
    raw_splits = splits if splits is not None else load_splits(root / "splits.json")
    selected = select_episodes(root, raw_splits, tcfg.episode_splits)

    train_loader, val_loader, pre = make_dataloaders(
        root, ds_cfg, selected, fmt="act", env_cfg=env_cfg, seed=tcfg.seed, repo_id=repo_id
    )
    model = build_model(act_cfg.model, pre, env_cfg, ds_cfg.chunk_size).to(torch_device)
    optimizer = make_optimizer(model, tcfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda s: lr_factor(s, tcfg))

    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    history: list[dict[str, Any]] = []
    latest_val: dict[str, float] = {}
    best_score: tuple[float, ...] | None = None

    spec = ActionSpec.from_control(env_cfg.control)
    cl_scenarios = None
    if val_loader is not None and selected["val"] and tcfg.closed_loop_every > 0:
        all_val_scenarios = validation_scenarios(
            root, selected["val"], splits=tcfg.episode_splits, env_cfg=env_cfg
        )
        cl_scenarios = all_val_scenarios[: tcfg.closed_loop_episodes]

    def _meta(step: int) -> dict[str, Any]:
        return {
            "step": step,
            **latest_val,
            "root": str(root),
            "train_episodes": list(selected["train"]),
            "val_episodes": list(selected["val"]),
            "act_config": act_cfg.to_dict(),
            "dataset_config": ds_cfg.to_dict(),
        }

    train_iter = iter(train_loader)
    acc = {"loss": 0.0, "l1": 0.0, "kl": 0.0, "grad_norm": 0.0}
    acc_steps = 0

    for step in range(1, tcfg.steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        metrics = train_step(model, batch, optimizer, tcfg, torch_device)
        scheduler.step()

        for k in acc:
            acc[k] += metrics[k]
        acc_steps += 1

        if step % tcfg.log_every == 0:
            entry = {
                "step": step,
                **{k: v / acc_steps for k, v in acc.items()},
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(entry)
            log(
                f"step {step:6d}/{tcfg.steps} | loss {entry['loss']:.4f} "
                f"(l1 {entry['l1']:.4f}, kl {entry['kl']:.4f}) | lr {entry['lr']:.2e}"
            )
            acc = {"loss": 0.0, "l1": 0.0, "kl": 0.0, "grad_norm": 0.0}
            acc_steps = 0

        if val_loader is not None and selected["val"]:
            run_val = (step % tcfg.val_every == 0) or (step == tcfg.steps)
            run_cl = (tcfg.closed_loop_every > 0) and (
                    (step % tcfg.closed_loop_every == 0) or (step == tcfg.steps)
            )
            if run_val or run_cl:
                val_metrics = validate(model, val_loader, torch_device, max_batches=tcfg.val_batches)
                latest_val.update(val_metrics)
                history.append({"step": step, **val_metrics})
                log(f"step {step:6d}/{tcfg.steps} | val_l1 {val_metrics['val_l1']:.4f}")

                if run_cl and cl_scenarios:
                    policy = ACTPolicy(
                        model, pre, spec.low, spec.high, execution=act_cfg.execution, device=torch_device
                    )
                    cl_res = Evaluator(env_cfg).evaluate(policy, cl_scenarios)
                    n_cl = max(1, len(cl_res))
                    cl_metrics = {
                        "cl_success_rate": float(sum(r.success for r in cl_res) / n_cl),
                        "cl_collision_rate": float(sum(r.collision for r in cl_res) / n_cl),
                    }
                    latest_val.update(cl_metrics)
                    history.append({"step": step, **cl_metrics})
                    log(
                        f"step {step:6d}/{tcfg.steps} | cl_success {cl_metrics['cl_success_rate']:.2%} "
                        f"| cl_collision {cl_metrics['cl_collision_rate']:.2%}"
                    )
                    score = (cl_metrics["cl_success_rate"], -val_metrics["val_l1"])
                    if best_score is None or score > best_score:
                        best_score = score
                        save_act_checkpoint(
                            best_path, model, preprocessor=pre, execution=act_cfg.execution,
                            env_cfg=env_cfg, metadata=_meta(step)
                        )
                elif tcfg.closed_loop_every == 0 or not cl_scenarios:
                    score = (-val_metrics["val_l1"],)
                    if best_score is None or score > best_score:
                        best_score = score
                        save_act_checkpoint(
                            best_path, model, preprocessor=pre, execution=act_cfg.execution,
                            env_cfg=env_cfg, metadata=_meta(step)
                        )
                model.train()

        if step % tcfg.checkpoint_every == 0 or step == tcfg.steps:
            save_act_checkpoint(
                last_path, model, preprocessor=pre, execution=act_cfg.execution,
                env_cfg=env_cfg, metadata=_meta(step)
            )

    if not best_path.exists():
        save_act_checkpoint(
            best_path, model, preprocessor=pre, execution=act_cfg.execution,
            env_cfg=env_cfg, metadata=_meta(tcfg.steps)
        )

    history_path = out_dir / "history.jsonl"
    history_path.write_text("\n".join(json.dumps(item) for item in history) + ("\n" if history else ""),
                            encoding="utf-8")

    return TrainResult(best_checkpoint=best_path, last_checkpoint=last_path, history=history)