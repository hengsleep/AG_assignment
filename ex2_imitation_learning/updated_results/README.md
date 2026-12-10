# Task 3 ACT results

The final K=20 model is the color-conditioned team checkpoint in
`run/color_team_k20/best.pt`. Fine-tuning selected epoch 2 by validation L1.
The original K=1 weights and report are in `run/k1_full_20000/`.
Each run directory holds its evaluation reports, checkpoint and training records.
The K=20 training figure and JSONL contain the three validation L1 values
recorded in the fine-tuning history. Earlier diagnostic runs and the goal-switch
experiment are in `support/`.

## Reproduce the K=20 evaluations

Use the repository's Exercise 2 environment. The `ex2_imitation_learning/`
subdirectory of this archive mirrors paths in the exercise and includes the
color-policy implementation and the three scenario metadata files used by
the checkpoint. For a fresh checkout, overlay those files on the exercise
before running. The working directory matters for the relative dataset paths
in the checkpoint. Closed-loop scoring regenerates the simulation from the
scenario metadata.

From the repository root in a fresh checkout:

```bash
cd ex2_imitation_learning
cp -R updated_results/ex2_imitation_learning/. .
run=updated_results/run/color_team_k20
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python scripts/eval_policy.py --checkpoint "$run/best.pt" --device cpu --extra-variants 2 --execution open_loop --out "$run/eval_val_ACT_K20_open_loop.json"
python scripts/eval_policy.py --checkpoint "$run/best.pt" --device cpu --extra-variants 2 --execution receding:10 --out "$run/eval_val_ACT_K20_receding10.json"
python scripts/eval_policy.py --checkpoint "$run/best.pt" --device cpu --extra-variants 2 --execution temporal_ensemble:0.01 --out "$run/eval_val_ACT_K20_ensemble.json"
```

The exercise export script accepts the color K=20 run first and the K=1
baseline second. It packages the checkpoint and reports alongside the required
implementation, configs and dataset. Its fixed file list predates the color
extension. Keep the updated source files and validation metadata in the
submitted repository so the instructor can load the model and repeat the runs.
