# Phase 4 v2 training launcher

This is a separate experiment from `phase4_all_training_v1`. It fixes the learning rate at
`2e-5` and uses the precomputed `api_validation_half_v1` overlay only for API internal
Validation. Phase 1--3 data, category Validation, fixed Validation100, and Test236 are not
changed.

## Dry-run

```bash
cd /home/nakagawa/lab-MLMLC
source /home/nakagawa/venvs/swallow-py312/bin/activate
python scripts/hierarchical_api_selection/run_all_training_fast_v2.py --dry-run --device cuda:0
```

## Full run (user starts this explicitly)

```bash
cd /home/nakagawa/lab-MLMLC
source /home/nakagawa/venvs/swallow-py312/bin/activate
python scripts/hierarchical_api_selection/run_all_training_fast_v2.py --run --device cuda:0
```

The default output is `results/hierarchical_api_selection/phase4_all_training_v2/`. Re-run
the identical command to resume. The launcher validates completed artifacts before skipping
them. Do not point this launcher at the v1 output.

For tmux:

```bash
tmux new -s phase4_v2
cd /home/nakagawa/lab-MLMLC
source /home/nakagawa/venvs/swallow-py312/bin/activate
python scripts/hierarchical_api_selection/run_all_training_fast_v2.py --run --device cuda:0
```

If already inside tmux, create a new window instead of nesting sessions:

```bash
tmux new-window -n phase4_v2
```

The full run plans 2,105 fits and an estimated 922,041,577,136 bytes of checkpoints before
the launcher's safety margin. Confirm disk capacity before starting. A GB10/PyTorch compute
capability warning is expected in the current environment; the short GPU smoke tests passed,
but they do not guarantee every full-data fit or recommendation quality.
