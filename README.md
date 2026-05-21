# Mini Pupper Grid-Action RL

This repository contains an Isaac Lab reinforcement-learning project for training
Mini Pupper locomotion with a discrete grid-action foothold policy. The policy
chooses from a finite set of candidate foot landing locations during swing, then
the environment turns the selected foothold into a Bezier swing trajectory,
analytical IK targets, and low-level PD joint commands.

The current setup targets flat-ground standing and basic walking.

## Project Structure

```text
.
├── task/
│   ├── grid_action_env.py       # Isaac Lab DirectRLEnv implementation
│   ├── grid_action_env_cfg.py   # Mini Pupper robot, sim, gait, reward config
│   └── __init__.py              # Gym task registration
├── ppo/
│   ├── actor_critic_discrete.py # Discrete actor-critic network
│   ├── ppo_discrete.py          # PPO update logic
│   └── runner_discrete.py       # On-policy rollout/training runner
├── usd/                         # Mini Pupper USD robot assets
├── train_grid_action.py         # Train PPO policies
├── play_grid_action.py          # Run a trained checkpoint
├── eval_grid_action.py          # Short evaluation helper
├── validate_grid_action.py      # Episode-level validation metrics
└── export_reward_every_100.py   # Reward-history export utility
```

## Registered Tasks

- `Isaac-Minipupper-GridAction-Direct-v0`: walking task.
- `Isaac-Minipupper-GridAction-Stand-v0`: standing/pretraining task.

Importing `task` registers both environments with Gymnasium.

## Requirements

This project is intended to run inside an Isaac Lab / Isaac Sim Python
environment with GPU support.

Main Python dependencies used by the project:

- Isaac Lab and Isaac Sim
- PyTorch
- Gymnasium
- NumPy

Activate your Isaac Lab environment before running the scripts.

## Training

Train the walking task:

```bash
python train_grid_action.py \
  --task Isaac-Minipupper-GridAction-Direct-v0 \
  --num_envs 64 \
  --max_iterations 1500
```

Train the standing task:

```bash
python train_grid_action.py \
  --task Isaac-Minipupper-GridAction-Stand-v0 \
  --num_envs 32 \
  --max_iterations 1000
```

Resume from a checkpoint:

```bash
python train_grid_action.py \
  --task Isaac-Minipupper-GridAction-Direct-v0 \
  --num_envs 32 \
  --max_iterations 1500 \
  --resume \
  --checkpoint logs/ppo/grid_action_stand/<run>/model_900.pt
```

Training outputs are written under `logs/ppo/`.

## Playing a Checkpoint

```bash
python play_grid_action.py \
  --task Isaac-Minipupper-GridAction-Direct-v0 \
  --checkpoint logs/ppo/grid_action_walk/<run>/model_1400.pt
```

Optional video recording:

```bash
python play_grid_action.py \
  --task Isaac-Minipupper-GridAction-Direct-v0 \
  --checkpoint logs/ppo/grid_action_walk/<run>/model_1400.pt \
  --video
```

## Evaluation and Validation

Run a short evaluation:

```bash
python eval_grid_action.py \
  --checkpoint logs/ppo/grid_action_walk/<run>/model_1400.pt \
  --output results/eval_summary.txt \
  --steps 200
```

Run validation metrics over several episodes:

```bash
python validate_grid_action.py \
  --checkpoint logs/ppo/grid_action_walk/<run>/model_1400.pt \
  --output results/validate \
  --num_episodes 5
```

Validation writes:

- `results/validate_steps.csv`
- `results/validate_summary.csv`

## Notes

- The action space is discrete: each policy action selects one of `K` foothold
  candidates.
- Candidate masking encourages stable support polygons, but it is not a formal
  dynamic-stability guarantee.
- Actor observations are latched at swing start; critic observations are live.
- The USD robot assets are included in `usd/`.

## Generated Files

Generated logs, checkpoints, videos, validation outputs, and Python caches are
ignored by Git. Keep large experiment artifacts out of the repository and store
them separately when needed.
