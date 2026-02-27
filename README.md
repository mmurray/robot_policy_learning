# RPL — Robot Policy Learning

Tools and framework for training continuous visiomotor policies for robotic manipulation.

Currently supported models include Diffusion Policy and Gaussian Policy.

Currently supported training algorithms include BC, DSRL, DPPO, RLPD, and I-DQL.

## Installation

Requires Python 3.11+. Uses [uv](https://docs.astral.sh/uv/) for fast, reproducible installs.

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Clone and install

```bash
git clone git@github.com:au-rmr/robot_policy_learning.git
cd robot_policy_learning
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
```

### 3. Configure environment variables

```bash
export RPL_DATA_ROOT=/data/rpl
export RPL_WANDB_ENTITY=your_entity
export RPL_WANDB_PROJECT=your_project
```

## Basic Usage

All experiments have reproducible configurations under `conf/experiment/`.

### Collect data from expert planner

```bash
python -m rpl.scripts.collect_agent_data \
    experiment=point_mass_expert_agent \
    collection.num_episodes=5000 \
    collection.collection_name="point_mass_expert_5000"
```

### Pre-train with collected dataset

```bash
python -m rpl.scripts.train_model \
    experiment=point_mass_diffusion_pretrain \
    train_dataset.file_paths='["/data/rpl/collections/point_mass_expert_5000.hdf5"]' \
    trainer.output_dir="/data/rpl/training_runs/point_mass_iter0_expert5k/"
```

### Evaluate pre-trained model

```bash
python -m rpl.scripts.evaluate_agent \
    experiment=point_mass_diffusion \
    model.network_path="/data/rpl/training_runs/point_mass_iter0_expert5k/final_model.pt" \
    env.render=True
```

### Fine-tune with PPO

```bash
python -m rpl.scripts.train_model \
    experiment=point_mass_diffusion_ppo \
    model.network_path="/data/rpl/training_runs/point_mass_iter0_expert5k/final_model.pt"
```

Entry-point scripts are also available after install:

```bash
rpl-train experiment=point_mass_diffusion_pretrain
rpl-eval experiment=point_mass_diffusion
rpl-collect experiment=point_mass_expert_agent
```
