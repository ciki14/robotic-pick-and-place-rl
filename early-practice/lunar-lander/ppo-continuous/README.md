# Continuous LunarLander with PPO

The agent controls the main and side engines with a two-dimensional Gaussian policy. It learns from Gymnasium's rewards without demonstrations. Training ran on CUDA with 16 Box2D environments and 256 actions per environment per rollout.

## Results

The selected policy trained for **204,800 environment steps** on LunarLander-v2. Each evaluation used 100 resets with seeds 1,000,000 through 1,000,099. Scores reflect complete episodes. A landing means the simulator reported the resting state that earns its terminal landing bonus. The 200-point column also accounts for the cost of the trajectory.

| Environment | Action selection | Mean return | Landings | Score ≥ 200 |
| --- | --- | ---: | ---: | ---: |
| v2 | Gaussian sample | 264.17 | 96/100 | 94/100 |
| v2 | Policy mean | 266.31 | 100/100 | 97/100 |
| v3 | Gaussian sample | 264.23 | 96/100 | 94/100 |
| v3 | Policy mean | 266.42 | 100/100 | 97/100 |

Both versions used the same saved weights. Evaluation ran on CPU with PyTorch 2.5.1. Sampling resets the PyTorch seed at the start of each episode. Other devices can produce different samples. The previous continuous policy averaged −81.05 in the v2 sampled evaluation with no landings.

## Run locally

Use Python 3.11 in a separate environment for v2. These versions match the original simulator. Install a CUDA build of PyTorch 2.5.1 if training. The Box2D package may need a C++ compiler and SWIG if a wheel is unavailable.

```bash
python -m pip install numpy==1.26.4 gymnasium==0.29.1 box2d-py==2.3.5 pygame==2.5.2 torch==2.5.1
python evaluate.py --sample
python evaluate.py
python evaluate.py --episodes 3 --render
python train.py --out runs/first
python evaluate.py --model runs/first/policy_model.pth --sample
```

With Gymnasium 1.0.0, these scripts select LunarLander-v3 automatically. Use `--env-id LunarLander-v2` to require the original environment. The included [notebook](PPO.ipynb) offers the same workflow.

## What changed in training

- The buffer retains the original Gaussian action for the likelihood ratio. Only the simulator command is clipped.
- Returns and generalized advantages are computed once per rollout. A time limit bootstraps the final observation without leaking into the next reset.
- The optimizer reuses shuffled minibatches for up to eight epochs with an approximate KL stopping rule. The discount factor is 0.995.
- Every ten rollouts, the policy is checked on 12 fixed validation resets starting at seed 500,000. The best validation mean determines the exported actor and critic. Training stops early when that mean reaches 250 and the last 100 training episodes average at least 200.
- Input scaling, the centered hidden sigmoid and the value scale are folded into the exported weights. The two state dictionaries keep the original network shapes and can be loaded by the earlier notebook.
