# Discrete LunarLander with PPO

This is the original 2024 [discrete PPO notebook](train.ipynb). The code cells are unchanged. Outputs and machine-specific notebook metadata have been removed. The policy samples from four actions. Use the same [Gymnasium 0.29.1 environment](../ppo-continuous/README.md#run-locally) as the continuous version and launch Jupyter in this folder. The original notebook trains on CPU and opens a simulator window. It will load previous local model files if present and save the final weights in this folder.

## Historical checkpoint evaluation

I re-evaluated the original local actor on 100 LunarLander-v2 episodes with no wind, using reset seeds 1,000,000 to 1,000,099. For stochastic actions, the PyTorch seed matched each reset seed. The archived model weights are excluded from this folder. A new training run will produce different weights.

| Action selection | Mean return | Landings | Score ≥ 200 |
| --- | ---: | ---: | ---: |
| Categorical sample | 159.99 | 68/100 | 65/100 |
| Most likely action | 151.67 | 78/100 | 78/100 |

A landing is the simulator's resting terminal state. The score also includes the approach and fuel costs. These results describe the original discrete policy. The [continuous policy](../ppo-continuous/) was retrained separately with a revised PPO implementation.
