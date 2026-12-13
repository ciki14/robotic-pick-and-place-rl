# Early reinforcement learning practice

These small projects cover discrete control, continuous actions and goal-conditioned replay. Each folder is self-contained. Start a fresh kernel in the notebook's own directory so that its helper modules and local model files stay separate. Install the root requirements, Jupyter and `pygame==2.5.2` for the Gymnasium render windows.

| Environment | Implementation | Recorded results |
| --- | --- | --- |
| CartPole-v1 | [Actor-Critic](cartpole/actor-critic/train.ipynb) · [PPO](cartpole/ppo/train.ipynb) | Mean returns of 493.83 and 500.00 over 100 evaluation episodes |
| MountainCarContinuous-v0 | [DDPG](mountain-car/ddpg/train.ipynb) · [DDPG with HER](mountain-car/ddpg-her/train.ipynb) | Mean returns of 93.99 and 93.43 over 100 evaluation episodes |
| LunarLander-v2 | [Discrete PPO](lunar-lander/ppo-discrete/) | Original policy, mean return 159.99 with categorical sampling over 100 tests |
| LunarLander-v2 (continuous) | [Continuous PPO](lunar-lander/ppo-continuous/) | Retrained policy, mean return 264.17 with Gaussian sampling and 266.31 using the policy mean over 100 tests each |
| PandaReach-v3 | [DDPG with HER](panda-reach/ddpg-her/train.ipynb) · [DDPG with prioritized HER](panda-reach/ddpg-pher/train.ipynb) · [PPO with HER](panda-reach/ppo-her/train.ipynb) | 100, 100 and 97 successes respectively in the final 100 logged training episodes |

LunarLander-v2 requires a separate Gymnasium 0.29.1 environment with Box2D. See the [setup instructions](lunar-lander/ppo-continuous/README.md#run-locally). The continuous PPO example includes its new actor and critic weights.

The CartPole and MountainCar scores come from deterministic evaluation of the original saved policies on seeds 1,000,000 through 1,000,099. PandaReach counts come from historical training logs, including a resumed PPO run. Historical weights, caches and notebook outputs are excluded. Results may differ on a fresh run.
