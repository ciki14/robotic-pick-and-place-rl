# Early reinforcement learning practice

These small projects cover discrete control, continuous actions and goal-conditioned replay. Each folder is self-contained. Start a fresh kernel in the notebook's own directory so that its helper modules and local model files stay separate. Install the root requirements, Jupyter and `pygame==2.5.2` for the Gymnasium render windows.

| Environment | Notebooks | Recorded results |
| --- | --- | --- |
| CartPole-v1 | [Actor-Critic](cartpole/actor-critic/train.ipynb) · [PPO](cartpole/ppo/train.ipynb) | Mean returns of 493.83 and 500.00 over 100 evaluation episodes |
| MountainCarContinuous-v0 | [DDPG](mountain-car/ddpg/train.ipynb) · [DDPG with HER](mountain-car/ddpg-her/train.ipynb) | Mean returns of 93.99 and 93.43 over 100 evaluation episodes |
| PandaReach-v3 | [DDPG with HER](panda-reach/ddpg-her/train.ipynb) · [DDPG with prioritized HER](panda-reach/ddpg-pher/train.ipynb) · [PPO with HER](panda-reach/ppo-her/train.ipynb) | 100, 100 and 97 successes respectively in the final 100 logged training episodes |

The classic control scores come from deterministic evaluation of the original saved policies on seeds 1,000,000 through 1,000,099. PandaReach counts come from historical training logs, including a resumed PPO run. These notebooks retain the training implementations. Old weights, caches and notebook outputs are excluded. Results may differ on a fresh run.
