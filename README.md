# Learning robotic pick and place

**A single TD3 policy grasped the cube in 98.2% of 2,000 simulated episodes and carried it within 1 cm of the target in 95.5%.** At each reset the cube started on the table with the gripper away from it. The robot controlled all three translation axes and its gripper. Evaluation used no demonstrations, forced holds or exploration noise.

![Two unassisted PyBullet rollouts of the 770,000-step TD3 policy with a tabletop target followed by an airborne target.](demo/td3.gif)

*The first two episodes of the second evaluation set, shown at one-fifth speed. The amber outline shows the allowable outer envelope of the blue cube. The episode ends when both finger pads support the cube and its center is less than 1 cm from the target in 3D. Release and stability after release are outside this task.*

## Results at 1 cm

I selected the [770,000-step checkpoint](demo/td3-770k-actor.pt) from a TD3 run trained in Panda Gym and PyBullet with a 1 cm tolerance. Each evaluation allowed 100 control steps. The table counts episodes with at least one verified grasp and episodes that met the [placement condition](panda_gym/PandaPickandPlace/goal_relabel_trial/contact_environment.py).

| Reset seeds | Episodes | Grasps | Successful placements |
| --- | ---: | ---: | ---: |
| 4,300,000 to 4,300,999 | 1,000 | 978 | 956 (95.6%) |
| 5,800,000 to 5,800,999 | 1,000 | 986 | 954 (95.4%) |
| **Combined** | **2,000** | **1,964 (98.2%)** | **1,910 (95.5%)** |

The policy reached 593 of 633 tabletop targets and 1,317 of 1,367 airborne targets. Of the 90 failed episodes, 36 had no verified grasp. The other 54 included a grasp but timed out before reaching the target. The [per-episode results](results/td3-770k-evaluation.csv) include reset seeds, goal heights, grasp and placement events, timeouts and final distances.

These are two fixed evaluation sets used to compare checkpoints from one training run (seed 42). They measure performance across scenes. Variation across training seeds remains untested.

## Try the trained policy

Use Python 3.11 from the repository root. The [inference checkpoint](demo/td3-770k-actor.pt) contains the online actor and evaluation settings. The default evaluator runs on CPU.

```bash
python -m pip install -r requirements.txt
python evaluate.py demo/td3-770k-actor.pt --episodes 100
python evaluate.py demo/td3-770k-actor.pt --seed 5800000 --episodes 2 --gif rollout.gif
```

To repeat the two reported evaluations, use a CUDA-enabled PyTorch build. The recorded results used an RTX 4080 and PyTorch 2.5.1+cu124. Small numerical differences across devices can change individual rollouts.

```bash
python evaluate.py demo/td3-770k-actor.pt --seed 4300000 --episodes 1000 --device cuda:0
python evaluate.py demo/td3-770k-actor.pt --seed 5800000 --episodes 1000 --device cuda:0
```

The evaluator reads the tolerance from the model. Use `--goal-tolerance` to override it in metres. The same script accepts DDPG checkpoints.

## Earlier experiments at 5 cm

The [earlier TD3 policy](demo/td3-470k-actor.pt) trained for 470,000 steps with a 5 cm tolerance. Tightening the evaluation threshold exposed a precision problem. It reached 99 of 100 targets at 5 cm and only 42 at 1 cm on the same scenes. This motivated training directly at 1 cm. The earlier evaluation used a different reset set from the 2,000 episodes above.

| Maximum 3D center error | 5 cm | 3 cm | 2 cm | 1.5 cm | 1 cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Successful placements out of 100 | 99 | 94 | 82 | 70 | 42 |

```bash
python evaluate.py demo/td3-470k-actor.pt
python evaluate.py demo/td3-470k-actor.pt --goal-tolerance 0.01
```

### What changed when I switched from DDPG to TD3?

Both agents used the original 5 cm tolerance, the same observation and action spaces, rewards, replay settings and training seed (42). The table compares **online training** at a shared budget of 220,000 real environment steps. Counts include only unassisted episodes. Exploration noise was still active.

| Algorithm | Grasps in last 100 | Placements in last 100 | Placements over all unassisted episodes |
| --- | ---: | ---: | ---: |
| TD3 | 84 | 78 | 1,506 / 3,019 |
| DDPG | 2 | 0 | 0 / 1,382 |

![Rolling grasp and placement rates across the two training runs](results/learning-curves.png)

DDPG uses one critic to guide the actor. If the critic overvalues an action, the actor can learn to favor it. TD3 uses the smaller estimate from two target critics, smooths target actions and updates the policy less often. These changes can reduce the influence of optimistic estimates.

Successful episodes end early, so TD3 completed more episodes within the same step budget. DDPG's critic also showed much larger errors. Between steps 200,000 and 220,000 the median logged critic loss was 9,169 for DDPG and 6.90 for TD3. Each log entry records the most recent update at episode end, including assisted episodes. TD3 averages the two critics' weighted losses. These runs differ in the replay samples collected, and a single seed cannot isolate the effect of any one TD3 change.

Rebuild the figure and the counts with `python results/compare.py`. The [DDPG](results/ddpg.csv) and [TD3](results/td3.csv) training logs cover completed episodes through the comparison cutoff. The frozen policy evaluations above are separate measurements.

## How the robot learns

- **Approach and grasp.** The reported 5 cm runs used a scripted open-gripper approach. In the 1 cm run, the script guides XYZ in assisted episodes while the policy controls the gripper at a distance. Once the end effector is within 12 cm of the cube center, the script opens the fingers as it approaches. The policy takes over when the fingers are aligned and at least 75 mm apart. A collision or an earlier physical grasp also ends guidance. Set `rlfd_open_radius = 0` for XYZ-only guidance. The chance of assistance starts at 0.5 and falls linearly to zero over 5,000 episodes. After a verified grasp in an assisted episode, a separate 0.5 draw can keep the fingers closed during transport.
- **Reinforcement learning from demonstrations (RLfD).** The policy learns from the scripted approach transitions and its own actions through the same reinforcement learning objective. Prioritized replay updates each sampled transition using its TD error.
- **Hindsight experience replay (HER).** A continuous carry can supply a second target from positions the cube physically reached. The relabelled episode ends at the first qualifying hit. The new target must be over 5 cm away from the carry start and outside the placement tolerance. The cube must travel at least 5 cm from the start by its first supported hit. Pick demonstrations and future-goal replay serve different phases.
- **Policy and critics.** The actor combines the robot and object state with relative positions and orientation at its output layer. Softsign maps four outputs into feasible translation and gripper commands. The critic sees the episode clock. TD3 adds a second critic, target policy smoothing and delayed policy updates.
- **Rewards.** A verified bilateral grasp earns 10. Goal arrival earns 20. An active release away from the target costs 15, pre-grasp contact costs 1 per affected step and timeout costs 25. Motion, gripper effort and elapsed time add smaller costs.

## Reproduce training

Training uses CUDA. Install a CUDA-enabled build of PyTorch 2.5.1 for your system, the packages above and Jupyter. The experiments used PyTorch 2.5.1+cu124. Open either notebook and run the settings cell followed by the training cell.

| Experiment | Notebook with experiment settings | Training entry point |
| --- | --- | --- |
| TD3 | [TD3 with optional MC calibration](panda_gym/PandaPickandPlace/ddpg_goal_relabel/TD3%20with%20MC.ipynb) | [train_td3.py](panda_gym/PandaPickandPlace/ddpg_goal_relabel/train_td3.py) |
| DDPG | [DDPG with HER](panda_gym/PandaPickandPlace/ddpg_goal_relabel/DDPG%20with%20HER.ipynb) | [train.py](panda_gym/PandaPickandPlace/ddpg_goal_relabel/train.py) |

The notebooks default to a 1 cm tolerance, a 1,638,400-step budget, batches of 512 and a replay capacity of 100,000 transitions. The reported model is the **770,000-step snapshot** of a TD3 run with training seed 42. The exploration noise scale decayed from 0.20 to 0.03 over 600,000 steps. Monte Carlo calibration and the actor output penalty were disabled.

To stop a new run at the published checkpoint budget while keeping the same exploration schedule, run these overrides **after the TD3 settings cell and before the training cell**. Setting the budget alone would shorten the notebook's automatic noise schedule.

```python
max_steps = 770_000
settings["noise_anneal_steps"] = 600_000
```

Set `render = False` for headless training. To resume your own run, set `resume_dir` to a trusted local run directory containing the complete training state and logs. The public actor files omit optimizer and replay state.

For a 4 cm cube and a 1 cm tolerance, the rounded target outline spans 6 cm along each local axis and follows the cube's orientation. It has no collision shape. The simulator checks 3D center distance and bilateral support.

Run the simulation and agent tests with

```bash
python -m unittest discover -s panda_gym/PandaPickandPlace/goal_relabel_trial
python -m unittest discover -s panda_gym/PandaPickandPlace/ddpg_goal_relabel
```

## Earlier work and history

[Early practice](early-practice/) collects my earlier implementations for CartPole, MountainCar, LunarLander and PandaReach. The Git history preserves selected changes from the original development branches, including experiments with replay, grasp detection and critic updates. The public history filters out unrelated files, notebook output and local training artifacts.
