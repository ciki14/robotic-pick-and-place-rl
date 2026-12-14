# Learning robotic pick and place

**TD3 reached the target in 99 of 100 new scenes at 5 cm tolerance and 42 of 100 at 1 cm.** Both evaluations used the same frozen policy trained with a 5 cm tolerance in Panda Gym and PyBullet. The robot started each episode away from a free cube, chose when to close its gripper and transported the cube to a tabletop or airborne target.

![Two unassisted TD3 rollouts in PyBullet. The robot carries a blue cube to an amber target.](demo/td3.gif)

*First two episodes at 1 cm tolerance, slowed down 5×. The amber outline shows the outer boundary for the entire blue cube. Both finger pads must support it on arrival. The task ends on arrival. It does not test releasing the cube or leaving it stable after release.*

## Try the trained policy

The [small inference model](demo/td3-470k-actor.pt) contains the actor and evaluation settings. No training or GPU is needed to reproduce the demo. From the repository root with Python 3.11, run

```bash
python -m pip install -r requirements.txt
python evaluate.py demo/td3-470k-actor.pt
python evaluate.py demo/td3-470k-actor.pt --goal-tolerance 0.01
python evaluate.py demo/td3-470k-actor.pt --goal-tolerance 0.01 --episodes 2 --gif rollout.gif
```

The 470,000-step TD3 checkpoint achieved **99 grasps in 100 episodes** at every tolerance tested, without demonstrations, forced holds or exploration noise.

| Maximum 3D center error | 5 cm (training) | 3 cm | 2 cm | 1.5 cm | 1 cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Successful placements out of 100 | 99 | 94 | 82 | 70 | 42 |

The evaluator reads the tolerance from the model and assumes 5 cm for older models. Use `--goal-tolerance` to override it in metres. A stricter evaluation keeps the original reset set. Evaluation used consecutive reset seeds 1,000,000 through 1,000,101, skipping the two scenes already solved at reset. Each episode allowed up to 100 control steps. Results describe one trained policy and the project's [custom contact and success rules](panda_gym/PandaPickandPlace/goal_relabel_trial/contact_environment.py). The same evaluation script accepts a DDPG checkpoint.

## What changed when I switched from DDPG to TD3?

Both agents used the original 5 cm tolerance, the same observation and action spaces, rewards, replay settings and training seed (42). The table compares **online training** at a shared budget of 220,000 real environment steps. Counts include only unassisted episodes. Exploration noise was still active.

| Algorithm | Grasps in last 100 | Placements in last 100 | Placements over all unassisted episodes |
| --- | ---: | ---: | ---: |
| TD3 | 84 | 78 | 1,506 / 3,019 |
| DDPG | 2 | 0 | 0 / 1,382 |

![Rolling grasp and placement rates across the two training runs](results/learning-curves.png)

Successful episodes end early, so TD3 completed more episodes within the same step budget. DDPG's critic also showed much larger errors. Between steps 200,000 and 220,000 the median logged critic loss was 9,169 for DDPG and 6.90 for TD3. Each log entry records the most recent update at episode end, including assisted episodes. TD3 averages the two critics' weighted losses. These runs differ in the replay samples collected, and a single seed cannot isolate the effect of any one TD3 change.

Rebuild the figure and the counts with `python results/compare.py`. The two [episode tables](results/) contain the completed episodes through the comparison cutoff. The later 470,000-step evaluation above is a separate measurement.

## How the robot learns

- **Approach and grasp.** The reported 5 cm runs used a scripted open-gripper approach. In new assisted episodes, the script guides XYZ while the policy controls the gripper at a distance. Once the end effector is within 12 cm of the cube center, the script opens the fingers as it approaches. The policy takes over when the fingers are aligned and at least 75 mm apart. A collision or an earlier physical grasp also ends guidance. Set `rlfd_open_radius = 0` for XYZ-only guidance. The chance of assistance starts at 0.5 and falls linearly to zero over 5,000 episodes. After a verified grasp in an assisted episode, a separate 0.5 draw can keep the fingers closed during transport.
- **Learning from demonstrations.** The policy learns from the scripted approach transitions and its own actions through the same reinforcement learning objective. Prioritized replay updates each sampled transition using its TD error.
- **Hindsight experience replay (HER).** A continuous carry can supply a second target from positions the cube physically reached. The relabelled episode ends at the first qualifying hit. The new target must be over 5 cm away from the carry start and outside the placement tolerance. The cube must travel at least 5 cm from the start by its first supported hit. Pick demonstrations and future-goal replay serve different phases.
- **Policy and critics.** The actor combines the robot and object state with relative positions and orientation at its output layer. Softsign maps four outputs into feasible translation and gripper commands. The critic sees the episode clock. TD3 adds a second critic, target policy smoothing and delayed policy updates.
- **Rewards.** A verified bilateral grasp earns 10. Goal arrival earns 20. An active release away from the target costs 15, pre-grasp contact costs 1 per affected step and timeout costs 25. Motion, gripper effort and elapsed time add smaller costs.

## Reproduce training

Training uses CUDA. Install a CUDA-enabled build of PyTorch 2.5.1 for your system, the packages above and Jupyter. The experiments used PyTorch 2.5.1+cu124. Open either notebook and run the settings cell followed by the training cell.

| Experiment | Notebook with experiment settings | Training entry point |
| --- | --- | --- |
| TD3 | [TD3 with optional MC calibration](panda_gym/PandaPickandPlace/ddpg_goal_relabel/TD3%20with%20MC.ipynb) | [train_td3.py](panda_gym/PandaPickandPlace/ddpg_goal_relabel/train_td3.py) |
| DDPG | [DDPG with HER](panda_gym/PandaPickandPlace/ddpg_goal_relabel/DDPG%20with%20HER.ipynb) | [train.py](panda_gym/PandaPickandPlace/ddpg_goal_relabel/train.py) |

New runs start from scratch with `goal_tolerance = 0.01` (1 cm). The earlier results used 5 cm, scripted opening and no output penalty. New DDPG and TD3 runs disable the penalty on raw actor outputs by default (`actor_logit_l2 = 0.0`). Resuming restores the original controller and coefficient. A placement requires a 3D center distance strictly below the tolerance while the robot holds the cube. The rounded outline follows the cube's orientation and spans 6 cm along each local axis for a 4 cm cube at 1 cm tolerance. It has no collision shape.

The notebooks use a planned upper limit of 1,638,400 steps, batch size 512 and a 100,000-transition buffer. Monte Carlo calibration was disabled. Use `render = False` for headless training. To resume, set `resume_dir` to a trusted local run directory containing the full training state. Resuming preserves the original tolerance and replay data. The included inference model has no optimizer or replay state.

Run the simulation and agent tests with

```bash
python -m unittest discover -s panda_gym/PandaPickandPlace/goal_relabel_trial
python -m unittest discover -s panda_gym/PandaPickandPlace/ddpg_goal_relabel
```

## Earlier work and history

[Early practice](early-practice/) collects my earlier implementations for CartPole, MountainCar, LunarLander and PandaReach. The Git history preserves selected changes from the original development branches, including experiments with replay, grasp detection and critic updates. The public history filters out unrelated files, notebook output and local training artifacts. The two experiment branches are combined here for comparison.
