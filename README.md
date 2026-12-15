# Learning robotic pick and place

**After 770,000 training steps, my TD3 policy grasped the cube in 98.2% of 2,000 simulated episodes and carried it within 1 cm of the target in 95.5%.** The robot controlled all three translation axes and its gripper. Evaluation used no demonstrations, forced holds or exploration noise.

I started this project at KIT and returned to it two years later. The hardest part was getting useful experience early in training. **How can a robot learn to grasp a cube if it almost never picks it up?**

![Two unassisted PyBullet rollouts of the 770,000-step TD3 policy with a tabletop target followed by an airborne target.](demo/td3.gif)

*The first two episodes of the second evaluation set, shown at one-fifth speed. The amber outline shows the allowable outer envelope of the blue cube. The episode ends when both finger pads support the cube and its center is less than 1 cm from the target in 3D. Release and stability after release are outside this task.*

[Run the policy](#try-the-trained-policy) · [Grasping and hindsight replay](#from-hindsight-replay-to-demonstrations) · [DDPG diagnosis](#why-i-switched-from-ddpg-to-td3) · [Train from scratch](#reproduce-training)

## Results at 1 cm

| Experiment | Task success | Goal tolerance | Training steps |
| --- | ---: | ---: | ---: |
| **This project · TD3 + demonstrations + Future HER** | **95.5%** | **1 cm** | **770,000** |
| Panda Gym baseline · DDPG + HER | ~50% | 5 cm | 1,600,000 |

[Gallouédec et al. (2021), Fig. 3](https://arxiv.org/pdf/2106.13687#page=4) report the median across 21 training seeds for a position-only goal with a 50-step limit. My [evaluation](results/td3-770k-evaluation.csv) allowed 100 steps and required a [verified grip at the target](panda_gym/PandaPickandPlace/goal_relabel_trial/contact_environment.py). For a comparison under the same conditions, see [my DDPG and TD3 runs](#training-at-the-same-step-budget).

<details>
<summary>Breakdown by evaluation set, target height and failure mode</summary>

| Reset seeds | Episodes | Grasps | Successful placements |
| --- | ---: | ---: | ---: |
| 4,300,000 to 4,300,999 | 1,000 | 978 | 956 (95.6%) |
| 5,800,000 to 5,800,999 | 1,000 | 986 | 954 (95.4%) |
| **Combined** | **2,000** | **1,964 (98.2%)** | **1,910 (95.5%)** |

The policy reached 593 of 633 tabletop targets and 1,317 of 1,367 airborne targets. Of the 90 failed episodes, 36 had no verified grasp. The other 54 included a grasp but timed out before reaching the target. The [per-episode results](results/td3-770k-evaluation.csv) include reset seeds, goal heights, grasp and placement events, timeouts and final distances.

Both sets helped select the [770,000-step checkpoint](demo/td3-770k-actor.pt) from one training run (seed 42). They measure variation across scenes. Variation across training seeds remains untested.

</details>

## From hindsight replay to demonstrations

**A missed target can still teach the robot something.** With sparse goal rewards, carrying a cube most of the way earns no placement bonus. Future Hindsight Experience Replay (HER) lets me use a position the cube actually reached as a new goal. If the gripper closes on empty space, however, changing the destination cannot create a grasp.

I tried [moving a virtual cube to where the fingers closed](panda_gym/PandaPickandPlace/goal_relabel_trial/synthetic.py). I checked its orientation, finger spacing and the entire approach for collisions. The geometry looked plausible. **But how would the arm have moved under load?**

The empty-handed trajectory could not tell me how contact forces and the cube’s inertia would have affected the arm. Keeping the original velocities after inventing a grasp risked training the critic on physically inconsistent data.

### Pick · Collect the missing interaction

I used **reinforcement learning from demonstrations (RLfD)** to collect those interactions in PyBullet. On selected training episodes, a [scripted expert](panda_gym/PandaPickandPlace/ddpg_goal_relabel/pick_demo.py) guided the arm from a normal reset to a graspable pose. The policy decided when to close the fingers. The simulator supplied the resulting contacts, motion and rewards.

Demonstrations and autonomous transitions entered the same [prioritized replay buffer](panda_gym/PandaPickandPlace/ddpg_goal_relabel/replay.py). Both contributed to the same reinforcement learning updates, **without a behavior cloning loss**. The probability of guidance fell linearly from 50% to zero over 5,000 episodes.

### Transport · Reuse the interaction

I kept [Future HER](panda_gym/PandaPickandPlace/ddpg_goal_relabel/hindsight.py) for uninterrupted carries. I select a position the cube actually reached while held, then recompute the reward and end the replay at the first instant the held cube enters the new goal region. The motion stays intact.

To exclude trivial successes, the new goal must lie beyond the placement tolerance and more than 5 cm from the carry’s starting point. At first entry, the cube must already be at least 5 cm from that point.

**Stage-based rewards** give feedback on verified grasps (+10), arrival at the goal (+20) and active releases away from it (−15). The policy receives no continuous reward for reducing the distance to the target.

<details>
<summary>Guidance, action bounds and reward settings</summary>

- **Approach.** The 5 cm runs used a scripted open-gripper approach. In the 1 cm run, the script guides XYZ while the policy controls the gripper at a distance. Within 12 cm of the cube center, the script opens the fingers. Control returns to the policy when the fingers are aligned and at least 75 mm apart. A collision or earlier grasp also ends guidance. Set `rlfd_open_radius = 0` for XYZ-only guidance.
- **Grip assistance.** After a verified grasp in an assisted episode, a separate 50% draw can keep the fingers closed during transport. This is disabled during evaluation.
- **Actor and critic.** The [actor](panda_gym/PandaPickandPlace/ddpg_goal_relabel/agent.py) combines the robot and object state with relative positions and orientation at its output layer. Softsign outputs are mapped to [feasible translation and gripper commands](panda_gym/PandaPickandPlace/goal_relabel_trial/action_bounds.py). Only the critics see the episode clock.
- **Costs.** [Pre-grasp contact](panda_gym/PandaPickandPlace/goal_relabel_trial/reward_rules.py) costs 1 per affected step and timeout costs 25. Motion, gripper effort and elapsed time add smaller costs.

</details>

## Why I switched from DDPG to TD3

The arm repeatedly stretched toward its workspace boundary. I initially suspected the actor’s activation function. To check the signal driving the actor, I froze the **300,000-step DDPG checkpoint** from the earlier 5 cm run and compared the online critic’s prediction for the first action with the discounted rewards that followed.

| Diagnostic across 20 unassisted episodes | Observed value |
| --- | ---: |
| Median initial Q estimate | **+15,379.10** |
| Median discounted return from the same starts (γ = 0.99) | **−12.65** |
| Steps with absolute gripper Softsign output above 0.95 | **1,736 / 2,000 (86.8%)** |
| Episodes with a verified grasp | **0 / 20** |

**Every initial Q estimate exceeded +10,000. Every realized return was negative.** The gripper output was also near saturation, where Softsign passes very little gradient. I measured it **before** the controller applied state-dependent action limits. The [step trace](results/ddpg-300k-diagnostics.csv) includes both the signal and the actual gripper command.

My working hypothesis was a feedback loop. DDPG trains its critic using a reward plus a discounted estimate of future value. Through this bootstrapping step, an inflated estimate can propagate into later targets. The actor can then learn to favor actions that exploit the error. The rollouts show overestimation and saturation together, but cannot establish causality.

[TD3](https://proceedings.mlr.press/v80/fujimoto18a.html) still bootstraps. My [implementation](panda_gym/PandaPickandPlace/ddpg_goal_relabel/td3_agent.py) takes the lower of two target critic estimates, smooths target actions and updates the actor less often. These changes help limit the influence of overly optimistic estimates.

<details>
<summary>Recompute the DDPG diagnostics or test a local checkpoint</summary>

Run the [analysis script](results/diagnose_ddpg.py) with the Python standard library to recompute the table from the saved trace.

```bash
python results/diagnose_ddpg.py
```

The trace starts at candidate reset seed 4,300,000. The simulator skips initially solved scenes, including seed 4,300,013. Each rollout used the frozen actor without exploration noise or assistance. The script compares the online critic at step zero with the discounted sum of that episode’s recorded rewards, starting with the first reward undiscounted.

To collect new rollouts, install the simulator dependencies below and supply a local DDPG checkpoint with a Softsign actor and its critic. I published the recorded trace for this run and left the old DDPG training checkpoint out of the repository.

```bash
python results/diagnose_ddpg.py --checkpoint path/to/checkpoint.pt --output my-rollouts.csv
```

</details>

### Training at the same step budget

At **220,000 environment steps**, TD3 placed the cube in **78 of its last 100 unassisted training episodes**. DDPG placed it in **zero**. Both used the earlier 5 cm tolerance, the same observation and action spaces, rewards, replay settings and training seed (42). Exploration noise was still active.

| Algorithm | Grasps in last 100 | Placements in last 100 | Placements over all unassisted episodes |
| --- | ---: | ---: | ---: |
| TD3 | 84 | 78 | 1,506 / 3,019 |
| DDPG | 2 | 0 | 0 / 1,382 |

![Rolling grasp and placement rates across the two training runs](results/learning-curves.png)

Successful episodes end early, so TD3 completed more episodes within the same budget. From steps 200,000 to 220,000, median logged critic loss was **9,169 for DDPG** and **6.90 for TD3**. Each episode logs its latest update, including assisted episodes. TD3 reports the mean of both critics’ weighted losses. This single-seed comparison cannot isolate the effect of each TD3 change.

Rebuild the figure and counts with `python results/compare.py`. The [DDPG](results/ddpg.csv) and [TD3](results/td3.csv) logs cover completed episodes through step 220,000. The diagnostic above uses a later checkpoint from the same DDPG run.

## Why I retrained at 1 cm

The [earlier TD3 policy](demo/td3-470k-actor.pt) trained for 470,000 steps with a 5 cm tolerance. Tightening the evaluation threshold exposed a precision problem. It reached 99 of 100 targets at 5 cm and only 42 at 1 cm on the same scenes. I then trained a new policy with the tighter threshold from the start. The earlier evaluation used a different reset set from the 2,000 episodes above.

| Maximum 3D center error | 5 cm | 3 cm | 2 cm | 1.5 cm | 1 cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Successful placements out of 100 | 99 | 94 | 82 | 70 | 42 |

```bash
python evaluate.py demo/td3-470k-actor.pt
python evaluate.py demo/td3-470k-actor.pt --goal-tolerance 0.01
```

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
