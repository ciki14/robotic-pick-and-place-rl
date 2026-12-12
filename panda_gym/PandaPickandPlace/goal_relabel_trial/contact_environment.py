"""Track physical contacts and reward verified grasps and placements."""

import gymnasium as gym
import numpy as np
from numbers import Integral

if __package__:
    from .episode_clock import EpisodeProgressObservation, episode_progress
    from .reward_rules import (DEFAULT_RELEASE_PENALTY_MODE, DEFAULT_WEIGHTS, FINGERS, GRIPPER_ACTIONS,
                               LEGACY_RELEASE_PENALTY_MODE, OFF_TARGET_RELEASE,
                               classify_contact, grasp_alignment, inner_pad_links, reward_costs, reward_for_step)
else:
    from episode_clock import EpisodeProgressObservation, episode_progress
    from reward_rules import (DEFAULT_RELEASE_PENALTY_MODE, DEFAULT_WEIGHTS, FINGERS, GRIPPER_ACTIONS,
                              LEGACY_RELEASE_PENALTY_MODE, OFF_TARGET_RELEASE,
                              classify_contact, grasp_alignment, inner_pad_links, reward_costs, reward_for_step)


DROP_DISTANCE = 0.005  # Unsupported descent threshold in older training runs, in metres.


class ContactTask(gym.Wrapper):
    """Track physical grasp state and rewards at each Panda simulation substep."""

    def __init__(self, env, *, weights=DEFAULT_WEIGHTS, dense=False, episode_horizon=None, observe_only=False,
                 release_penalty_mode=DEFAULT_RELEASE_PENALTY_MODE):
        # Reuse the native observation clock even through an external TimeLimit.
        clock = env
        while isinstance(clock, gym.Wrapper) and not isinstance(clock, EpisodeProgressObservation):
            clock = clock.env
        if not isinstance(clock, EpisodeProgressObservation):
            env = clock = EpisodeProgressObservation(env, episode_horizon)
        self._clock = clock
        super().__init__(env)
        self.observation_space = gym.spaces.Dict({**env.observation_space.spaces, "holding": gym.spaces.MultiBinary(1)})
        self.weights = weights
        if release_penalty_mode not in (GRIPPER_ACTIONS, OFF_TARGET_RELEASE, LEGACY_RELEASE_PENALTY_MODE):
            raise ValueError(f"Unknown release penalty mode: {release_penalty_mode!r}.")
        self.release_penalty_mode = release_penalty_mode
        self.dense = dense
        self.observe_only = observe_only
        self.record_carry_substeps = False
        self.robot = self.unwrapped.robot
        self.sim = self.unwrapped.sim
        self.client = self.sim.physics_client
        if not observe_only and weights.drop is not None:
            # Keep contact ordering reproducible when a pregrasp pose is installed
            # in a fresh verifier or reconstructed from a training checkpoint.
            self.client.setPhysicsEngineParameter(deterministicOverlappingPairs=1)
        self.robot_id = self.sim._bodies_idx[self.robot.body_name]
        self.box_id = self.sim._bodies_idx["object"]
        self.substep_dt = self.sim.dt / self.sim.n_substeps
        # A surrounding TimeLimit can also cut a rollout short for observation.
        # Only the task's own action budget is a failure.
        if episode_horizon is None:
            episode_horizon = clock.episode_horizon
        if episode_horizon is not None and (isinstance(episode_horizon, bool)
                or not isinstance(episode_horizon, Integral) or episode_horizon < 1):
            raise ValueError("episode_horizon must be a positive number of actions.")
        self._clock.episode_horizon = None if episode_horizon is None else int(episode_horizon)
        self.finished = True

    @property
    def episode_horizon(self):
        return self._clock.episode_horizon

    @property
    def episode_steps(self):
        return self._clock.episode_steps

    def _with_holding(self, obs):
        return {**obs, "holding": np.array([self.holding], dtype=np.int8)}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.box_id = self.sim._bodies_idx["object"]
        self.box_size = obs["object_size"]
        self.finished = self.grasp_awarded = self.holding = False
        self.pending_origin = None
        self.pending_time = 0.0
        self.unloaded_time = 0.0
        self.release_peak_z = None
        if not self.observe_only:
            info = {**info, "native_success": bool(info["is_success"]), "is_success": False, "timeout": False}
        return self._with_holding(obs), info

    def _inspect(self, closing):
        """Return the physical event and whether both inner pads currently carry load."""
        # A fresh closest-points query also catches intersections before a constraint
        # has positive force. No distance-to-hand proxy is used to infer collision.
        geometry = self.client.getClosestPoints(self.robot_id, self.box_id, distance=1e-8)
        points = [p for p in geometry if p[3] in (8, 9, 10) and p[8] <= 0.0]
        links = {p[3] for p in points}
        if not links:
            self.pending_origin = None
            self.holding = False
            return "clear", False
        # Native contacts carry normal forces from the constraint solver. Only
        # consult them for links that still intersect in the fresh geometry query.
        manifold = self.client.getContactPoints(self.robot_id, self.box_id)
        box, box_quat = self.client.getBasePositionAndOrientation(self.box_id)
        # A forced FK refresh changes the cached pose returned by Panda's native
        # observation. Read its existing link pose during native evaluation.
        hand, quat = self.client.getLinkState(self.robot_id, self.robot.ee_link,
                                              computeForwardKinematics=not self.observe_only)[:2]
        width = self.robot.get_fingers_width()
        aligned, width_matches = grasp_alignment(hand, quat, width, box, box_quat, self.box_size)
        loaded = {p[3] for p in manifold if p[3] in links & FINGERS and p[8] <= 0 and p[9] > 0}
        pads = inner_pad_links(points, quat)
        bilateral = FINGERS.issubset(loaded & pads)
        historical = self.release_penalty_mode != GRIPPER_ACTIONS
        if historical and self.pending_origin is not None:
            # Only old checkpoints inferred a shove from world displacement and time.
            self.pending_time += self.substep_dt
            displacement = np.linalg.norm(np.asarray(box) - self.pending_origin)
            if not closing or not aligned or self.pending_time > 0.08 or displacement > 0.003:
                return "collision", False
        # A legal pinch can move with the wrist. Measure load at the pads, not lift
        # height, a fixed wrist pose or motion relative to the first point of contact.
        event = classify_contact(links, pad_links=pads, closing=closing, holding=self.holding,
                                 aligned=aligned, width_matches=width_matches, loaded_links=loaded,
                                 require_alignment=historical)
        if historical and event == "closing" and self.pending_origin is None:
            self.pending_origin = np.array(box)
            self.pending_time = 0.0
        elif event == "grasp":
            self.pending_origin = None
            self.holding = True
        if self.holding:
            self.unloaded_time = 0.0 if bilateral else self.unloaded_time + self.substep_dt
            if self.unloaded_time > 0.02:
                self.holding = False
        return event, bilateral

    def _fell_after_release(self, released):
        if self.holding:
            self.release_peak_z = None
            return False
        if not released and self.release_peak_z is None:
            return False
        z = self.client.getBasePositionAndOrientation(self.box_id)[0][2]
        if self.release_peak_z is None or z > self.release_peak_z:
            self.release_peak_z = z
        if self.release_peak_z - z >= DROP_DISTANCE:
            self.release_peak_z = None
            return True
        # A supported release on the table completes the release without a fall.
        contacts = self.client.getContactPoints(bodyA=self.box_id)
        if any(p[2] != self.robot_id and p[7][2] > 0.5 and p[9] > 0 for p in contacts):
            self.release_peak_z = None
        return False

    def _object_at_goal(self):
        task = self.unwrapped.task
        return bool(task.is_success(task.get_achieved_goal(), task.get_goal()))

    def step(self, action):
        if self.finished:
            raise gym.error.ResetNeeded("Reset the contact task before another action.")
        command = np.clip(np.asarray(action, dtype=np.float32), self.action_space.low, self.action_space.high)
        grasp = placed = collision = False
        grip_lost = closing_contact = False
        drop_count = 0
        substeps = 0
        was_holding = self.holding
        closing = bool(command[-1] < 0)
        continuous_hold = was_holding
        record_carry = self.record_carry_substeps and was_holding
        carry_substeps = []

        def advance():
            nonlocal substeps, grasp, placed, collision, drop_count, continuous_hold
            nonlocal grip_lost, closing_contact
            for _ in range(self.sim.n_substeps):
                self.client.stepSimulation()
                substeps += 1
                held_before_substep = self.holding
                event, bilateral = self._inspect(closing)
                if self.observe_only:
                    continue
                physically_released = held_before_substep and not self.holding
                grip_lost |= physically_released
                closing_contact |= event == "closing"
                continuous_hold = continuous_hold and self.holding
                if event == "collision":
                    collision = True
                if collision:
                    # Keep an existing pinch only while it stays physically held.
                    # A new pinch on this action must qualify on a later clean step.
                    self.holding = continuous_hold
                    grasp = False
                elif event == "grasp":
                    eligible = not was_holding if self.weights.drop is not None else not self.grasp_awarded
                    grasp |= eligible
                if self.weights.drop is not None:
                    if self.release_penalty_mode == LEGACY_RELEASE_PENALTY_MODE:
                        if self._fell_after_release(was_holding and held_before_substep and not self.holding):
                            drop_count = 1
                    elif self.release_penalty_mode == GRIPPER_ACTIONS:
                        # One off-target opening that releases a held object costs
                        # one penalty. Passive loss still breaks the physical carry.
                        if was_holding and command[-1] > 0 and physically_released and not self._object_at_goal():
                            drop_count = 1
                    elif physically_released and not self._object_at_goal():
                        drop_count += 1
                if record_carry:
                    # The normal observation wrapper advances the action clock after sim.step returns.
                    snapshot = self._with_holding(self._clock.observation(self.unwrapped._get_obs()))
                    snapshot["episode_progress"] = episode_progress(self.episode_steps + 1, self.episode_horizon)
                    carry_substeps.append((substeps * self.substep_dt, snapshot,
                                           bool(continuous_hold and bilateral and not collision)))
                if not collision and self.holding and bilateral and self._object_at_goal():
                    placed = True
                    break

        # RobotTaskEnv.step calls sim.step exactly once after setting the joint
        # targets. Only this simulator instance is intercepted for that call.
        original_step = self.sim.step
        self.sim.step = advance
        try:
            obs, native_reward, native_terminated, truncated, info = self.env.step(action if self.observe_only else command)
        finally:
            self.sim.step = original_step
        if self.observe_only:
            return self._with_holding(obs), native_reward, native_terminated, truncated, info
        if self.weights.drop is not None:
            grasp &= self.holding
        if self.release_penalty_mode == GRIPPER_ACTIONS and closing_contact and not was_holding and not grasp:
            # A one-sided sweep can still cost a pick collision. Decide at the end
            # of this command so the first pad cannot veto a subsequent legal pinch.
            collision = True
        self.grasp_awarded |= grasp
        deadline = self.episode_horizon is not None and self.episode_steps >= self.episode_horizon
        timeout = deadline and not placed
        terminated = bool(placed or timeout)
        truncated = bool(truncated and not terminated)
        self.finished = terminated or truncated
        duration = self.substep_dt * substeps
        distance = None
        if self.dense:
            target = obs["desired_goal"] if was_holding else obs["observation"][:3]
            distance = np.linalg.norm(obs["achieved_goal"] - target)
        pick_collision = collision and not was_holding
        reward = reward_for_step(command, duration, collision=collision, pick_collision=pick_collision,
                                 grasp=grasp, dropped=drop_count, placed=placed,
                                 timeout=timeout, distance=distance, weights=self.weights)
        arm, gripper, time = reward_costs(command, duration, self.weights)
        return self._with_holding(obs), reward, terminated, truncated, {
            **info, "native_success": bool(info["is_success"]), "native_reward": float(native_reward),
            "is_success": placed, "collision": collision, "timeout": timeout, "grasp_event": grasp, "place_event": placed,
            "drop_event": bool(drop_count), "drop_event_count": drop_count, "grip_lost": grip_lost,
            "pick_collision": pick_collision, "pick_collision_cost": self.weights.pick_collision * pick_collision,
            "carry_continuous": bool(continuous_hold and not collision), "carry_substeps": carry_substeps,
            "holding": self.holding, "step_duration": duration, "arm_cost": arm, "gripper_cost": gripper,
            "time_cost": time, "distance_cost": 0.0 if distance is None else float(self.weights.distance * duration * distance),
        }
