import io
import json
import sys
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpg_goal_relabel.hindsight import finish_ddpg_hindsight, future_place_paths, stage_keep_probabilities
from ddpg_goal_relabel.replay import ReplayBuffer
from ddpg_goal_relabel.train import DEFAULTS, hindsight_totals, record_donor_step
from goal_relabel_trial.action_bounds import bounds_numpy
from goal_relabel_trial.aligned_reset import try_aligned_start
from goal_relabel_trial.object_observation import make_env
from goal_relabel_trial.reward_rules import DEFAULT_WEIGHTS, reward_for_step
from goal_relabel_trial.synthetic import SyntheticTransition
from goal_relabel_trial.train import HER_METRICS, donor_frame, encode


def frame(x, step, held=True, speed=0.):
    physical = np.zeros(19, dtype=np.float32)
    physical[:3] = physical[7:10] = [x, 0., .05]
    physical[6] = .04 if held else .08
    physical[13:16] = [speed, 1., 2.]
    return {"observation": physical, "object_size": np.full(3, .04, dtype=np.float32),
            "gripper_quat": np.array([0., 0., 0., 1.]), "holding": np.array([held]),
            "achieved_goal": physical[7:10].copy(), "desired_goal": np.array([.1, .1, .1], dtype=np.float32),
            "episode_progress": np.array([step / 100], dtype=np.float32)}


def donor():
    # During the third action the box enters the goal radius before bilateral
    # finger load is verified, then continues on to the furthest recorded target.
    open_, start, middle, end = frame(0, 0, False), frame(0, 1), frame(.028, 2), frame(.11, 3)
    grasp = {**start, "_grasp_event": True, "_step_duration": .04}
    first = {**middle, "_carry_substeps": [(.04, middle, True)], "_carry_continuous": True,
             "_step_duration": .04}
    samples = [(.012, frame(.065, 3, speed=2.), False), (.016, frame(.068, 3, speed=7.), True),
               (.04, end, True)]
    last = {**end, "_carry_substeps": samples, "_carry_continuous": True, "_step_duration": .04}
    close = np.array([0., 0., 0., -.2], dtype=np.float32)
    carry = np.array([.23, .05, -.13, -.09], dtype=np.float32)
    return [(open_, close, grasp), (start, carry, first), (middle, carry * .5, last)]


def carry_at(*positions):
    source = []
    before = frame(0, 0)
    for step, x in enumerate(positions, 1):
        final = frame(x, step)
        after = {**final, "_carry_substeps": [(.04, final, True)], "_carry_continuous": True,
                 "_step_duration": .04}
        source.append((before, np.zeros(4, dtype=np.float32), after))
        before = final
    return source


class FutureHindsightTests(unittest.TestCase):
    def test_jittered_pick_does_not_spend_grasp_budget_and_reports_checked_prefixes(self):
        # Two verified closing poses. The long prefix repeatedly reverses before a second approach.
        xyz = [(0, 0, z) for z in (.13, .09, .05, .02, .065, .105)]
        xyz += [(x, 0, .105) for x in (.032, .018, .032, .018, .032, .064, .096)]
        xyz += [(.096, 0, .065), (.096, 0, .02)]
        frames = []
        for i, pos in enumerate(xyz):
            obs = frame(0, i, False)
            obs["observation"][:3] = pos
            obs["observation"][6] = .025 if i in (3, len(xyz) - 1) else .08
            obs["observation"][7:10] = obs["achieved_goal"] = np.array([.14, .12, .02], dtype=np.float32)
            obs["gripper_quat"] = np.array([1., 0., 0., 0.])
            frames.append(obs)
        episode = []
        for before, after in zip(frames, frames[1:]):
            arm = (after["observation"][:3] - before["observation"][:3]) / .05
            fingers = -1. if after["observation"][6] < .04 else .4
            episode.append((before, np.append(arm, fingers).astype(np.float32), after))
        # With seed 0 the longer of the two measured approaches is considered first.
        scene = SimpleNamespace(episode=episode, episode_start_step=0, seed=0,
                                env=SimpleNamespace(episode_horizon=100))
        args = SimpleNamespace(**(DEFAULTS | {"weights": DEFAULT_WEIGHTS, "her_pick_prefixes_per_episode": 1}))
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                args.her_pick_filter_jitter = enabled
                counts, log = dict.fromkeys(HER_METRICS, 0), io.StringIO()
                replay = ReplayBuffer(64, np.random.default_rng(42), max_her_fraction=1.)
                written = finish_ddpg_hindsight(scene, len(episode), args, counts, log, episode_number=1,
                                                pick_keep=1., place_keep=0., replay=replay)
                self.assertEqual(written, 4 if enabled else len(episode) + 1)
                self.assertEqual(written, replay.her_size)
                report = json.loads(log.getvalue())
                for stats in (report, hindsight_totals(counts)):
                    self.assertEqual(stats["her_pick_jitter_checked"], 2 if enabled else 0)
                    self.assertEqual(stats["her_pick_jitter_rejected"], int(enabled))
                    self.assertEqual(stats["her_pick_jitter_rejection_rate"], .5 if enabled else None)
                    self.assertEqual(stats["her_pick_prefix_trajectories"], 1)
                self.assertEqual(report["rejected_candidates"]["pick_jitter"], int(enabled))

    def test_stage_probabilities_use_independent_inclusive_cutoffs_and_caps(self):
        args = SimpleNamespace(synthetic=True, her_keep_probability=.5, her_generation_episodes=4,
                               her_pick_keep_probability=.25, her_pick_generation_episodes=None,
                               her_place_keep_probability=.75, her_place_generation_episodes=6,
                               her_pick_prefixes_per_episode=2, her_future_goals_per_carry=1)
        self.assertEqual(stage_keep_probabilities(args, 4), (.125, .375))
        self.assertEqual(stage_keep_probabilities(args, 5), (0., .375))
        self.assertEqual(stage_keep_probabilities(args, 6), (0., .375))
        self.assertEqual(stage_keep_probabilities(args, 7), (0., 0.))
        args.her_pick_generation_episodes, args.her_place_generation_episodes = 2, 0
        self.assertEqual(stage_keep_probabilities(args, 2), (.125, 0.))
        self.assertEqual(stage_keep_probabilities(args, 3), (0., 0.))
        args.her_pick_prefixes_per_episode = 0
        self.assertEqual(stage_keep_probabilities(args, 1), (0., 0.))
        args.synthetic, args.her_future_goals_per_carry, args.her_place_generation_episodes = False, 2, 10
        self.assertEqual(stage_keep_probabilities(args, 1), (0., 0.))

    def test_disabled_stages_skip_generation_and_only_enabled_paths_reach_replay(self):
        source = donor()
        start, action, held = source[0]
        close = SyntheticTransition("grasp", start, action, held, 10., True, "grasp", .04, 1, False, True)
        scene = SimpleNamespace(episode=source, episode_start_step=0, seed=18,
                                env=SimpleNamespace(episode_horizon=100))
        args = SimpleNamespace(**(DEFAULTS | {"weights": DEFAULT_WEIGHTS, "her_pick_prefixes_per_episode": 1}))
        # With this donor seed the first two schedule draws are 0.277 and 0.296.
        cases = ((0., 0., 0, 0), (0., 1., 0, 1), (1., 0., 1, 0), (1., 1., 1, 1),
                 (.1, .9, 0, 1), (.9, .1, 1, 0))
        for pick, place, expected_pick, expected_place in cases:
            with self.subTest(pick=pick, place=place):
                counts = dict.fromkeys(HER_METRICS, 0)
                replay = ReplayBuffer(64, np.random.default_rng(42), max_her_fraction=1.)
                with patch("ddpg_goal_relabel.hindsight.generate", return_value=[close]) as pick_generator, \
                        patch("ddpg_goal_relabel.hindsight.future_place_paths", wraps=future_place_paths) as place_generator:
                    added = finish_ddpg_hindsight(scene, 3, args, counts, None, episode_number=1,
                                                  pick_keep=pick, place_keep=place, replay=replay)
                self.assertEqual((pick_generator.called, place_generator.called), (bool(pick), bool(place)))
                self.assertEqual(counts.get("her_pick_prefix_trajectories", 0), expected_pick)
                self.assertEqual(counts.get("her_future_place_trajectories", 0), expected_place)
                self.assertEqual(added, replay.her_size)

    def test_real_bullet_rerun_at_future_goal_reproduces_her_samples(self):
        for tolerance in (.01, .05):
            with self.subTest(goal_tolerance=tolerance):
                self._rerun_at_future_goal(tolerance)

    def _rerun_at_future_goal(self, tolerance):
        rng = Mock()
        rng.choice.return_value = [-1]
        with closing(make_env("PandaPickAndPlaceDense-v3", goal_tolerance=tolerance)) as env:
            obs, _ = env.reset(seed=0)
            obs, aligned = try_aligned_start(env, obs, 0)
            self.assertTrue(aligned)
            scene = SimpleNamespace(episode=[], env=env)
            env.record_carry_substeps = True
            for step in range(8):
                low, high = bounds_numpy(obs["observation"][:3], obs["observation"][6])
                command = np.array([0., 0., min(.5, high[2]) if step else 0., low[3]], dtype=np.float32)
                before = donor_frame(env, obs)
                obs, _, end, truncated, info = env.step(command)
                record_donor_step(scene, before, command, obs, info, end, truncated, real_future=True)
                if end or truncated:
                    break
            path, grasp_step, _, _ = next(future_place_paths(scene.episode, rng, reward_type="dense",
                                                            goal_tolerance=tolerance))
            replay = ReplayBuffer(64, np.random.default_rng(42), max_her_fraction=1., head_geometry="both",
                                  goal_tolerance=tolerance)
            self.assertEqual(replay.add_future_place_path(path), len(path))

            obs, _ = env.reset(seed=0)
            obs, aligned = try_aligned_start(env, obs, 0)
            self.assertTrue(aligned)
            env.record_carry_substeps = False
            env.unwrapped.task.goal = path[0].obs["desired_goal"].copy()
            for step, (_, command, _) in enumerate(scene.episode, 1):
                obs, reward, terminated, truncated, info = env.step(command)
                if step > grasp_step:
                    t = path[step - grasp_step - 1]
                    np.testing.assert_array_equal(encode(obs, head_geometry="both"),
                                                  encode(t.next_obs, head_geometry="both"))
                    self.assertAlmostEqual(reward, t.reward)
                    self.assertEqual(info["step_duration"], t.elapsed_s)
                    self.assertEqual(terminated, t.terminated)
                if terminated or truncated:
                    break
            self.assertTrue(info["place_event"])
            self.assertEqual(step, path[-1].episode_step)

    def test_goal_tolerance_controls_first_supported_hit_and_replay_acceptance(self):
        source = donor()
        source[-1][2]["_carry_substeps"][2:2] = [
            (.020, frame(.094, 3), True), (.024, frame(.106, 3), False), (.028, frame(.105, 3), True)]
        rng = Mock()
        rng.choice.return_value = [-1]  # The same .11 m goal at all three tolerances.
        strict = ReplayBuffer(64, np.random.default_rng(42), max_her_fraction=1., goal_tolerance=.01)
        for tolerance, elapsed in ((.05, .016), (.02, .020), (.01, .028)):
            with self.subTest(goal_tolerance=tolerance):
                (path, _, _, _), = future_place_paths(source, rng, goal_tolerance=tolerance)
                self.assertEqual(path[-1].elapsed_s, elapsed)
                self.assertEqual(strict.add_future_place_path(path), len(path) if tolerance == .01 else 0)
        self.assertEqual(strict.her_size, 2)

    def test_tighter_goal_preserves_minimum_carry_and_rejects_an_early_hit(self):
        rng = np.random.default_rng(42)
        self.assertEqual(list(future_place_paths(carry_at(.049), rng, goal_tolerance=.01)), [])
        source = carry_at(.046, .054)
        self.assertEqual(list(future_place_paths(source, rng, goal_tolerance=.01)), [])
        (legacy, _, _, _), = future_place_paths(source, rng, goal_tolerance=.01, measured_place_goal=False)
        replay = ReplayBuffer(64, rng, max_her_fraction=1., goal_tolerance=.01)
        self.assertEqual(replay.add_future_place_path(legacy), 0)
        self.assertEqual(replay.add_future_place_path(legacy, measured_place_goal=False), len(legacy))

    def test_exact_physical_substep_and_reward_at_first_loaded_hit(self):
        source = donor()
        rng = Mock()
        rng.choice.return_value = [-1]
        path, grasp, goal_step, goal_time = next(future_place_paths(source, rng, reward_type="dense"))
        self.assertEqual((grasp, goal_step, goal_time), (1, 3, .04))
        self.assertEqual([(t.event, t.episode_step, t.terminated) for t in path],
                         [("move", 2, False), ("place", 3, True)])
        self.assertEqual([t.elapsed_s for t in path], [.04, .016])
        target = source[-1][2]["achieved_goal"]
        rows = [source[1][2], source[2][2]["_carry_substeps"][1][1]]
        for i, (t, expected) in enumerate(zip(path, rows)):
            self.assertEqual(t.starts_trajectory, i == 0)
            self.assertFalse(any(key.startswith("_") for key in t.next_obs))
            for key, value in t.next_obs.items():
                np.testing.assert_array_equal(value, target if key == "desired_goal" else expected[key])
            np.testing.assert_array_equal(t.action, source[i + 1][1])
            self.assertFalse(np.shares_memory(t.action, source[i + 1][1]))
            self.assertAlmostEqual(t.reward, reward_for_step(t.action, t.elapsed_s, placed=t.terminated,
                distance=np.linalg.norm(expected["achieved_goal"] - target)))
        self.assertEqual(source[0][0]["desired_goal"][0], np.float32(.1))

    def test_no_target_inside_start_tolerance_or_outside_goal_space(self):
        source = donor()
        after = source[-1][2]
        for x, z in ((.049, .05), (.18, .05), (.08, .015), (.08, .25)):
            candidate = frame(x, 3)
            candidate["achieved_goal"][2] = z
            after["_carry_substeps"] = [(.04, candidate, True)]
            self.assertEqual(list(future_place_paths(source, np.random.default_rng(42))), [])

    def test_holding_segment_without_grasp_frame_reaches_replay_from_any_start(self):
        source = donor()[1:]
        args = SimpleNamespace(**DEFAULTS, weights=DEFAULT_WEIGHTS)
        for start_kind, demo_selected in (("natural", False), ("aligned", False), ("aligned", True), ("demo", True)):
            with self.subTest(start_kind=start_kind, demo_selected=demo_selected):
                scene = SimpleNamespace(episode=source, episode_start_step=8, seed=18, start_kind=start_kind,
                                        env=SimpleNamespace(episode_horizon=100))
                if start_kind != "demo":  # Historical demos encoded the controller in start_kind.
                    scene.pick_demo_selected = demo_selected
                counts, log = dict.fromkeys(HER_METRICS, 0), io.StringIO()
                replay = ReplayBuffer(64, np.random.default_rng(42), max_her_fraction=1.)
                written = finish_ddpg_hindsight(scene, 10, args, counts, log, episode_number=1,
                                                pick_keep=0., place_keep=1., replay=replay)
                self.assertGreater(written, 0)
                self.assertEqual(written, replay.her_size)
                report = json.loads(log.getvalue())
                item, = report["trajectories"]
                self.assertEqual(report["source_start_kind"], start_kind)
                self.assertEqual(report["source_pick_demo_selected"], demo_selected)
                self.assertIsNone(item["source_grasp_step"])
                self.assertEqual(item["source_carry_start_step"], 9)

    def test_recovered_carry_starts_after_interruption_with_its_own_goal_radius(self):
        for key, value in (("_carry_continuous", False), ("_carry_substeps", []), ("_collision", True),
                           ("_grip_lost", True), ("_drop_event", True), ("_terminated", True), ("_truncated", True)):
            with self.subTest(key=key):
                source = donor()
                source[1][2][key] = value
                self.assertEqual(list(future_place_paths(source, np.random.default_rng(0))), [])
                # The .11 m goal first matches at .068 m, only .040 m from the
                # recovered start. An extra .012 m of actual movement qualifies.
                source[2][2]["_carry_substeps"][1] = (.016, frame(.08, 3), True)
                (path, grasp_step, goal_step, _), = future_place_paths(source, np.random.default_rng(0))
                self.assertIsNone(grasp_step)
                self.assertEqual(([t.episode_step for t in path], goal_step), ([3], 3))
                np.testing.assert_array_equal(path[0].obs["achieved_goal"], source[2][0]["achieved_goal"])
                source[2][2]["_carry_substeps"] = [(.016, frame(.068, 3), True)]
                self.assertEqual(list(future_place_paths(source, np.random.default_rng(0))), [])

    def test_uncertified_steps_cannot_provide_future_goals(self):
        for key, value in (("_carry_continuous", False), ("_carry_substeps", []), ("_collision", True),
                           ("_grip_lost", True), ("_drop_event", True), ("holding", np.array([False]))):
            with self.subTest(key=key):
                source = donor()
                source[-1][2][key] = value
                self.assertEqual(list(future_place_paths(source, np.random.default_rng(0))), [])
        source = donor()
        source[-1][0]["holding"] = np.array([False])
        self.assertEqual(list(future_place_paths(source, np.random.default_rng(0))), [])

    def test_goal_count_and_duplicate_positions(self):
        source = donor()
        samples = source[-1][2]["_carry_substeps"]
        samples.insert(2, (.02, samples[1][1], True))
        rng = np.random.default_rng(0)
        self.assertEqual(list(future_place_paths(source, rng, max_goals=0)), [])
        paths = list(future_place_paths(source, rng, max_goals=10))
        self.assertEqual(len(paths), 1)
        self.assertAlmostEqual(paths[0][0][0].obs["desired_goal"][0], .11)
        legacy = list(future_place_paths(source, rng, max_goals=10, measured_place_goal=False))
        self.assertEqual(len(legacy), 2)
        self.assertEqual(len({tuple(path[0].obs["desired_goal"]) for path, *_ in legacy}), 2)

    def test_release_prefers_latest_supported_sample_and_excludes_action_that_loses_grip(self):
        for penalty_recorded, opening in ((True, .8), (False, 0.)):
            with self.subTest(penalty_recorded=penalty_recorded, opening=opening):
                source = carry_at(.025, .045, .066, .085, .112, .14, .112)
                # The last .112 observation is the one just before release. A
                # later unloaded sample and all samples of the loss action are ineligible.
                source[-1][2]["_carry_substeps"].append((.04, frame(.146, 7), False))
                before = source[-1][2]
                command = np.array([0., 0., 0., opening], dtype=np.float32)
                source.append((before, command, {**frame(.15, 8, held=False), "_drop_event": penalty_recorded,
                              "_carry_substeps": [(.01, frame(.149, 8), True)]}))
                for seed in range(8):
                    paths = list(future_place_paths(source, np.random.default_rng(seed), max_goals=5, start_step=20))
                    path, _, goal_step, goal_time = paths[0]
                    self.assertAlmostEqual(path[0].obs["desired_goal"][0], .112)
                    self.assertEqual((goal_step, goal_time), (27, .04))
                    self.assertEqual(path[-1].episode_step, 23)
                    goals = [round(float(p[0].obs["desired_goal"][0]), 3) for p, *_ in paths]
                    self.assertCountEqual(goals, [.112, .14])
                    self.assertTrue(all(t.episode_step < 28 for p, *_ in paths for t in p))

    def test_random_fallback_trials_reach_each_valid_goal_even_when_many_candidates_hit_too_early(self):
        for ending in ("timeout", "place", "no_release", "out_of_workspace_at_loss", "short_first_hit_at_loss"):
            with self.subTest(ending=ending):
                source = carry_at(.025, .045, .055, .063, .072, .085, .112, .14)
                if ending.endswith("_at_loss"):
                    last = .16 if ending == "out_of_workspace_at_loss" else .063
                    source = carry_at(.025, .045, .055, .063, .072, .085, .112, .14, last)
                    source.append((source[-1][2], np.zeros(4, dtype=np.float32), frame(.145, 10, held=False)))
                elif ending in ("timeout", "place"):
                    source[-1][2].update(_terminated=True, _place_event=ending == "place")
                goals = set()
                for seed in range(32):
                    (path, _, _, _), = future_place_paths(source, np.random.default_rng(seed))
                    goals.add(round(float(path[0].obs["desired_goal"][0]), 3))
                self.assertEqual(goals, {.112, .14})

    def test_first_hit_can_equal_five_cm_but_goal_must_exceed_it(self):
        source = carry_at(.05, .09)
        for coordinate, (_, _, after) in zip((.05, .09), source):
            point = after["_carry_substeps"][0][1]
            point["achieved_goal"] = np.array([coordinate, 0., .05], dtype=np.float64)
        source[0][0]["achieved_goal"] = np.array([0., 0., .05], dtype=np.float64)
        (path, _, _, _), = future_place_paths(source, np.random.default_rng(7), max_goals=5)
        self.assertEqual(path[-1].next_obs["achieved_goal"][0], .05)
        self.assertEqual(path[0].obs["desired_goal"][0], .09)

    def test_usable_carry_precedes_release_and_report_counts_only_admitted_stages(self):
        source = donor()
        source.append((frame(.11, 3), np.zeros(4, dtype=np.float32),
                       {**frame(.12, 4, held=False), "_drop_event": True}))
        scene = SimpleNamespace(episode=source, episode_start_step=0, seed=18,
                                start_kind="aligned", hold_closed_selected=True,
                                env=SimpleNamespace(episode_horizon=100))
        for admit, tolerance, displacement in ((False, .05, .068), (True, .05, .068), (True, .01, .11)):
            args = SimpleNamespace(**(DEFAULTS | {"weights": DEFAULT_WEIGHTS, "goal_tolerance": tolerance}))
            replay = ReplayBuffer(64, np.random.default_rng(42), max_her_fraction=float(admit),
                                  goal_tolerance=tolerance)
            counts, log = dict.fromkeys(HER_METRICS, 0), io.StringIO()
            with patch("ddpg_goal_relabel.hindsight.generate", return_value=[]) as generated:
                written = finish_ddpg_hindsight(scene, 4, args, counts, log, episode_number=1,
                                                pick_keep=1., place_keep=1., replay=replay)
            self.assertEqual(generated.call_args.kwargs["max_place_steps"], 0)
            report = json.loads(log.getvalue())
            self.assertEqual(report["training_trajectories"], int(admit))
            item, = report["trajectories"]
            self.assertEqual(item["kind"], "real_carry_future_goal")
            self.assertTrue(report["source_hold_closed_selected"])
            self.assertEqual(item["source_grasp_step"], 1)
            self.assertEqual(item["source_carry_start_step"], 2)
            self.assertAlmostEqual(item["goal_displacement_m"], .11)
            self.assertAlmostEqual(item["first_hit_displacement_m"], displacement)
            self.assertEqual(counts["her_sources_with_output"], 1)
            self.assertEqual(counts["her_sources_without_output"], 0)
            self.assertEqual(counts["her_ppo_grasped_trajectories"], 0)
            self.assertEqual(counts["her_ppo_placed_trajectories"], int(admit))
            self.assertEqual(written, item["transitions"] if admit else 0)

    def test_future_place_counts_track_generated_paths_before_schedule_and_admission(self):
        args = SimpleNamespace(**(DEFAULTS | {"weights": DEFAULT_WEIGHTS, "her_future_goals_per_carry": 2,
                                              "goal_tolerance": .05}))
        counts = dict.fromkeys(HER_METRICS, 0)
        keys = ("her_future_place_generated", "her_future_place_trajectories", "her_future_place_transitions")
        # A previous checkpoint may already have the admission totals but no generation count.
        counts.update(her_future_place_trajectories=3, her_future_place_transitions=20)
        totals = [0, 3, 20]
        for outcome, keep, fraction, expected in (
                ("admitted", 1., 1., (2, 2, 8)), ("schedule", .001, 1., (2, 0, 0)),
                ("buffer_quota", 1., 0., (2, 0, 0)), ("unverified", 1., 1., (2, 0, 0)),
                ("disabled", 0., 1., (0, 0, 0))):
            with self.subTest(outcome=outcome):
                source = carry_at(.025, .045, .066, .085, .112, .14)
                if outcome == "unverified":
                    source[0][1][0] = 2.  # Both generated prefixes fail the replay action-bounds check.
                first = source[0][0]
                scene = SimpleNamespace(episode=source, episode_start_step=0, seed=18,
                                        initial_hand=first["observation"][:3], initial_cube=first["achieved_goal"],
                                        initial_goal=first["desired_goal"], env=SimpleNamespace(episode_steps=len(source)))
                replay = ReplayBuffer(64, np.random.default_rng(42), max_her_fraction=fraction)
                log = io.StringIO()
                written = finish_ddpg_hindsight(scene, len(source), args, counts, log, episode_number=1,
                                                pick_keep=0., place_keep=keep, replay=replay)
                report = json.loads(log.getvalue())
                self.assertEqual(tuple(report[k] for k in keys), expected)
                totals = [old + value for old, value in zip(totals, expected)]
                self.assertEqual([counts[k] for k in keys], totals)
                self.assertEqual((written, replay.her_size), (expected[2], expected[2]))
                self.assertEqual(report["generated"], bool(expected[0]))
                if outcome == "unverified":
                    self.assertEqual(report["rejected_candidates"]["unverified"], 2)
                elif outcome != "disabled":
                    self.assertEqual([item["admission"] for item in report["trajectories"]], [outcome] * 2)


if __name__ == "__main__":
    unittest.main()
