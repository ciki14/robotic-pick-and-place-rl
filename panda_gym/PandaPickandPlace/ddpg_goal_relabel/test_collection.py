import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddpg_goal_relabel.agent import DDPG
from ddpg_goal_relabel.reporting import count_episode, format_episode, new_group_totals
from ddpg_goal_relabel.train import collection_action, main, select_hold_closed, update_assistance
from goal_relabel_trial.action_bounds import action_bounds
from goal_relabel_trial.contact_environment import ContactTask
from goal_relabel_trial.episode_rates import RecentEpisodes
from goal_relabel_trial.training_resume import load_resume, save_resume


class CollectionTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "DDPG collector integration requires CUDA")
    def test_collision_steps_cost_and_affected_episodes_survive_mid_episode_resume(self):
        original_step = ContactTask.step

        def colliding_step(env, command):
            obs, reward, terminated, truncated, info = original_step(env, command)
            # Use a fixed contact signal without changing the saved physical trajectory.
            if env.episode_steps <= 3:
                info.update(collision=True, pick_collision=True, pick_collision_cost=env.weights.pick_collision)
                reward -= env.weights.pick_collision + env.weights.collision
            return obs, reward, terminated, truncated, info

        with tempfile.TemporaryDirectory() as tmp, patch.object(ContactTask, "step", colliding_step):
            main(["--out", tmp, "--steps", "2", "--episode-horizon", "5", "--no-synthetic",
                  "--aligned-start-probability", "0", "--weight-pick-collision", "1",
                  "--weight-collision", ".5", "--batch-size", "16", "--buffer-size", "32"])
            output = io.StringIO()
            with redirect_stdout(output):
                main(["--resume", tmp, "--steps", "10"])
            rows = [json.loads(line) for line in (Path(tmp) / "progress.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            for number, row in enumerate(rows, 1):
                self.assertEqual((row["collision_steps"], row["collision_cost"]), (3, 4.5))
                self.assertEqual(row["natural_totals"]["collision_episodes"], number)
                self.assertEqual(row["natural_totals"]["collision_steps"], 3 * number)
                self.assertEqual(row["aligned_policy_totals"]["collision_episodes"], 0)
                self.assertEqual(row["episode_group"], "natural")
                self.assertEqual(row["group_totals"]["natural"]["collision_episodes"], number)
                self.assertFalse(row["hold_closed_selected"])
                self.assertEqual(row["episode_her_future_place_generated"], 0)
            lines = output.getvalue().splitlines()
            self.assertEqual(lines[1:], [format_episode(row, 10) for row in rows])
            self.assertIn("natural timeout", lines[-1])
            self.assertIn("natural[2] 0/2/0 RLfD[0] 0/0/0 forced[0] 0/0/0", lines[-1])
            self.assertIn("last   2 grasp/place 0.00/0.00 natural[  2] 0.00/0.00", lines[-1])

    def test_single_line_reports_episode_counts_by_policy_group(self):
        row = dict(steps=123456, episode=2000, events={"placed": True}, timeout=False,
                   start_kind="natural", episode_group="natural", pick_demo_selected=False, noise_sigma=.03,
                   group_totals={
                       "natural": dict(grasped=75, collision_episodes=12, placed=25, episodes=100),
                       "rlfd": dict(grasped=8, collision_episodes=2, placed=5, episodes=10),
                       "forced": dict(grasped=5, collision_episodes=1, placed=3, episodes=5)})
        window = RecentEpisodes()
        window.add(True, True, False)
        row["recent_100"] = window.summary()
        line = format_episode(row, 1638400)
        self.assertTrue(line.startswith("Episode 2000"))
        self.assertIn("natural placed", line)
        self.assertIn("OU 0.030 | last   1 grasp/place 1.00/1.00 natural[  0]   --/  --", line)
        self.assertTrue(line.endswith("grasp/collision/place natural[100] 75/12/25 RLfD[10] 8/2/5 forced[5] 5/1/3"))
        self.assertTrue(line.isascii())
        self.assertEqual(line.splitlines(), [line])
        self.assertNotIn("%", line)

        row.update(episode_group="rlfd", pick_demo_selected=True, start_kind="assisted",
                   handoff_step=None, events={"placed": False})
        for i in range(100):
            window.add(i < 82, i < 80, True)
        row.update(episode=1234567, steps=1638400, recent_100=window.summary())
        row["group_totals"]["natural"]["episodes"] = 1000000
        del row["noise_sigma"]
        other = format_episode(row, 1638400)
        self.assertIn("RLfD no handoff", other)
        self.assertIn("last 100 grasp/place 0.82/0.80 natural[100] 0.82/0.80", other)
        self.assertEqual([i for i, char in enumerate(line) if char == "|"],
                         [i for i, char in enumerate(other) if char == "|"])
        row["handoff_step"] = 9
        self.assertIn("RLfD truncated", format_episode(row, 1638400))
        row["timeout"] = True
        self.assertIn("RLfD timeout", format_episode(row, 1638400))

    def test_recent_window_evicts_oldest_and_keeps_natural_denominators(self):
        recent = RecentEpisodes()
        self.assertIsNone(recent.summary()["place_rate"])
        recent.add(True, True, True)
        for _ in range(98):
            recent.add(False, False, True)
        recent.add(True, True, False)
        self.assertEqual(recent.summary()["grasp_rate"], .02)
        restored = RecentEpisodes(recent.snapshot())
        restored.add(True, False, True)
        self.assertEqual(restored.summary(), dict(episodes=100, grasp_rate=.02, place_rate=.01,
                         natural_episodes=99, natural_grasp_rate=1/99, natural_place_rate=0.))

    def test_group_counts_follow_executed_actions_once_per_episode(self):
        groups = new_group_totals()
        empty = dict(episodes=0, grasped=0, collision_episodes=0, placed=0)
        self.assertEqual(groups, {key: empty for key in ("natural", "rlfd", "forced")})
        cases = [
            # start, demo, handoff, hold selected, forced steps, collision steps, grasp, place, expected group
            ("natural", False, None, False, 0, 0, True, True, "natural"),
            ("natural", False, None, False, 0, 4, False, False, "natural"),
            ("assisted", True, None, False, 0, 5, False, False, "rlfd"),
            ("assisted", True, 8, True, 0, 0, True, True, "rlfd"),
            ("assisted", True, 8, True, 7, 3, True, True, "forced"),
            ("aligned", False, None, True, 2, 0, True, False, "forced"),
        ]
        for start, demo, handoff, selected, forced, collisions, grasp, place, group in cases:
            row = dict(start_kind=start, pick_demo_selected=demo, handoff_step=handoff,
                       hold_closed_selected=selected, forced_hold_steps=forced, collision_steps=collisions,
                       events=dict(grasped=grasp, placed=place))
            self.assertEqual(count_episode(groups, row), group)
        self.assertEqual(groups, {
            "natural": dict(episodes=2, grasped=1, collision_episodes=1, placed=1),
            "rlfd": dict(episodes=2, grasped=1, collision_episodes=1, placed=1),
            "forced": dict(episodes=2, grasped=2, collision_episodes=1, placed=1)})

    def test_hold_selection_is_per_aligned_episode_and_separate_from_real_grasp(self):
        scene = SimpleNamespace(seed=42, start_kind="aligned")
        for seed in range(50):
            scene.seed = seed
            self.assertFalse(select_hold_closed(scene, 0.))
            self.assertTrue(select_hold_closed(scene, 1.))
        decisions = []
        for seed in range(50):
            scene.seed = seed
            decisions.append(select_hold_closed(scene, .5))
            self.assertEqual(select_hold_closed(scene, .5), decisions[-1])
        self.assertIn(True, decisions)
        self.assertIn(False, decisions)
        scene.start_kind = "natural"
        self.assertFalse(select_hold_closed(scene, 1.))
        scene.obs = {"observation": np.array([0., 0., .1, 0., 0., 0., .04]), "holding": [1]}
        policy = np.array([.1, -.2, .3, .15], dtype=np.float32)
        for selected, grasped, holding in ((False, True, 1), (True, False, 1), (True, True, 0), (True, True, 1)):
            scene.hold_closed_selected, scene.legal_grasp = selected, grasped
            scene.obs["holding"][0] = holding
            action, forced = collection_action(scene, policy)
            self.assertEqual(forced, bool(selected and grasped and holding))
            if forced:
                np.testing.assert_array_equal(action[:3], policy[:3])
                self.assertAlmostEqual(action[3], -.2, places=6)
            else:
                np.testing.assert_array_equal(action, policy)
        self.assertAlmostEqual(policy[3], .15, places=6)

    def test_guided_grasp_ends_guidance_and_only_a_confirmed_grasp_can_arm_hold(self):
        for grasped in (False, True):
            scene = SimpleNamespace(seed=42, grasp_events=int(grasped), handoff_step=None, demo_steps=6,
                                    hold_closed_selected=False, force_hold_active=False, approach_active=True)
            obs = {"holding": [grasped]}
            info = {"grasp_event": grasped, "collision": not grasped, "drop_event": False}
            update_assistance(scene, np.array([0., 0., 0., -.2]), obs, info, True, 1.)
            self.assertFalse(scene.approach_active)
            self.assertEqual(scene.handoff_step, 6 if grasped else None)
            self.assertEqual(scene.force_hold_active, grasped)

    def test_new_hold_is_armed_by_a_post_handoff_policy_grasp_and_clears_on_release(self):
        scene = SimpleNamespace(seed=42, grasp_events=1, handoff_step=None, hold_closed_selected=False,
                                force_hold_active=False)
        obs = {"holding": [True]}
        grasp = {"grasp_event": True, "drop_event": False}
        close = np.array([0., 0., 0., -.2])
        update_assistance(scene, close, obs, grasp, False, 1.)
        self.assertFalse(scene.force_hold_active)
        scene.handoff_step = 9
        for action, event, probability in ((-close, grasp, 1.), (close, {**grasp, "grasp_event": False}, 1.),
                                           (close, grasp, 0.)):
            update_assistance(scene, action, obs, event, False, probability)
            self.assertFalse(scene.force_hold_active)
        update_assistance(scene, close, obs, grasp, False, 1.)
        self.assertTrue(scene.force_hold_active)
        update_assistance(scene, close, {"holding": [False]}, {"grasp_event": False, "drop_event": True}, False, 1.)
        self.assertFalse(scene.force_hold_active)
        self.assertTrue(scene.hold_closed_selected)  # Episode statistics retain the earlier selection.
        # A slip and a recontact in one control step break the latch even without a penalty.
        scene.force_hold_active = True
        slip = {"grasp_event": False, "drop_event": False, "grip_lost": True}
        update_assistance(scene, close, obs, slip, False, 1.)
        self.assertFalse(scene.force_hold_active)

    @unittest.skipUnless(torch.cuda.is_available(), "DDPG collector integration requires CUDA")
    def test_open_approach_and_postgrasp_hold_survive_resume(self):
        def request_open_while_lifting(agent, state, noise):
            lo, hi = action_bounds(torch.from_numpy(state))
            action = np.zeros(4, dtype=np.float32)
            if state[22]:
                action[2] = min(.45, float(hi[2]))
                action[3] = float(hi[3])
            else:
                gap = state[:3] - state[7:10]  # Positions are encoded at 0.1 times metres.
                centered = np.linalg.norm(gap[:2]) <= .0004 and abs(gap[2]) < .0009
                action[3] = float(lo[3] if centered else hi[3])
            return action

        with tempfile.TemporaryDirectory() as tmp, patch.object(DDPG, "act", request_open_while_lifting):
            baseline, restored, free = [Path(tmp) / s for s in ("baseline", "restored", "free")]
            horizon, check_step = 24, 15
            options = ["--seed", "42", "--aligned-start-probability", "1", "--batch-size", "4",
                       "--pick-demo-probability", "1", "--device", "cuda:0",
                       "--buffer-size", "64", "--her-generation-episodes", "0", "--episode-horizon", str(horizon),
                       "--max-her-fraction", ".8", "--her-pick-keep-probability", "0",
                       "--her-place-generation-episodes", "1"]
            for path, chance, steps in ((baseline, 1, check_step), (restored, 1, 4), (free, 0, check_step)):
                main(["--out", str(path), "--steps", str(steps), "--aligned-hold-closed-probability", str(chance),
                      *options])
            expected = load_resume(baseline, "DDPG")
            unforced = load_resume(free, "DDPG")
            handoff = expected["scene"]["handoff_step"]  # Number of guided XYZ steps before the policy closes.
            self.assertGreater(handoff, 4)
            self.assertLess(handoff + 1, check_step)
            during_approach = load_resume(restored, "DDPG")
            self.assertTrue(during_approach["scene"]["approach_active"])
            self.assertIsNone(during_approach["scene"]["handoff_step"])
            self.assertFalse(during_approach["scene"]["hold_closed_selected"])
            self.assertTrue(np.all(during_approach["replay"]["columns"][1][:, 3] >= 0.))
            main(["--resume", str(restored), "--steps", str(handoff + 1)])
            just_grasped = load_resume(restored, "DDPG")
            self.assertEqual(just_grasped["scene"]["handoff_step"], handoff)
            self.assertFalse(just_grasped["scene"]["approach_active"])
            self.assertTrue(just_grasped["scene"]["force_hold_active"])
            self.assertTrue(just_grasped["scene"]["obs"]["holding"][0])
            self.assertEqual(just_grasped["progress"]["forced_hold_steps"], 0)
            self.assertEqual(len(just_grasped["replay"]["demo_slots"]), handoff)
            self.assertLess(just_grasped["scene"]["resume_actions"][handoff][3], 0.)
            main(["--resume", str(restored), "--steps", str(check_step)])
            resumed = load_resume(restored, "DDPG")
            self.assertEqual(expected["scene"]["start_kind"], "assisted")
            self.assertEqual(expected["progress"]["forced_hold_steps"], check_step - handoff - 1)
            self.assertEqual(unforced["progress"]["forced_hold_steps"], 0)
            self.assertFalse(unforced["scene"]["hold_closed_selected"])
            first_carry = handoff + 1
            self.assertGreater(unforced["scene"]["resume_actions"][first_carry][3], 0.)
            self.assertLess(expected["scene"]["resume_actions"][first_carry][3], 0.)
            np.testing.assert_array_equal(expected["scene"]["resume_actions"][first_carry][:3],
                                          unforced["scene"]["resume_actions"][first_carry][:3])
            for column, duplicate in zip(expected["replay"]["columns"], resumed["replay"]["columns"]):
                np.testing.assert_array_equal(column, duplicate)
            for name in ("real_fifo", "demo_slots", "priorities"):
                np.testing.assert_array_equal(expected["replay"][name], resumed["replay"][name])
            for name in ("actor", "critic", "target_actor", "target_critic"):
                torch.testing.assert_close(expected["agent"][name], resumed["agent"][name], rtol=0., atol=0.)
            np.testing.assert_array_equal(resumed["replay"]["columns"][1], resumed["scene"]["resume_actions"])
            for (start, action, end), (other_start, other_action, other_end) in zip(
                    expected["scene"]["episode"], resumed["scene"]["episode"]):
                self.assertNotIn("_carry_substeps", start)
                np.testing.assert_array_equal(start["episode_progress"], other_start["episode_progress"])
                self.assertAlmostEqual(float(end["episode_progress"][0]) - float(start["episode_progress"][0]), 1 / horizon)
                np.testing.assert_array_equal(action, other_action)
                self.assertEqual(bool(start["holding"][0]), bool(end["_carry_substeps"]))
                self.assertEqual(len(end["_carry_substeps"]), len(other_end["_carry_substeps"]))
                for (elapsed, obs, valid), (other_elapsed, other_obs, other_valid) in zip(
                        end["_carry_substeps"], other_end["_carry_substeps"]):
                    self.assertEqual((elapsed, valid), (other_elapsed, other_valid))
                    for key in obs:
                        np.testing.assert_array_equal(obs[key], other_obs[key])
            self.assertEqual(json.loads((baseline / "status.json").read_text()),
                             json.loads((restored / "status.json").read_text()))
            main(["--resume", str(restored), "--steps", str(horizon)])
            report = json.loads((restored / "her_episodes.jsonl").read_text())
            row = json.loads((restored / "progress.jsonl").read_text())
            self.assertTrue(row["forced_hold_executed"])
            self.assertEqual(row["forced_hold_steps"], horizon - handoff - 1)
            label = format_episode(row, horizon)
            self.assertEqual(len(label.splitlines()), 1)
            self.assertEqual(row["episode_group"], "forced")
            self.assertIn("forced timeout", label)
            self.assertEqual(row["group_totals"]["forced"]["episodes"], 1)
            self.assertEqual(row["recent_100"]["grasp_rate"], 1.)
            self.assertEqual(row["recent_100"]["natural_episodes"], 0)
            self.assertEqual(row["group_totals"]["rlfd"]["episodes"], 0)
            self.assertEqual(row["handoff_step"], handoff)
            self.assertEqual(row["episode_her_future_place_generated"], 1)
            self.assertEqual(row["episode_her_future_place_trajectories"], 1)
            self.assertEqual(report["source_steps"], horizon)
            self.assertTrue(report["source_hold_closed_selected"])
            self.assertEqual((report["pick_keep_probability"], report["place_keep_probability"]), (0., 1.))
            placed = [path for path in report["trajectories"]
                      if path["kind"] == "real_carry_future_goal" and path["used_for_training"]]
            self.assertEqual(len(placed), 1)
            self.assertTrue(placed[0]["place"])
            no_place = Path(tmp) / "no_place"
            main(["--out", str(no_place), "--steps", str(handoff + 1), "--seed", "42", "--batch-size", "16",
                  "--buffer-size", "32", "--aligned-start-probability", "1", "--aligned-hold-closed-probability", "1",
                  "--her-pick-keep-probability", "0", "--her-place-keep-probability", "0",
                  "--pick-demo-probability", "1"])
            snapshot = load_resume(no_place, "DDPG")
            self.assertTrue(snapshot["scene"]["obs"]["holding"][0])
            self.assertEqual(snapshot["scene"]["episode"], [])

    @unittest.skipUnless(torch.cuda.is_available(), "DDPG resume requires CUDA")
    def test_older_checkpoints_keep_collection_and_reward_rules_on_each_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            main(["--out", tmp, "--steps", "6", "--batch-size", "16", "--buffer-size", "32",
                  "--episode-horizon", "5", "--aligned-start-probability", "0",
                  "--aligned-hold-closed-probability", "0", "--weight-pick-collision", "0",
                  "--output-activation", "tanh", "--weight-timeout", "20"])
            config = json.loads((path / "config.json").read_text())
            for name in ("her_strategy", "output_activation", "aligned_hold_closed_probability", "protect_her_buffer",
                         "weight_pick_collision", "her_pick_prefixes_per_episode", "her_future_goals_per_carry",
                         "noise_theta", "release_penalty_mode", "her_pick_keep_probability", "her_place_keep_probability",
                         "her_pick_generation_episodes", "her_place_generation_episodes"):
                config.pop(name, None)
            (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            checkpoint = load_resume(path, "DDPG")
            del checkpoint["her_strategy"]
            del checkpoint["output_activation"]
            del checkpoint["progress"]["report_counts_from_step"]
            del checkpoint["progress"]["group_totals"]
            del checkpoint["recent_episodes"]
            progress_log = path / "progress.jsonl"
            first = json.loads(progress_log.read_text(encoding="utf-8"))
            self.assertEqual(first["episode"], 1)
            del first["episode_group"], first["group_totals"], first["recent_100"]
            old_line = (json.dumps(first) + "\n").encode("utf-8")
            progress_log.write_bytes(old_line)
            checkpoint["log_offsets"]["progress"] = len(old_line)
            for group in ("natural", "aligned", "aligned_policy", "demo"):
                del checkpoint["progress"][group]["collision_episodes"]
                del checkpoint["progress"][group]["collision_steps"]
            save_resume(path, "DDPG", checkpoint)
            with patch("goal_relabel_trial.train.generate", return_value=[]) as legacy, \
                    patch("ddpg_goal_relabel.train.finish_ddpg_hindsight") as fresh:
                main(["--resume", tmp, "--steps", "10"])
                main(["--resume", tmp, "--steps", "15"])
            self.assertEqual(legacy.call_count, 2)
            fresh.assert_not_called()
            rows = [json.loads(line) for line in progress_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["episode"] for row in rows], [1, 2, 3])
            self.assertEqual([row["group_totals"]["natural"]["episodes"] for row in rows[1:]], [2, 3])
            self.assertEqual([row["recent_100"]["natural_episodes"] for row in rows[1:]], [2, 3])
            last = rows[-1]
            self.assertEqual(last["report_counts_from_step"], 6)
            self.assertIn("natural timeout", format_episode(last, 15))
            self.assertEqual(load_resume(path, "DDPG")["progress"]["group_totals"], last["group_totals"])
            config = json.loads((path / "config.json").read_text())
            self.assertEqual(config["her_strategy"], "legacy")
            self.assertEqual(config["aligned_hold_closed_probability"], 0.)
            self.assertEqual(config["weight_pick_collision"], 0.)
            self.assertEqual(config["weight_timeout"], 20.)
            self.assertEqual(config["output_activation"], "tanh")
            self.assertEqual(load_resume(path, "DDPG")["output_activation"], "tanh")
            self.assertTrue(config["protect_her_buffer"])
            self.assertEqual(config["release_penalty_mode"], "fall")
            self.assertEqual((config["her_pick_keep_probability"], config["her_place_keep_probability"]), (1., 1.))
            self.assertIsNone(config["her_pick_generation_episodes"])
            self.assertIsNone(config["her_place_generation_episodes"])


if __name__ == "__main__":
    unittest.main()
