import argparse
from contextlib import closing
import json
from pathlib import Path
import random
import signal
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from object_observation import make_env
from train import Scene
import training_resume as resume


class TrainingResumeTests(unittest.TestCase):
    def test_reconstruct_second_episode_after_a_different_contact_history(self):
        rng = np.random.default_rng(42)
        with closing(make_env()) as first, closing(make_env()) as second:
            live = Scene(first, 123, 1)
            for _ in range(60):
                first.step(np.array([0., 0., -1., -.2], dtype=np.float32))
            live.reset()
            for _ in range(37):
                action = rng.uniform(-1, 1, 4).astype(np.float32)
                live.obs, *_ = first.step(action)
                live.resume_actions.append(action)
                live.measure(live.obs)
            saved = resume.scene_state(live)
            restored = Scene(second, 123, 1)
            resume.restore_scene(restored, saved)
            self.assertEqual(second.episode_steps, first.episode_steps)
            self.assertEqual(restored.next_seed, live.next_seed)
            for _ in range(10):
                action = rng.uniform(-1, 1, 4).astype(np.float32)
                a, reward, terminated, truncated, info = first.step(action)
                b, other_reward, other_terminated, other_truncated, other_info = second.step(action)
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key])
                self.assertEqual((reward, terminated, truncated, info["collision"]),
                                 (other_reward, other_terminated, other_truncated, other_info["collision"]))

    def test_log_and_checkpoint_rollback_to_the_last_complete_write(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "episodes.jsonl"
            with resume.open_run_log(path) as log:
                log.write('{"episode":"甲"}\n')
                committed = resume.log_offset(log)
                resume.save_resume(directory, "DDPG", {"steps": 17, "offset": committed})
                log.write('{"partial":')
            with patch.object(torch, "save", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    resume.save_resume(directory, "DDPG", {"steps": 18})
            checkpoint = resume.load_resume(directory, "DDPG")
            self.assertEqual(checkpoint["steps"], 17)
            with self.assertRaises(ValueError):
                resume.open_run_log(path, committed - 1)
            with resume.open_run_log(path, checkpoint["offset"]) as log:
                log.write('{"episode":2}\n')
            self.assertEqual([json.loads(s)["episode"] for s in path.read_text("utf-8").splitlines()], ["甲", 2])
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                resume.load_resume(directory, "PPO")
            resume.save_resume(directory, "DDPG", {"her_object_start": "other_branch"})
            with self.assertRaisesRegex(ValueError, "branch"):
                resume.load_resume(directory, "DDPG")

    def test_resume_uses_saved_hyperparameters_and_accepts_a_larger_budget(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--resume", type=Path)
        parser.add_argument("--out", type=Path)
        parser.add_argument("--max-steps", "--steps", dest="steps", type=int, default=400)
        parser.add_argument("--synthetic", action=argparse.BooleanOptionalAction, default=True)
        parser.add_argument("--seed", type=int, default=40)
        parser.add_argument("--aligned-start-probability", type=float, default=.5)
        parser.add_argument("--weight-drop", type=float, default=15.)
        parser.add_argument("--weight-pick-collision", type=float, default=5.)
        parser.add_argument("--aligned-hold-closed-probability", type=float, default=.5)
        parser.add_argument("--protect-her-buffer", action=argparse.BooleanOptionalAction, default=True)
        parser.add_argument("--protect-demo-buffer", action=argparse.BooleanOptionalAction, default=True)
        parser.set_defaults(release_penalty_mode="off_target_release")
        parser.add_argument("--her-pick-keep-probability", type=float, default=1.)
        parser.add_argument("--her-pick-filter-jitter", action=argparse.BooleanOptionalAction, default=True)
        parser.add_argument("--pick-demo-probability", type=float, default=.1)
        parser.add_argument("--pick-demo-max-grasps", type=int, default=10)
        parser.add_argument("--her-place-generation-episodes", type=int)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "config.json").write_text(json.dumps({"algorithm": "DDPG", "steps": 41,
                "seed": 7, "synthetic": False, "out": "a moved directory"}), encoding="utf-8")
            resume.save_resume(directory, "DDPG", {})
            args = resume.parse_run_args(parser, ["--resume", tmp], "DDPG")
            self.assertEqual((args.steps, args.seed, args.synthetic, args.out), (41, 7, False, directory.resolve()))
            self.assertEqual(args.aligned_start_probability, 0.)
            self.assertIsNone(args.weight_drop)
            self.assertEqual((args.weight_pick_collision, args.aligned_hold_closed_probability,
                              args.protect_her_buffer), (0., 0., True))
            self.assertFalse(args.protect_demo_buffer)
            opted_in = resume.parse_run_args(parser, ["--resume", tmp, "--protect-demo-buffer"], "DDPG")
            self.assertTrue(opted_in.protect_demo_buffer)
            self.assertEqual(args.release_penalty_mode, "fall")
            self.assertEqual(args.her_pick_keep_probability, 1.)
            self.assertFalse(args.her_pick_filter_jitter)
            self.assertEqual((args.pick_demo_probability, args.pick_demo_max_grasps), (0., 0))
            self.assertIsNone(args.her_place_generation_episodes)
            args = resume.parse_run_args(parser, ["--resume", tmp, "--max-steps", "51"], "DDPG")
            self.assertEqual(args.steps, 51)
            with patch.object(parser, "error", side_effect=ValueError) as error, self.assertRaises(ValueError):
                resume.parse_run_args(parser, ["--resume", tmp, "--seed", "8"], "DDPG")
            self.assertIn("--seed", error.call_args.args[0])

            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            config.update(protect_demo_buffer=True, protect_her_buffer=False)
            (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
            args = resume.parse_run_args(parser, ["--resume", tmp], "DDPG")
            self.assertTrue(args.protect_demo_buffer)
            self.assertFalse(args.protect_her_buffer)
            args = resume.parse_run_args(parser, ["--resume", tmp, "--no-protect-demo-buffer"], "DDPG")
            self.assertFalse(args.protect_demo_buffer)
            self.assertFalse(args.protect_her_buffer)

    def test_rng_and_interrupt_handler_are_restored(self):
        state = resume.capture_rng("cpu")
        try:
            first = (random.random(), np.random.random(), torch.rand(3))
            resume.restore_rng(state, "cpu")
            self.assertEqual(random.random(), first[0])
            self.assertEqual(np.random.random(), first[1])
            torch.testing.assert_close(torch.rand(3), first[2], rtol=0, atol=0)
        finally:
            resume.restore_rng(state, "cpu")
        original = signal.getsignal(signal.SIGINT)
        with resume.interrupted() as stop:
            handler = signal.getsignal(signal.SIGINT)
            if handler is original:
                self.skipTest("Test process ignores SIGINT")
            handler(signal.SIGINT, None)
            self.assertTrue(stop.requested)
            with self.assertRaises(KeyboardInterrupt):
                handler(signal.SIGINT, None)
        self.assertIs(signal.getsignal(signal.SIGINT), original)
