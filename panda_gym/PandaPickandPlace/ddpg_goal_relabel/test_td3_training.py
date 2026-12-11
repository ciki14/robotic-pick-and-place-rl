import json
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddpg_goal_relabel.agent import load_actor
from ddpg_goal_relabel.mc_calibration import collect_mc_batch
from ddpg_goal_relabel.td3_agent import TD3
from ddpg_goal_relabel.train_td3 import DEFAULTS, main as train_td3
from goal_relabel_trial.training_resume import load_resume, save_resume


@unittest.skipUnless(torch.cuda.is_available(), "TD3 training requires CUDA")
class TD3TrainingTests(unittest.TestCase):
    base = ["--device", "cuda:0", "--no-render", "--episode-horizon", "8",
            "--buffer-size", "40", "--aligned-start-probability", "0", "--seed", "14"]

    def test_mid_episode_resume_matches_continuous_training_across_mc_refresh(self):
        options = [*self.base, "--batch-size", "2", "--mc-warmup-updates", "2",
                   "--mc-refresh-updates", "1", "--mc-refresh-every", "4", "--mc-state-steps", "0",
                   "--mc-train-episodes", "1", "--mc-eval-episodes", "1", "--checkpoint-every", "5"]
        with tempfile.TemporaryDirectory() as tmp:
            uninterrupted, split = Path(tmp) / "continuous", Path(tmp) / "split"
            train_td3([*options, "--out", str(uninterrupted), "--steps", "9"])
            train_td3([*options, "--out", str(split), "--steps", "5"])
            train_td3(["--resume", str(split), "--steps", "9"])

            expected, actual = [load_resume(path, "TD3") for path in (uninterrupted, split)]
            self.assertEqual(expected["progress"]["updates"], actual["progress"]["updates"])
            self.assertGreater(actual["progress"]["updates"], 0)
            for name in ("actor", "critic", "critic2", "target_actor", "target_critic", "target_critic2"):
                for key, tensor in expected["agent"][name].items():
                    torch.testing.assert_close(tensor, actual["agent"][name][key], atol=0, rtol=0)
            for a, b in zip(expected["replay"]["columns"], actual["replay"]["columns"]):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(expected["replay"]["priorities"], actual["replay"]["priorities"])
            for path in (uninterrupted, split):
                with (path / "mc_metrics.jsonl").open(encoding="utf-8") as log:
                    reports = [json.loads(line) for line in log]
                self.assertEqual(len(reports), 3)  # initial fit plus the 4- and 8-step refresh
            actor = load_actor(split / "final.pt")
            for key, tensor in actor.state_dict().items():
                torch.testing.assert_close(tensor, actual["agent"]["actor"][key], atol=0, rtol=0)

    def test_interrupt_during_calibration_resumes_missing_seeds(self):
        options = [*self.base, "--batch-size", "2", "--mc-warmup-updates", "2", "--mc-state-steps", "0",
                   "--mc-train-episodes", "1", "--mc-eval-episodes", "1", "--mc-refresh-every", "0"]
        stop = SimpleNamespace(requested=False)

        def finish_one_seed(*args, **kwargs):
            batch = collect_mc_batch(*args, **kwargs)
            stop.requested = True
            return batch

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with patch("ddpg_goal_relabel.train.interrupted", return_value=nullcontext(stop)), \
                    patch("ddpg_goal_relabel.mc_calibration.collect_mc_batch", side_effect=finish_one_seed):
                train_td3([*options, "--out", tmp, "--steps", "2"])
            snapshot = load_resume(path, "TD3")
            self.assertEqual(snapshot["steps"], 0)
            self.assertEqual(len(snapshot["mc"]["pending"]["fit"]), 1)
            self.assertEqual((path / "mc_metrics.jsonl").read_text(), "")

            with patch("ddpg_goal_relabel.mc_calibration.collect_mc_batch", wraps=collect_mc_batch) as collect:
                train_td3(["--resume", tmp, "--steps", "2"])
            self.assertEqual(collect.call_count, 1)
            self.assertEqual(load_resume(path, "TD3")["mc"]["updates"], 2)
            self.assertEqual(len((path / "mc_metrics.jsonl").read_text().splitlines()), 1)

    def test_fresh_run_has_new_networks_empty_replay_and_zero_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            stop_before_first_action = nullcontext(SimpleNamespace(requested=True))
            with patch("ddpg_goal_relabel.train.interrupted", return_value=stop_before_first_action):
                train_td3([*self.base, "--batch-size", "16", "--out", tmp, "--steps", "1"])
            snapshot = load_resume(Path(tmp), "TD3")
            self.assertEqual(snapshot["steps"], 0)
            for name in ("steps", "episodes", "updates", "pick_demo_steps", "her_transitions"):
                self.assertEqual(snapshot["progress"][name], 0)
            self.assertEqual(snapshot["agent"]["td_updates"], 0)
            self.assertEqual(snapshot["mc"]["updates"], 0)
            self.assertEqual(snapshot["mc"]["rounds"], 0)
            self.assertIsNone(snapshot["mc"]["pending"])
            self.assertEqual(len(snapshot["replay"]["active"]), 0)
            self.assertEqual(len(snapshot["replay"]["priorities"]), 0)
            self.assertTrue(all(len(column) == 0 for column in snapshot["replay"]["columns"]))

            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(14)
                expected = TD3("cpu", DEFAULTS["actor_lr"], DEFAULTS["critic_lr"], DEFAULTS["gamma"],
                               DEFAULTS["tau"], head_geometry=DEFAULTS["head_geometry"])
            for name in TD3.NETWORKS:
                torch.testing.assert_close(snapshot["agent"][name], getattr(expected, name).state_dict(), rtol=0, atol=0)
            for name in TD3.OPTIMIZERS:
                self.assertEqual(snapshot["agent"][name]["state"], {})

    def test_td3_resume_rejects_ddpg_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text(json.dumps({"algorithm": "DDPG"}), encoding="utf-8")
            save_resume(path, "DDPG", {"steps": 4})
            previous = (path / "training_state.pt").read_bytes()
            message = StringIO()
            with redirect_stderr(message), self.assertRaises(SystemExit):
                train_td3(["--resume", tmp])
            self.assertIn("incompatible with TD3", message.getvalue())
            self.assertEqual((path / "training_state.pt").read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
