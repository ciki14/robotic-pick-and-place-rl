import io
import json
import math
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddpg_goal_relabel import train
from ddpg_goal_relabel.agent import OUNoise
from goal_relabel_trial.training_resume import save_resume


def parsed(*argv):
    with patch.object(train, "train") as trainer:
        train.main(list(argv))
    trainer.assert_called_once()
    return trainer.call_args.args[0]


class ExplorationScheduleTests(unittest.TestCase):
    def test_cosine_uses_completed_environment_steps_and_clamps_at_the_end(self):
        args = SimpleNamespace(noise_sigma=.2, noise_sigma_end=.03, noise_anneal_steps=100)
        expected = {0: .2, 25: .03 + .085 * (1 + math.sqrt(.5)), 50: .115, 100: .03, 101: .03}
        for step, sigma in expected.items():
            with self.subTest(step=step):
                self.assertAlmostEqual(train.exploration_sigma(args, step), sigma)
        args.noise_anneal_steps = 0
        self.assertEqual(train.exploration_sigma(args, 1000), .2)

    def test_scaled_output_keeps_raw_ou_state_and_rng_across_a_checkpoint(self):
        args = SimpleNamespace(noise_sigma=.2, noise_sigma_end=0., noise_anneal_steps=4)
        reference = OUNoise(23, sigma=.2)
        running = OUNoise(23, sigma=.2)
        for step in range(7):
            if step == 2:
                resumed = OUNoise(901, sigma=.2)
                resumed.state[:] = running.state
                resumed.rng.bit_generator.state = running.rng.bit_generator.state
                running = resumed
            sigma = train.exploration_sigma(args, step)
            raw = reference.sample()
            scaled = running.scaled_sample(sigma)
            np.testing.assert_array_equal(reference.state, running.state)
            np.testing.assert_allclose(scaled, raw * (sigma / args.noise_sigma), atol=1e-8)
            if step >= args.noise_anneal_steps:
                np.testing.assert_array_equal(scaled, np.zeros_like(raw))
        silent = OUNoise(23, sigma=0.)
        np.testing.assert_array_equal(silent.scaled_sample(0.), np.zeros_like(silent.state))

    def test_cli_defaults_start_aliases_and_disabled_exploration(self):
        with TemporaryDirectory() as tmp:
            defaults = parsed("--out", tmp)
            self.assertEqual((defaults.noise_sigma, defaults.noise_sigma_end, defaults.noise_anneal_steps),
                             (.2, .03, min(600_000, train.MAX_TRAINING_STEPS * 3 // 4)))
            self.assertFalse(defaults.actor_use_time)
            for name in ("--noise-sigma", "--noise-sigma-start"):
                with self.subTest(name=name):
                    self.assertEqual(parsed("--out", tmp, name, ".4").noise_sigma, .4)
            args = parsed("--out", tmp, "--noise-sigma", "0")
            for step in (0, 100, args.noise_anneal_steps):
                self.assertEqual(train.exploration_sigma(args, step), 0.)

    def test_cli_rejects_increasing_or_negative_noise_schedules(self):
        with TemporaryDirectory() as tmp:
            for options in (("--noise-sigma-end", ".21"), ("--noise-sigma-start", "-.1"),
                            ("--noise-sigma-end", "-.01"), ("--noise-anneal-steps", "-1")):
                with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parsed("--out", tmp, *options)

    def test_goal_tolerance_for_fresh_and_legacy_runs(self):
        with TemporaryDirectory() as tmp:
            self.assertEqual(parsed("--out", tmp).goal_tolerance, .01)
            self.assertEqual(parsed("--out", tmp, "--goal-tolerance", ".02").goal_tolerance, .02)
            for value in ("0", "nan", "inf", "-1"):
                with self.subTest(value=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parsed("--out", tmp, "--goal-tolerance", value)
            config = Path(tmp) / "config.json"
            config.write_text(json.dumps({"algorithm": "DDPG"}), encoding="utf-8")
            save_resume(Path(tmp), "DDPG", {})
            self.assertEqual(parsed("--resume", tmp).goal_tolerance, .05)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parsed("--resume", tmp, "--goal-tolerance", ".01")
            config.write_text(json.dumps({"algorithm": "DDPG", "goal_tolerance": .01}), encoding="utf-8")
            self.assertEqual(parsed("--resume", tmp).goal_tolerance, .01)

    def test_historical_fixed_noise_is_retained_unless_explicitly_overridden(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps({"algorithm": "DDPG", "noise_sigma": .36}),
                                                   encoding="utf-8")
            save_resume(Path(tmp), "DDPG", {})
            fixed = parsed("--resume", tmp)
            self.assertTrue(fixed.actor_use_time)
            self.assertEqual(train.exploration_sigma(fixed, 700_000), .36)
            updated = parsed("--resume", tmp, "--noise-sigma-end", ".04", "--noise-anneal-steps", "40")
            self.assertAlmostEqual(train.exploration_sigma(updated, 20), .2)
            self.assertAlmostEqual(train.exploration_sigma(updated, 40), .04)


if __name__ == "__main__":
    unittest.main()
