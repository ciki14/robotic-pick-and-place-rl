import json
import signal
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR))

from ddpg_goal_relabel.agent import Actor, DDPG, OUNoise, load_actor
from ddpg_goal_relabel.replay import ReplayBuffer
from ddpg_goal_relabel.td3_agent import TD3
from ddpg_goal_relabel.train import main
from goal_relabel_trial.action_bounds import action_bounds
from goal_relabel_trial.synthetic import SyntheticTransition
from goal_relabel_trial.train import ACTION_DIM, STATE_DIM


def grasp_path(last_event):
    def frame(step, width):
        robot = np.zeros(19, dtype=np.float32)
        robot[2] = robot[9] = 0.02
        robot[6] = width
        return {"observation": robot, "object_size": np.full(3, .04, dtype=np.float32),
                "gripper_quat": np.array([0., 0., 0., 1.]),
                "desired_goal": np.array([0., 0., .02], dtype=np.float32), "achieved_goal": robot[7:10].copy(),
                "holding": np.array([step > 0]), "episode_progress": np.array([step / 100], dtype=np.float32)}

    start, held, final = frame(0, .08), frame(1, .04), frame(2, .04)
    close = np.array([0., 0., 0., -.4], dtype=np.float32)
    return [SyntheticTransition("grasp", start, close, held, 10., True, "grasp", .04, 1, False, True),
            SyntheticTransition("place", held, close / 2, final, 20. if last_event == "place" else -20.,
                                True, last_event, .04, 2, last_event == "timeout")]


class ActorRegularizationTests(unittest.TestCase):
    def test_ddpg_and_td3_disable_output_penalty_by_default(self):
        for algorithm in (DDPG, TD3):
            with self.subTest(algorithm=algorithm.__name__):
                agent = algorithm("cpu", .001, .001, .99, .005)
                self.assertEqual(agent.actor_logit_l2, 0.)

    def test_penalty_applies_before_activation_and_uses_replay_weights(self):
        states = torch.zeros(2, STATE_DIM)
        weights = torch.tensor([1., .25])
        for strength in (0., .001):
            agent = DDPG("cpu", .001, .001, .99, .005, actor_logit_l2=strength)
            with torch.no_grad():
                agent.critic.fc4.weight.zero_()
                agent.critic.fc4.bias.fill_(2.)
                agent.actor.fc4.weight.zero_()
                agent.actor.fc4.bias.copy_(torch.tensor([1., 2., -3., -700.]))
            loss = agent._actor_loss(states, weights)
            expected = weights.mean() * (-2. + strength * agent.actor.fc4.bias.square().sum())
            torch.testing.assert_close(loss, expected)
            loss.backward()
            torch.testing.assert_close(agent.actor.fc4.bias.grad, 2 * strength * weights.mean() * agent.actor.fc4.bias)

    def test_invalid_regularization_is_rejected(self):
        for value in (-.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                DDPG("cpu", .001, .001, .99, .005, actor_logit_l2=value)


class ReplayTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "DDPG resume test requires CUDA")
    def test_interrupted_mid_episode_matches_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, resumed = (Path(tmp) / s for s in ("baseline", "resumed"))
            options = ["--seed", "7", "--batch-size", "32", "--buffer-size", "128",
                       "--her-generation-episodes", "2", "--checkpoint-every", "52", "--pick-demo-probability", "0",
                       "--noise-anneal-steps", "180", "--noise-sigma-end", "0"]
            generate = "ddpg_goal_relabel.hindsight.generate"
            with patch(generate, side_effect=AssertionError("RLfD must not synthesize pick data")):
                main(["--out", str(baseline), "--max-steps", "210", *options])
            sample = OUNoise.sample
            calls = 0

            def interrupt_during_step(noise):
                nonlocal calls
                calls += 1
                if calls == 137:
                    signal.raise_signal(signal.SIGINT)
                return sample(noise)

            with patch.object(OUNoise, "sample", interrupt_during_step), patch(generate, side_effect=AssertionError):
                main(["--out", str(resumed), "--max-steps", "180", *options])
            status = json.loads((resumed / "status.json").read_text())
            self.assertEqual((status["status"], status["steps"]), ("interrupted", 137))
            self.assertTrue(0 < status["noise_sigma"] < .2)
            for name in ("progress.jsonl", "her_episodes.jsonl"):
                with (resumed / name).open("ab") as log:
                    log.write(b"unfinished row after last durable checkpoint")
            with patch(generate, side_effect=AssertionError):
                main(["--resume", str(resumed), "--max-steps", "210"])
            self.assertEqual(json.loads((resumed / "status.json").read_text())["noise_sigma"], 0.)
            self.assertEqual(json.loads((baseline / "status.json").read_text()),
                             json.loads((resumed / "status.json").read_text()))
            for name in ("progress.jsonl", "her_episodes.jsonl"):
                def rows(directory):
                    records = [json.loads(line) for line in (directory / name).read_text().splitlines()]
                    for row in records:
                        row.pop("elapsed_s", None)
                    return records
                self.assertEqual(rows(baseline), rows(resumed))
            original = torch.load(baseline / "final.pt", map_location="cpu", weights_only=True)
            continued = torch.load(resumed / "final.pt", map_location="cpu", weights_only=True)
            for name in ("actor", "critic", "target_actor", "target_critic"):
                for key in original[name]:
                    torch.testing.assert_close(original[name][key], continued[name][key], rtol=0, atol=0)

    def test_only_task_terminals_stop_bootstrapping_and_uniform_replay_is_reproducible(self):
        def replay():
            buf = ReplayBuffer(8, np.random.default_rng(42), max_her_fraction=.8)
            state = np.zeros(STATE_DIM, dtype=np.float32)
            buf.add_real(state, np.zeros(ACTION_DIM), -7., state, True)
            for event in ("place", "timeout"):
                self.assertEqual(buf.add_hindsight([grasp_path(event)]), 2)
            return buf

        buf = replay()
        batch, her_count = buf.sample(128, "cpu")
        repeated, repeated_count = replay().sample(128, "cpu")
        self.assertEqual(her_count, repeated_count)
        for column, duplicate in zip(batch, repeated):
            torch.testing.assert_close(column, duplicate)
        _, _, rewards, _, terminals = batch
        self.assertEqual(set(rewards.tolist()), {-7., 10., 20., -20.})
        self.assertEqual(her_count, int((rewards != -7.).sum()))
        torch.testing.assert_close(terminals, rewards != 10.)

    def test_per_uses_td_errors_for_both_sources_and_replaces_overwritten_priorities(self):
        buf = ReplayBuffer(3, np.random.default_rng(3), alpha=1., epsilon=1., max_her_fraction=.75)
        state = np.zeros(STATE_DIM, dtype=np.float32)
        buf.add_real(state, np.zeros(ACTION_DIM), -4., state, True)
        buf.add_hindsight([grasp_path("place")])
        initial, _, slots, _ = buf.sample_prioritized(128, 0., "cpu")
        real, grasp, place = (slots[initial[2].numpy() == reward][0] for reward in (-4., 10., 20.))
        buf.update_priorities([real, grasp, grasp, place], torch.tensor([0., -7., 4., 1.]))
        batch, her_count, slots, weights = buf.sample_prioritized(10000, 1., "cpu")
        masses = np.empty(3)
        masses[[real, grasp, place]] = [1., 8., 2.]
        np.testing.assert_allclose(np.bincount(slots, minlength=3) / len(slots), masses / masses.sum(), atol=.02)
        np.testing.assert_allclose(weights.numpy(), 1. / masses[slots])
        self.assertEqual(her_count, int((batch[2] != -4.).sum()))
        # Replace all entries with real experience. The evicted priorities must not
        # survive in their slots; new entries start with the same maximum priority.
        for i in range(3):
            buf.add_real(state, np.zeros(ACTION_DIM), i + 1., state, True, grasp_success=i == 0)
        self.assertEqual((len(buf), buf.real_size, buf.her_size), (3, 3, 0))
        batch, her_count, _, weights = buf.sample_prioritized(128, 1., "cpu")
        self.assertEqual(her_count, 0)
        self.assertEqual(set(batch[2].tolist()), {1., 2., 3.})
        torch.testing.assert_close(weights, torch.ones_like(weights))

    def test_only_successes_displace_oldest_complete_her_paths(self):
        buf = ReplayBuffer(8, np.random.default_rng(18), max_her_fraction=.5)
        state, action = np.zeros(STATE_DIM), np.zeros(ACTION_DIM)
        paths = [[replace(t, reward=base + i) for i, t in enumerate(grasp_path("place"))]
                 for base in (10, 20, 30)]

        def check_population(expected_her):
            self.assertEqual(buf.her_size, len(expected_her))
            uniform, uniform_her = buf.sample(512, "cpu")
            prioritized, per_her, _, weights = buf.sample_prioritized(512, 1., "cpu")
            for batch, drawn_her in ((uniform, uniform_her), (prioritized, per_her)):
                rewards = batch[2]
                self.assertEqual(set(rewards[rewards >= 0].tolist()), expected_her)
                self.assertEqual(int((rewards >= 0).sum()), drawn_her)
            torch.testing.assert_close(weights, torch.ones_like(weights))

        for _ in range(4):
            buf.add_real(state, action, -1., state, False)
        self.assertEqual(buf.add_hindsight(paths[:2]), 4)
        for _ in range(10):
            buf.add_real(state, action, -1., state, True)
        check_population({10., 11., 20., 21.})
        self.assertEqual(buf.add_hindsight([paths[2]]), 2)
        check_population({20., 21., 30., 31.})
        buf.add_real(state, action, -2., state, False, grasp_success=True)
        self.assertEqual((len(buf), buf.real_size), (7, 5))
        check_population({30., 31.})

    def test_quota_uses_current_occupancy_and_rejection_preserves_old_paths(self):
        buf = ReplayBuffer(6, np.random.default_rng(10))
        state, action = np.zeros(STATE_DIM), np.zeros(ACTION_DIM)
        path = grasp_path("place")
        buf.add_real(state, action, -1., state, False)
        self.assertEqual(buf.add_hindsight([path[:1]]), 0)
        for _ in range(2):
            buf.add_real(state, action, -1., state, False)
        self.assertEqual(buf.add_hindsight([path[:1]]), 1)
        for _ in range(2):
            buf.add_real(state, action, -1., state, False)
        self.assertEqual(buf.add_hindsight([path]), 0)
        self.assertEqual(buf.add_hindsight([[replace(path[0], event="move", reward=7.)]]), 0)
        self.assertEqual((len(buf), buf.real_size, buf.her_size), (6, 5, 1))
        batch, _ = buf.sample(128, "cpu")
        self.assertEqual(set(batch[2].tolist()), {-1., 10.})

    @unittest.skipUnless(torch.cuda.is_available(), "DDPG integration test requires CUDA")
    def test_per_runs_from_first_update_and_her_generation_stops_at_cutoff(self):
        terminal = grasp_path("place")[-1]
        for obs in (terminal.obs, terminal.next_obs):
            obs["desired_goal"][:2] = .046
        # This first hit is inside the goal radius and over 5 cm from the carry start.
        terminal.next_obs["observation"][[0, 1, 7, 8]] = .04
        terminal.next_obs["achieved_goal"][:2] = .04
        terminal.action[:2] = .8
        for limit, fraction, admitted in ((0, .25, 0), (1, .25, 1), (1, .001, 0)):
            with self.subTest(limit=limit, fraction=fraction), tempfile.TemporaryDirectory() as tmp:
                # Supply the same verified candidate each time the generator is called,
                # independent of whether the initial random policy happens to grasp.
                with patch("ddpg_goal_relabel.hindsight.future_place_paths",
                           return_value=[([terminal], 1, 5, .04)]) as generator, \
                        patch("ddpg_goal_relabel.hindsight.generate", side_effect=AssertionError), \
                        patch.object(ReplayBuffer, "sample_prioritized", autospec=True,
                                     side_effect=ReplayBuffer.sample_prioritized) as per_sample, \
                        patch.object(ReplayBuffer, "update_priorities", autospec=True,
                                     side_effect=ReplayBuffer.update_priorities) as write_priorities:
                    main(["--out", tmp, "--steps", "200", "--her-generation-episodes", str(limit),
                          "--max-her-fraction", str(fraction), "--batch-size", "64", "--seed", "7",
                          "--aligned-start-probability", "0", "--pick-demo-probability", "0"])
                with (Path(tmp) / "her_episodes.jsonl").open(encoding="utf-8") as log:
                    reports = [json.loads(line) for line in log]
                self.assertGreaterEqual(len(reports), 2)
                self.assertEqual(generator.call_count, limit)
                if limit:
                    self.assertEqual(generator.call_args.kwargs["goal_tolerance"], .01)
                for row in reports:
                    self.assertEqual(row["generation_attempted"], row["episode_number"] <= limit)
                    self.assertEqual(row["keep_probability"], float(row["episode_number"] <= limit))
                    self.assertEqual(row["pick_keep_probability"], 0.)
                    self.assertEqual(row["place_keep_probability"], row["keep_probability"])
                    self.assertEqual(row["generated"], row["episode_number"] <= limit)
                    used = sum(path["used_for_training"] for path in row["trajectories"])
                    self.assertEqual(row["training_trajectories"], used)
                    self.assertEqual(used, admitted if row["episode_number"] == 1 else 0)
                with (Path(tmp) / "progress.jsonl").open(encoding="utf-8") as log:
                    episodes = [json.loads(line) for line in log]
                self.assertEqual(episodes[-1]["her_transitions_added"], admitted)
                self.assertEqual(episodes[-1]["her_pick_prefix_transitions"], 0)
                self.assertEqual(episodes[-1]["her_future_place_transitions"], admitted)
                self.assertEqual(episodes[-1]["her_future_place_generated"], limit)
                for episode, report in zip(episodes, reports):
                    for metric in ("her_future_place_generated", "her_future_place_trajectories",
                                   "her_future_place_transitions"):
                        self.assertEqual(episode["episode_" + metric], report[metric])
                self.assertEqual(episodes[0]["episode_her_future_place_generated"], limit)
                self.assertEqual(episodes[0]["episode_her_future_place_trajectories"], admitted)
                self.assertEqual(episodes[1]["episode_her_future_place_generated"], 0)
                self.assertEqual(episodes[-1]["her_draws_this_episode"] > 0, bool(admitted))
                self.assertEqual(episodes[-1]["her_replay_stages"]["placed"], admitted)
                self.assertGreater(episodes[0]["updates"], 0)
                self.assertGreater(episodes[-1]["updates"], episodes[0]["updates"])
                for row in episodes:
                    self.assertEqual(row["replay_mode"], "per")
                    self.assertEqual(row["per_updates"], row["updates"])
                self.assertEqual(per_sample.call_count, episodes[-1]["updates"])
                self.assertEqual(write_priorities.call_count, per_sample.call_count)
                actor = load_actor(Path(tmp) / "final.pt")
                self.assertEqual(actor.goal_tolerance, .01)
                self.assertFalse(actor.actor_use_time)
                self.assertEqual(actor.output_activation, "softsign")
                self.assertEqual((actor.reward_weights.pick_collision, actor.reward_weights.timeout), (1., 25.))
                self.assertEqual(actor.head_geometry, "both")
                self.assertEqual(actor.release_penalty_mode, "gripper_actions")
                self.assertEqual(actor.reward_weights.grasp, 10.)


class NetworkTests(unittest.TestCase):
    def test_softsign_default_and_legacy_tanh_before_action_scaling(self):
        state = torch.zeros(STATE_DIM)
        state[2], state[6] = .01, .004  # Interior wrist position and half-open jaws.
        low, high = action_bounds(state)
        logits = torch.tensor([-12., -2., 2., 12.])
        for kwargs, expected in (({}, "softsign"), ({"output_activation": "tanh"}, "tanh")):
            agent = DDPG("cpu", .001, .001, .99, .01, **kwargs)
            self.assertEqual(agent.target_actor.output_activation, expected)
            actor = agent.actor
            with torch.no_grad():
                actor.fc4.weight.zero_()
                actor.fc4.bias.copy_(logits)
            normalized = actor(state) / ((high - low) / 2)
            if expected == "softsign":
                torch.testing.assert_close(normalized, logits / (1 + logits.abs()))
                normalized.sum().backward()
                torch.testing.assert_close(actor.fc4.bias.grad, 1 / (1 + logits.abs()).square())
            else:
                torch.testing.assert_close(normalized, logits.tanh())

    def test_ddpg_geometry_enters_the_final_layer_including_for_saved_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode, extra_width in (("none", 0), ("position", 6), ("orientation", 6), ("both", 12)):
                with self.subTest(mode=mode):
                    actor = Actor(head_geometry=mode, output_activation="tanh")
                    states = torch.randn(2, STATE_DIM + extra_width)
                    states[:, :STATE_DIM] = 0.
                    captured = []
                    with actor.fc4.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach())):
                        expected = actor(states)
                    hidden = actor.fc3.out_features
                    torch.testing.assert_close(captured[0][0, :hidden], captured[0][1, :hidden])
                    torch.testing.assert_close(captured[0][:, hidden:], states[:, STATE_DIM:])
                    checkpoint = {"algorithm": "DDPG", "actor": actor.state_dict()}
                    if mode != "none":
                        checkpoint["head_geometry"] = mode
                    path = Path(tmp) / "model.pt"
                    torch.save(checkpoint, path)
                    loaded = load_actor(path)
                    self.assertEqual(loaded.output_activation, "tanh")
                    self.assertEqual(loaded.release_penalty_mode, "off_target_release")
                    torch.testing.assert_close(loaded(states), expected, atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "DDPG optimizer test requires CUDA")
    def test_bounded_actions_and_independent_target_updates(self):
        torch.manual_seed(9)
        agent = DDPG("cuda:0", actor_lr=.001, critic_lr=.001, gamma=.99, tau=.1)
        states = torch.rand(12, STATE_DIM, device=agent.device) * .003
        states[::2, 6] = .008  # encoded fully open aperture
        states[1::2, 6] = 0.
        lows, highs = action_bounds(states)
        observations = states.cpu().numpy()
        np.testing.assert_array_equal(agent.act(observations), agent.act(observations))
        for sign, bound in ((-1, lows), (1, highs)):
            actions = agent.act(observations, np.full((len(states), ACTION_DIM), sign * 100.))
            np.testing.assert_allclose(actions, bound.cpu().numpy(), atol=1e-7)

        targets = (agent.target_actor, agent.target_critic)
        online = (agent.actor, agent.critic)
        old_targets = [[p.detach().clone() for p in net.parameters()] for net in targets]
        for source, target in zip(online, targets):
            for a, b in zip(source.parameters(), target.parameters()):
                self.assertNotEqual(a.data_ptr(), b.data_ptr())
                self.assertFalse(b.requires_grad)
                torch.testing.assert_close(a, b)

        actions = agent.actor(states).detach()
        rewards = torch.linspace(-1., 1., len(states), device=agent.device)
        ended = rewards < 0
        losses = agent.update((states, actions, rewards, states.roll(1, 0), ended))
        self.assertTrue(np.isfinite(losses).all())
        for source, target, old in zip(online, targets, old_targets):
            self.assertTrue(any(not torch.equal(p, before) for p, before in zip(source.parameters(), old)))
            for a, b, before in zip(source.parameters(), target.parameters(), old):
                torch.testing.assert_close(b, torch.lerp(before, a.detach(), agent.tau))


if __name__ == "__main__":
    unittest.main()
