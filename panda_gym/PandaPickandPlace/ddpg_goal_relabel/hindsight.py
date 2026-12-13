"""DDPG hindsight from a verified pick prefix or a physically recorded carry."""

import json
from functools import partial

import numpy as np

from ddpg_goal_relabel.pick_motion import has_pick_jitter
from ddpg_goal_relabel.reporting import future_place_totals
from goal_relabel_trial.reward_rules import DEFAULT_WEIGHTS, reward_for_step
from goal_relabel_trial.synthetic import GOAL_HEIGHT_RANGE, GOAL_RADIUS, SPAWN_HALF_SIDE, SyntheticTransition, generate
from goal_relabel_trial.train import hindsight_episode_report, record_hindsight, record_skipped_hindsight


# A tighter placement tolerance must not make tiny carries useful HER examples.
MIN_CARRY_DISTANCE = 0.05


def _real_carries(episode, start_step):
    """Yield physically continuous holding segments and their observed grasp step, if available."""
    grasp_step = None
    carry = []
    for step, (before, action, after) in enumerate(episode, start_step + 1):
        lost = after.get("_grip_lost") or after.get("_drop_event")
        complete = (before["holding"][0] and after["holding"][0]
                    and after.get("_carry_continuous", False) and after.get("_carry_substeps")
                    and not lost and not after.get("_collision"))
        if complete:
            carry.append((step, before, action, after))
        if not complete or after.get("_terminated") or after.get("_truncated"):
            if carry:
                yield grasp_step, carry
            carry = []
            grasp_step = None
        if (after.get("_grasp_event") and not before["holding"][0] and after["holding"][0]
                and not (after.get("_collision") or lost or after.get("_terminated") or after.get("_truncated"))):
            grasp_step = step
    if carry:
        yield grasp_step, carry


def _with_goal(frame, goal):
    # Private donor metadata includes substep samples; never nest it in replay observations.
    return {key: (goal if key == "desired_goal" else value).copy()
            for key, value in frame.items() if not key.startswith("_")}


def _relabel_carry(carry, goal, first_hit, reward_type, weights):
    hit_step, hit_time, hit_frame = first_hit
    path = []
    for step, before, action, after in carry:
        placed = step == hit_step
        elapsed, final = (hit_time, hit_frame) if placed else (after["_step_duration"], after)
        distance = np.linalg.norm(final["achieved_goal"] - goal) if reward_type == "dense" else None
        reward = reward_for_step(action, elapsed, placed=placed, distance=distance, weights=weights)
        path.append(SyntheticTransition(
            "place", _with_goal(before, goal), action.copy(), _with_goal(final, goal),
            reward, placed, "place" if placed else "move", elapsed, step,
            timed_out=False, starts_trajectory=not path))
        if placed:
            return path
    raise ValueError("A future achieved goal must have a supported hit in its source carry.")


def _ends_at_release(episode, carry, start_step):
    step, _, _, last = carry[-1]
    next_index = step - start_step
    if next_index >= len(episode) or last.get("_terminated") or last.get("_truncated"):
        return False
    before, _, after = episode[next_index]
    return bool(before["holding"][0] and (
        after.get("_grip_lost") or after.get("_drop_event") or not after["holding"][0]
        or any(not frame["holding"][0] for _, frame, _ in after.get("_carry_substeps", ()))))


def _ordered_goals(candidates, preferred, rng, max_goals, measured_place_goal):
    if preferred is not None:
        step, elapsed, frame = preferred
        box = frame["achieved_goal"]
        if candidates.pop(tuple(box), None) is not None:
            yield step, elapsed, box
    if candidates:
        distinct = list(candidates.values())
        # A near-start first hit may disqualify a candidate. Keep drawing until
        # the quota is filled or every distinct candidate has been tried.
        count = len(distinct) if measured_place_goal else min(max_goals, len(distinct))
        for index in rng.choice(len(distinct), size=count, replace=False):
            yield distinct[index]


def future_place_paths(episode, rng, *, reward_type="sparse", weights=DEFAULT_WEIGHTS, start_step=0,
                       max_goals=1, measured_place_goal=True, goal_tolerance=GOAL_RADIUS):
    """Relabel distinct achieved goals per uninterrupted carry up to their first loaded hit."""
    if not 0 < goal_tolerance < np.inf:
        raise ValueError("Goal tolerance must be positive and finite.")
    min_goal_distance = max(MIN_CARRY_DISTANCE, goal_tolerance)
    if max_goals == 0:
        return
    for grasp_step, carry in _real_carries(episode, start_step):
        initial = carry[0][1]
        start = initial["achieved_goal"]
        z_min = float(initial["object_size"][2]) / 2
        candidates = {}
        supported = []
        for step, _, _, after in carry:
            for elapsed, frame, eligible in after["_carry_substeps"]:
                if not (eligible and frame["holding"][0]):
                    continue
                supported.append((step, elapsed, frame))
                box = frame["achieved_goal"]
                if (np.all(np.abs(box[:2]) <= SPAWN_HALF_SIDE)
                        and z_min <= box[2] <= z_min + GOAL_HEIGHT_RANGE
                        and np.linalg.norm(box - start) > min_goal_distance
                        and not np.array_equal(box, initial["desired_goal"])):
                    candidates.setdefault(tuple(box), (step, elapsed, box))
        if not candidates:
            continue
        positions = np.stack([frame["achieved_goal"] for _, _, frame in supported])
        preferred = supported[-1] if measured_place_goal and _ends_at_release(episode, carry, start_step) else None
        admitted = 0
        for step, elapsed, goal in _ordered_goals(candidates, preferred, rng, max_goals, measured_place_goal):
            # A later sample cannot rescue a first supported hit too close to the start.
            hit = supported[np.flatnonzero(np.linalg.norm(positions - goal, axis=1) < goal_tolerance)[0]]
            if measured_place_goal and np.linalg.norm(hit[2]["achieved_goal"] - start) < MIN_CARRY_DISTANCE:
                continue
            path = _relabel_carry(carry, goal, hit, reward_type, weights)
            yield path, grasp_step, step, elapsed
            admitted += 1
            if admitted >= max_goals:
                break


def _future_stage_steps(path):
    origin = path[0].obs["achieved_goal"]
    stages = {"placed": path[-1].episode_step}
    for item in path:
        delta = item.next_obs["achieved_goal"] - origin
        if delta[2] >= .02:
            stages.setdefault("lifted", item.episode_step)
        if np.linalg.norm(delta[:2]) >= .02:
            stages.setdefault("carried", item.episode_step)
    return stages


def stage_keep_probabilities(args, episode_number):
    """Effective probabilities for this one-based real episode, including stage budgets."""
    def effective(probability, cutoff, budget):
        limit = args.her_generation_episodes if cutoff is None else cutoff
        if not args.synthetic or not budget or episode_number > limit:
            return 0.0
        return args.her_keep_probability * probability

    return (effective(args.her_pick_keep_probability, args.her_pick_generation_episodes,
                      args.her_pick_prefixes_per_episode),
            effective(args.her_place_keep_probability, args.her_place_generation_episodes,
                      args.her_future_goals_per_carry))


def pick_jitter_stats(checked=0, rejected=0):
    """Only physically verified pick candidates tested by the filter enter the denominator."""
    return {"her_pick_jitter_checked": checked, "her_pick_jitter_rejected": rejected,
            "her_pick_jitter_rejection_rate": rejected / checked if checked else None}


def finish_ddpg_hindsight(scene, completed, args, counts, log, *, episode_number, pick_keep, place_keep, replay,
                          measured_place_goal=True):
    """Apply the DDPG generation cutoff and quota to each complete pick or real-carry path."""
    demo_selected = getattr(scene, "pick_demo_selected", getattr(scene, "start_kind", None) == "demo")
    previous_place_counts = future_place_totals(counts)
    counts.update(previous_place_counts)
    if not (pick_keep or place_keep):
        record_skipped_hindsight(scene, completed, episode_number, counts, log,
                                 source_pick_demo_selected=demo_selected,
                                 pick_keep_probability=pick_keep, place_keep_probability=place_keep,
                                 her_pick_prefix_trajectories=0, her_pick_prefix_transitions=0,
                                 **dict.fromkeys(previous_place_counts, 0), **pick_jitter_stats())
        return 0
    pick_seed, select_seed, future_seed = np.random.SeedSequence(scene.seed).spawn(3)
    selector = np.random.default_rng(select_seed)
    diagnostics = {}
    items = []
    if pick_keep:
        reject_prefix = None
        if args.her_pick_filter_jitter:
            reject_prefix = partial(has_pick_jitter, window_steps=args.her_pick_jitter_window_steps,
                                    min_excursion=args.her_pick_jitter_min_excursion,
                                    max_net_ratio=args.her_pick_jitter_max_net_ratio)
        items = generate(scene.episode, np.random.default_rng(pick_seed),
                         max_grasps=args.her_pick_prefixes_per_episode, max_place_steps=0,
                         reward_type=args.reward, weights=args.weights, bounded_actions=True, diagnostics=diagnostics,
                         reject_pick_prefix=reject_prefix,
                         episode_start_step=scene.episode_start_step,
                         episode_horizon=scene.env.episode_horizon - scene.episode_start_step)
        if not items and not diagnostics:
            diagnostics["no_candidate"] = 1
    selected, skipped, over_quota = [], [], []
    admitted = record_hindsight(selected, items, counts, diagnostics, keep_probability=pick_keep,
                                selection_rng=selector, skipped_paths=skipped, bounded_actions=True,
                                admit_path=replay.add_hindsight_path, quota_skipped_paths=over_quota)
    written = len(admitted)
    checked, rejected = diagnostics.get("pick_jitter_checked", 0), diagnostics.get("pick_jitter", 0)
    counts["her_pick_jitter_checked"] = counts.get("her_pick_jitter_checked", 0) + checked
    counts["her_pick_jitter_rejected"] = counts.get("her_pick_jitter_rejected", 0) + rejected
    counts["her_pick_prefix_transitions"] = counts.get("her_pick_prefix_transitions", 0) + written
    counts["her_pick_prefix_trajectories"] = counts.get("her_pick_prefix_trajectories", 0) + len(selected)
    report = None
    if log is not None:
        report = hindsight_episode_report(scene, admitted, diagnostics, skipped_paths=skipped,
                                          quota_skipped_paths=over_quota)
        for trajectory in report["trajectories"]:
            trajectory["kind"] = "pick_prefix"
        report["rejected_candidates"]["pick_jitter"] = rejected
        report.update(her_pick_prefix_trajectories=len(selected), her_pick_prefix_transitions=written,
                      **pick_jitter_stats(checked, rejected))
        report.update(completed_at_policy_step=completed, episode_number=episode_number,
                      keep_probability=args.her_keep_probability, pick_keep_probability=pick_keep,
                      place_keep_probability=place_keep, generation_attempted=True,
                      source_start_kind=getattr(scene, "start_kind", "natural"),
                      source_pick_demo_selected=demo_selected,
                      source_aligned_start_probability=getattr(scene, "start_probability", 0.0),
                      source_hold_closed_selected=getattr(scene, "hold_closed_selected", False))

    has_output = bool(selected or skipped or over_quota)
    future_paths = (future_place_paths(scene.episode, np.random.default_rng(future_seed), reward_type=args.reward,
                                      weights=args.weights, start_step=scene.episode_start_step,
                                      max_goals=args.her_future_goals_per_carry,
                                      goal_tolerance=getattr(args, "goal_tolerance", GOAL_RADIUS),
                                      measured_place_goal=measured_place_goal) if place_keep else ())
    for path, grasp_step, goal_step, goal_time in future_paths:
        counts["her_future_place_generated"] += 1
        stages = _future_stage_steps(path)
        cap_rejections = replay.her_paths_rejected_by_cap
        if place_keep < 1 and selector.random() >= place_keep:
            admission = "schedule"
            counts["her_schedule_skipped"] += 1
        elif not replay.add_future_place_path(path, measured_place_goal=measured_place_goal):
            if cap_rejections == replay.her_paths_rejected_by_cap:
                counts["her_rejected_unverified"] += 1
                if report is not None:
                    report["rejected_candidates"]["unverified"] += 1
                continue
            admission = "buffer_quota"
            counts["her_replay_quota_skipped"] += 1
        else:
            admission = "admitted"
            written += len(path)
            counts["her_trajectories"] += 1
            counts["fake_place"] += len(path)
            counts["fake_place_success"] += 1
            counts["her_future_place_transitions"] += len(path)
            counts["her_future_place_trajectories"] += 1
            for stage in stages:
                counts[f"her_ppo_{stage}_trajectories"] += 1
        counts["her_eligible_trajectories"] += 1
        if not has_output:
            # record_hindsight counted this source once using only its pick candidates.
            counts["her_sources_without_output"] -= 1
            counts["her_sources_with_output"] += 1
            has_output = True
        if report is not None:
            first, last = path[0].obs, path[-1]
            key = {"admitted": "training_trajectories", "schedule": "schedule_skipped",
                   "buffer_quota": "replay_quota_skipped"}[admission]
            report[key] += 1
            report["trajectories"].append({
                "kind": "real_carry_future_goal", "used_for_training": admission == "admitted",
                "admission": admission, "transitions": len(path), "stage_steps": stages,
                "source_grasp_step": grasp_step, "source_carry_start_step": path[0].episode_step,
                "goal_source_step": goal_step,
                "goal_source_elapsed_s": float(goal_time), "first_hit_elapsed_s": float(last.elapsed_s),
                "initial_hand_xyz": first["observation"][:3].tolist(),
                "initial_box_xyz": first["achieved_goal"].tolist(), "goal_xyz": first["desired_goal"].tolist(),
                "goal_displacement_m": float(np.linalg.norm(first["desired_goal"] - first["achieved_goal"])),
                "first_hit_displacement_m": float(np.linalg.norm(last.next_obs["achieved_goal"] - first["achieved_goal"])),
                "last_event": last.event, "last_reward": float(last.reward),
                "grasp": False, "place": True, "timeout": False, "task_terminated": True,
            })
    if report is not None:
        report.update({key: counts[key] - previous for key, previous in previous_place_counts.items()})
        report["generated"] |= bool(report["her_future_place_generated"])
        log.write(json.dumps(report, allow_nan=False) + "\n")
    return written
