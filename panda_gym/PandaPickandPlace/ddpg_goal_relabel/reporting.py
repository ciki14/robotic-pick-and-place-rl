"""Console summaries built from the same real-episode records as progress.jsonl."""

import os
import sys

from goal_relabel_trial.episode_rates import format_prefix, format_recent


FUTURE_PLACE_METRICS = (
    "her_future_place_generated", "her_future_place_trajectories", "her_future_place_transitions",
)


def configure_cli_output():
    """Use UTF-8 for redirected Windows output while respecting explicit stream settings."""
    if (sys.platform == "win32" and not os.getenv("PYTHONIOENCODING")
            and hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty()):
        sys.stdout.reconfigure(encoding="utf-8")


def future_place_totals(counts):
    return {name: counts.get(name, 0) for name in FUTURE_PLACE_METRICS}


def count_collisions(totals, steps):
    """Keep elapsed collision steps separate from the number of affected episodes."""
    totals["collision_episodes"] = totals.get("collision_episodes", 0) + int(steps > 0)
    totals["collision_steps"] = totals.get("collision_steps", 0) + steps


GROUP_LABELS = {"natural": "natural", "rlfd": "RLfD", "forced": "forced"}


def _empty_counts():
    return dict(episodes=0, grasped=0, collision_episodes=0, placed=0)


def new_group_totals():
    return {key: _empty_counts() for key in GROUP_LABELS}


def count_episode(groups, row):
    """Assign the whole episode once, using executed actions rather than the hold draw."""
    if row.get("forced_hold_steps", row.get("forced_hold_executed", False)) > 0:
        key = "forced"
    elif row.get("pick_demo_selected") or row.get("start_kind") in ("assisted", "demo"):
        key = "rlfd"
    elif row.get("start_kind") == "aligned":
        # Historical direct resets had no approach. Keep them out of the three live groups.
        key = "legacy"
        groups.setdefault(key, _empty_counts())
    else:
        key = "natural"
    counts = groups[key]
    counts["episodes"] += 1
    counts["grasped"] += int(row["events"]["grasped"])
    counts["placed"] += int(row["events"]["placed"])
    if "collision_steps" in row:
        counts["collision_episodes"] += int(row["collision_steps"] > 0)
    else:
        counts["unknown_collisions"] = counts.get("unknown_collisions", 0) + 1
    return key


def _policy_counts(label, totals):
    episodes = totals["episodes"]
    collisions = totals["collision_episodes"]
    unknown = totals.get("unknown_collisions", 0)
    if unknown:
        collisions = "?" if unknown == episodes else f">={collisions}"
    return f"{label}[{episodes}] {totals['grasped']}/{collisions}/{totals['placed']}"


def format_episode(row, max_steps):
    """Show the episode outcome and cumulative policy-group counts on one line."""
    counts = " ".join(_policy_counts(label, row["group_totals"][key]) for key, label in GROUP_LABELS.items())
    source = GROUP_LABELS.get(row["episode_group"], "legacy")
    outcome = "placed" if row["events"]["placed"] else ("timeout" if row["timeout"] else "truncated")
    if row["episode_group"] == "rlfd" and "handoff_step" in row and row["handoff_step"] is None:
        outcome = "no handoff"
    prefix = format_prefix(row["episode"], row["steps"], max_steps)
    result = f"{source} {outcome}"
    noise = f"{row['noise_sigma']:.3f}" if "noise_sigma" in row else "--"
    recent = format_recent(row.get("recent_100"))
    # Put the variable-width lifetime counts last so they cannot move any separator.
    return (f"{prefix} {result:<17} | OU {noise:>5}{recent} | "
            f"grasp/collision/place {counts}")
