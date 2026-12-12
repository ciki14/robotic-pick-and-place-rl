"""Console summaries built from the same real-episode records as progress.jsonl."""

import os
import sys


FUTURE_PLACE_METRICS = (
    "her_future_place_generated", "her_future_place_trajectories", "her_future_place_transitions",
)


def configure_cli_output():
    """Keep redirected Chinese progress readable on Windows without changing notebook streams."""
    if (sys.platform == "win32" and not os.getenv("PYTHONIOENCODING")
            and hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty()):
        sys.stdout.reconfigure(encoding="utf-8")


def future_place_totals(counts):
    return {name: counts.get(name, 0) for name in FUTURE_PLACE_METRICS}


def count_collisions(totals, steps):
    """Keep elapsed collision steps separate from the number of affected episodes."""
    totals["collision_episodes"] = totals.get("collision_episodes", 0) + int(steps > 0)
    totals["collision_steps"] = totals.get("collision_steps", 0) + steps


def _policy_rates(totals):
    episodes = totals["episodes"]
    if not episodes:
        return "--"
    return f"{totals['grasped'] / episodes:.1%}/{totals['placed'] / episodes:.1%}"


def format_episode(row, max_steps):
    """Keep the live display compact. Full per-episode diagnostics stay in progress.jsonl."""
    natural = _policy_rates(row["natural_totals"])
    assisted = _policy_rates(row["aligned_policy_totals"])
    source = "自然" if row["start_kind"] == "natural" else "辅助"
    outcome = "成功" if row["events"]["placed"] else ("超时" if row["timeout"] else "截断")
    if row["pick_demo_selected"] and "handoff_step" not in row:
        source = "示范"
    elif row["pick_demo_selected"] and row["handoff_step"] is None:
        source, outcome = "示范", "未交接"
    sigma = f" | σ{row['noise_sigma']:.3f}" if "noise_sigma" in row else ""
    return (f"[{row['steps']}/{max_steps}] E{row['episode']} {source}{outcome} | "
            f"累计抓/放 自然 {natural} 辅助 {assisted}{sigma}")
