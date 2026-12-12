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


def _policy_counts(totals):
    return "/".join(str(totals.get(key, 0)) for key in ("grasped", "collision_episodes", "placed", "episodes"))


def _episode_source(row):
    if row["pick_demo_selected"]:
        prefix = f"RLfD {row['episode_demo_steps']}步"
        if "handoff_step" in row:
            return prefix + (" -> aligned" if row["handoff_step"] is not None else " (未交接)")
        return prefix + " (旧版抓取示范)"
    return "aligned" if row["start_kind"] == "aligned" else "自然"


def _future_summary(row):
    if "her_place_keep_probability" not in row:
        return f"旧版 HER 累计入池 {row['her_transitions_added']}步"
    generated = row["episode_her_future_place_generated"]
    admitted = row["episode_her_future_place_trajectories"]
    steps = row["episode_her_future_place_transitions"]
    current = (f"本回合生成 {generated}条 入池 {admitted}条({steps}步)"
               if row["her_place_keep_probability"] else "本回合关闭")
    prefix = "累计" if row["report_counts_from_step"] else f"累计生成 {row['her_future_place_generated']}条 "
    total = f"{prefix}入池 {row['her_future_place_trajectories']}条({row['her_future_place_transitions']}步)"
    return f"future HER {current} | {total}"


def format_episode(row, max_steps):
    """One print per episode, with separate denominators for policy outcomes and scripted approaches."""
    outcome = "放置成功" if row["events"]["placed"] else ("超时" if row["timeout"] else "截断")
    if row["forced_hold_steps"]:
        forced = f"已执行 {row['forced_hold_steps']}步"
    elif row["hold_closed_selected"]:
        forced = "已选中但未执行"
    else:
        forced = "未触发"
    natural = _policy_counts(row["natural_totals"])
    aligned = _policy_counts(row["aligned_policy_totals"])
    if "handoff_step" in row:
        demo = (f"RLfD 交接/碰撞/尝试 {row['approach_handoffs']}/"
                f"{row['demo_totals'].get('collision_episodes', 0)}/{row['pick_demo_attempts']}"
                f" (概率 {row['aligned_start_probability']:.1%})")
    elif row["pick_demo_attempts"]:
        demo = f"RLfD 旧版抓取/尝试 {row['pick_demo_successes']}/{row['pick_demo_attempts']}"
    else:
        demo = f"旧版 pick HER 入池 {row['her_pick_prefix_trajectories']}条"
    buf = row["replay"]
    size = buf["real_transitions"] + buf["her_transitions"]
    lines = [
        f"[{row['steps']}/{max_steps} 步] 第{row['episode']}回合 | {_episode_source(row)} | {outcome} | "
        f"回报 {row['episode_return']:.2f} | 强制闭爪 {forced}",
        f"  本回合 抓取 {row['grasp_events']}次 松手扣罚 {row['drop_events']}次 "
        f"碰撞 {row['collision_steps']}步(扣{row['collision_cost']:.2f}分) | "
        f"累计抓取/松手扣罚 {row['total_grasp_events']}/{row['total_drop_events']}次",
        f"  累计 抓取/碰撞/放置/回合  自然 {natural}  aligned {aligned} | {demo}",
        f"  {_future_summary(row)} | PER 池 {size}步 示范/HER {buf['demo_transitions']}/{buf['her_transitions']}步"
        f"(HER {buf['her_fraction']:.1%}) 本回合抽样 {row['demo_draws_this_episode']}/{row['her_draws_this_episode']}次",
    ]
    if "noise_sigma" in row:
        lines[0] += f" | OU σ {row['noise_sigma']:.4f}"
    if row["report_counts_from_step"]:
        lines[2] += f" (碰撞从第{row['report_counts_from_step'] + 1}步统计)"
    return "\n".join(lines)
