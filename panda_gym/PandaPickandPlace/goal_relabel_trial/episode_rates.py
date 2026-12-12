"""Rolling success rates over completed physical episodes, in completion order."""

import json
from collections import deque


class RecentEpisodes:
    def __init__(self, outcomes=()):
        self.outcomes = deque(outcomes, maxlen=100)

    def add(self, grasped, placed, natural):
        self.outcomes.append((bool(grasped), bool(placed), bool(natural)))

    def snapshot(self):
        return list(self.outcomes)

    def restore_log(self, path):
        """Recover old checkpoints after the training log has been trimmed to its saved offset."""
        self.outcomes.clear()
        with path.open("rb") as stream:
            for line in deque(stream, maxlen=self.outcomes.maxlen):
                row = json.loads(line)
                natural = row.get("start_kind", "natural") == "natural"
                if "events" in row:
                    natural = (natural and not row.get("pick_demo_selected")
                               and not row.get("forced_hold_steps", row.get("forced_hold_executed")))
                    self.add(row["events"]["grasped"], row["events"]["placed"], natural)
                else:
                    self.add(row["legal_grasp"], row["place"], natural)

    def summary(self):
        n = len(self.outcomes)
        natural = [outcome for outcome in self.outcomes if outcome[2]]
        return {
            "episodes": n,
            "grasp_rate": sum(g for g, _, _ in self.outcomes) / n if n else None,
            "place_rate": sum(p for _, p, _ in self.outcomes) / n if n else None,
            "natural_episodes": len(natural),
            "natural_grasp_rate": sum(g for g, _, _ in natural) / len(natural) if natural else None,
            "natural_place_rate": sum(p for _, p, _ in natural) / len(natural) if natural else None,
        }


def format_prefix(episodes, steps, max_steps):
    """Reserve enough digits for the entire run, including changes in episode length."""
    width = max(7, len(str(max_steps)))
    return f"Episode {episodes:<{width}} [{steps:>{width}}/{max_steps:>{width}}]"


def format_recent(summary):
    """Use one denominator for each grasp/place pair, including during warm-up."""
    if summary is None:
        return ""

    def pair(prefix):
        grasp, place = summary[prefix + "grasp_rate"], summary[prefix + "place_rate"]
        return f"{grasp:.2f}/{place:.2f}" if grasp is not None else "  --/  --"

    return (f" | last {summary['episodes']:3d} grasp/place {pair('')}"
            f" natural[{summary['natural_episodes']:3d}] {pair('natural_')}")
