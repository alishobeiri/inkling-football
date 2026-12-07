"""Compare verified match results and observed possession outcomes on paired fixtures."""
import json
import sys

from compare_box_edge_levels import eligible
from compare_possession_routes import OUT, SEEDS
from match_store import save


def decide(stage):
    totals = {}
    possession = {}
    rows = {}
    for level, seeds in SEEDS[stage].items():
        for directory in sorted((OUT / stage / level).iterdir()):
            if not directory.is_dir():
                continue
            score = json.loads((directory / "summary.json").read_text())
            tracked = json.loads((directory / "possession.json").read_text())
            assert len(seeds) == tracked["matches"] == len(score["scores"])
            mode = directory.name
            totals.setdefault(mode, {})[level] = score
            m = possession.setdefault(mode, {})[level] = tracked["metrics"]
            rows.setdefault(level, {})[mode] = dict(
                matches=len(seeds), wins=score["wins"], clean_wins=score["clean_wins"],
                goals_for=score["goals_for"], goals_against=score["goals_against"],
                own_half_turnovers=m["own_half_losses"], backwards_passes_completed=m["backward_completed"],
                retained_five_seconds=m["retained5"], completed_passes_observed_five_seconds=m["observed5"],
                central_cross_receipts=m.get("central_cross_receipts",0), goals_from_crosses=m.get("cross_goals",0),
            )
    promoted = []
    for mode, scores in totals.items():
        if mode == "usual" or not eligible(scores, totals["usual"]):
            continue
        hard = possession[mode]["hard"]
        if mode in ("aim_through", "single_turn") and hard["own_half_losses"] > possession["usual"]["hard"]["own_half_losses"]:
            continue
        if mode == "aim_through" and hard["backward_completed"] <= possession["combined"]["hard"]["backward_completed"]:
            continue
        promoted.append(mode)
    save(OUT / (stage + "-decision.json"), dict(results=rows, passed=promoted, seeds=SEEDS[stage]))
    print(json.dumps(dict(results=rows, passed=promoted), indent=2))


if __name__ == "__main__":
    decide(sys.argv[1])
