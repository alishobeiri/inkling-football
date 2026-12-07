"""Test whether a deliberate return pass or cross reaches its target when Inkling holds its aim."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys

from compare_dribble_pursuit import play
from compare_possession_routes import OUT, SEEDS
from delivery_aim import SYSTEM, briefing
from escape_touch import briefing as escape_briefing
from match_store import save
from possession_routes import SYSTEM as ROUTE_SYSTEM
from sampling_protocol import MENU_SUFFIX


def main(stage, feature="delivery_aim"):
    design = dict(
        seeds=SEEDS, route_system=ROUTE_SYSTEM + MENU_SUFFIX, system=SYSTEM + MENU_SUFFIX,
        parent="combined", arm="aim_through",
        criterion="For promotion require more actual backward receipts than combined on hard, no additional own-half turnovers versus usual, and the existing hard and medium match gate. Repeat on the reserved seeds before promotion.",
    )
    name = "delivery-aim"
    reader = briefing
    extra = dict(route_system=design["route_system"])
    if feature == "escape_touch":
        name = "single-turn"
        reader = escape_briefing
        extra = {}
        design = dict(seeds=SEEDS, parent="combined", arm="single_turn", system=ROUTE_SYSTEM + MENU_SUFFIX,
                      criterion="Allow one escape turn per continuous possession in buildup (x <= 0.40), followed by an immediate safe return pass if the target stays open. In attack, look for the cross. Require the existing hard and medium match gate and no additional own-half losses on hard. Confirm on reserved seeds.")
    path = OUT / (name + "-design.json")
    if path.exists():
        assert json.loads(path.read_text()) == design
    else:
        save(path, design)
    if stage == "design":
        return
    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {
            pool.submit(play, OUT / stage / level / design["arm"], level, "combined", seeds,
                        feature, reader, design["system"], extra): level
            for level, seeds in SEEDS[stage].items()
        }
        for job in as_completed(jobs):
            level = jobs[job]
            results[level] = job.result()
            print(level, {k: results[level][k] for k in ("wins", "clean_wins", "goals_for", "goals_against")}, flush=True)
    save(OUT / (stage + "-" + name + ".json"), results)


if __name__ == "__main__":
    main(*sys.argv[1:])
