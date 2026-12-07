"""Use physical shot contacts and actual possession to find why hard matches stay 0–0."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from match_store import load_match, save
from measure_opening_goal_outcomes import event
from play_first_touch_context import GROUPS, CONFIRM, OUT as PRIOR
from shot_preparation import metres
from test_contact_refresh import OUT
from trace_native_concessions import scan

DEST = OUT / "scoreless-attacks"


def analyze(path):
    game = load_match(path)
    native = scan((path, DEST / "contacts"))
    assert native["score"] == game["score"] and native["seed"] == game["seed"]
    opening = event(game)
    stop = opening["first_frame"]
    rows = game["decisions"]
    shots = sorted({e["tick"] for e in native["touches"] if e["tick"] < stop and e["team"] == 0 and
                    e["action"] == "shot" and e["type"] == "kicked"})
    spells = []
    spell = None
    for t, row in enumerate(rows[:stop]):
        state = row["state"]
        side, shirt = state["possession"]
        if side == 1 or state["mode"] != "normal":
            spell = None
            continue
        if side == 0 and state["active"] == shirt and shirt > 0:
            x, y = metres(state["ours"][shirt])
            inside = x >= 54.4-16.5 and abs(y) <= 20.16
            if inside and spell is None:
                spell = dict(start=t, end=t, shirts=[], central=False, shot_requested=False)
                spells.append(spell)
            if spell and inside:
                if not spell["shirts"] or spell["shirts"][-1] != shirt:
                    spell["shirts"].append(shirt)
                spell["central"] |= x >= 54.4-13 and abs(y) <= 11
        if spell is not None:
            spell["end"] = t
            spell["shot_requested"] |= row["action"] == "shot"
    for spell in spells:
        spell["shot"] = any(spell["start"] <= t <= spell["end"] for t in shots)
    return dict(seed=game["seed"], first=opening["first"], ticks=stop, goals=game["score"], box_attacks=spells,
                shots=shots, counts=dict(games=1, scoreless_ticks=stop, box_attacks=len(spells),
                    box_attacks_with_shot=sum(int(s["shot"]) for s in spells), central_attacks=sum(int(s["central"]) for s in spells),
                    central_attacks_with_shot=sum(int(s["central"] and s["shot"]) for s in spells),
                    shots=len(shots), games_without_shot=not shots, games_without_box_entry=not spells))


def main():
    (DEST / "contacts").mkdir(exist_ok=True, parents=True)
    paths = [PRIOR / group / "coached" / f"match-{seed}.json" for group, seeds in {**GROUPS, **CONFIRM}.items() for seed in seeds]
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(analyze, paths))
    by_first = {}
    for label in ("ours", "theirs", "none"):
        by_first[label] = sum((Counter(x["counts"]) for x in results if x["first"] == label), Counter())
    save(DEST / "report.json", dict(by_first_goal=by_first, games=results))
    print(by_first, flush=True)


if __name__ == "__main__":
    main()
