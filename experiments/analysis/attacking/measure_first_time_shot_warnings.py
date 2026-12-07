"""Check the projected shooter against future control and recorded scoring contacts."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from time import sleep

from hard_evals import check, read, signature, verified_game
from match_store import save
from read_a_possible_first_time_shot import opening
from trace_first_control_in_our_box import FIXTURES, OUT as PARENT


OUT = PARENT / "loose-ball-shot-warning"


def inspect_game(path):
    seed = int(path.stem[6:])
    game = verified_game(path.parent, seed)
    states = [row["state"] for row in game["decisions"]] + [game["final_state"]]
    memory, offers = {}, []
    for tick,state in enumerate(states[:-1]):
        if state["score"][1]:
            break
        warning = opening(memory, tick, state)
        if warning is None:
            continue
        end = tick
        next_control = None
        goal = False
        for step,after in enumerate(states[tick+1:tick+51],1):
            if after["score"] != state["score"] or after["mode"] != "normal":
                goal = after["score"][1] > state["score"][1]
                break
            if after["possession"][0] >= 0:
                next_control = dict(owner=after["possession"],step=step)
                break
            end = tick+step
        offers.append(dict(tick=tick, loose_through=end, warning=warning, next_control=next_control,
                           goal_before_control=goal, full_second=tick+10 < len(states)))
    return dict(seed=seed, trace=signature(path), offers=offers)


def attribute(games, kicks):
    by_seed = {g["seed"]:g for g in games}
    rows = []
    for r in kicks["records"]:
        k = r["last_deliberate_kick"]
        if not k or k["team"] != 1 or k["action"] not in ("shot","header") or k["owner"][0] != -1:
            continue
        g = by_seed[r["seed"]]
        check(g["trace"] == r["source"], "Kick and warning traces differ")
        before = [v for v in g["offers"] if v["tick"] <= k["tick"] <= v["loose_through"]]
        matching = [v for v in before if v["warning"]["receiver"] == k["shirt"]]
        prior = [c for c in r["contacts"] if c["ms"] < k["ms"]]
        rows.append(dict(seed=r["seed"], shot=k["tick"], shooter=k["shirt"], inside=k["inside"],
                         preceding_touch_by_different_player=(prior[-1]["team"],prior[-1]["shirt"])!=(1,k["shirt"]) if prior else None,
                         any_warning=bool(before), matched_tick=matching[-1]["tick"] if matching else None))
    leads = [(r["shot"]-r["matched_tick"])/10 for r in rows if r["matched_tick"] is not None]
    return dict(loose_at_shot=len(rows), warning_on_same_flight=sum(r["any_warning"] for r in rows),
                named_shooter=len(leads), named_before_contact=sum(t>0 for t in leads),
                median_seconds_before_contact=median(leads) if leads else None, cases=rows)


def main():
    OUT.mkdir(exist_ok=True)
    source = read(FIXTURES)
    stamp = dict(cue=signature(Path(opening.__code__.co_filename)), sources=signature(FIXTURES),
                 evaluation=signature(Path(__file__)))
    dest = OUT / "all-warnings.json"
    if dest.exists():
        evidence = read(dest)
        check(evidence["hashes"] == stamp, "Warning definition changed")
        games = evidence["games"]
    else:
        with ProcessPoolExecutor(3) as pool:
            games = list(pool.map(inspect_game, map(Path,source["fixtures"])))
        stats = Counter()
        for g in games:
            for offer in g["offers"]:
                first = offer["next_control"]
                correct = first and first["step"] <= 10 and first["owner"] == [1,offer["warning"]["receiver"]]
                stats.update(alerts=1, full_second=int(offer["full_second"]),
                             predicted_controls_in_one_second=int(offer["full_second"] and bool(correct)),
                             goals_before_next_control=int(offer["goal_before_control"]))
        save(dest,dict(hashes=stamp,stats=stats,games=games))
        print(stats,flush=True)
    kicks = PARENT / "no-entry-kicks/results.json"
    while not kicks.exists():
        sleep(15)
    result = attribute(games, read(kicks))
    save(OUT/"attributed-kicks.json", dict(warnings=signature(dest),source=signature(kicks),**result))
    print({k:v for k,v in result.items() if k!="cases"},flush=True)


if __name__ == "__main__":
    main()
