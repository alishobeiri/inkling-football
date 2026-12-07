"""Attribute public first concessions to observed physical kicks and trace the preceding delivery."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
from math import dist
from pathlib import Path

from hard_evals import TRIALS, check, read, signature, verified_game
from match_store import save
from shot_preparation import metres


PARENT = TRIALS / "defender-trailing-ball-v1"
OUT = PARENT / "conceded-goal-review"
PASSES = {"short pass", "long pass", "high pass"}


def main(study=PARENT, replay=False):
    output=study/"conceded-goal-review"
    contacts=output/"native-touches"
    if replay:
        from trace_native_concessions import scan
        contacts.mkdir(exist_ok=True,parents=True)
        paths=[f/f"match-{r['seed']}.json" for f in sorted(study.glob("screen-*/challenger"))
               for r in read(f/"verified-decisions.json") if r["score"][1]]
        manifest={str(p):signature(p) for p in paths}
        from compare_clean_defenses import frozen_json
        frozen_json(output/"contact-sources.json",manifest)
        with ProcessPoolExecutor(2) as pool:
            list(pool.map(scan,[(p,contacts) for p in paths]))
    result, counts = [], Counter()
    for folder in sorted(study.glob("screen-*/challenger")):
        for item in read(folder / "verified-decisions.json"):
            if not item["score"][1]:
                continue
            seed = item["seed"]
            path = contacts / f"match-{seed}.json"
            contact = read(path)
            if not contact["conceded"]:
                continue
            game = verified_game(folder, seed)
            rows = game["decisions"]
            check(contact["score"] == game["score"], "Native contact trace has different score")
            t = contact["conceded"][0]
            after = rows[t]["state"] if t < len(rows) else game["final_state"]
            check(rows[t-1]["state"]["score"][1] == 0 and after["score"][1] == 1,
                  "Incorrect first-concession tick")
            touches = [e for e in contact["touches"] if t-15 <= e["tick"] < t]
            deliberate = [e for e in touches if e["type"] == "kicked" and e["action"] in PASSES | {"shot", "header"}]
            last = deliberate[-1] if deliberate else None
            record = dict(seed=seed, goal_tick=t, final_contacts=touches, last_kick=last)
            if last:
                s = rows[last["tick"]]["state"]
                b = metres(s["ball"])
                active_out = [(dist(metres(v), b), j) for j, v in enumerate(s["ours"]) if j and s["ours_active"][j]]
                nearest, n = min(active_out)
                keeper = metres(s["ours"][0])
                record.update(distance_to_goal=round(dist(b, (-54.4, 0)), 1), active=s["active"],
                              nearest_outfielder=n, nearest_outfielder_metres=round(nearest, 1),
                              keeper_depth=round(54.4+keeper[0],1), keeper_to_ball=round(dist(keeper,b),1),
                              keeper_rush_requests_2s=sum(r["action"]=="keeper_rush" for r in
                                                          rows[max(0,last["tick"]-20):last["tick"]+1]))
                counts[f'team {last["team"]} {last["action"]} by #{last["shirt"]}'] += 1
            if last and last["team"] == 1:
                shot = last["tick"]
                earlier = [e for e in contact["touches"] if shot-80 <= e["tick"] < shot and
                           e["type"] == "kicked" and e["action"] in PASSES | {"shot", "header"}]
                e = earlier[-1] if earlier else None
                if e and e["team"] == 1 and e["action"] in PASSES:
                    receiver = next(((i, r["state"]["possession"]) for i, r in enumerate(rows[e["tick"]+1:shot+1], e["tick"]+1)
                                     if r["state"]["possession"][0] >= 0 and r["state"]["possession"] != [1, e["shirt"]]), None)
                    if receiver and receiver[1] == [1, last["shirt"]] and all(
                            r["state"]["mode"] == "normal" and r["state"]["possession"][0] != 0
                            for r in rows[e["tick"]+1:shot+1]):
                        record["pass_to_shooter"] = dict(contact=e, received=receiver[0], shot=shot)
                        counts["pass reached shooter in same play within 8s"] += 1
            result.append(record)
    save(output / "first-concession-kicks.json", dict(first_concessions=len(result), counts=counts, records=result))
    print(len(result), counts)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,default=PARENT)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    main(args.study,args.replay)
