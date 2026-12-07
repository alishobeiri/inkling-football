"""Compare two predecision receiver forecasts with the actual native shirt at kick release."""
from collections import Counter

import numpy as np

from audit_pre_receipt_motion import groups
from compare_clean_defenses import frozen_json
from match_store import load_match, save
from native_pass_target import dist as probabilities
from passing_targets import held_key
from player_context import ACTIONS, KEY_TO_ACTION
from play_crowded_warning import read
from probe_first_ground_pass_aim import OUT
from rank_forward_pass_targets import OUT as TARGET, features


def forecasts(rows, tick, heading, nominal, model):
    row = rows[tick]
    s = row["state"]
    if heading != held_key(s):
        sticky = [a for a in s["sticky"] if a not in ACTIONS[1:9]] + [KEY_TO_ACTION[heading]]
        row = dict(row,state=dict(s,sticky=sticky))
    last = [rows[tick-1],row]
    x,mask = features(last,1,nominal)
    norm = np.clip((x-model["mean"])/model["scale"],-5,5)
    odds = probabilities(norm[None],mask[None],model["weights"])[0]
    order = np.argsort(-odds)
    return [int(n) for n in order[:2]],float(odds[order[0]])


def main():
    model = read(TARGET/"model.json")
    frozen_json(OUT/"target-forecast-design.json",dict(
        method="Score only the positions where Inkling actually chose a different heading. Before the decision, use the same observed positions, velocities and previous heading for both arms, with the proposed heading substituted for the alternative. Compare the untouched learned receiver ranker and the geometric receiver that the prompt showed. Conditional on an actual short kick before another player touched within 1.5 seconds, measure the target selected at release. Separately count actual short completions among all changed decisions. Require a higher top-one count on turned kicks in both disjoint replay sets before considering a different prompt. Neither forecast observes later actions or physics."))
    summary = {}
    events = []
    for stage in ("screen","second"):
        totals = {arm:Counter() for arm in ("current","read")}
        for path in groups()[stage]:
            openings = read(OUT/stage/path.name.replace("match-", "seed-"))["records"]
            actual = read(OUT/"physical"/stage/path.name)
            if not any(r["chosen"] != "p" for r in openings):
                continue
            rows = load_match(path)["decisions"]
            for r,c in zip(openings,actual,strict=True):
                assert r["tick"] == c["tick"]
                if r["chosen"] == "p":
                    continue
                for arm,heading,nominal in (("current",held_key(rows[r["tick"]]["state"]),r["tag"]["original_receiver"]),
                                            ("read",r["chosen"],r["tag"]["receiver"])):
                    order,top = forecasts(rows,r["tick"],heading,nominal,model)
                    z = c["arms"][arm]
                    counts = totals[arm]
                    counts["decisions"] += 1
                    if not z["kick"] or z["kick"]["target"] is None:
                        continue
                    target = z["kick"]["target"]
                    n = z["after_kick"]
                    counts.update(kicks=1,geometry_correct=int(nominal==target),
                                  learned_correct=int(order[0]==target),top_two_correct=int(target in order),
                                  completed=int(bool(n and not n["side"])), predicted_high=int(top>=.65),
                                  high_correct=int(top>=.65 and order[0]==target))
                    events.append(dict(group=stage,seed=r["seed"],tick=r["tick"],arm=arm,geometry=nominal,
                                       top_two=order,top_probability=round(top,3),target=target))
        summary[stage] = totals
    better = all(v["read"]["learned_correct"] > v["read"]["geometry_correct"] for v in summary.values())
    save(OUT/"target-forecast.json",dict(groups=summary,improved_in_both=better,events=events))
    print(summary,better,flush=True)


if __name__ == "__main__":
    main()
