"""Estimate an own-half turnover at the moment of a pass request, including failed kicks."""
from concurrent.futures import ProcessPoolExecutor
from math import dist, hypot
from pathlib import Path

import numpy as np

from compare_clean_defenses import frozen_json
from fit_clean_win_value import fit, probability
from fit_crowded_regain_warning import fixtures as earlier_games
from hard_evals import TRIALS, check, read, signature
from match_store import load_match, save
from offside_attempt import initial_request
from onside_passing import POWER
from passing_targets import held_key
from replay_box_entry_choices import fixtures
from short_pass_projection import UNIT, projected, ranked_receivers
from shot_preparation import M, metres
from wing_outlet_context import clearance


OUT = TRIALS / "reconciling-outlet-risk-with-possession-v1"
BUTTONS = ("p", "l", "h")
HORIZON = 40
BASE = 9


def eligible(s, key):
    return key in BUTTONS and s["mode"] == "normal" and s["possession"] == [0, s["active"]] and s["ball"][0] < 0


def observations(rows, i, key):
    s = rows[i]["state"]
    n = s["active"]
    ball = metres(s["ball"])
    vx, vy = metres(s["ours_direction"][n])
    side = 1 if ball[1] >= 0 else -1
    heading = held_key(s)
    aim = heading
    if aim is None:
        aim = max(UNIT, key=lambda k: vx*UNIT[k][0] + vy*UNIT[k][1]) if hypot(vx, vy) > .04 else "6"
    opponents = [j for j, on in enumerate(s["theirs_active"]) if on]
    now = [metres(s["theirs"][j]) for j in opponents]
    later = [projected(s, "theirs", j, 5) for j in opponents]
    near = min(dist(ball, p) for p in now)
    x = [ball[0], abs(ball[1]), float(n == 0), float(n in (1, 2, 3, 4)), float(key == "h"),
         float(key == "l"), near, min(near, 4), hypot(vx, vy)]
    assert len(x) == BASE
    same_shirt, same_heading = 0, 0
    for t in range(i-1, max(-1, i-16), -1):
        q = rows[t]["state"]
        if q["mode"] != "normal" or q["score"] != s["score"] or q["possession"] != [0, n]:
            break
        same_shirt += 1
        if same_heading == same_shirt-1 and held_key(q) == heading:
            same_heading += 1
    ux, uy = UNIT[aim]
    future = projected(s, "ours", n, 5)
    closest = min(dist(future, p) for p in later)
    x += [int(heading is not None), ux, uy*side, vx*ux+vy*uy, near-closest,
          closest, min(closest, 3), sum(dist(ball, p) < 7 for p in now), same_shirt,
          same_heading, int("sprint" in s["sticky"]), int("dribble" in s["sticky"]),
          dist(ball, metres(s["ours"][n])), s["ball"][2], s["steps_left"]/3000,
          max(-3, min(3, s["score"][0]-s["score"][1]))]
    options = ranked_receivers(s, aim, 4, M*POWER[key])
    blocks = []
    for rating, shirt, point in options[:2]:
        length = dist(ball, point)
        marker = min(dist(point, p) for p in later)
        lane = clearance(ball, point, later)
        lead = point[0]-ball[0]
        blocks.append([rating, length, lead, abs(point[1]), marker, lane, marker/max(2, length),
                       lane/max(2, length), int(shirt == 0), max(0, -lead)/(1+marker),
                       min(lane, 3), min(marker, 4), int(point[0] < -M+18 and abs(point[1]) < 15)])
    if len(blocks) < 2:
        return None
    return x + blocks[0] + blocks[1] + [blocks[1][0]-blocks[0][0]]


def outcome(initial, future):
    opponent_run = 0
    receiver_run = 0
    receiver = None
    for step, s in enumerate(future[:HORIZON], 1):
        if s["score"] != initial["score"]:
            return ("loss" if s["score"][1] > initial["score"][1] else "we_scored"), step
        if s["mode"] != "normal":
            return "stoppage", step
        side, shirt = s["possession"]
        opponent_run = opponent_run + 1 if side == 1 and s["ball"][0] < 0 else 0
        if side == 0 and shirt != initial["active"]:
            receiver_run = receiver_run+1 if shirt == receiver else 1
            receiver = shirt
        else:
            receiver, receiver_run = None, 0
        if opponent_run >= 3:
            return "loss", step
        if receiver_run >= 3:
            return "receipt", step
    return "other", HORIZON


def extract(job):
    group, path = job
    dest = OUT / group / path.name
    stamp = signature(path)
    if dest.exists():
        result = read(dest)
        check(result["source"] == stamp, "Outlet tape changed")
        return result["examples"]
    g = load_match(path)
    rows = g["decisions"]
    states = [r["state"] for r in rows] + [g["final_state"]]
    check(len(rows) == 3001 and read(path.parent / "settings.json")["scenario"] == "11_vs_11_hard_stochastic",
          "Expected complete Hard match")
    cases = []
    for t, row in enumerate(rows[:-HORIZON]):
        s, key = row["state"], row["reply"]
        if not eligible(s, key) or not initial_request(rows, t):
            continue
        x = observations(rows, t, key)
        if x is None:
            continue
        result, delay = outcome(s, states[t+1:t+HORIZON+1])
        cases.append(dict(seed=g["seed"], tick=t, key=key, keeper=s["active"] == 0,
                          result=result, delay=delay, x=x))
    save(dest, dict(source=stamp, examples=cases))
    return cases


def assess(x, y, model, cut):
    p = probability(x, model)
    high = p >= cut
    wins = np.sort(p[y == 0])
    lo = np.searchsorted(wins, p[y == 1], "left")
    hi = np.searchsorted(wins, p[y == 1], "right")
    return dict(requests=len(y), losses=int(y.sum()), forecast=float(p.mean()),
                brier=float(np.mean((p-y)**2)), auc=float(((lo+hi)/2).mean()/len(wins)) if len(wins) and y.sum() else None,
                warnings=int(high.sum()), losses_warned=int(y[high].sum()), losses_elsewhere=int(y[~high].sum()))


def main():
    earlier = earlier_games()
    current = fixtures()
    groups = dict(train=earlier["train"], tune=earlier["tune"], earlier=earlier["held"],
                  public=current["public"], archived=current["archived"])
    names = [p.name for ps in groups.values() for p in ps]
    check(len(names) == len(set(names)) == 340, "Training, tuning and independent games must be disjoint")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json", dict(code=signature(Path(__file__)), groups={k:[p.name for p in v] for k,v in groups.items()},
        method="Predict a conceded goal or three consecutive ticks of opponent possession in our half within four seconds "
        "of an open-play pass request, before another teammate settles the ball for three ticks or play stops. Include "
        "keepers, failed kicks and all three passes. Fit on 120 earlier complete Hard matches, select regularization "
        "and the top-quartile warning threshold on 40 others. Test independently on 80 earlier, 40 public and 60 archived "
        "fixtures. Require lower Brier than location, pressure and pass type, and greater loss frequency warned than "
        "unwarned in each group. The follow-up is a paired action comparison before any full-match claim."))
    heads = {}
    reports = {}
    with ProcessPoolExecutor(3) as pool:
        for group, paths in groups.items():
            (OUT/group).mkdir(exist_ok=True)
            cases = [e for part in pool.map(extract, [(group,p) for p in paths]) for e in part]
            x = np.asarray([e["x"] for e in cases])
            y = np.asarray([e["result"] == "loss" for e in cases], dtype=int)
            if group == "train":
                candidates = {label:[fit(x,y,dim,v) for v in (10,60,180,500)]
                              for label,dim in (("field",BASE),("passing",x.shape[1]))}
                continue
            if group == "tune":
                for label, options in candidates.items():
                    h = min(options, key=lambda m: assess(x,y,m,1.)["brier"])
                    heads[label] = dict(model=h, cut=float(np.quantile(probability(x,h),.75)))
                frozen_json(OUT/"estimates.json",heads)
            scores = {k:assess(x,y,v["model"],v["cut"]) for k,v in heads.items()}
            m = scores["passing"]
            count = m["warnings"]
            scores["qualified"] = bool(m["brier"] < scores["field"]["brier"] and 15 <= count < len(y)
                and m["losses_warned"]/count > m["losses_elsewhere"]/(len(y)-count))
            reports[group] = scores
            save(OUT/(group+"-scorecard.json"),scores)
            print(group, scores, flush=True)
    save(OUT/"decision.json",dict(test_actions=all(reports[g]["qualified"] for g in ("earlier","public","archived"))))


if __name__ == "__main__":
    main()
