"""Test whether a visible ball in flight identifies a dangerous receiver missed by the wide-pass prompt."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist, hypot
from statistics import median

from compare_clean_defenses import frozen_json
from hard_evals import TRIALS, check, read, verified_game
from match_store import save
from replay_contact_angles_on_fresh_hard_duels import folders as archived
from short_pass_projection import projected
from shot_preparation import metres
from wide_delivery import forecast


PARENT = TRIALS / "defender-trailing-ball-v1"
OUT = PARENT / "incoming-pass-coverage"


def later_forecast(s, kicker, cfg, age):
    import numpy as np
    from opponent_receiver import weights
    from running_ball import encode, predictions, UNCLAIMED
    from wide_delivery import landing_features
    model = weights(cfg["path"], cfg["sha256"])
    x, mask = encode(s, age, kicker)
    probabilities, times = predictions(x, mask, model)
    j = int(probabilities.argmax())
    p = dict(index=j, probability=float(probabilities[j]))
    if j != UNCLAIMED:
        eta = float(times[j])
        pos = metres(s["ours" if j<11 else "theirs"][j%11])
        offset = np.asarray(landing_features(s,j,eta)) @ model["landing"]
        p.update(eta=eta, target=[pos[0]+float(offset[0]), pos[1]+float(offset[1])*(1 if s["ball"][1]>=0 else -1)])
    return p


def opening(rows, i, cfg, age=0):
    start = i-age
    prev, row = rows[start-1]["state"], rows[i]
    s = row["state"]
    side, kicker = prev["possession"]
    if (s["mode"] != "normal" or prev["mode"] != "normal" or prev["score"] != s["score"] or s["score"][1] or
            side != 1 or s["possession"][0] != -1 or row.get("cross_forecast") or s["active"] == 0):
        return
    if age and any(r["state"]["mode"] != "normal" or r["state"]["possession"][0] != -1 or r.get("cross_forecast")
                   for r in rows[start:i]):
        return
    b, velocity = metres(s["ball"]), metres(s["ball_direction"])
    at_release = rows[start]["state"]
    if metres(at_release["ball"])[0] > 20 or hypot(*metres(at_release["ball_direction"])) < 1.2:
        return
    if age:
        pred = later_forecast(s, kicker, cfg, age)
    else:
        pred = forecast(s, {"kicker": kicker}, cfg)
    j = pred["index"]
    if not (11 < j < 22 and j-11 != kicker and pred["probability"] >= .65 and 5 <= pred["eta"] <= 30):
        return
    x, y = pred["target"]
    if not (-55 < x <= -22 and abs(y) <= 22):
        return
    # Compare against geometry on exactly the same alerts and with the same time estimate.
    steps = min(12, pred["eta"])
    arrival = (b[0] + steps * velocity[0], b[1] + steps * velocity[1])
    nearest = min((dist(projected(s, team, shirt, steps), arrival), off + shirt)
                  for team, off in (("ours", 0), ("theirs", 11))
                  for shirt, on in enumerate(s[team + "_active"]) if on and off + shirt != 11 + kicker)[1]
    return dict(tick=i, kicker=kicker, runner=j-11, geometry=nearest, confidence=round(pred["probability"], 4),
                estimated_ticks=round(pred["eta"], 2), predicted_target=[round(x, 2), round(y, 2)])


def one(job):
    folder, seed, *ages = job
    age = ages[0] if ages else 0
    g = verified_game(folder, seed)
    rows = g["decisions"]
    result = []
    for i in range(1+age, len(rows)-30):
        a = opening(rows, i, g["features"]["defend_wide_delivery"], age)
        if not a:
            continue
        actual, delay = None, None
        for j in range(i+1, i+31):
            s = rows[j]["state"]
            if s["mode"] != "normal" or s["score"] != rows[i]["state"]["score"]:
                break
            team, player = s["possession"]
            if team >= 0:
                actual, delay = 11 * team + player, j-i
                break
        result.append(dict(a, seed=seed, actual=actual, observed_ticks=delay))
    return result


def main():
    OUT.mkdir(exist_ok=True)
    groups = {"public": [PARENT / f"screen-{i}" / "challenger" for i in (1, 2)], "separate": archived()["test"]}
    jobs = {k: [(f, r["seed"]) for f in ds for r in read(f / "verified-decisions.json") if r["verified_decisions"] == 3001]
            for k, ds in groups.items()}
    check(len({s for group in jobs.values() for _,s in group}) == 80, "Overlapping or missing Hard fixtures")
    frozen_json(OUT / "design.json", dict(source={k:[s for _,s in group] for k,group in jobs.items()},
        method="Check new alerts during live play only. Require the opponent to have just released a moving ball, "
        "with no ordinary wide-delivery forecast that tick. Use the existing frozen arrival model. Require 65% "
        "confidence, projected arrival in 0.5–3 seconds and inside our central defensive 33 m. Count the first "
        "observed owner within 3 seconds, including interceptions, dead and unresolved balls in the denominator. "
        "Advance only with at least 15 alerts in each set, >=70% correct names, at least ten correct alerts "
        "0.5 s or more before receipt, and at least as many correct names as the geometric comparison in each set."))
    reports = {}
    for phase, work in jobs.items():
        with ProcessPoolExecutor(2) as pool:
            rows = [r for group in pool.map(one, work) for r in group]
        hits = [r for r in rows if r["actual"] == 11 + r["runner"]]
        early = sum(r["observed_ticks"] >= 5 for r in hits)
        near = sum(r["actual"] == r["geometry"] for r in rows)
        reports[phase] = dict(alerts=len(rows), correct=len(hits), early=early, geometry_correct=near,
                              median_lead_seconds=median(r["observed_ticks"] for r in hits)/10 if hits else None,
                              runners=Counter(r["runner"] for r in hits),
                              passed=len(rows)>=15 and len(hits)>=.7*len(rows) and early>=10 and len(hits)>=near)
        save(OUT / f"{phase}.json", rows)
        print(phase, reports[phase], flush=True)
    save(OUT / "results.json", reports)


if __name__ == "__main__":
    main()
