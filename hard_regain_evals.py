"""Trace what happens after a controlled own-half regain on verified Hard fixtures."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path

from hard_evals import TRIALS, check, identity, read, signature, verified_game
from match_store import save
from shot_preparation import metres


def phase(score):
    if score == [0, 0]:
        return "scoreless"
    if score[1] == 0:
        return "clean_lead"
    return "after_conceding"


def sequence(states, start):
    """Times are absolute native ticks. Stop the possession at its first loss or stoppage."""
    opening = states[start]
    winner = opening["possession"][1]
    streak = 0
    teammate = None
    record = dict(secure_outlet=None, receiver=None, exit=None, lost=None, loss_in_own_half=None,
                  conceded_after_loss=None, stopped=None)
    for tick in range(start + 1, start + 81):
        s = states[tick]
        if s["score"] != opening["score"] or s["mode"] != "normal":
            record["stopped"] = tick
            break
        side, shirt = s["possession"]
        if side == 1:
            record["lost"] = tick
            record["loss_in_own_half"] = s["ball"][0] < 0
            # Only credit this turnover with the subsequent attack up to the horizon.
            for j in range(tick + 1, start + 81):
                z = states[j]
                if z["score"] != opening["score"]:
                    if z["score"][1] > opening["score"][1]:
                        record["conceded_after_loss"] = j
                    break
                if z["mode"] != "normal" or z["possession"][0] == 0:
                    break
            break
        if side == 0 and s["ball"][0] >= 0 and record["exit"] is None:
            record["exit"] = tick
        if side == 0 and shirt != winner:
            streak = streak + 1 if shirt == teammate else 1
            teammate = shirt
            if streak == 3 and record["secure_outlet"] is None:
                record.update(secure_outlet=tick, receiver=shirt)
        else:
            teammate, streak = None, 0
    return record


def fixtures_events(game):
    rows = game["decisions"]
    states = [r["state"] for r in rows] + [game["final_state"]]
    events = []
    censored = Counter()
    previous_team = None
    last_their_tick = None
    last_ours = None
    restart = None
    first = None
    for t, s in enumerate(states):
        if t and s["score"] != states[t-1]["score"]:
            if first is None:
                first = dict(tick=t, team="ours" if s["score"][0] else "theirs",
                             last_own_control=last_ours, prior_restart=restart)
            previous_team, last_ours = None, None
        if s["mode"] != "normal":
            previous_team, last_ours = None, None
            restart = dict(tick=t, mode=s["mode"])
            continue
        side, shirt = s["possession"]
        if side < 0:
            continue
        if (side == 0 and previous_team == 1 and t-last_their_tick <= 40 and
                s["active"] == shirt and s["ball"][0] < 0):
            label = phase(s["score"])
            if t+80 >= len(states):
                censored[label] += 1
            else:
                pressure = min((dist(metres(s["ours"][shirt]), metres(p))
                                for p, on in zip(s["theirs"], s["theirs_active"]) if on), default=float("inf"))
                events.append(dict(tick=t, phase=label, score=s["score"], winner=shirt, action=rows[t]["action"],
                                   depth_metres=round(54.4+metres(s["ball"])[0], 2), pressured=pressure<=4,
                                   **sequence(states, t)))
        if side == 1:
            last_their_tick = t
        else:
            last_ours = dict(tick=t, shirt=shirt, own_half=s["ball"][0]<0)
        previous_team = side
    return dict(seed=game["seed"], score=game["score"], opening_goal=first, censored=censored, regains=events)


def summarize(matches):
    rows = [e for m in matches for e in m["regains"]]
    groups = {}
    for name, events in (("all", rows), ("scoreless", [e for e in rows if e["phase"] == "scoreless"]),
                         ("scoreless_pressured", [e for e in rows if e["phase"] == "scoreless" and e["pressured"]]),
                         ("scoreless_unpressured", [e for e in rows if e["phase"] == "scoreless" and not e["pressured"]]),
                         ("clean_lead", [e for e in rows if e["phase"] == "clean_lead"]),
                         ("after_conceding", [e for e in rows if e["phase"] == "after_conceding"])):
        counts = Counter(opportunities=len(events))
        for e in events:
            def by(key, ticks):
                return e[key] is not None and e[key]-e["tick"] <= ticks
            counts.update(secure_outlet_3s=by("secure_outlet", 30), lost_1s=by("lost", 10),
                          lost_3s=by("lost", 30), lost_own_half_3s=by("lost", 30) and e["loss_in_own_half"],
                          lost_before_secure_outlet_3s=by("lost", 30) and e["secure_outlet"] is None,
                          controlled_exit_8s=by("exit", 80), conceded_after_loss_8s=by("conceded_after_loss", 80))
        groups[name] = dict(counts)
    opening = Counter()
    for m in matches:
        o = m["opening_goal"]
        opening[o["team"] if o else "goalless"] += 1
        if o and o["team"] == "theirs":
            last = o["last_own_control"]
            opening["after_last_own_half_control"] += bool(last and last["own_half"])
            opening["after_measured_regain_and_loss_8s"] += any(e["conceded_after_loss"] == o["tick"] for e in m["regains"])
    return dict(matches=len(matches), opening=opening, groups=groups,
                censored=sum((Counter(m["censored"]) for m in matches), Counter()))


def score_file(path):
    game = verified_game(path.parent, int(path.stem[6:]))
    return dict(**fixtures_events(game), trace=str(path), trace_sha256=signature(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=TRIALS/"defender-trailing-ball-v1")
    p.add_argument("--arm", choices=("current", "challenger"), default="current")
    p.add_argument("--archived", type=Path, help="Optional design with an independent fixtures.held list")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    design = read(args.study/"design.json")
    sets = {"public": [args.study/f"screen-{i}"/args.arm/f"match-{s}.json"
                       for i, block in enumerate(design["screen"], 1) for s in block]}
    if args.archived:
        sets["archived"] = [Path(s) for s in read(args.archived)["fixtures"]["held"]]
    paths = [path for group in sets.values() for path in group]
    check(len({p.stem for p in paths}) == len(paths), "Overlapping match seeds")
    profile = identity(args.study/"players"/args.arm)
    check(all(identity(folder) == profile for folder in {p.parent for p in paths}), "Different player profiles")
    dest = args.out or args.study/"regain-sequences"/args.arm
    dest.mkdir(parents=True, exist_ok=True)
    report = dict(profile=profile, evaluator_sha256=signature(Path(__file__)), sets={})
    with ProcessPoolExecutor(2) as pool:
        for name, group in sets.items():
            matches = list(pool.map(score_file, group))
            report["sets"][name] = summarize(matches)
            save(dest/(name+".json"), matches)
            print(name, report["sets"][name], flush=True)
    save(dest/"summary.json", report)


if __name__ == "__main__":
    main()
