"""Give Inkling paired outcomes for two movements in comparable positions from other games."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import dist
from pathlib import Path
from time import sleep

import numpy as np

from box_entry_footwork_context import SYSTEM, menu
from compare_clean_defenses import frozen_json
from evaluate_inkling import DecisionCache
from expand_defensive_footwork_training import OUT as MORE
from hard_box_cover_evals import lane_cover
from hard_evals import CACHE, check, read, signature
from keeper_support import open_square_pass
from match_store import load_match, save
from passing_targets import held_key
from qualify_inkling import ROOT
from replay_box_entry_choices import fixtures
from replay_defensive_footwork_at_box_entry import OUT as NATIVE
from short_pass_projection import UNIT, projected
from shot_preparation import M, metres
from train_box_entry_footwork import BASE, utility


OUT = NATIVE / "moves-in-similar-games"
MARGINS = (0., .03, .06, .10)
NEIGHBORS = 24


def geometry(s):
    carrier = s["possession"][1]
    actor = s["active"]
    ball = metres(s["theirs"][carrier])
    wing = -1 if ball[1] < 0 else 1
    def coordinates(point):
        return point[0], wing * point[1]
    def relative(team, shirt, t):
        p = projected(s, team, shirt, t)
        q = projected(s, "theirs", carrier, t)
        return coordinates((p[0]-q[0], p[1]-q[1]))
    helpers = [n for n, on in enumerate(s["ours_active"]) if on and n not in (0, actor)]
    helper = min(helpers, key=lambda n: dist(projected(s, "ours", n, 4), projected(s, "theirs", carrier, 4)),
                 default=None)
    hx, hy = relative("ours", helper, 4) if helper is not None else (25., 0.)
    ax, ay = relative("ours", actor, 0)
    fx, fy = relative("ours", actor, 4)
    vx, vy = coordinates(metres(s["theirs_direction"][carrier]))
    ux, uy = coordinates(UNIT.get(held_key(s), (0., 0.)))
    cover = lane_cover(s, carrier)
    return np.clip([(ball[0]+M)/8, abs(ball[1])/8, ax/5, ay/5, (fx-ax)/2, (fy-ay)/2,
                    vx/.45, vy/.45, hx/9, hy/9, ux, uy, "sprint" in s["sticky"],
                    cover == "controlled defender", cover == "teammate only", open_square_pass(s)], -4, 4)


def entries(paths, source):
    result = []
    for path in paths:
        branch = read(source/path.name)
        check(branch["source"] == signature(path), "Different match replay")
        if not branch["events"]:
            continue
        game = load_match(path)
        for event in branch["events"]:
            row = game["decisions"][event["tick"]]
            text, mapping = menu(row["state"], row["reply"])
            check(row["reply"] == event["usual"] and set(mapping.values()) == set(event["arms"]),
                  "Different available controls in native replay")
            usual = next(code for code, key in mapping.items() if key == row["reply"])
            arms = {code: (arm if "5s" in arm else {"5s": arm})
                    for code, key in mapping.items() for arm in [event["arms"][key]]}
            held = held_key(row["state"])
            same = {"5", held}
            if "sprint" in row["state"]["sticky"]:
                same.add("r")
            candidates = [code for code, key in mapping.items() if key in UNIT or key in ("5", "R", "x", "t")]
            # Keep an explicit held-direction or idle button from competing against an equivalent original.
            candidates = [code for code in candidates if code != usual and
                          not (row["reply"] in same and mapping[code] in same) and
                          not (mapping[code] == held and "5" in mapping)]
            result.append(dict(seed=game["seed"], tick=event["tick"], x=geometry(row["state"]), usual=usual,
                               text=text, arms=arms, candidates=candidates))
    return result


def split_bank(rows):
    seeds = sorted({r["seed"] for r in rows}, key=lambda s: sha256(f"footwork match split/{s}".encode()).digest())
    nominate = set(seeds[::2])
    return [[r for r in rows if (r["seed"] in nominate) == first] for first in (True, False)]


def nearest(bank, row, key):
    # Each different kickoff contributes at most one observation for this exact button pair.
    by_seed = {}
    for example in bank:
        if example["seed"] == row["seed"] or not {key, row["usual"]} <= example["arms"].keys():
            continue
        distance = float(np.sum((example["x"]-row["x"])**2))
        previous = by_seed.get(example["seed"])
        if previous is None or (distance, example["tick"]) < previous[:2]:
            by_seed[example["seed"]] = (distance, example["tick"], example)
    return [z[2] for z in sorted(by_seed.values(), key=lambda v: (v[0],v[2]["seed"]))[:NEIGHBORS]]


def evidence(rows, original, alternative, horizon="5s"):
    pairs = [(r["arms"][original][horizon], r["arms"][alternative][horizon]) for r in rows
             if horizon in r["arms"][original] and horizon in r["arms"][alternative]]
    if not pairs:
        return dict(n=0, gain=0.)
    def counts(index):
        outcomes = [p[index] for p in pairs]
        return dict(ga=sum(a["conceded"] for a in outcomes), regains=sum(a["regain"] is not None for a in outcomes))
    gain = sum(utility(b)-utility(a) for a,b in pairs)/len(pairs)
    return dict(n=len(pairs), gain=gain, original=counts(0), alternative=counts(1))


def compare(row, banks, longer):
    original = row["usual"]
    suggestions = []
    for key in row["candidates"]:
        ev = evidence(nearest(banks[0],row,key),original,key)
        if ev["n"] >= 12 and ev["gain"] > 0:
            suggestions.append((ev["gain"],key,ev))
    if not suggestions:
        return
    _, key, nom = max(suggestions)
    independent = nearest(banks[1],row,key)
    confirm = evidence(independent,original,key)
    if confirm["n"] < 12:
        return
    if longer:
        long = evidence(independent,original,key,"12s")
        if long["n"] < 6 or long["gain"] <= 0:
            return
    return dict(key=key, strength=min(nom["gain"],confirm["gain"]), independent=confirm)


def grade(rows, picks, horizon="5s"):
    totals = Counter(cases=0,changed=0,ga=0,gf=0,regains=0,penalties=0)
    for r,k in zip(rows,picks,strict=True):
        if horizon in r["arms"][k]:
            a = r["arms"][k][horizon]
            totals.update(cases=1, changed=int(k!=r["usual"]), ga=int(a["conceded"]), gf=int(a["scored"]),
                          regains=int(a["regain"] is not None), penalties=int(a["penalty"]))
    return dict(totals)


def better(a,b):
    return (a["changed"] >= 3 and a["ga"] <= b["ga"] and a["gf"] >= b["gf"] and
            a["regains"] >= b["regains"] and a["penalties"] <= b["penalties"] and
            (a["ga"] < b["ga"] or a["regains"] > b["regains"]))


def prompt(row, offer):
    original, alternative = row["usual"], offer["key"]
    ev = offer["independent"]
    def description(key, a):
        return f'{key} conceded {a["ga"]} and regained the ball {a["regains"]} times'
    first, second = description(original,ev["original"]), description(alternative,ev["alternative"])
    note = (f'In {ev["n"]} similar positions from different Hard games, replaying each button with the same '
            f'follow-up inputs for five seconds, {first}. On those same positions, {second}. ')
    return row["text"].replace("Previous policy chose ",note+"Previous policy chose ")


def assess(rows, offers, margin, cache=None):
    use = [o if o and o["strength"] > margin else None for o in offers]
    usual = [r["usual"] for r in rows]
    ranked = [o["key"] if o else k for o,k in zip(use,usual,strict=True)]
    picks = {"incumbent":usual, "estimated":ranked}
    if cache is not None:
        def choose(item):
            r,o = item
            return cache.choose(prompt(r,o)) if o else r["usual"]
        with ThreadPoolExecutor(3) as pool:
            picks["inkling"] = list(pool.map(choose,zip(rows,use,strict=True)))
    report = {h:{k:grade(rows,ks,h) for k,ks in picks.items()} for h in ("5s","12s")}
    choices = [dict(seed=r["seed"],tick=r["tick"],usual=k,offer=o,chosen=picks.get("inkling",ranked)[i])
               for i,(r,k,o) in enumerate(zip(rows,usual,use,strict=True)) if o]
    return report, choices


def run(groups, paths, expanded):
    folder = OUT / ("expanded" if expanded else "initial")
    folder.mkdir(exist_ok=True)
    def data(group):
        while not all((NATIVE/group/p.name).is_file() for p in groups[group]):
            sleep(5)
        items = entries(groups[group],NATIVE/group)
        if expanded and group in ("train","tune"):
            while not (MORE/(group+"-result.json")).is_file():
                sleep(5)
            items += entries([ROOT/p for p in paths[group]],MORE/group)
        return items
    banks = split_bank(data("train"))
    train_seeds = {r["seed"] for bank in banks for r in bank}
    tune = data("tune")
    def estimates(rows):
        check(train_seeds.isdisjoint(r["seed"] for r in rows), "Evaluation kickoff in training")
        return [compare(r,banks,expanded) for r in rows]
    offers = estimates(tune)
    trials = []
    for margin in MARGINS:
        report,_ = assess(tune,offers,margin)
        def improves(h):
            z = report[h]
            return better(z["estimated"],z["incumbent"])
        z = report["5s"]["estimated"]
        passes = improves("5s") and (not expanded or improves("12s"))
        trials.append(((passes,-z["ga"],z["regains"],z["gf"],-z["penalties"],margin),report))
    rank, tuning = max(trials,key=lambda v:v[0])
    margin = rank[-1]
    save(folder/"tuning.json",dict(training_positions=sum(map(len,banks)),training_games=len(train_seeds),
         margin=margin,qualifies=rank[0],results=tuning,margins=[dict(margin=q[-1],passed=q[0],results=z) for q,z in trials]))
    print(folder.name,"tune",tuning,rank[0],flush=True)
    if not rank[0]:
        save(folder/"decision.json",dict(advance=False,stopped_at="tuning"))
        return
    cache = DecisionCache(CACHE,SYSTEM,(BASE/"sampler-checkpoint.txt").read_text().strip())
    try:
        for name in ("public","archived"):
            rows = data(name)
            report,choices = assess(rows,estimates(rows),margin,cache)
            z = report["5s"]
            passed = better(z["inkling"],z["incumbent"]) and z["inkling"]["ga"] < z["incumbent"]["ga"]
            save(folder/(name+"-result.json"),dict(passed=passed,results=report,offers=choices))
            print(folder.name,name,z,passed,flush=True)
            if not passed:
                save(folder/"decision.json",dict(advance=False,stopped_at=name))
                return
        save(folder/"decision.json",dict(advance=True))
    finally:
        cache.db.close()


def main():
    groups = fixtures()
    paths = read(MORE/"games.json")
    original = [p.stem for group in groups.values() for p in group]
    historical = [Path(p).stem for group in paths.values() for p in group]
    check(len(set(original+historical)) == len(original+historical), "Source games overlap")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),native=signature(NATIVE/"design.json"),
        historical=signature(MORE/"games.json"),context=signature(Path(menu.__code__.co_filename)),
        neighbors=NEIGHBORS,margins=MARGINS,method="Reflect both wings to one frame. Split training games into "
        "two disjoint banks. Nominate a move using up to 24 physically similar games; verify its paired gain on "
        "up to 24 other similar games. Each kickoff votes once per bank. Select an abstention margin on tuning "
        "games. Test 80 training and 20 tuning games first, then 240 training and 60 tuning games when complete. "
        "The expanded estimate must also improve on independently measured 12-second continuations. If tuning "
        "qualifies, show Inkling counts of concessions and regains for both buttons without removing any options. "
        "Retain the incumbent outside these offers. Require fewer concessions, preserved recoveries, goals for "
        "and penalties for Inkling's actual inputs in each of two other fixture sets before full matches."))
    for expanded in (False,True):
        run(groups,paths,expanded)


if __name__ == "__main__":
    main()
