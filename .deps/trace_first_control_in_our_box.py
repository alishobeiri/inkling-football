"""Trace the first controlled entry into our penalty area in each attack while the score is clean."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from hard_danger_receipt_evals import openings as central_receptions
from hard_evals import TRIALS, check, read, signature, verified_game
from match_store import save
from shot_preparation import M, metres


PARENT = TRIALS / "defender-trailing-ball-v1"
FIXTURES = PARENT / "full-matches-fresh-regain-shot-census/design.json"
OUT = PARENT / "first-control-in-our-box"


def in_box(s):
    x,y = metres(s["ball"])
    return x <= -M+16.5 and abs(y) <= 20.16


def inspect(path):
    game = verified_game(path.parent,int(path.stem[6:]))
    states = [r["state"] for r in game["decisions"]] + [game["final_state"]]
    receipts = set(central_receptions(states))
    entries, restarts = [], []
    chain = None
    previous = None
    restart = dict(mode="kickoff",tick=0,side=None,goal=None)
    last_origin = "kickoff"
    first_goal = None
    first_entry = None
    for t,s in enumerate(states):
        changed = t and s["score"] != states[t-1]["score"]
        if changed:
            restart["goal"] = t if s["score"][1] else None
            restarts.append(restart)
            if s["score"][1]:
                first_goal = t
                if chain:
                    first_entry = chain["entry"]
                    if first_entry is not None:
                        first_entry["goal"] = t
                break
            restart = dict(mode="kickoff",tick=t,side=None,goal=None)
            last_origin = "kickoff"
            chain = previous = None
        if s["mode"] != "normal":
            if t and (s["mode"] != states[t-1]["mode"] or changed):
                restarts.append(restart)
                restart = dict(mode=s["mode"],tick=t,side=None,goal=None)
            last_origin = s["mode"]
            chain = previous = None
            continue
        side,shirt = s["possession"]
        if side < 0:
            continue
        if restart["side"] is None:
            restart["side"] = side
        if side == 0:
            chain = previous = None
            last_origin = "our possession"
            continue
        if chain is None:
            chain = dict(start=t,entry=None)
        if chain["entry"] is None and in_box(s):
            if previous is None:
                kind = "first control inside"
            else:
                kind = "carry across line" if previous == shirt else "new receiver inside"
            event = dict(seed=game["seed"],tick=t,kind=kind,origin=last_origin,score=s["score"][0],
                         shirt=shirt,active=s["active"],goal=None,chain_start=chain["start"])
            chain["entry"] = event
            entries.append(event)
        previous = shirt
    if first_goal is None:
        restarts.append(restart)
    for e in entries:
        end = e["goal"] if e["goal"] is not None else e["tick"]
        e["central_receipt_before_entry"] = any(e["chain_start"]<=t<=e["tick"] for t in receipts)
        e["central_receipt_before_goal"] = e["goal"] is not None and any(e["chain_start"]<=t<end for t in receipts)
    return dict(seed=game["seed"],first_goal=first_goal,entry_before_goal=first_entry is not None,
                restarts=restarts,entries=entries,score=game["score"])


def summarize(games):
    groups = defaultdict(list)
    modes = defaultdict(Counter)
    for game in games:
        for entry in game["entries"]:
            groups[entry["kind"]].append(entry)
        for start in game["restarts"]:
            if start["side"]==1:
                mode=modes[start["mode"]]
                mode["opponent_first_control"]+=1
                mode["first_goal_by_20s_before_next_restart"]+=int(start["goal"] is not None and start["goal"]-start["tick"]<=200)
    report={}
    for kind,entries in groups.items():
        goals=[e for e in entries if e["goal"] is not None]
        report[kind]=dict(entries=len(entries),first_concessions=len(goals),
            preceded_by_receipt_prompt=sum(e["central_receipt_before_goal"] for e in goals),
            median_seconds_to_goal=median((e["goal"]-e["tick"])/10 for e in goals) if goals else None)
    return dict(matches=len(games),first_concessions=sum(g["first_goal"] is not None for g in games),
        goals_without_controlled_box_entry=sum(g["first_goal"] is not None and not g["entry_before_goal"] for g in games),
        entries=report,restarts=dict(modes))


def main():
    paths=[Path(p) for p in read(FIXTURES)["fixtures"]]
    check(len(paths)==len({p.stem for p in paths})==280,"Changed incumbent census")
    with ProcessPoolExecutor(3) as pool:
        games=list(pool.map(inspect,paths))
    public={s for b in read(PARENT/"design.json")["screen"] for s in b}
    groups=dict(public=[g for g in games if g["seed"] in public],other_archive=[g for g in games if g["seed"] not in public],all=games)
    result={k:summarize(v) for k,v in groups.items()}
    OUT.mkdir(exist_ok=True)
    save(OUT/"results.json",dict(source=signature(FIXTURES),groups=result,games=games))
    print(result["all"],flush=True)


if __name__=="__main__":
    main()
