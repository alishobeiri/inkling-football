"""Identify the last opportunity for a different player or earlier touch to prevent a warned loss."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_clean_defenses import frozen_json
from fit_clean_win_value import probability
from hard_evals import check, read, signature, verified_game
from identify_vulnerable_outlet_passes import OUT as RISK
from match_store import save
from replay_box_entry_choices import fixtures


OUT = RISK/"possession-before-the-passing-decision"


def origin(states, start, passer):
    """Last player to hold three consecutive ticks in the preceding three seconds."""
    score = states[start]["score"]
    for i in range(start-1, max(1,start-31), -1):
        state = states[i]
        if state["mode"]!="normal" or state["score"]!=score:
            return "restart"
        team, shirt = state["possession"]
        if team == -1:
            continue
        previous = states[i-2:i]
        if all(s["possession"]==[team,shirt] and s["score"]==score and s["mode"]=="normal" for s in previous):
            return "opponent" if team==1 else "same player" if shirt==passer else "teammate"
    return "unsettled"


def fixture(job):
    group, path = job
    target = OUT/group/path.name
    packet = RISK/group/path.name
    stamp = signature(packet)
    if target.is_file():
        result = read(target)
        check(result["outlets"]==stamp and result["match"]==signature(path),"Outlet or game changed")
        return result
    seed = int(path.stem[6:])
    game = verified_game(path.parent,seed)
    examples = read(packet)
    check(examples["source"]==signature(path),"Different match from the passing warning")
    states = [r["state"] for r in game["decisions"]] + [game["final_state"]]
    head = read(RISK/"estimates.json")["passing"]
    events = []
    for e in examples["examples"]:
        if probability(e["x"],head["model"]) < head["cut"]:
            continue
        i = e["tick"]
        s = states[i]
        n = s["active"]
        check(e["seed"]==seed and s["possession"]==[0,n],"Different passer at the warning")
        start = i
        while start>0:
            p = states[start-1]
            if p["active"]!=n or p["possession"]!=[0,n] or p["score"]!=s["score"] or p["mode"]!="normal":
                break
            start-=1
        events.append(dict(tick=i,passer=n,score=s["score"],age=i-start,origin=origin(states,start,n),
                           result=e["result"],result_tick=i+e["delay"]))
    first_goal = next((i for i,s in enumerate(states) if s["score"][1]),None)
    exposed = []
    if first_goal is not None:
        for e in events:
            if not (e["result"]=="loss" and first_goal-100<=e["tick"]<first_goal and e["result_tick"]<=first_goal):
                continue
            # Exclude any breaks and settled recoveries after the warned turnover up to the goal.
            consecutive = 0
            for s in states[e["result_tick"]:first_goal]:
                if s["mode"]!="normal" or s["score"]!=e["score"]:
                    break
                consecutive=consecutive+1 if s["possession"][0]==0 else 0
                if consecutive>=3:
                    break
            else:
                exposed.append(e["tick"])
    result = dict(seed=seed,match=examples["source"],outlets=stamp,first_goal=first_goal,
                  preceding_losses=exposed,events=events)
    save(target,result)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),model=signature(RISK/"estimates.json"),
        method="Use every frozen own-half pass warning on 40+60 complete Hard matches. Count uninterrupted ticks "
        "with the current carrier and the last settled possession before that spell. A settled player held the "
        "ball three ticks. Include one count per first concession where a warned loss occurred within ten seconds "
        "with no restart or subsequent three-tick team recovery. This measures coverage, not causation."))
    for group,paths in ((g,fixtures()[g]) for g in ("public","archived")):
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            games = list(pool.map(fixture,[(group,p) for p in paths]))
        cases = [e for game in games for e in game["events"]]
        report = dict(matches=len(games),warnings=len(cases),first_concessions=sum(g["first_goal"] is not None for g in games),
                      first_concessions_after_warning=sum(bool(g["preceding_losses"]) for g in games),by_result={})
        for label,events in (("loss",[e for e in cases if e["result"]=="loss"]),
                             ("other",[e for e in cases if e["result"]!="loss"])):
            counts = Counter()
            for e in events:
                timing = "first two ticks" if e["age"]<=1 else "0.2 to 0.5 s" if e["age"]<=5 else "0.6 s or longer"
                counts[timing+" after "+e["origin"]]+=1
            report["by_result"][label] = dict(cases=len(events),timing=counts)
        save(OUT/(group+"-summary.json"),report)
        print(group,report,flush=True)


if __name__=="__main__":
    main()
