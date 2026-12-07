"""Measure what happened after the first different movement in each verified full match."""
from collections import Counter
from time import sleep

from hard_danger_receipt_evals import metrics
from hard_evals import check, first_difference, read, signature, verified_game
from match_store import save
from play_the_box_entry_comparison import TRIAL
from replay_box_entry_choices import fixtures


def outcomes(game,tick):
    states = [r["state"] for r in game["decisions"]]+[game["final_state"]]
    result = {}
    for h in (50,300):
        if tick+h >= len(states):
            continue
        future = states[tick+1:tick+h+1]
        counts = metrics(states[tick],future)
        result[str(h)] = dict(regain=counts["regain"],gf=future[-1]["score"][0]-states[tick]["score"][0],
                              ga=future[-1]["score"][1]-states[tick]["score"][1])
    return result


def inspect(paths,dests):
    cases = []
    transitions = Counter()
    summary = {}
    for path,dest in zip(paths,dests,strict=True):
        seed = int(path.stem[6:])
        a,b = verified_game(path.parent,seed),verified_game(dest,seed)
        t = first_difference(a,b)
        start = (a["score"][0]>a["score"][1]==0)
        end = (b["score"][0]>b["score"][1]==0)
        transitions[{(True,True):"both",(False,True):"gained",(True,False):"lost",(False,False):"neither"}[start,end]]+=1
        case = dict(seed=seed,current=a["score"],candidate=b["score"],first_change=t,
                    source=[signature(path),signature(dest/path.name)])
        if t is not None:
            original,candidate=(g["decisions"][t] for g in (a,b))
            review = candidate["box_entry_read"]
            check(original["state"]==candidate["state"] and review["original"]==original["reply"] and
                  review["alternative"]==candidate["reply"],"First different action was outside the movement review")
            case.update(original=original["reply"],chosen=candidate["reply"],
                        after={name:outcomes(g,t) for name,g in (("current",a),("candidate",b))})
            for name,windows in case["after"].items():
                for horizon,o in windows.items():
                    tally = summary.setdefault(horizon,{}).setdefault(name,Counter())
                    tally.update(matches=1,goals_for=o["gf"],goals_against=o["ga"],secure_regains=int(o["regain"] is not None))
        cases.append(case)
    return dict(matches=len(cases),different=sum(r["first_change"] is not None for r in cases),
                clean_win_transitions=transitions,following_the_first_change=summary,examples=cases)


def main():
    groups = fixtures()
    for name,grade in (("public",TRIAL/"scorecard.json"),("archived",TRIAL/"separate-scorecard.json")):
        while not grade.exists():
            if (TRIAL/"decision.json").exists():
                return
            sleep(4)
        paths = groups[name]
        if name=="public":
            dests = [TRIAL/p.parent.parent.name/"challenger" for p in paths]
        else:
            dests = [TRIAL/f"separate-{i//20+1}"/"challenger" for i in range(len(paths))]
        report = inspect(paths,dests)
        save(TRIAL/(name+"-first-change.json"),report)
        print(name,{k:v for k,v in report.items() if k!="examples"},flush=True)


if __name__=="__main__":
    main()
