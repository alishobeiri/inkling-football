"""Choose a turnover press on training seeds using the current score, then test it on held-out matches."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_store import save
from select_defensive_intervention import cases

OUT=ROOT/"runs/tinker-imitation/goal-tuned-pair-distillation/counterpress-after-turnovers"


def totals(rows, choose):
    selected=[]
    for seed,c in rows:
        method=choose(c)
        outcome=c["outcomes"][method]
        us,opp=outcome["score"]
        selected.append((us-c["score"][0],opp-c["score"][1],int(us>opp and opp==0),
                         int(us>opp),int(outcome["box_entry"])))
    fields=("goals_for","goals_against","clean_wins_at_window_end","leads_at_window_end","deep_opponent_entries")
    return dict(positions=len(rows),**dict(zip(fields,map(sum,zip(*selected)))))


def policy(method,scope):
    def selected(c):
        us,opp=c["score"]
        applies=(scope=="all" or scope=="clean_lead" and us>0 and opp==0
                 or scope=="still_clean" and opp==0)
        return method if applies else "base"
    return selected


if __name__=="__main__":
    design=json.loads((OUT/"design.json").read_text())
    train=design["training"];test=design["validation"]
    assert set(train).isdisjoint(test)
    deadline=time.monotonic()+3600
    for split in [train,test]:
        while not all((OUT/f"seed-{s}.json").is_file() for s in split):
            if time.monotonic()>deadline:raise TimeoutError("Turnover replays unfinished")
            time.sleep(3)
        if split==train:
            tr=cases(OUT,train)
            rows=[]
            for method in design["actions"]:
                for scope in (("all",) if method=="base" else ("all","clean_lead","still_clean")):
                    t=totals(tr,policy(method,scope))
                    rows.append(dict(method=method,scope=scope,**t))
            # Rank by protecting a lead without conceding; an outright reduction in conceded goals breaks a tie.
            chosen=max(rows,key=lambda v:(v["clean_wins_at_window_end"],-v["goals_against"],
                        v["leads_at_window_end"],v["goals_for"]))
            save(OUT/"score-aware-training-selection.json",dict(chosen=chosen,candidates=rows))
    valid=cases(OUT,test);choose=policy(chosen["method"],chosen["scope"])
    comparison=dict(method=chosen["method"],scope=chosen["scope"],
        validation_baseline=totals(valid,policy("base","all")),validation_selected=totals(valid,choose),
        affected=sum(choose(c)!="base" for _,c in valid))
    save(OUT/"score-aware-validation.json",comparison)
    print(comparison,flush=True)
