"""Count actual completed open-play passes, passing moves, and sources of goals on the paired fixtures."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from coach_defensive_examples import wait_for
from learn_hard_defensive_examples import OUT
from match_store import load_match,save
from play_crowded_warning import read
from play_hard_defensive_examples import OUT as FIRST
from replicate_hard_recovery import OUT as VALIDATION
from review_loft_concessions import origin
from trace_native_concessions import scan

PASSES={"short pass","long pass","high pass"}


def match(path):
    g=load_match(path)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    mode=[(r["state"]["mode"],r["state"]["score"]) for r in rows]
    goals=Counter()
    for t in range(1,len(rows)):
        if mode[t][1][1]>mode[t-1][1][1]:
            kind=origin(rows,t)["kind"]
            goals["goals_against"]+=1;goals[kind]+=1
            if mode[t-1][1][1]==0:goals["first_goal_"+kind]+=1
    assert goals["goals_against"]==g["score"][1]
    dest=path.parent/"physical-contacts";dest.mkdir(exist_ok=True)
    obs=scan((path,dest))
    assert obs["score"]==g["score"] and obs["seed"]==g["seed"]
    events=obs["touches"]
    stats=Counter();chain=0;last_tick=0;pending=None
    for e in events:
        t=e["tick"];s=rows[t]["state"]
        reset=(s["mode"]!="normal" or any(mode[k]!=mode[t] for k in range(last_tick,t)))
        if reset:
            chain=0;pending=None
        last_tick=t
        if s["mode"]!="normal":continue
        if e["team"]:
            pending=None;chain=0
        elif pending and e["shirt"]==pending["shirt"] and e["ms"]>pending["ms"]:
            pending=None;chain=0
        elif pending and e["shirt"]!=pending["shirt"]:
            age=t-pending["tick"]
            if age<=60:
                stats["completed_"+pending["action"]]+=1;chain+=1
                stats["three_pass_moves"]+=chain==3
                stats["longest_move"]=max(chain,stats["longest_move"])
            else:chain=0
            pending=None
        if e["team"]:continue
        if e["type"]=="kicked" and e["action"] in PASSES:
            stats["kicked_"+e["action"]]+=1;pending=e
        elif e["type"]=="kicked" and e["action"] in ("shot","header"):
            pending=None;chain=0
    return dict(seed=g["seed"],goals=goals,passing=stats)


def main(stage):
    root=FIRST if stage=="original" else VALIDATION
    phases=["first"] if stage=="original" else ["first","second"]
    outputs={}
    for phase in phases:
        for j in (1,2):
            for arm in ("current","factual"):
                wait_for(root/f"{phase}-{j}"/arm/"summary.json")
        outputs[phase]={}
        with ProcessPoolExecutor(3) as pool:
            for arm in ("current","factual"):
                paths=sorted(root.glob(phase+"-*/"+arm+"/match-*.json"));assert len(paths)==40
                stats=list(pool.map(match,paths))
                goals=sum((Counter(z["goals"]) for z in stats),Counter())
                passing=sum((Counter(z["passing"]) for z in stats),Counter())
                passing["longest_move"]=max(z["passing"].get("longest_move",0) for z in stats)
                outputs[phase][arm]=dict(goals=goals,passing=passing)
        print(stage,phase,outputs[phase],flush=True)
    save(OUT/("match-play-"+stage+".json"),outputs)


if __name__=="__main__":main(sys.argv[1])
