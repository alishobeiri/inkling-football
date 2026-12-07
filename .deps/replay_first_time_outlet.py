"""Compare when to request an observable short outlet for an incoming contested loose ball."""
from collections import Counter
from pathlib import Path
import sys

from audit_own_half_losses import OUT as PROJECT
from branch_runner_or_carrier import CACHE,PARENT,groups
from branch_return_run import collect
from evaluate_inkling import DecisionCache
from match_store import save
from own_half_recovery import approach
from passing_targets import held_key
from protected_pass import support
from replay_own_half_recovery import SPAN,engine
from test_central_regain import BASE

OUT=PROJECT/"first-time-outlet"
MODES=("usual","early","on_control","aim_before")


def offer(rows,i):
    s=rows[i]["state"]
    if s["possession"][0]!=-1 or not (f:=approach(rows,i)):
        return None
    outlet=support(s,rows[i-1]["state"])
    if not outlet or not outlet[2]:
        return None
    return dict(f,aim=outlet[1],target=outlet[2],already_aimed=held_key(s)==outlet[1])


def buffer_points(game):
    rows=game["decisions"]
    found={}
    previous=-SPAN
    for i in range(1,len(rows)-SPAN):
        if i-previous>=SPAN and (f:=offer(rows,i)):
            found[i]=f
            previous=i
    return found


def opening_button(mode,h,states,f):
    # Stop immediately on loss, a restart, or automatic control switching to another player.
    if h>15:
        return None
    s=states[-1]
    if any(z["score"]!=states[0]["score"] or z["mode"]!="normal" or z["active"]!=f["shirt"]
           or z["possession"][0]==1 or z["possession"][0]==0 and z["possession"][1]!=f["shirt"] for z in states):
        return None
    first_owned=next((j for j,z in enumerate(states) if z["possession"]==[0,f["shirt"]]),None)
    kick=0 if mode=="early" else first_owned
    if kick is not None:
        if kick>9 or h-kick>6:
            return None
        if h==kick:
            return "p"
        return "5" if held_key(s)==f["aim"] else f["aim"]
    if mode=="aim_before" and h<2:
        return f["aim"]
    return None


def buffer_outcome(states,f):
    for s in states[1:51]:
        if s["score"]!=states[0]["score"] or s["mode"]!="normal":
            break
        side,n=s["possession"]
        if side==1:
            return dict(named=False,teammate=False,opponent=True,stopped=False)
        if side==0 and n!=f["shirt"]:
            return dict(named=n==f["target"],teammate=True,opponent=False,stopped=False)
    return dict(named=False,teammate=False,opponent=False,stopped=True)


def run():
    OUT.mkdir(exist_ok=True)
    sets={"development":sorted(BASE.glob("match-*.json"))[:24],"confirmation":groups()["test"]}
    assert all(sets.values()) and not ({p.stem for p in sets["development"]} & {p.stem for p in sets["confirmation"]})
    save(OUT/"design.json",dict(seeds={k:[p.stem for p in v] for k,v in sets.items()},method=(
        "Only use a low loose ball after an opponent touch with the controlled outfielder and challenger "
        "within reach, plus a plausible clear outfield outlet. From exactly the same native snapshot compare "
        "ordinary play, pressing short pass before contact, pressing it on first possession, or aiming up to "
        "two ticks before contact and pressing on first possession. After the button maintain the selected aim "
        "for up to 0.6 seconds even during a loose-ball interval as long as the same player remains controlled. "
        "Count the first different controller or stoppage, regains, retention and controlled exits, and both "
        "teams' goals over 15 seconds. For each stage require more teammate first touches, no loss of controlled "
        "exits or regains, no more concessions, and at least 90% of original goals for.")))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    eligible=list(MODES[1:])
    try:
        for stage,files in sets.items():
            cases=collect(files,stage,cache,OUT,__file__)
            scores={m:Counter() for m in MODES}
            for case in cases:
                for m,v in case["outcomes"].items():
                    scores[m].update(cases=1,**v)
            b=scores["usual"]
            eligible=[m for m in eligible if scores[m]["teammate"]>b["teammate"]
                      and scores[m]["controlled_exit"]>=b["controlled_exit"] and scores[m]["regain"]>=b["regain"]
                      and scores[m]["ga"]<=b["ga"] and scores[m]["gf"]>=.9*b["gf"]]
            save(OUT/(stage+".json"),dict(scores=scores,eligible=eligible))
            print(stage,scores,eligible,flush=True)
            if not eligible:
                break
        save(OUT/"decision.json",dict(stage=stage,eligible=eligible))
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],study="buffer")
    else:
        run()
