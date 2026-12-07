"""Compare the frozen wing-passing player with its immediate parent and identify a real scoring possession."""
from collections import Counter
import json
from pathlib import Path
import sys

from test_restart_flight import fixtures, config
from match_analysis import score_totals
from match_store import load_match,save
from passing_reward import passing_stats
from switch_play import briefing,initial


def scoring_moves(g):
    rows=g["decisions"]
    moves=[]
    last=-1
    for i,r in enumerate(rows):
        if i<=last or r["reply"]!="p":
            continue
        cue=briefing(g,i)
        if not cue:
            continue
        follow=cue[0].startswith("You have aimed")
        plan=initial(g,i-1 if follow else i)
        if not plan or plan[2][2]!="p" or not follow and plan[1]!="p":
            continue
        s=r["state"]
        receive=None
        touches=[dict(tick=i,shirt=s["active"])]
        for j in range(i+1,min(len(rows),i+221)):
            z=rows[j]["state"]
            if z["score"][0]>s["score"][0]:
                if receive:
                    moves.append(dict(seed=g["seed"],tick=i,goal=j,receive=receive,
                        passer=s["active"],receiver=touches[1]["shirt"],intended=plan[2][3],
                        from_xy=s["ball"][:2],to_xy=rows[receive]["state"]["ball"][:2],touches=touches))
                    last=j
                break
            if z["mode"]!="normal" or z["score"]!=s["score"] or z["possession"][0]==1:
                break
            team,n=z["possession"]
            if team==0 and n!=touches[-1]["shirt"]:
                touches.append(dict(tick=j,shirt=n))
                if receive is None:
                    receive=j
            if receive is None and j-i>40:
                break
    return moves


def main():
    folder=Path(sys.argv[1]).resolve()
    frozen=json.loads((folder/"frozen.json").read_text())
    seeds=frozen["seeds"]
    parent=config("meet")
    fs=json.loads((folder/"features.json").read_text())
    assert fs.pop("switch_play")["mode"]=="inside" and fs==parent
    games=[load_match(folder/f"match-{s}.json") for s in seeds]
    assert all(g["finished"] and g["frames"]==len(g["decisions"])==3001 for g in games)
    candidates=[c for g in games for c in scoring_moves(g)]
    save(folder/"passing-goals.json",candidates)
    dest=folder/"paired-free-kick-control"
    current_scores=[g["score"] for g in games]
    current=sum((Counter(passing_stats(g)) for g in games),Counter())
    controls=[]
    baseline=Counter()
    for g in fixtures(dest,parent,seeds):
        controls.append(g["score"])
        baseline.update(passing_stats(g))
    summary=dict(seeds=seeds,current=score_totals(current_scores),parent=score_totals(controls),
                 current_scores=current_scores,parent_scores=controls,current_passing=current,parent_passing=baseline,
                 scoring_possessions_after_offered_inside_pass=len(candidates))
    save(dest/"comparison.json",summary)
    print(summary["current"],summary["parent"],current,baseline,"scoring moves",len(candidates),flush=True)


if __name__=="__main__":
    main()
