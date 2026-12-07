"""Find the moment a fast, low opposition ball became playable and link it to the same attack."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from audit_attack_origins import origins
from match_store import load_match, save
from tactical_context import xy
from test_switch_play import OUT as WING
from test_transition_handoff import OUT as HANDOFF, SOURCE

OUT=WING.parent/"intercept-running-ball"


def flights(game):
    rows=game["decisions"]
    s=[r["state"] for r in rows]+[game["final_state"]]
    phases,_=origins(game)
    goals={p["goal_tick"] for p in phases if p["goals"]}
    next_goal=None
    upcoming={}
    for j in reversed(range(len(s))):
        st=s[j]
        if st["possession"][0]==0 or st["mode"]!="normal":
            next_goal=None
        if j in goals:
            next_goal=j
        upcoming[j]=next_goal
    for i in range(1,len(rows)):
        st,prev=s[i],s[i-1]
        if (st["mode"]!="normal" or prev["mode"]!="normal" or st["score"]!=prev["score"]
                or st["possession"][0]!=-1 or prev["possession"][0]!=1 or st["ball"][0]>.35):
            continue
        bx,by=xy(st["ball"])
        u,v=xy(st["ball_direction"])
        if st["ball"][2]>1.2 or st["ball_direction"][2]>.3 or u>=-.007 or dist((0,0),(u,v))*54.4<.95:
            continue
        n=st["active"]
        end=i
        while end<min(len(s)-1,i+48) and s[end]["score"]==st["score"] and s[end]["mode"]=="normal" and s[end]["possession"][0]==-1:
            end+=1
        nxt=s[end]
        side,owner=nxt["possession"] if nxt["mode"]=="normal" and nxt["score"]==st["score"] else (-1,-1)
        # Keep direct shots and the passer's own next touch visible as distinct outcomes.
        result=("our touch" if side==0 else "other opponent" if side==1 and owner!=prev["possession"][1]
                else "same opponent" if side==1 else "unclaimed")
        linked=upcoming[i]
        pos=xy(nxt["ball"])
        yield dict(tick=i,end=end,result=result,receiver=owner,passer=prev["possession"][1],shirt=n,
                   start=[bx*54.4,by*54.4],arrival=[p*54.4 for p in pos],flight=end-i,
                   active_to_arrival=round(dist(xy(st["ours"][n]),pos)*54.4,2),
                   goal=linked if linked is not None and linked-i<=160 else None)


def fixtures():
    folders=[WING/"development/inside",WING/"confirmation/inside",SOURCE,HANDOFF/"development/original",
             HANDOFF/"target-distance/development/original",WING.parent/"own-half-carries/development/original",
             SOURCE.parent/"20261202T133156587343Z/paired-wing-passing-control"]
    paths=[p for d in folders for p in sorted(d.glob("match-*.json"))]
    assert len({p.name for p in paths})==len(paths)
    return paths


def measure(path):
    g=load_match(path)
    return g["seed"],g["score"][1],list(flights(g))


def main():
    OUT.mkdir(exist_ok=True)
    cases=[];counts=Counter();links=set();goals=0
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed,ga,found in pool.map(measure,fixtures()):
            goals+=ga
            counts["matches"]+=1
            for c in found:
                cnt=c["result"]
                counts[cnt]+=1
                if c["goal"] is not None:
                    links.add((seed,c["goal"]))
                    counts[cnt+" followed by goal"]+=1
                cases.append(dict(seed=seed,**c))
    save(OUT/"audit.json",dict(counts=counts,goals=goals,distinct_linked_goals=len(links),cases=cases))
    print(counts,goals,len(links),flush=True)


if __name__=="__main__":
    main()
