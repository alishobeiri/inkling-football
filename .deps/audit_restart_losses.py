"""Identify what precedes opponent free kicks and penalties in recorded medium matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist

from audit_running_balls import fixtures
from branch_box_approach import OUT as BOX
from match_store import load_match, save
from tactical_context import xy


def team_at_restart(s):
    if s["possession"][0] >= 0:
        return s["possession"][0]
    ball = xy(s["ball"])
    def nearest(team):
        return min(dist(xy(p),ball)*54.4 for p,on in zip(s[team],s[team+"_active"]) if on)
    difference = nearest("ours")-nearest("theirs")
    return 1 if difference > 1 else 0 if difference < -1 else -1


def inspect(path):
    game = load_match(path)
    rows = game["decisions"]+[dict(state=game["final_state"])]
    events = []
    for i,r in enumerate(rows[1:],1):
        s = r["state"]
        mode = s["mode"]
        if mode not in ("free_kick","penalty") or mode==rows[i-1]["state"]["mode"]:
            continue
        end = i
        while end < len(rows) and rows[end]["state"]["mode"]==mode:
            end += 1
        if end==len(rows) or team_at_restart(rows[end-1]["state"])!=1:
            continue
        last = None
        prior_kick = None
        slide = None
        for j in range(i-1,max(-1,i-26),-1):
            z = rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"]:
                break
            if last is None and z["possession"][0]>=0:
                last = z["possession"][0]
            who = z["active"]
            button = rows[j].get("reply")
            if prior_kick is None and button in ("p","h","l","s") and z["possession"]==[0,who]:
                prior_kick = i-j
            if slide is None and who and button=="t" and z["possession"][0]!=0:
                gap = dist(xy(z["ours"][who]),xy(z["ball"]))*54.4
                if gap <= 5:
                    slide = i-j
        label = ("nearby slide within 1.5 s" if slide is not None and slide<=15 else
                 "our kick before stoppage" if prior_kick is not None and last==0 else
                 "last possession ours" if last==0 else "last possession theirs" if last==1 else "ball loose")
        goal = False
        for point in rows[end:]:
            z = point["state"]
            if z["score"]!=s["score"]:
                goal = z["score"][1]>s["score"][1]
                break
            if z["mode"]!="normal" or z["possession"][0]==0:
                break
        events.append(dict(seed=game["seed"],tick=i,mode=mode,depth=(1+rows[end-1]["state"]["ball"][0])*54.4,
                           preceding_play=label,near_slide_ticks=slide,our_kick_ticks=prior_kick,goal=goal))
    return events


if __name__=="__main__":
    paths=fixtures()
    with ProcessPoolExecutor(max_workers=3) as pool:
        events=[row for batch in pool.map(inspect,paths) for row in batch]
    counts={}
    for e in events:
        counts.setdefault(e["preceding_play"],Counter()).update(restarts=1,goals=int(e["goal"]),penalties=int(e["mode"]=="penalty"))
    out=BOX.parent/"restart-origins"
    out.mkdir(exist_ok=True)
    save(out/"audit.json",dict(matches=len(paths),groups=counts,events=events))
    print(len(paths),counts,flush=True)
