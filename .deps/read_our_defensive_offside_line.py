"""Find opposing runs kept onside by the defender Inkling controls."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path

from compare_clean_defenses import frozen_json
from hard_evals import TRIALS, check, read, signature, verified_game
from match_store import save
from replay_box_entry_choices import fixtures
from shot_preparation import M, metres


OUT = TRIALS/"the-defender-who-sets-the-line-v1"
HORIZON = 80


def read_line(s):
    side,carrier = s["possession"]
    n = s["active"]
    if side!=1 or not carrier or not n or s["mode"]!="normal" or s["score"][1]:
        return
    ball = metres(s["ball"])
    if not -M+6<ball[0]<10:
        return
    depth = sorted((metres(p)[0],j) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on)
    if len(depth)<3 or depth[0][1]!=0 or depth[1][1]!=n:
        return
    # With the keeper deepest, removing our controlled defender from the line leaves the next teammate.
    line = min(0.,ball[0],depth[1][0])
    next_line = min(0.,ball[0],depth[2][0])
    if next_line-line<1.5:
        return
    me = metres(s["ours"][n])
    candidates = []
    for j,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])):
        if not on or j in (0,carrier):
            continue
        pos = metres(p)
        if not line+.12<=pos[0]<=next_line-.12 or dist(pos,ball)>36:
            continue
        candidates.append((dist(pos,(-M,0)),j,pos))
    if not candidates:
        return
    _,runner,target = min(candidates)
    return dict(defender=n,carrier=carrier,runner=runner,anchor=depth[2][1],ball=ball,me=me,target=target,
                line=line,next_line=next_line,space=next_line-line,runner_onside=target[0]-line,
                gap_to_ball=dist(me,ball),gap_to_runner=dist(me,target))


def openings(rows):
    last = -HORIZON
    for t,row in enumerate(rows[:-HORIZON]):
        if t-last<HORIZON:
            continue
        info = read_line(row["state"])
        if info:
            yield t,info
            last=t


def result(start,future,info):
    own = their = 0
    receipt = carrier_through = False
    gf = ga = 0
    highest_line = start_line = info["line"]
    exposed = 0
    for age,z in enumerate(future,1):
        gf,ga = (b-a for a,b in zip(start["score"],z["score"]))
        if gf or ga or z["mode"]!="normal":
            break
        team,j = z["possession"]
        own = own+1 if team==0 else 0
        if own>=3:
            break
        depth = sorted(metres(p)[0] for p,on in zip(z["ours"],z["ours_active"]) if on)
        line = min(0.,metres(z["ball"])[0],depth[1])
        if age<=6:
            highest_line=max(highest_line,line)
        if team==1:
            their+=1
            receipt |= j==info["runner"]
            carrier_through |= j==info["carrier"] and metres(z["ball"])[0] < start_line-1
            exposed += z["ball"][0]<-.70 and abs(z["ball"][1])<.24
    return dict(runner_receives=receipt,carrier_dribbles_through=carrier_through,box_ticks=exposed,
                regain=own>=3,opponent_ticks=their,goal_against=ga,goal_for=gf,
                line_rose_half_metre=highest_line>=start_line+.5)


def inspect(job):
    group,path = job
    dest = OUT/group/path.name
    stamp = signature(path)
    if dest.exists():
        packet = read(dest)
        check(packet["source"]==stamp,"Changed offside-line fixture")
        return packet
    g=verified_game(path.parent,int(path.stem[6:]))
    rows=g["decisions"]
    states=[r["state"] for r in rows]+[g["final_state"]]
    events=[]
    for t,info in openings(rows):
        events.append(dict(tick=t,info=info,button=rows[t]["reply"],outcome=result(states[t],states[t+1:t+HORIZON+1],info)))
    d=dict(seed=g["seed"],source=stamp,first_conceded=bool(g["score"][1]),events=events)
    save(dest,d)
    return d


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),method="Use observations available before the "
        "opponent releases the ball. The controlled outfielder alone keeps a forward onside behind the next deepest "
        "teammate. The actual line includes the ball and halfway. Require a 1.5 metre gap and omit borderline calls. "
        "Use disjoint eight-second windows while the clean sheet is intact. Count receipt by the runner, the "
        "carrier going through directly, seconds in our box, and first goals before a restart or settled recovery."))
    for group in ("public","archived"):
        paths=fixtures()[group]
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            games=list(pool.map(inspect,[(group,p) for p in paths]))
        events=[e for g in games for e in g["events"]]
        counts=Counter()
        for e in events:
            counts.update(e["outcome"])
        report=dict(matches=len(games),matches_with_openings=sum(bool(g["events"]) for g in games),openings=len(events),
                    all_first_concessions=sum(g["first_conceded"] for g in games),outcomes=counts)
        save(OUT/(group+"-report.json"),report)
        print(group,report,flush=True)


if __name__=="__main__":
    main()
