"""Audit lane-cover interventions at their first changed decision in each native branch."""
from collections import Counter,defaultdict
from math import dist
from audit_hard_final_pass import HARD,NEW
from compare_dribble_pursuit import OUT
from match_store import load_match,save
from tactical_context import xy,lane_gap
import json

def geometry(s):
    n=s["active"];owner=s["possession"][1]
    me=xy(s["ours"][n]);runner=xy(s["theirs"][owner])
    others=[xy(p) for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if i not in (0,n) and on]
    nearest=min(dist(p,runner) for p in others)*54.4
    gap=dist(me,runner)*54.4
    screen=lane_gap(runner,(-1.,0.),others)*54.4
    return dict(behind=round((me[0]-runner[0])*54.4,2),lateral=round((abs(me[1])-abs(runner[1]))*54.4,2),
                goal_distance=round(dist(runner,(-1.,0.))*54.4,1),nearest_other=round(nearest,2),
                gap=round(gap,2),screen=round(screen,2),closest=gap<=nearest,other_goal_side=any(p[0]<runner[0] and dist(p,runner)*54.4<9 for p in others))

def main():
    data=json.loads((OUT/"paired-windows.json").read_text())["events"]
    records=[]
    for d in (HARD,NEW/"hard/usual"):
        for p in sorted(d.glob("match-*.json")):
            g=load_match(p)
            for e in (x for x in data if x["seed"]==g["seed"]):
                b=e["outcomes"]["usual"];a=e["outcomes"]["block"]
                if a["first_changed_tick"] is None:continue
                i=e["tick"]+a["first_changed_tick"];s=g["decisions"][i]["state"]
                fields=geometry(s)
                records.append(dict(seed=g["seed"],tick=i,group="first" if d==HARD else "next",saved=b["ga"]>a["ga"],
                    extra=b["ga"]<a["ga"],regain=int(a["regained"] is not None)-int(b["regained"] is not None),**fields))
    summary=defaultdict(Counter)
    for r in records:
        for category in ("all","behind" if r["behind"]>0 else "goal side",
                         "outside" if r["lateral"]>0 else "inside",
                         "nearer" if r["closest"] else "another nearer",
                         "covered" if r["other_goal_side"] else "uncovered",
                         "central" if r["screen"]<3 else "clear lane"):
            summary[r["group"]+" "+category].update(n=1,saved=r["saved"],extra=r["extra"],regain=r["regain"])
    save(OUT/"paired-cover-audit.json",dict(cases=records,groups=summary))
    for k,v in sorted(summary.items()):print(k,v)
    print("goal changes")
    for r in records:
        if r["saved"] or r["extra"]:print(r)

if __name__=="__main__":main()
