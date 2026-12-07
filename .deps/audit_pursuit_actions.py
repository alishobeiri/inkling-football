"""Audit actual steering sequences and the post estimate used in the hard prompt comparison."""
import json
from collections import Counter
from math import dist
from compare_dribble_pursuit import OUT
from dribble_pursuit import METRES,briefing,pursuit
from match_store import load_match,save
from tactical_context import xy

def post_clearance(point, keeper, y):
    dx,dy=-1-point[0],y-point[1]
    t=max(0,min(1,((keeper[0]-point[0])*dx+(keeper[1]-point[1])*dy)/(dx*dx+dy*dy)))
    return dist(keeper,(point[0]+t*dx,point[1]+t*dy))*METRES

def measure(folder):
    counts=Counter()
    for file in sorted(folder.glob("match-*.json")):
        g=load_match(file)
        rows=g["decisions"]
        last=None
        for i,r in enumerate(rows):
            cue=briefing(g,i)
            if not cue:continue
            s=r["state"]
            me,carrier,v,(cx,cy)=pursuit(rows,i)
            n=s["active"];k=r["reply"];keeper=xy(s["ours"][0])
            counts["decisions"]+=1
            counts["steered"]+=k!=cue[1]
            counts["sprint_and_direction_next_tick"]+=i+1<len(rows) and rows[i+1]["state"]["active"]==n and "sprint" in rows[i+1]["state"]["sticky"] and r["action"] in rows[i+1]["state"]["sticky"]
            ticks=min(14,max(5,round(dist(me,carrier)*METRES/.68)))
            q=(carrier[0]+ticks*cx,carrier[1]+ticks*cy)
            side=-.055 if keeper[1]>=0 else .055
            diff=post_clearance(q,keeper,side)-post_clearance(q,keeper,-side)
            counts["post_with_more_geometric_space"]+=diff>.15
            counts["post_with_less_geometric_space"]+=diff<-.15
            counts["post_similar_space"]+=abs(diff)<=.15
            if last is None or i-last[0]>20 or (n,s["possession"][1])!=last[1:]:
                counts["encounters"]+=1
            last=(i,n,s["possession"][1])
    return counts

if __name__=="__main__":
    rs={m:measure(OUT/"development/hard"/m) for m in ("meet","block")}
    save(OUT/"steering-audit.json",rs);print(rs)
